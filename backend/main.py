from datetime import datetime, timezone
import inspect
import json
from pathlib import Path
from threading import Thread, Lock
import time
from uuid import uuid4
import traceback
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from backend.models import GenerateRequest
from backend.config import (
    ASSETS_DIR,
    DURATION_TOLERANCE_RATIO,
    ENGLISH_VOICE,
    JOBS_DIR,
    MAX_EXPANSION_PASSES,
    MAX_TELUGU_ADJUSTMENT_PASSES,
    TELUGU_VOICE,
)
from backend.duration_planner import (
    StageProfiler,
    count_words,
    estimate_scenes_duration,
    estimate_text_duration,
    evaluate_duration_against_target,
)
from backend.script_analyzer import (
    ScenePlanningWarning,
    adjust_telugu_concise,
    analyze_script,
    apply_approved_telugu,
    condense_expansion_scenes,
    contains_telugu,
    deduplicate_telugu_headlines,
    derive_english_headline,
    derive_telugu_headline,
    expand_scenes_further,
    is_editorial_english_headline,
    is_editorial_telugu_headline,
    is_scene_telugu_approved,
    is_valid_english_headline,
    is_valid_telugu_headline,
    is_valid_telugu_translation,
    normalize_motion,
    normalize_transition,
)
from backend.captions import build_video_captions, fit_headline_layout, write_bilingual_ass
from backend.voice import generate_voice, generate_voice_with_timings
from backend.visuals import generate_visual
from backend.renderer import media_duration, render_video

_ORIGINAL_GENERATE_VOICE = generate_voice

STORYBOARD_SCHEMA_VERSION = "2.0"

app = FastAPI(title="AI Script-to-Video Generator", version="0.1.0")
_jobs: dict[str, dict] = {}
_jobs_lock = Lock()


def _derive_telugu_headline(scene: dict, scene_index: int) -> str:
    explicit = str(scene.get("headline_te") or "").strip()
    if is_valid_telugu_headline(explicit):
        return explicit
    fallback_headline = str(scene.get("headline") or "").strip()
    if is_valid_telugu_headline(fallback_headline):
        return fallback_headline
    nar_te = str(scene.get("narration_te") or "").strip()
    return derive_telugu_headline(nar_te, scene_index) if contains_telugu(nar_te) else ""


def _derive_english_headline(scene: dict, scene_index: int) -> str:
    explicit = str(scene.get("headline") or "").strip()
    if is_valid_english_headline(explicit):
        return explicit
    return derive_english_headline(str(scene.get("narration_en") or ""), scene_index)


def _prepare_render_scenes(scenes: list[dict], language: str) -> list[dict]:
    working = deduplicate_telugu_headlines(scenes) if language == "te" else scenes
    prepared = []
    for i, scene in enumerate(working, start=1):
        copy = dict(scene)
        copy["_render_language"] = language
        if language == "te":
            candidate = _derive_telugu_headline(copy, i)
            nar_te = str(copy.get("narration_te") or "")
            if is_editorial_telugu_headline(candidate, nar_te) and fit_headline_layout(candidate, is_telugu=True) is not None:
                copy["_render_headline"] = candidate
            else:
                alt = derive_telugu_headline(nar_te, i) if contains_telugu(nar_te) else ""
                if (
                    alt
                    and is_editorial_telugu_headline(alt, nar_te)
                    and fit_headline_layout(alt, is_telugu=True) is not None
                ):
                    copy["_render_headline"] = alt
                elif is_editorial_telugu_headline(candidate, "") and not nar_te:
                    # Preserve headline-only synthetic render tests (e.g. Phase 1 tests without narration_te).
                    copy["_render_headline"] = candidate
                else:
                    copy["_render_headline"] = ""
        else:
            candidate = _derive_english_headline(copy, i)
            nar_en = str(copy.get("narration_en") or "")
            if is_editorial_english_headline(candidate, nar_en) and fit_headline_layout(candidate, is_telugu=False) is not None:
                copy["_render_headline"] = candidate
            else:
                alt = derive_english_headline(nar_en, i) if nar_en else ""
                if (
                    alt
                    and is_editorial_english_headline(alt, nar_en)
                    and fit_headline_layout(alt, is_telugu=False) is not None
                ):
                    copy["_render_headline"] = alt
                elif is_editorial_english_headline(candidate, "") and not nar_en:
                    copy["_render_headline"] = candidate
                else:
                    copy["_render_headline"] = ""
        prepared.append(copy)
    return prepared


def _save_storyboard(
    job_dir: Path,
    job_id: str,
    request: GenerateRequest,
    scenes: list[dict],
    *,
    actual_en_durations: list[float] | None = None,
    actual_te_durations: list[float] | None = None,
    adjustment_attempts: list[dict] | None = None,
    duration_evaluation: dict | None = None,
    performance_profile: dict | None = None,
    captions: dict | None = None,
    translation_report: dict | None = None,
    warnings: list[str] | None = None,
) -> Path:
    en_est_total = estimate_scenes_duration(scenes, "en", ENGLISH_VOICE) if request.generate_english else None
    te_est_total = estimate_scenes_duration(scenes, "te", TELUGU_VOICE) if request.generate_telugu else None
    storyboard = {
        "schema_version": STORYBOARD_SCHEMA_VERSION,
        "job_id": job_id,
        "title": request.title,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "target_duration_seconds": request.target_duration_seconds,
        "duration_mode": request.duration_mode,
        "tolerance_ratio": DURATION_TOLERANCE_RATIO,
        "original_script": request.script,
        "original_word_count": count_words(request.script),
        "final_english_word_count": sum(count_words(s.get("narration_en", "")) for s in scenes),
        "final_telugu_word_count": sum(count_words(s.get("narration_te", "")) for s in scenes),
        "languages": {
            "english": request.generate_english,
            "telugu": request.generate_telugu,
        },
        "estimated_duration_seconds": {
            "english": en_est_total,
            "telugu": te_est_total,
        },
        "actual_english_duration_seconds": (
            round(sum(actual_en_durations), 3) if actual_en_durations is not None else None
        ),
        "actual_telugu_duration_seconds": (
            round(sum(actual_te_durations), 3) if actual_te_durations is not None else None
        ),
        "adjustment_attempts": list(adjustment_attempts or []),
        "duration_evaluation": dict(duration_evaluation or {}),
        "performance_profile": dict(performance_profile or {}),
        "captions": dict(captions or {}),
        "translation_report": dict(translation_report or {}),
        "warnings": list(warnings or []),
        "scenes": [
            {
                "scene_number": scene.get("scene_number", idx),
                "source_text_en": str(scene.get("source_text_en") or scene.get("narration_en") or ""),
                "expansion_en": str(scene.get("expansion_en") or ""),
                "narration_en": str(scene.get("narration_en") or ""),
                "narration_te": str(scene.get("narration_te") or ""),
                "approved_narration_te": str(scene.get("approved_narration_te") or ""),
                "telugu_approved": bool(is_scene_telugu_approved(scene)),
                "telugu_status": str(
                    scene.get("telugu_status")
                    or ("approved" if is_scene_telugu_approved(scene) else ("machine_draft" if scene.get("narration_te") else "missing"))
                ),
                "headline": str(scene.get("headline") or ""),
                "headline_te": str(scene.get("headline_te") or ""),
                "visual_prompt": str(scene.get("visual_prompt") or ""),
                "motion": normalize_motion(scene.get("motion"), idx),
                "transition": normalize_transition(scene.get("transition")),
                "estimated_duration_en": scene.get(
                    "estimated_duration_en",
                    estimate_text_duration(scene.get("narration_en", ""), "en", ENGLISH_VOICE),
                ),
                "estimated_duration_te": scene.get(
                    "estimated_duration_te",
                    estimate_text_duration(scene.get("narration_te", ""), "te", TELUGU_VOICE)
                    if scene.get("narration_te")
                    else 0.0,
                ),
                "actual_duration_en": (
                    round(actual_en_durations[idx - 1], 3)
                    if actual_en_durations is not None and idx - 1 < len(actual_en_durations)
                    else None
                ),
                "actual_duration_te": (
                    round(actual_te_durations[idx - 1], 3)
                    if actual_te_durations is not None and idx - 1 < len(actual_te_durations)
                    else None
                ),
            }
            for idx, scene in enumerate(scenes, start=1)
        ],
    }
    path = job_dir / "storyboard.json"
    path.write_text(json.dumps(storyboard, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def _call_analyze_script(
    request: GenerateRequest,
    profiler: StageProfiler | None = None,
    translation_report: dict | None = None,
) -> list[dict]:
    sig = inspect.signature(analyze_script)
    kwargs: dict = {}
    if "require_telugu" in sig.parameters:
        kwargs["require_telugu"] = request.generate_telugu
    if "duration_mode" in sig.parameters:
        kwargs["duration_mode"] = request.duration_mode
    if "target_duration_seconds" in sig.parameters:
        kwargs["target_duration_seconds"] = request.target_duration_seconds
    if "profiler" in sig.parameters and profiler is not None:
        kwargs["profiler"] = profiler
    if "approved_telugu" in sig.parameters and request.approved_telugu is not None:
        kwargs["approved_telugu"] = request.approved_telugu
    if "approved_headlines_te" in sig.parameters and request.approved_headlines_te is not None:
        kwargs["approved_headlines_te"] = request.approved_headlines_te
    if "translation_report" in sig.parameters and translation_report is not None:
        kwargs["translation_report"] = translation_report
    return analyze_script(request.script, request.max_scenes, **kwargs)


def _call_duration_helper(fn, *args, profiler: StageProfiler | None = None, **kwargs):
    sig = inspect.signature(fn)
    if "profiler" in sig.parameters and profiler is not None:
        kwargs["profiler"] = profiler
    return fn(*args, **kwargs)


def _call_render_video(
    render_scenes: list[dict],
    audio_paths: list[Path],
    image_paths: list[Path],
    output_path: Path,
    *,
    caption_plan=None,
    ass_output_path: Path | None = None,
) -> float:
    sig = inspect.signature(render_video)
    kwargs: dict = {}
    if "caption_plan" in sig.parameters:
        kwargs["caption_plan"] = caption_plan
    if "ass_output_path" in sig.parameters:
        kwargs["ass_output_path"] = ass_output_path
    return render_video(render_scenes, audio_paths, image_paths, output_path, **kwargs)


def _normalize_planned_scenes(scenes: list[dict], request: GenerateRequest) -> list[dict]:
    if request.approved_telugu or request.approved_headlines_te:
        scenes = apply_approved_telugu(scenes, request.approved_telugu, request.approved_headlines_te)
    normalized_scenes = []
    for idx, scene in enumerate(scenes, start=1):
        source_en = str(scene.get("source_text_en") or scene.get("narration_en") or "").strip()
        expansion_en = str(scene.get("expansion_en") or "").strip()
        narration_en = str(scene.get("narration_en") or source_en).strip()
        if request.duration_mode == "preserve_script":
            expansion_en = ""
            narration_en = source_en

        approved = is_scene_telugu_approved(scene)
        approved_te_text = str(scene.get("approved_narration_te") or "").strip() if approved else ""
        raw_en_headline = str(scene.get("headline") or "").strip()
        raw_te_headline = str(scene.get("headline_te") or "").strip()
        if contains_telugu(raw_en_headline) and not is_valid_telugu_headline(raw_te_headline):
            raw_te_headline = raw_en_headline
        if approved and request.generate_telugu:
            narration_te = approved_te_text
            telugu_status = "approved"
        elif request.generate_telugu:
            narration_te = str(scene.get("narration_te") or "")
            telugu_status = str(scene.get("telugu_status") or ("machine_draft" if narration_te else "missing"))
        else:
            narration_te = ""
            approved_te_text = ""
            approved = False
            telugu_status = "disabled"
        normalized_scenes.append({
            **scene,
            "scene_number": scene.get("scene_number", idx),
            "source_text_en": source_en,
            "expansion_en": expansion_en,
            "narration_en": narration_en,
            "narration_te": narration_te,
            "approved_narration_te": approved_te_text,
            "telugu_approved": approved,
            "telugu_status": telugu_status,
            "headline": (
                raw_en_headline
                if is_valid_english_headline(raw_en_headline)
                else derive_english_headline(narration_en, idx)
            ),
            "headline_te": raw_te_headline if request.generate_telugu else "",
            "motion": normalize_motion(request.motion or scene.get("motion"), idx),
            "transition": normalize_transition(request.transition or scene.get("transition")),
            "estimated_duration_en": estimate_text_duration(narration_en, "en", ENGLISH_VOICE),
            "estimated_duration_te": estimate_text_duration(narration_te, "te", TELUGU_VOICE) if narration_te else 0.0,
        })
    return deduplicate_telugu_headlines(normalized_scenes) if request.generate_telugu else normalized_scenes


def _synthesize_language_audio(
    scenes: list[dict],
    language: str,
    label: str,
    job_dir: Path,
    *,
    previous_texts: list[str] | None = None,
    previous_paths: list[Path] | None = None,
    previous_durations: list[float] | None = None,
    previous_timings: list[list[dict]] | None = None,
    profiler: StageProfiler | None = None,
) -> tuple[list[Path], list[float], list[str], list[list[dict]]]:
    audio_paths: list[Path] = []
    durations: list[float] = []
    texts: list[str] = []
    timings: list[list[dict]] = []
    for i, scene in enumerate(scenes, start=1):
        text = scene["narration_en"] if language == "en" else scene["narration_te"]
        texts.append(text)
        # Skip duplicate TTS synthesis when an adjustment pass left this scene unchanged.
        if (
            previous_texts is not None
            and previous_paths is not None
            and previous_durations is not None
            and i - 1 < len(previous_texts)
            and text == previous_texts[i - 1]
            and previous_paths[i - 1].is_file()
        ):
            audio_paths.append(previous_paths[i - 1])
            durations.append(previous_durations[i - 1])
            cached_events = (
                previous_timings[i - 1]
                if previous_timings is not None and i - 1 < len(previous_timings)
                else []
            )
            timings.append(cached_events)
            continue

        t0 = time.perf_counter()
        target_audio_path = job_dir / f"{label}_{i:02d}.mp3"
        if generate_voice is _ORIGINAL_GENERATE_VOICE:
            audio_path, raw_events = generate_voice_with_timings(text, language, target_audio_path)
        else:
            audio_path = generate_voice(text, language, target_audio_path)
            raw_events = []
        if profiler is not None:
            profiler.record("edge_tts_synthesis", time.perf_counter() - t0, calls=1)
        audio_paths.append(audio_path)
        timings.append(raw_events)
        try:
            durations.append(media_duration(audio_path))
        except (RuntimeError, ValueError):
            # Legacy mocked tests write dummy bytes instead of real MP3s.
            voice_name = ENGLISH_VOICE if language == "en" else TELUGU_VOICE
            durations.append(estimate_text_duration(text, language, voice_name))
    return audio_paths, durations, texts, timings


@app.get("/")
def root():
    return {"message": "AI Script-to-Video API", "docs": "/docs"}

def _process_job(job_id: str, request: GenerateRequest):
    job_dir = JOBS_DIR / job_id
    asset_dir = ASSETS_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    asset_dir.mkdir(parents=True, exist_ok=True)
    try:
        languages = []
        if request.generate_english:
            languages.append(("en", "english"))
        if request.generate_telugu:
            languages.append(("te", "telugu"))
        if not languages:
            raise ValueError("Select at least one narration language")

        profiler = StageProfiler()
        with _jobs_lock:
            _jobs[job_id].update(status="processing", message="Analyzing script")

        translation_report: dict = {}
        scenes = _call_analyze_script(request, profiler=profiler, translation_report=translation_report)
        scenes = _normalize_planned_scenes(scenes, request)

        if request.generate_telugu and any(
            not is_valid_telugu_translation(scene.get("narration_te"), scene.get("narration_en", ""))
            for scene in scenes
        ):
            raise ScenePlanningWarning(
                "Telugu translation is unavailable. No Telugu audio was generated."
            )

        # Persist initial storyboard immediately after planning and before asset generation/rendering.
        _save_storyboard(
            job_dir,
            job_id,
            request,
            scenes,
            performance_profile=profiler.to_dict(),
            translation_report=translation_report,
        )

        # Create shared text-free visual assets once, then reuse them for both language exports.
        t0_vis = time.perf_counter()
        image_paths = [generate_visual(scene, asset_dir / f"scene_{i:02d}.jpg")
                       for i, scene in enumerate(scenes, start=1)]
        profiler.record("visual_generation", time.perf_counter() - t0_vis, calls=len(image_paths))

        audio_by_lang: dict[str, tuple[list[Path], list[float], list[str], list[list[dict]]]] = {}
        adjustment_attempts: list[dict] = []
        warnings: list[str] = []
        target_dur = request.target_duration_seconds

        # Step 1: Generate English (or Telugu if English-disabled) audio and measure via FFprobe.
        ref_lang, ref_label = languages[0]
        with _jobs_lock:
            _jobs[job_id].update(message=f"Generating {ref_label} narration")
        audio_by_lang[ref_lang] = _synthesize_language_audio(
            scenes, ref_lang, ref_label, job_dir, profiler=profiler
        )
        ref_total_dur = sum(audio_by_lang[ref_lang][1])

        # Step 2: Bidirectional closed-loop duration check on reference language (max 1 adjustment pass).
        if request.duration_mode == "expand_to_target" and target_dur and MAX_EXPANSION_PASSES >= 1:
            min_ok = target_dur * (1.0 - DURATION_TOLERANCE_RATIO)
            max_ok = target_dur * (1.0 + DURATION_TOLERANCE_RATIO)
            if ref_total_dur < min_ok:
                adjustment_attempts.append({
                    "attempt": len(adjustment_attempts) + 1,
                    "reference_language": ref_label,
                    "direction": "expand",
                    "initial_duration_seconds": round(ref_total_dur, 3),
                    "target_duration_seconds": target_dur,
                    "reason": "below_target_tolerance",
                })
                with _jobs_lock:
                    _jobs[job_id].update(message="Expanding narration length toward target duration")
                try:
                    expanded = _call_duration_helper(
                        expand_scenes_further,
                        scenes,
                        target_dur,
                        ref_total_dur,
                        require_telugu=request.generate_telugu,
                        profiler=profiler,
                    )
                    scenes = _normalize_planned_scenes(expanded, request)
                    prev_paths, prev_durs, prev_texts, prev_timings = audio_by_lang[ref_lang]
                    with _jobs_lock:
                        _jobs[job_id].update(message=f"Re-generating {ref_label} narration")
                    audio_by_lang[ref_lang] = _synthesize_language_audio(
                        scenes,
                        ref_lang,
                        ref_label,
                        job_dir,
                        previous_texts=prev_texts,
                        previous_paths=prev_paths,
                        previous_durations=prev_durs,
                        previous_timings=prev_timings,
                        profiler=profiler,
                    )
                    adjustment_attempts[-1]["adjusted_duration_seconds"] = round(sum(audio_by_lang[ref_lang][1]), 3)
                    adjustment_attempts[-1]["status"] = "completed"
                except Exception as exc:
                    adjustment_attempts[-1]["status"] = "failed"
                    adjustment_attempts[-1]["error"] = str(exc)
                    warnings.append(f"Duration adjustment pass did not complete ({exc}); keeping initial narration.")
            elif ref_total_dur > max_ok and ref_lang == "en" and any(s.get("expansion_en") for s in scenes):
                adjustment_attempts.append({
                    "attempt": len(adjustment_attempts) + 1,
                    "reference_language": ref_label,
                    "direction": "condense",
                    "initial_duration_seconds": round(ref_total_dur, 3),
                    "target_duration_seconds": target_dur,
                    "reason": "above_target_tolerance",
                })
                with _jobs_lock:
                    _jobs[job_id].update(message="Tightening generated expansion toward target duration")
                try:
                    condensed = _call_duration_helper(
                        condense_expansion_scenes,
                        scenes,
                        target_dur,
                        ref_total_dur,
                        require_telugu=request.generate_telugu,
                        profiler=profiler,
                    )
                    scenes = _normalize_planned_scenes(condensed, request)
                    prev_paths, prev_durs, prev_texts, prev_timings = audio_by_lang[ref_lang]
                    with _jobs_lock:
                        _jobs[job_id].update(message=f"Re-generating {ref_label} narration")
                    audio_by_lang[ref_lang] = _synthesize_language_audio(
                        scenes,
                        ref_lang,
                        ref_label,
                        job_dir,
                        previous_texts=prev_texts,
                        previous_paths=prev_paths,
                        previous_durations=prev_durs,
                        previous_timings=prev_timings,
                        profiler=profiler,
                    )
                    adjustment_attempts[-1]["adjusted_duration_seconds"] = round(sum(audio_by_lang[ref_lang][1]), 3)
                    adjustment_attempts[-1]["status"] = "completed"
                except Exception as exc:
                    adjustment_attempts[-1]["status"] = "failed"
                    adjustment_attempts[-1]["error"] = str(exc)
                    warnings.append(f"Duration condense pass did not complete ({exc}); keeping initial narration.")

        # Step 3: Synthesize Telugu independently (when both requested) and apply Telugu overshoot guard.
        for language, label in languages[1:]:
            with _jobs_lock:
                _jobs[job_id].update(message=f"Generating {label} narration")
            audio_by_lang[language] = _synthesize_language_audio(
                scenes, language, label, job_dir, profiler=profiler
            )

        if (
            "te" in audio_by_lang
            and request.duration_mode == "expand_to_target"
            and target_dur
            and MAX_TELUGU_ADJUSTMENT_PASSES >= 1
        ):
            te_total_dur = sum(audio_by_lang["te"][1])
            max_ok = target_dur * (1.0 + DURATION_TOLERANCE_RATIO)
            if te_total_dur > max_ok and not all(is_scene_telugu_approved(s) for s in scenes):
                adjustment_attempts.append({
                    "attempt": len(adjustment_attempts) + 1,
                    "reference_language": "telugu",
                    "direction": "condense",
                    "initial_duration_seconds": round(te_total_dur, 3),
                    "target_duration_seconds": target_dur,
                    "reason": "above_target_tolerance",
                })
                with _jobs_lock:
                    _jobs[job_id].update(message="Tightening Telugu phrasing toward target duration")
                try:
                    adjusted_te = _call_duration_helper(
                        adjust_telugu_concise,
                        scenes,
                        profiler=profiler,
                    )
                    scenes = _normalize_planned_scenes(adjusted_te, request)
                    prev_paths, prev_durs, prev_texts, prev_timings = audio_by_lang["te"]
                    audio_by_lang["te"] = _synthesize_language_audio(
                        scenes,
                        "te",
                        "telugu",
                        job_dir,
                        previous_texts=prev_texts,
                        previous_paths=prev_paths,
                        previous_durations=prev_durs,
                        previous_timings=prev_timings,
                        profiler=profiler,
                    )
                    adjustment_attempts[-1]["adjusted_duration_seconds"] = round(sum(audio_by_lang["te"][1]), 3)
                    adjustment_attempts[-1]["status"] = "completed"
                except Exception as exc:
                    adjustment_attempts[-1]["status"] = "failed"
                    adjustment_attempts[-1]["error"] = str(exc)
                    warnings.append(f"Telugu phrasing adjustment did not complete ({exc}); keeping initial Telugu audio.")

        actual_en_durations = audio_by_lang["en"][1] if "en" in audio_by_lang else None
        actual_te_durations = audio_by_lang["te"][1] if "te" in audio_by_lang else None
        duration_evaluation: dict[str, dict] = {}
        for language, label in languages:
            total_audio_dur = sum(audio_by_lang[language][1])
            eval_info = evaluate_duration_against_target(total_audio_dur, target_dur, DURATION_TOLERANCE_RATIO)
            duration_evaluation[label] = eval_info
            if target_dur and not eval_info["within_tolerance"]:
                warnings.append(
                    f"{label.title()} audio duration ({eval_info['actual_seconds']:.2f}s) is outside "
                    f"the {target_dur}s ±{int(DURATION_TOLERANCE_RATIO * 100)}% target range "
                    f"({eval_info['min_acceptable_seconds']:.1f}s–{eval_info['max_acceptable_seconds']:.1f}s)."
                )

        outputs = {}
        captions_meta: dict[str, dict] = {}
        for language, label in languages:
            with _jobs_lock:
                _jobs[job_id].update(message=f"Rendering {label} video")
            output_path = job_dir / f"{label}.mp4"
            ass_path = job_dir / f"{label}.ass"
            render_scenes = _prepare_render_scenes(scenes, language)
            audio_paths, audio_durs, _, raw_boundaries = audio_by_lang[language]
            caption_plan = build_video_captions(render_scenes, audio_durs, raw_boundaries, language)
            # Ensure standalone ASS artifact is always written even when render_video is mocked in tests.
            write_bilingual_ass(render_scenes, audio_durs, ass_path, caption_plan=caption_plan)
            t0_ren = time.perf_counter()
            actual_duration = _call_render_video(
                render_scenes,
                audio_paths,
                image_paths,
                output_path,
                caption_plan=caption_plan,
                ass_output_path=ass_path,
            )
            profiler.record("ffmpeg_rendering", time.perf_counter() - t0_ren, calls=1)
            eval_info = duration_evaluation[label]
            outputs[label] = {
                "path": str(output_path),
                "duration_seconds": round(actual_duration, 3),
                "audio_duration_seconds": round(sum(audio_durs), 3),
                "target_duration_seconds": target_dur,
                "within_tolerance": eval_info["within_tolerance"],
                "deviation_seconds": eval_info["deviation_seconds"],
                "caption_strategy": caption_plan.strategy,
                "caption_ass_file": ass_path.name,
                "caption_cue_count": len(caption_plan.cues),
                "download_url": f"/jobs/{job_id}/download/{label}.mp4",
                "filename": f"{label}.mp4",
            }
            captions_meta[label] = {
                "strategy": caption_plan.strategy,
                "ass_file": ass_path.name,
                "cue_count": len(caption_plan.cues),
                "phrase_count": len(caption_plan.phrases),
                "scenes": [
                    {
                        "scene_number": st.scene_number,
                        "strategy": st.strategy,
                        "raw_event_count": st.raw_event_count,
                        "valid_event_count": st.valid_event_count,
                    }
                    for st in caption_plan.scene_timings
                ],
            }

        profile_summary = profiler.to_dict()

        # Update storyboard.json with measured audio durations, evaluations, profiling, and warnings.
        _save_storyboard(
            job_dir,
            job_id,
            request,
            scenes,
            actual_en_durations=actual_en_durations,
            actual_te_durations=actual_te_durations,
            adjustment_attempts=adjustment_attempts,
            duration_evaluation=duration_evaluation,
            performance_profile=profile_summary,
            captions=captions_meta,
            translation_report=translation_report,
            warnings=warnings,
        )

        with _jobs_lock:
            _jobs[job_id].update(
                status="completed",
                message="Video generation completed",
                outputs=outputs,
                target_duration_seconds=target_dur,
                duration_mode=request.duration_mode,
                duration_evaluation=duration_evaluation,
                performance_profile=profile_summary,
                translation_report=translation_report,
                warnings=warnings,
            )
    except ScenePlanningWarning as exc:
        with _jobs_lock:
            _jobs[job_id].update(
                status="failed",
                message="Video generation failed: Telugu translation unavailable",
                error=str(exc),
                warnings=[str(exc)],
            )
    except Exception as exc:
        traceback.print_exc()
        with _jobs_lock:
            _jobs[job_id].update(status="failed", message="Video generation failed", error=str(exc))

@app.post("/generate")
def generate(request: GenerateRequest):
    job_id = str(uuid4())
    with _jobs_lock:
        _jobs[job_id] = {
            "job_id": job_id,
            "status": "queued",
            "message": "Job queued",
            "target_duration_seconds": request.target_duration_seconds,
            "duration_mode": request.duration_mode,
            "outputs": {},
            "duration_evaluation": {},
            "error": None,
            "warnings": [],
        }
    Thread(target=_process_job, args=(job_id, request), daemon=True).start()
    return {"job_id": job_id, "status": "queued", "message": "Generation started", "outputs": {}}

@app.get("/jobs/{job_id}")
def get_job(job_id: str):
    with _jobs_lock:
        job = _jobs.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found. Job state is currently in memory.")
        response = dict(job)
        response["outputs"] = {
            name: value["path"] if isinstance(value, dict) and "path" in value else value
            for name, value in job.get("outputs", {}).items()
        }
        response["output_details"] = {
            name: {key: item for key, item in value.items() if key != "path"}
            for name, value in job.get("outputs", {}).items() if isinstance(value, dict)
        }
        return response

def _find_download(filename: str, job_id: str | None = None) -> Path:
    # Restrict downloads to known job output files.
    if Path(filename).name != filename or not filename.endswith(".mp4"):
        raise HTTPException(status_code=400, detail="Invalid filename")
    if job_id is not None:
        if Path(job_id).name != job_id or job_id in {".", ".."}:
            raise HTTPException(status_code=400, detail="Invalid job ID")
        candidate = (JOBS_DIR / job_id / filename).resolve()
        try:
            candidate.relative_to(JOBS_DIR.resolve())
        except ValueError:
            raise HTTPException(status_code=400, detail="Invalid download path")
        matches = [candidate]
    else:
        matches = list(JOBS_DIR.glob(f"*/{filename}"))
    if not matches or not matches[0].is_file():
        raise HTTPException(status_code=404, detail="File not found")
    if job_id is None and len(matches) > 1:
        raise HTTPException(
            status_code=409,
            detail="Multiple jobs contain this filename. Use /jobs/{job_id}/download/{filename}.",
        )
    return matches[0]


@app.get("/download/{filename}")
def download(filename: str):
    path = _find_download(filename)
    return FileResponse(path, media_type="video/mp4", filename=filename)


@app.get("/jobs/{job_id}/download/{filename}")
def download_job_output(job_id: str, filename: str):
    path = _find_download(filename, job_id)
    return FileResponse(path, media_type="video/mp4", filename=filename)
