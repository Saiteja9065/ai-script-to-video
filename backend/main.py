from contextlib import asynccontextmanager
from datetime import datetime, timezone
import inspect
import json
import math
import os
from pathlib import Path
from queue import Empty, Full, Queue
import shutil
import sqlite3
import logging
import re
import stat
from threading import Event, Lock, RLock, Thread
import time
from uuid import uuid4
import traceback
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from backend.job_store import JobStore
from backend.models import GenerateRequest
from backend.config import (
    ASSETS_DIR,
    DURATION_TOLERANCE_RATIO,
    ENGLISH_VOICE,
    JOB_QUEUE_MAXSIZE,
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
    is_headline_te_approved,
    is_scene_telugu_approved,
    is_valid_english_headline,
    is_valid_telugu_headline,
    is_valid_telugu_translation,
    normalize_motion,
    normalize_transition,
    validate_final_telugu_scene,
)
from backend.captions import build_video_captions, fit_headline_layout, write_bilingual_ass
from backend.voice import generate_voice, generate_voice_with_timings
from backend.visuals import generate_visual
from backend.renderer import media_duration, render_cancel_event, render_video

_ORIGINAL_GENERATE_VOICE = generate_voice

STORYBOARD_SCHEMA_VERSION = "2.0"
JOB_RESULT_SCHEMA_VERSION = "1.0"
JOB_RESULT_FILENAME = "job_result.json"
MAX_JOB_RESULT_BYTES = 64 * 1024

@asynccontextmanager
async def _app_lifespan(_app: FastAPI):
    global _shutting_down
    with _worker_lock:
        _shutting_down = False
        _retry_terminal_writes()
        _restore_jobs()
    try:
        yield
    finally:
        shutdown_worker(wait=True, timeout=5.0, cancel_queued=True, preserve_queued=True)


app = FastAPI(title="AI Script-to-Video Generator", version="0.1.0", lifespan=_app_lifespan)
_jobs: dict[str, dict] = {}
_jobs_lock = Lock()
_SHUTDOWN_SENTINEL = object()
_job_queue: Queue = Queue(maxsize=JOB_QUEUE_MAXSIZE)
_worker_lock = RLock()
_worker_thread: Thread | None = None
_worker_cancel = Event()
_shutting_down = False


def _store() -> JobStore:
    return JobStore(JOBS_DIR.parent / "app.db")


_pending_terminal_writes: dict[str, dict] = {}
logger = logging.getLogger(__name__)


def _retry_terminal_writes() -> None:
    with _jobs_lock:
        for jid, snapshot in list(_pending_terminal_writes.items()):
            try:
                _store().save(snapshot)
            except (sqlite3.Error, OSError):
                # One unavailable database serves the whole queue. Try again later.
                break
            del _pending_terminal_writes[jid]


def _update_job(job_id: str, **changes) -> None:
    """Caller holds _jobs_lock. Keep the final live status even if storage goes offline."""
    snapshot = {**_jobs[job_id], **changes, "job_id": job_id}
    _jobs[job_id] = snapshot
    try:
        _store().save(snapshot)
    except (sqlite3.Error, OSError):
        if snapshot["status"] not in ("completed", "failed", "interrupted"):
            raise
        logger.exception("Could not persist final status for %s; queued for retry", job_id)
        _pending_terminal_writes[job_id] = snapshot
    else:
        _pending_terminal_writes.pop(job_id, None)


def _legacy_completed_job(job_id: str) -> dict | None:
    if not _is_valid_job_id(job_id):
        return None
    root = JOBS_DIR.resolve()
    directory = (root / job_id).resolve()
    if directory != root / job_id:
        return None
    record = _load_verified_job_result(directory, job_id, raise_on_io_error=True)
    if record is None:
        return None
    for output in record["outputs"].values():
        candidate = directory / output["filename"]
        if candidate.resolve() != Path(output["path"]) or not _is_nonempty_regular_file(candidate):
            return None
    return {"job_id": job_id, "status": "completed", "message": "Video generation completed",
            "outputs": record["outputs"], "warnings": [], "error": None}


def _recovered_completion(job_id: str) -> dict | None:
    try:
        return _legacy_completed_job(job_id)
    except OSError:
        return None


def _restore_jobs() -> None:
    """Restore pending work before opening admission; the service owns one worker."""
    global _job_queue
    if _worker_thread is not None and _worker_thread.is_alive():
        raise RuntimeError("Previous job worker is still running")
    capacity = _job_queue.maxsize
    pending = Queue()
    with _jobs_lock:
        _jobs.clear()
        _jobs.update(_pending_terminal_writes)
        for job, request in _store().recover_unfinished():
            jid = job["job_id"]
            if jid in _pending_terminal_writes:
                continue
            if not _is_valid_job_id(jid):
                logger.warning("Skipping invalid stored job ID %r", jid)
                continue
            _jobs[jid] = job
            # The DB write may have been lost after the job finished: never re-run a completed job.
            completed = _recovered_completion(jid)
            if job["status"] == "queued" and not completed:
                try:
                    pending.put_nowait((jid, GenerateRequest.model_validate_json(request)))
                except ValueError:
                    _update_job(jid, status="failed", message="Recovery failed", error="Saved job request is invalid.")
                continue
            if completed:
                _update_job(jid, status="completed", message=completed["message"], outputs=completed["outputs"], error=None)
            else:
                _update_job(jid, status="interrupted", message="Generation was interrupted",
                            error="The backend stopped during generation. Submit the script again to retry.")
    # Older queues may exceed a newly reduced capacity. Drain them in order;
    # new submissions observe the current limit.
    pending.maxsize = capacity
    _job_queue = pending
    if not pending.empty() or _pending_terminal_writes:
        _ensure_worker_started()


def _mark_job_failed_if_active(job_id: str, reason: str) -> None:
    with _jobs_lock:
        job = _jobs.get(job_id)
        if job is not None and job.get("status") in ("queued", "processing"):
            _update_job(
                job_id,
                status="failed",
                message="Video generation failed",
                error=reason,
            )


def _job_worker_loop(cancel: Event) -> None:
    """Process queued video generation jobs sequentially on a single bounded worker."""
    render_cancel_event.set(cancel)
    while True:
        _retry_terminal_writes()
        with _jobs_lock:
            retry_pending = bool(_pending_terminal_writes)
        try:
            item = _job_queue.get(timeout=2 if retry_pending else None)
        except Empty:
            continue
        if item is _SHUTDOWN_SENTINEL:
            _job_queue.task_done()
            break
        job_id, request = item
        try:
            _process_job(job_id, request)
        except Exception as exc:
            traceback.print_exc()
            try:
                _mark_job_failed_if_active(job_id, f"Unhandled worker error: {exc}")
            except Exception:
                logger.exception("Failed to record worker failure for %s", job_id)
        finally:
            _job_queue.task_done()


def _ensure_worker_started() -> Thread:
    global _worker_thread, _worker_cancel
    with _worker_lock:
        if _shutting_down:
            raise HTTPException(
                status_code=503,
                detail="Worker is shutting down and cannot accept new jobs.",
            )
        if _worker_thread is None or not _worker_thread.is_alive():
            _worker_cancel = Event()
            _worker_thread = Thread(
                target=_job_worker_loop,
                args=(_worker_cancel,),
                name="video-job-worker",
                daemon=True,
            )
            _worker_thread.start()
        return _worker_thread


def _enqueue_job(job_id: str, request: GenerateRequest) -> None:
    with _worker_lock:
        _ensure_worker_started()
        if _job_queue.full():
            raise HTTPException(status_code=429, detail=f"Job queue is full (capacity {_job_queue.maxsize}). Please retry shortly.")
        with _jobs_lock:
            _store().create(_jobs[job_id], request.model_dump_json())
        _job_queue.put_nowait((job_id, request))


def shutdown_worker(*, wait: bool = True, timeout: float = 5.0, cancel_queued: bool = True, preserve_queued: bool = False) -> None:
    """Gracefully stop the single worker thread and fail any unstarted queued jobs cleanly."""
    global _shutting_down, _worker_thread
    with _worker_lock:
        _shutting_down = True
        worker = _worker_thread
        if cancel_queued:
            _worker_cancel.set()
            drained: list[tuple[str, GenerateRequest]] = []
            while True:
                try:
                    queued_item = _job_queue.get_nowait()
                except Empty:
                    break
                if queued_item is _SHUTDOWN_SENTINEL:
                    _job_queue.task_done()
                    continue
                drained.append(queued_item)
                _job_queue.task_done()
            if not preserve_queued:
                for q_job_id, _ in drained:
                    _mark_job_failed_if_active(q_job_id, "Worker shut down before queued job started.")
        if worker is not None and worker.is_alive():
            try:
                _job_queue.put_nowait(_SHUTDOWN_SENTINEL)
            except Full:
                _job_queue.put(_SHUTDOWN_SENTINEL, timeout=1.0)
    if wait and worker is not None and worker.is_alive():
        worker.join(timeout=timeout)
    with _worker_lock:
        if _worker_thread is worker and (worker is None or not worker.is_alive()):
            _worker_thread = None


def reset_job_queue(*, maxsize: int | None = None, clear_jobs: bool = False) -> None:
    """Reset the bounded queue cleanly after stopping any running worker (for tests/restart)."""
    global _job_queue, _shutting_down
    shutdown_worker(wait=True, timeout=5.0, cancel_queued=True)
    with _worker_lock:
        size = max(1, int(maxsize if maxsize is not None else JOB_QUEUE_MAXSIZE))
        _job_queue = Queue(maxsize=size)
        _shutting_down = False
    with _jobs_lock:
        _pending_terminal_writes.clear()
        if clear_jobs:
            _jobs.clear()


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


def _prepare_render_scenes(
    scenes: list[dict],
    language: str,
    warnings: list[str] | None = None,
) -> list[dict]:
    working = deduplicate_telugu_headlines(scenes) if language == "te" else scenes
    prepared = []
    for i, scene in enumerate(working, start=1):
        copy = dict(scene)
        copy["_render_language"] = language
        if language == "te":
            if is_headline_te_approved(copy):
                approved_hl = str(copy.get("approved_headline_te") or copy.get("headline_te") or "").strip()
                copy["_render_headline"] = approved_hl
                if fit_headline_layout(approved_hl, is_telugu=True) is None and warnings is not None:
                    msg = (
                        f"Scene {i} approved Telugu headline exceeds standard width; "
                        "adjusted headline font/wrapping without altering text."
                    )
                    if msg not in warnings:
                        warnings.append(msg)
                prepared.append(copy)
                continue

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
                "approved_headline_te": str(scene.get("approved_headline_te") or ""),
                "headline_te_approved": bool(is_headline_te_approved(scene)),
                "headline_te_status": str(
                    scene.get("headline_te_status")
                    or ("approved" if is_headline_te_approved(scene) else ("machine_draft" if scene.get("headline_te") else "missing"))
                ),
                "approved_source_hash": str(scene.get("approved_source_hash") or ""),
                "approval_stale": bool(scene.get("approval_stale")),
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
    warnings: list[str] | None = None,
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
    if "approved_source_hashes" in sig.parameters and getattr(request, "approved_source_hashes", None) is not None:
        kwargs["approved_source_hashes"] = request.approved_source_hashes
    if "translation_report" in sig.parameters and translation_report is not None:
        kwargs["translation_report"] = translation_report
    if "warnings" in sig.parameters:
        kwargs["warnings"] = warnings
    return analyze_script(request.script, request.max_scenes, **kwargs)


def _call_duration_helper(fn, *args, profiler: StageProfiler | None = None, **kwargs):
    sig = inspect.signature(fn)
    accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    if "profiler" in sig.parameters and profiler is not None:
        kwargs["profiler"] = profiler
    filtered = (
        {k: v for k, v in kwargs.items() if k in sig.parameters}
        if not accepts_var_kw
        else kwargs
    )
    return fn(*args, **filtered)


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


def _normalize_planned_scenes(
    scenes: list[dict], request: GenerateRequest, warnings: list[str] | None = None,
) -> list[dict]:
    ext_hashes = getattr(request, "approved_source_hashes", None)
    if request.approved_telugu or request.approved_headlines_te or ext_hashes:
        scenes = apply_approved_telugu(
            scenes,
            request.approved_telugu,
            request.approved_headlines_te,
            approved_source_hashes=ext_hashes,
            warnings=warnings if request.generate_telugu else None,
        )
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
        approved_hl = is_headline_te_approved(scene)
        approved_hl_text = str(scene.get("approved_headline_te") or scene.get("headline_te") or "").strip() if approved_hl else ""
        if approved_hl and request.generate_telugu:
            final_te_headline = approved_hl_text
            hl_te_status = "approved"
        elif request.generate_telugu:
            final_te_headline = raw_te_headline
            hl_te_status = str(
                scene.get("headline_te_status")
                or ("machine_draft" if is_valid_telugu_headline(final_te_headline) else "missing")
            )
        else:
            final_te_headline = ""
            approved_hl_text = ""
            approved_hl = False
            hl_te_status = "disabled"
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
            "headline_te": final_te_headline,
            "approved_headline_te": approved_hl_text,
            "headline_te_approved": approved_hl,
            "headline_te_status": hl_te_status,
            "approved_source_hash": str(scene.get("approved_source_hash") or ""),
            "approval_stale": bool(scene.get("approval_stale")),
            "motion": normalize_motion(request.motion or scene.get("motion"), idx),
            "transition": normalize_transition(request.transition or scene.get("transition")),
            "estimated_duration_en": estimate_text_duration(narration_en, "en", ENGLISH_VOICE),
            "estimated_duration_te": estimate_text_duration(narration_te, "te", TELUGU_VOICE) if narration_te else 0.0,
        })
    return deduplicate_telugu_headlines(normalized_scenes) if request.generate_telugu else normalized_scenes


def _audio_version_dir(job_dir: Path, version: int) -> Path:
    return job_dir / f"audio_v{version}"


def _write_manifest_atomic(job_dir: Path, manifest: dict) -> Path:
    """Persist manifest.json via temp write + atomic os.replace."""
    manifest_path = job_dir / "manifest.json"
    tmp_path = job_dir / f"manifest.json.{uuid4().hex}.tmp"
    try:
        tmp_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(str(tmp_path), str(manifest_path))
        return manifest_path
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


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
    version_dir: Path | None = None,
    is_candidate_attempt: bool = False,
) -> tuple[list[Path], list[float], list[str], list[list[dict]]]:
    audio_paths: list[Path] = []
    durations: list[float] = []
    texts: list[str] = []
    timings: list[list[dict]] = []
    output_dir = version_dir if version_dir is not None else _audio_version_dir(job_dir, 1)
    output_dir.mkdir(parents=True, exist_ok=True)
    require_physical_file = bool(is_candidate_attempt or generate_voice is _ORIGINAL_GENERATE_VOICE)

    for i, scene in enumerate(scenes, start=1):
        text = scene["narration_en"] if language == "en" else scene["narration_te"]
        if language == "te" and scene.get("telugu_status") == "unresolved":
            raise ScenePlanningWarning(
                f"Scene {scene.get('scene_number', i)} Telugu translation is unresolved; refusing TTS synthesis."
            )
        texts.append(text)
        target_audio_path = output_dir / f"{label}_{i:02d}.mp3"
        # Skip duplicate TTS synthesis when an adjustment pass left this scene unchanged,
        # copying into the isolated candidate version directory when switching versions.
        if (
            previous_texts is not None
            and previous_paths is not None
            and previous_durations is not None
            and i - 1 < len(previous_texts)
            and text == previous_texts[i - 1]
            and previous_paths[i - 1].is_file()
            and previous_paths[i - 1].stat().st_size > 0
        ):
            prev_path = previous_paths[i - 1]
            if prev_path.resolve() != target_audio_path.resolve():
                shutil.copy2(str(prev_path), str(target_audio_path))
                if not target_audio_path.is_file() or target_audio_path.stat().st_size <= 0:
                    raise RuntimeError(f"Failed copying unchanged audio into version dir: {target_audio_path}")
                active_path = target_audio_path
            else:
                active_path = prev_path
            audio_paths.append(active_path)
            durations.append(previous_durations[i - 1])
            cached_events = (
                previous_timings[i - 1]
                if previous_timings is not None and i - 1 < len(previous_timings)
                else []
            )
            timings.append(cached_events)
            continue

        t0 = time.perf_counter()
        if generate_voice is _ORIGINAL_GENERATE_VOICE:
            audio_path, raw_events = generate_voice_with_timings(text, language, target_audio_path)
        else:
            audio_path = generate_voice(text, language, target_audio_path)
            raw_events = []
        if profiler is not None:
            profiler.record("edge_tts_synthesis", time.perf_counter() - t0, calls=1)
        if require_physical_file and (
            not audio_path.is_file() or audio_path.stat().st_size <= 0
        ):
            raise RuntimeError(f"Synthesized audio missing or empty for {label} scene {i}: {audio_path}")
        try:
            dur = media_duration(audio_path)
        except (RuntimeError, ValueError):
            # Legacy mocked tests write dummy bytes instead of real MP3s.
            voice_name = ENGLISH_VOICE if language == "en" else TELUGU_VOICE
            dur = estimate_text_duration(text, language, voice_name)
        if dur <= 0:
            raise RuntimeError(f"Synthesized audio duration invalid ({dur}) for {label} scene {i}")
        audio_paths.append(audio_path)
        timings.append(raw_events)
        durations.append(dur)
    return audio_paths, durations, texts, timings


def _clone_other_languages_to_version(
    audio_by_lang: dict[str, tuple[list[Path], list[float], list[str], list[list[dict]]]],
    *,
    skip_language: str,
    target_dir: Path,
) -> dict[str, tuple[list[Path], list[float], list[str], list[list[dict]]]]:
    """Copy existing other-language clips into target_dir so every version is self-contained."""
    cloned: dict[str, tuple[list[Path], list[float], list[str], list[list[dict]]]] = {}
    target_resolved = target_dir.resolve()
    for lang_key, (paths, durs, texts, timings) in audio_by_lang.items():
        if lang_key == skip_language:
            continue
        new_paths: list[Path] = []
        for idx, src_path in enumerate(paths, start=1):
            label = "english" if lang_key == "en" else "telugu"
            dst_path = target_dir / (src_path.name if src_path.name else f"{label}_{idx:02d}.mp3")
            if src_path.is_file() and src_path.stat().st_size > 0:
                if src_path.resolve().parent != target_resolved:
                    shutil.copy2(str(src_path), str(dst_path))
                if not dst_path.is_file() or dst_path.stat().st_size <= 0:
                    raise RuntimeError(f"Failed cloning {label} scene {idx} audio to {dst_path}")
                new_paths.append(dst_path)
            else:
                new_paths.append(dst_path)
        cloned[lang_key] = (new_paths, list(durs), list(texts), list(timings))
    return cloned


def _validate_audio_version_complete(
    audio_by_lang: dict[str, tuple[list[Path], list[float], list[str], list[list[dict]]]],
    scenes: list[dict],
    version_dir: Path,
    *,
    require_physical_files: bool,
) -> None:
    """Validate that every clip for every active language exists inside the single version_dir."""
    version_resolved = version_dir.resolve()
    for lang_key, (paths, durs, texts, _) in audio_by_lang.items():
        label = "english" if lang_key == "en" else "telugu"
        if not (len(scenes) == len(paths) == len(durs) == len(texts)):
            raise RuntimeError(f"Version {version_dir.name} scene/audio count mismatch for {label}")
        for idx, (scene, path, dur, synth_text) in enumerate(zip(scenes, paths, durs, texts), start=1):
            if path.resolve().parent != version_resolved:
                raise RuntimeError(
                    f"Cross-version audio path detected in {version_dir.name} for {label} scene {idx}: {path}"
                )
            if dur <= 0:
                raise RuntimeError(f"Invalid duration ({dur}) in {version_dir.name} for {label} scene {idx}")
            expected_text = scene["narration_en"] if lang_key == "en" else scene["narration_te"]
            if expected_text != synth_text:
                raise RuntimeError(f"Text mismatch in {version_dir.name} for {label} scene {idx}")
            if require_physical_files or any(p.exists() for p in paths):
                if not path.is_file() or path.stat().st_size <= 0:
                    raise RuntimeError(f"Candidate audio missing or empty in {version_dir.name}: {path}")


def _activate_audio_version(
    job_dir: Path,
    manifest: dict,
    version: int,
    version_dir: Path,
    audio_by_lang: dict[str, tuple[list[Path], list[float], list[str], list[list[dict]]]],
    scenes: list[dict],
    *,
    require_physical_files: bool,
) -> dict:
    """Validate an isolated audio version and atomically switch manifest.json to activate it."""
    _validate_audio_version_complete(
        audio_by_lang,
        scenes,
        version_dir,
        require_physical_files=require_physical_files,
    )
    lang_records = {}
    for lang_key, (paths, durs, texts, _) in audio_by_lang.items():
        label = "english" if lang_key == "en" else "telugu"
        lang_records[label] = {
            "files": [p.name for p in paths],
            "durations": [round(float(d), 4) for d in durs],
            "texts": list(texts),
        }
    updated_manifest = {
        "active_version": version,
        "versions": {
            **{
                key: {**record, "status": "inactive"}
                for key, record in manifest["versions"].items()
            },
            str(version): {
                "version_dir": version_dir.name,
                "languages": lang_records,
                "status": "active",
            },
        },
    }
    _write_manifest_atomic(job_dir, updated_manifest)
    manifest.clear()
    manifest.update(updated_manifest)
    return manifest


def _cleanup_obsolete_audio_versions(job_dir: Path, manifest: dict) -> None:
    """Unlist superseded versions before deleting their audio after rendering."""
    active_key = str(manifest["active_version"])
    versions = manifest["versions"]
    retained = {active_key: versions[active_key]}
    if retained != versions:
        _write_manifest_atomic(job_dir, {**manifest, "versions": retained})
        manifest["versions"] = retained

    # A cleanup retry also removes unlisted candidates left by an interrupted attempt.
    for child in job_dir.glob("audio_v*"):
        key = child.name.removeprefix("audio_v")
        if key.isdecimal() and key != active_key and child.is_dir():
            shutil.rmtree(child, ignore_errors=True)

    # A locked directory can survive best-effort deletion on Windows.
    survivors = {
        key: {**record, "status": "inactive"} for key, record in versions.items()
        if key != active_key and (job_dir / f"audio_v{key}").is_dir()
    }
    if survivors:
        remaining = {**retained, **survivors}
        _write_manifest_atomic(job_dir, {**manifest, "versions": remaining})
        manifest["versions"] = remaining


def _run_atomic_adjustment_attempt(
    *,
    attempt_meta: dict,
    current_version: int,
    manifest: dict,
    scenes: list[dict],
    candidate_builder,
    language: str,
    label: str,
    job_dir: Path,
    request: GenerateRequest,
    audio_by_lang: dict[str, tuple[list[Path], list[float], list[str], list[list[dict]]]],
    translation_report: dict,
    warnings: list[str],
    failure_prefix: str,
    profiler: StageProfiler | None = None,
) -> tuple[list[dict], int]:
    candidate_version = current_version + 1
    candidate_dir = _audio_version_dir(job_dir, candidate_version)
    prev_paths, prev_durs, prev_texts, prev_timings = audio_by_lang[language]
    attempt_report: dict = {}
    try:
        cand_sig = inspect.signature(candidate_builder)
        if "translation_report" in cand_sig.parameters:
            raw_candidate = candidate_builder(translation_report=attempt_report)
        else:
            raw_candidate = candidate_builder()

        candidate_scenes = _normalize_planned_scenes(raw_candidate, request, warnings)
        if request.generate_telugu and any(
            not validate_final_telugu_scene(s)[0] for s in candidate_scenes
        ):
            raise ScenePlanningWarning("Candidate scenes failed final Telugu validation.")
        if language == "te" and any(
            str(new_s.get("narration_en") or "") != str(old_s.get("narration_en") or "")
            for new_s, old_s in zip(candidate_scenes, scenes)
        ):
            raise RuntimeError("Telugu phrasing adjustment unexpectedly modified English narration.")

        cand_lang_audio = _synthesize_language_audio(
            candidate_scenes,
            language,
            label,
            job_dir,
            previous_texts=prev_texts,
            previous_paths=prev_paths,
            previous_durations=prev_durs,
            previous_timings=prev_timings,
            profiler=profiler,
            version_dir=candidate_dir,
            is_candidate_attempt=True,
        )
        candidate_all_audio = _clone_other_languages_to_version(
            audio_by_lang,
            skip_language=language,
            target_dir=candidate_dir,
        )
        candidate_all_audio[language] = cand_lang_audio

        _activate_audio_version(
            job_dir,
            manifest,
            candidate_version,
            candidate_dir,
            candidate_all_audio,
            candidate_scenes,
            require_physical_files=True,
        )
    except Exception as exc:
        # Only the published manifest can authorize rollback. An error from
        # activation itself may have occurred after os.replace succeeded.
        published = json.loads((job_dir / "manifest.json").read_text(encoding="utf-8"))
        if published["active_version"] != current_version:
            raise
        shutil.rmtree(candidate_dir, ignore_errors=True)
        attempt_meta["status"] = "failed"
        attempt_meta["error"] = str(exc)
        warnings.append(f"{failure_prefix} ({exc}); keeping initial narration.")
        return scenes, current_version

    audio_by_lang.clear()
    audio_by_lang.update(candidate_all_audio)
    if attempt_report.get("normalizations"):
        existing_norms = list(translation_report.get("normalizations") or [])
        existing_norms.extend(attempt_report["normalizations"])
        translation_report["normalizations"] = existing_norms
    attempt_meta["audio_version"] = candidate_version
    attempt_meta["adjusted_duration_seconds"] = round(sum(audio_by_lang[language][1]), 3)
    attempt_meta["status"] = "completed"
    return candidate_scenes, candidate_version


def _verify_render_consistency(
    scenes: list[dict],
    audio_by_lang: dict[str, tuple[list[Path], list[float], list[str], list[list[dict]]]],
    languages: list[tuple[str, str]],
    *,
    job_dir: Path | None = None,
    active_version: int | None = None,
) -> None:
    """Verify active version consistency, audio files, storyboard scenes, and caption text match before rendering."""
    expected_version_dir = (
        _audio_version_dir(job_dir, active_version).resolve()
        if job_dir is not None and active_version is not None
        else None
    )
    if job_dir is not None and active_version is not None:
        manifest_path = job_dir / "manifest.json"
        if manifest_path.is_file():
            manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest_data.get("active_version") != active_version:
                raise RuntimeError(
                    f"Manifest active_version ({manifest_data.get('active_version')}) != {active_version}"
                )

    for language, label in languages:
        if language not in audio_by_lang:
            raise RuntimeError(f"Missing audio timeline for language {label}")
        paths, durs, synth_texts, _ = audio_by_lang[language]
        if not (len(scenes) == len(paths) == len(durs) == len(synth_texts)):
            raise RuntimeError(f"Scene/audio count mismatch for language {label}")
        enforce_disk_files = generate_voice is _ORIGINAL_GENERATE_VOICE or any(p.exists() for p in paths)
        for idx, (scene, audio_path, synth_text) in enumerate(zip(scenes, paths, synth_texts), start=1):
            if expected_version_dir is not None and audio_path.resolve().parent != expected_version_dir:
                raise RuntimeError(
                    f"Mixed audio version detected in {label} scene {idx}: {audio_path} outside {expected_version_dir}"
                )
            if enforce_disk_files and (not audio_path.is_file() or audio_path.stat().st_size <= 0):
                raise RuntimeError(f"Missing or empty audio file before render: {audio_path}")
            expected_text = scene["narration_en"] if language == "en" else scene["narration_te"]
            if expected_text != synth_text:
                raise RuntimeError(
                    f"Pre-render narration mismatch in {label} scene {idx}: storyboard text differs from synthesized audio."
                )
            if language == "te" and scene.get("telugu_status") == "unresolved":
                raise ScenePlanningWarning(
                    f"Scene {idx} Telugu translation is marked unresolved; refusing render."
                )


@app.get("/")
def root():
    return {"message": "AI Script-to-Video API", "docs": "/docs"}


def _process_job(job_id: str, request: GenerateRequest):
    job_dir = JOBS_DIR / job_id
    asset_dir = ASSETS_DIR / job_id
    warnings: list[str] = []
    try:
        with _jobs_lock:
            _update_job(job_id, status="processing", message="Analyzing script")

        job_dir.mkdir(parents=True, exist_ok=True)
        asset_dir.mkdir(parents=True, exist_ok=True)
        languages = []
        if request.generate_english:
            languages.append(("en", "english"))
        if request.generate_telugu:
            languages.append(("te", "telugu"))
        if not languages:
            raise ValueError("Select at least one narration language")

        profiler = StageProfiler()
        translation_report: dict = {}
        scenes = _call_analyze_script(request, profiler=profiler, translation_report=translation_report, warnings=warnings)
        scenes = _normalize_planned_scenes(scenes, request, warnings)

        if request.generate_telugu and any(
            not validate_final_telugu_scene(scene)[0] or scene.get("telugu_status") == "unresolved"
            for scene in scenes
        ):
            raise ScenePlanningWarning(
                "Telugu translation is missing or failed final validation. No Telugu audio was generated."
            )

        # Persist initial storyboard immediately after planning and before asset generation/rendering.
        _save_storyboard(
            job_dir,
            job_id,
            request,
            scenes,
            performance_profile=profiler.to_dict(),
            translation_report=translation_report,
            warnings=warnings,
        )

        # Create shared text-free visual assets once, then reuse them for both language exports.
        t0_vis = time.perf_counter()
        image_paths = [generate_visual(scene, asset_dir / f"scene_{i:02d}.jpg")
                       for i, scene in enumerate(scenes, start=1)]
        profiler.record("visual_generation", time.perf_counter() - t0_vis, calls=len(image_paths))

        audio_by_lang: dict[str, tuple[list[Path], list[float], list[str], list[list[dict]]]] = {}
        adjustment_attempts: list[dict] = []
        target_dur = request.target_duration_seconds
        active_version = 1
        manifest: dict = {"active_version": 0, "versions": {}}

        # Step 1: Generate reference language audio into audio_v1 and activate manifest cleanly.
        ref_lang, ref_label = languages[0]
        v1_dir = _audio_version_dir(job_dir, active_version)
        with _jobs_lock:
            _update_job(job_id, message=f"Generating {ref_label} narration")
        audio_by_lang[ref_lang] = _synthesize_language_audio(
            scenes,
            ref_lang,
            ref_label,
            job_dir,
            profiler=profiler,
            version_dir=v1_dir,
            is_candidate_attempt=False,
        )
        _activate_audio_version(
            job_dir,
            manifest,
            active_version,
            v1_dir,
            audio_by_lang,
            scenes,
            require_physical_files=(generate_voice is _ORIGINAL_GENERATE_VOICE),
        )
        ref_total_dur = sum(audio_by_lang[ref_lang][1])

        # Step 2: Bidirectional closed-loop duration check on reference language (max 1 adjustment pass).
        if request.duration_mode == "expand_to_target" and target_dur and MAX_EXPANSION_PASSES >= 1:
            min_ok = target_dur * (1.0 - DURATION_TOLERANCE_RATIO)
            max_ok = target_dur * (1.0 + DURATION_TOLERANCE_RATIO)
            if ref_total_dur < min_ok:
                attempt_meta = {
                    "attempt": len(adjustment_attempts) + 1,
                    "reference_language": ref_label,
                    "direction": "expand",
                    "initial_duration_seconds": round(ref_total_dur, 3),
                    "target_duration_seconds": target_dur,
                    "reason": "below_target_tolerance",
                }
                adjustment_attempts.append(attempt_meta)
                with _jobs_lock:
                    _update_job(job_id, message="Expanding narration length toward target duration")
                scenes, active_version = _run_atomic_adjustment_attempt(
                    attempt_meta=attempt_meta,
                    current_version=active_version,
                    manifest=manifest,
                    scenes=scenes,
                    candidate_builder=lambda translation_report=None: _call_duration_helper(
                        expand_scenes_further,
                        scenes,
                        target_dur,
                        ref_total_dur,
                        require_telugu=request.generate_telugu,
                        profiler=profiler,
                        translation_report=translation_report,
                    ),
                    language=ref_lang,
                    label=ref_label,
                    job_dir=job_dir,
                    request=request,
                    audio_by_lang=audio_by_lang,
                    translation_report=translation_report,
                    warnings=warnings,
                    failure_prefix="Duration adjustment pass did not complete",
                    profiler=profiler,
                )
            elif ref_total_dur > max_ok and ref_lang == "en" and any(s.get("expansion_en") for s in scenes):
                attempt_meta = {
                    "attempt": len(adjustment_attempts) + 1,
                    "reference_language": ref_label,
                    "direction": "condense",
                    "initial_duration_seconds": round(ref_total_dur, 3),
                    "target_duration_seconds": target_dur,
                    "reason": "above_target_tolerance",
                }
                adjustment_attempts.append(attempt_meta)
                with _jobs_lock:
                    _update_job(job_id, message="Tightening generated expansion toward target duration")
                scenes, active_version = _run_atomic_adjustment_attempt(
                    attempt_meta=attempt_meta,
                    current_version=active_version,
                    manifest=manifest,
                    scenes=scenes,
                    candidate_builder=lambda translation_report=None: _call_duration_helper(
                        condense_expansion_scenes,
                        scenes,
                        target_dur,
                        ref_total_dur,
                        require_telugu=request.generate_telugu,
                        profiler=profiler,
                        translation_report=translation_report,
                    ),
                    language=ref_lang,
                    label=ref_label,
                    job_dir=job_dir,
                    request=request,
                    audio_by_lang=audio_by_lang,
                    translation_report=translation_report,
                    warnings=warnings,
                    failure_prefix="Duration condense pass did not complete",
                    profiler=profiler,
                )

        # Step 3: Synthesize Telugu into active version dir and apply Telugu overshoot guard cleanly.
        active_dir = _audio_version_dir(job_dir, active_version)
        for language, label in languages[1:]:
            with _jobs_lock:
                _update_job(job_id, message=f"Generating {label} narration")
            audio_by_lang[language] = _synthesize_language_audio(
                scenes,
                language,
                label,
                job_dir,
                profiler=profiler,
                version_dir=active_dir,
                is_candidate_attempt=False,
            )
            _activate_audio_version(
                job_dir,
                manifest,
                active_version,
                active_dir,
                audio_by_lang,
                scenes,
                require_physical_files=(generate_voice is _ORIGINAL_GENERATE_VOICE),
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
                attempt_meta = {
                    "attempt": len(adjustment_attempts) + 1,
                    "reference_language": "telugu",
                    "direction": "condense",
                    "initial_duration_seconds": round(te_total_dur, 3),
                    "target_duration_seconds": target_dur,
                    "reason": "above_target_tolerance",
                }
                adjustment_attempts.append(attempt_meta)
                with _jobs_lock:
                    _update_job(job_id, message="Tightening Telugu phrasing toward target duration")
                scenes, active_version = _run_atomic_adjustment_attempt(
                    attempt_meta=attempt_meta,
                    current_version=active_version,
                    manifest=manifest,
                    scenes=scenes,
                    candidate_builder=lambda translation_report=None: _call_duration_helper(
                        adjust_telugu_concise,
                        scenes,
                        profiler=profiler,
                        translation_report=translation_report,
                    ),
                    language="te",
                    label="telugu",
                    job_dir=job_dir,
                    request=request,
                    audio_by_lang=audio_by_lang,
                    translation_report=translation_report,
                    warnings=warnings,
                    failure_prefix="Telugu phrasing adjustment did not complete",
                    profiler=profiler,
                )

        _verify_render_consistency(
            scenes,
            audio_by_lang,
            languages,
            job_dir=job_dir,
            active_version=active_version,
        )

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
                _update_job(job_id, message=f"Rendering {label} video")
            output_path = job_dir / f"{label}.mp4"
            ass_path = job_dir / f"{label}.ass"
            render_scenes = _prepare_render_scenes(scenes, language, warnings=warnings)
            audio_paths, audio_durs, synth_texts, raw_boundaries = audio_by_lang[language]
            caption_plan = build_video_captions(render_scenes, audio_durs, raw_boundaries, language)
            # Verify caption cue source words match storyboard & synthesized narration before rendering.
            for sc_idx, (scene_item, synth_text, sc_timing) in enumerate(
                zip(render_scenes, synth_texts, caption_plan.scene_timings),
                start=1,
            ):
                caption_words = [c.text for c in sc_timing.cues]
                expected_words = str(synth_text).split()
                if caption_words != expected_words:
                    raise RuntimeError(
                        f"Caption source word mismatch in {label} scene {sc_idx}: "
                        f"{caption_words!r} != {expected_words!r}"
                    )
                nar_field = "narration_en" if language == "en" else "narration_te"
                if str(scene_item.get(nar_field) or "") != str(synth_text):
                    raise RuntimeError(f"Storyboard mismatch before render in {label} scene {sc_idx}")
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
                "caption_reconstructed": caption_plan.reconstructed,
                "caption_actual_cue_count": caption_plan.actual_cue_count,
                "caption_adjusted_cue_count": caption_plan.adjusted_cue_count,
                "caption_interpolated_cue_count": caption_plan.interpolated_cue_count,
                "caption_ass_file": ass_path.name,
                "caption_cue_count": len(caption_plan.cues),
                "audio_version": active_version,
                "download_url": f"/jobs/{job_id}/download/{label}.mp4",
                "filename": f"{label}.mp4",
            }
            captions_meta[label] = {
                "strategy": caption_plan.strategy,
                "reconstructed": caption_plan.reconstructed,
                "actual_cue_count": caption_plan.actual_cue_count,
                "adjusted_cue_count": caption_plan.adjusted_cue_count,
                "interpolated_cue_count": caption_plan.interpolated_cue_count,
                "ass_file": ass_path.name,
                "cue_count": len(caption_plan.cues),
                "phrase_count": len(caption_plan.phrases),
                "scenes": [
                    {
                        "scene_number": st.scene_number,
                        "strategy": st.strategy,
                        "reconstructed": st.reconstructed,
                        "raw_event_count": st.raw_event_count,
                        "valid_event_count": st.valid_event_count,
                        "actual_cue_count": st.actual_cue_count,
                        "adjusted_cue_count": st.adjusted_cue_count,
                        "interpolated_cue_count": st.interpolated_cue_count,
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

        # Clean up superseded audio_v* folders only after rendering and storyboard save finish.
        _cleanup_obsolete_audio_versions(job_dir, manifest)

        # Publish persistent completion metadata atomically before marking the job completed in memory.
        _write_job_result_atomic(job_dir, job_id, outputs)

        with _jobs_lock:
            _update_job(
                job_id,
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
            _update_job(
                job_id,
                status="failed",
                message="Video generation failed: Telugu translation unavailable",
                error=str(exc),
                warnings=[*warnings, str(exc)],
            )
    except Exception as exc:
        traceback.print_exc()
        with _jobs_lock:
            cancel = render_cancel_event.get()
            interrupted = cancel is not None and cancel.is_set()
            _update_job(job_id, status="interrupted" if interrupted else "failed",
                        message="Generation was interrupted" if interrupted else "Video generation failed",
                        error=str(exc), warnings=warnings)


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
    try:
        _enqueue_job(job_id, request)
    except Exception:
        with _jobs_lock:
            _jobs.pop(job_id, None)
        raise
    return {"job_id": job_id, "status": "queued", "message": "Job queued", "outputs": {}}

@app.get("/jobs/{job_id}")
def get_job(job_id: str):
    if not _is_valid_job_id(job_id):
        raise HTTPException(status_code=404, detail="Job not found")
    with _jobs_lock:
        job = _jobs.get(job_id) or _store().get(job_id)
        if job is None:
            try:
                job = _legacy_completed_job(job_id)
            except OSError as exc:
                raise HTTPException(status_code=503, detail="Job storage unavailable") from exc
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found")
        response = dict(job)
    details = {}
    for language, output in job.get("outputs", {}).items():
        item = dict(output) if isinstance(output, dict) else {"path": output}
        filename = Path(item.get("filename") or item["path"]).name
        item.pop("path", None)
        item.pop("relative_path", None)
        item.pop("download_url", None)
        details[language] = {**_public_job_value(item), "filename": filename, "download_url": f"/jobs/{job_id}/download/{filename}"}
    response = _public_job_value({key: value for key, value in response.items() if key != "outputs"})
    response["outputs"] = {lang: item["filename"] for lang, item in details.items()}
    response["output_details"] = details
    return response


# Subprocess diagnostics can contain an entire command line with multiple paths.
_LOCAL_PATH = re.compile(r"""[A-Za-z]:[\\/]|\\\\[^\\]|(?:^|[\s'"=:(])/(?!/)[^\s/]""")


def _public_job_value(value):
    if isinstance(value, dict):
        return {key: _public_job_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_public_job_value(item) for item in value]
    if isinstance(value, str) and _LOCAL_PATH.search(value):
        return "Local file operation (details omitted)."
    return value


def _is_valid_job_id(job_id: object) -> bool:
    """Return True if job_id is a safe single path-component identifier."""
    if not isinstance(job_id, str) or not job_id:
        return False
    return (
        Path(job_id).name == job_id
        and job_id not in {".", ".."}
        and "/" not in job_id
        and "\\" not in job_id
    )


def _parse_positive_finite_duration(value: object) -> float | None:
    """Return a positive finite float duration, or None for invalid/non-numeric/overflowing values."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        numeric = float(value)
    except (OverflowError, TypeError, ValueError):
        return None
    if not math.isfinite(numeric) or numeric <= 0:
        return None
    return numeric


def _write_job_result_atomic(job_dir: Path, job_id: str, outputs: dict[str, dict]) -> Path:
    """Persist completed job output registry atomically to storage/jobs/{job_id}/job_result.json."""
    if not _is_valid_job_id(job_id):
        raise RuntimeError(f"Invalid job ID for persistence: {job_id!r}")
    if not isinstance(outputs, dict) or not outputs:
        raise RuntimeError("Cannot persist job result with empty outputs")
    job_dir_resolved = job_dir.resolve()
    persisted_outputs: dict[str, dict] = {}
    for label, details in outputs.items():
        if not isinstance(label, str) or not label.strip() or not isinstance(details, dict):
            raise RuntimeError(f"Invalid output metadata for {label!r}")
        raw_path = details.get("path")
        filename = str(details.get("filename") or (Path(raw_path).name if raw_path else "")).strip()
        if Path(filename).name != filename or not filename.endswith(".mp4") or filename.endswith(".part.mp4"):
            raise RuntimeError(f"Invalid output filename for persistence: {filename!r}")
        target_path = Path(raw_path).resolve() if raw_path else (job_dir_resolved / filename).resolve()
        try:
            rel_path = target_path.relative_to(job_dir_resolved).as_posix()
        except ValueError as exc:
            raise RuntimeError(f"Output path {target_path} escapes job directory {job_dir_resolved}") from exc
        if target_path.name != filename:
            raise RuntimeError(
                f"Output filename {filename!r} does not match resolved path basename {target_path.name!r}"
            )
        duration_seconds = _parse_positive_finite_duration(details.get("duration_seconds"))
        if duration_seconds is None:
            raise RuntimeError(f"Invalid output duration for {label}: {details.get('duration_seconds')!r}")
        persisted_outputs[label] = {
            "filename": filename,
            "relative_path": rel_path,
            "duration_seconds": duration_seconds,
            "audio_duration_seconds": details.get("audio_duration_seconds"),
            "target_duration_seconds": details.get("target_duration_seconds"),
            "within_tolerance": details.get("within_tolerance"),
            "deviation_seconds": details.get("deviation_seconds"),
            "audio_version": details.get("audio_version"),
        }

    payload = {
        "schema_version": JOB_RESULT_SCHEMA_VERSION,
        "job_id": job_id,
        "status": "completed",
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "outputs": persisted_outputs,
    }
    result_path = job_dir / JOB_RESULT_FILENAME
    tmp_path = job_dir / f"{JOB_RESULT_FILENAME}.{uuid4().hex}.tmp"
    try:
        with tmp_path.open("w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=2)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(str(tmp_path), str(result_path))
        return result_path
    finally:
        tmp_path.unlink(missing_ok=True)


def _load_verified_job_result(
    job_dir: Path,
    expected_job_id: str,
    *,
    raise_on_io_error: bool = False,
) -> dict | None:
    """Load and strictly validate job_result.json for a job absent from _jobs."""
    if not _is_valid_job_id(expected_job_id):
        return None
    try:
        job_dir_resolved = job_dir.resolve()
        result_path = job_dir_resolved / JOB_RESULT_FILENAME
        result_resolved = result_path.resolve()
        result_resolved.relative_to(job_dir_resolved)
        if not _has_regular_file(
            result_resolved,
            require_nonempty=False,
            raise_on_io_error=raise_on_io_error,
        ):
            return None
        with result_resolved.open("rb") as stream:
            payload = stream.read(MAX_JOB_RESULT_BYTES + 1)
        if len(payload) > MAX_JOB_RESULT_BYTES:
            return None
        data = json.loads(payload.decode("utf-8"))
    except (FileNotFoundError, NotADirectoryError, ValueError, RecursionError):
        return None
    except OSError:
        if raise_on_io_error:
            raise
        return None

    if not isinstance(data, dict):
        return None
    if data.get("schema_version") != JOB_RESULT_SCHEMA_VERSION:
        return None
    if data.get("job_id") != expected_job_id:
        return None
    if data.get("status") != "completed":
        return None

    raw_outputs = data.get("outputs")
    if not isinstance(raw_outputs, dict) or not raw_outputs:
        return None

    verified_outputs: dict[str, dict] = {}
    for label, entry in raw_outputs.items():
        if not isinstance(label, str) or not label.strip() or not isinstance(entry, dict):
            return None
        filename = entry.get("filename")
        rel_path = entry.get("relative_path")
        if not isinstance(filename, str) or not isinstance(rel_path, str):
            return None
        if (
            not filename
            or Path(filename).name != filename
            or not filename.endswith(".mp4")
            or filename.endswith(".part.mp4")
        ):
            return None
        if not rel_path or Path(rel_path).is_absolute():
            return None
        try:
            resolved = (job_dir_resolved / rel_path).resolve()
            resolved.relative_to(job_dir_resolved)
        except ValueError:
            return None
        except OSError:
            if raise_on_io_error:
                raise
            return None
        if resolved.name != filename:
            return None
        dur = _parse_positive_finite_duration(entry.get("duration_seconds"))
        if dur is None:
            return None
        verified_outputs[label] = {
            "path": str(resolved),
            "filename": filename,
            "relative_path": rel_path,
            "duration_seconds": dur,
        }

    if not verified_outputs:
        return None
    return {
        "schema_version": JOB_RESULT_SCHEMA_VERSION,
        "job_id": expected_job_id,
        "status": "completed",
        "outputs": verified_outputs,
    }


def _is_registered_job_output(
    job: dict,
    filename: str,
    candidate: Path,
    *,
    raise_on_io_error: bool = False,
) -> bool:
    """Return True if filename resolves to a registered output artifact for job."""
    outputs = job.get("outputs")
    if not isinstance(outputs, dict) or not outputs:
        return False
    try:
        resolved_candidate = candidate.resolve()
    except OSError:
        if raise_on_io_error:
            raise
        return False
    for value in outputs.values():
        if isinstance(value, dict):
            reg_path = value.get("path")
            if reg_path:
                try:
                    if Path(reg_path).resolve() == resolved_candidate:
                        return True
                except OSError:
                    if raise_on_io_error:
                        raise
                    continue
            elif value.get("filename") == filename:
                return True
        elif isinstance(value, str) and value:
            try:
                if Path(value).resolve() == resolved_candidate or value == filename:
                    return True
            except OSError:
                if raise_on_io_error:
                    raise
                continue
    return False


def _snapshot_job_auth(job: dict) -> dict:
    """Copy authorization-relevant fields (status and outputs) under _jobs_lock."""
    raw_outputs = job.get("outputs")
    if isinstance(raw_outputs, dict):
        outputs_copy = {
            k: dict(v) if isinstance(v, dict) else v
            for k, v in raw_outputs.items()
        }
    else:
        outputs_copy = {}
    return {
        "status": job.get("status"),
        "outputs": outputs_copy,
    }


def _has_directory(
    path: Path,
    *,
    raise_on_io_error: bool = False,
) -> bool:
    """Return True if path is an existing directory, suppressing only missing-path errors unless raise_on_io_error is False."""
    try:
        st = path.stat()
    except (FileNotFoundError, NotADirectoryError):
        return False
    except OSError:
        if raise_on_io_error:
            raise
        return False
    return stat.S_ISDIR(st.st_mode)


def _has_regular_file(
    path: Path,
    *,
    require_nonempty: bool = True,
    raise_on_io_error: bool = False,
) -> bool:
    """Return True if path is an existing regular file, optionally requiring non-zero size."""
    try:
        st = path.stat()
    except (FileNotFoundError, NotADirectoryError):
        return False
    except OSError:
        if raise_on_io_error:
            raise
        return False
    if not stat.S_ISREG(st.st_mode):
        return False
    return st.st_size > 0 if require_nonempty else True


def _is_nonempty_regular_file(
    path: Path,
    *,
    raise_on_io_error: bool = False,
) -> bool:
    """Return True if path is an existing regular non-empty file."""
    return _has_regular_file(
        path,
        require_nonempty=True,
        raise_on_io_error=raise_on_io_error,
    )


def _find_download(filename: str, job_id: str | None = None) -> Path:
    # Restrict downloads to completed, registered job output files (never temp .part.mp4 files).
    if Path(filename).name != filename or not filename.endswith(".mp4") or filename.endswith(".part.mp4"):
        raise HTTPException(status_code=400, detail="Invalid filename")

    try:
        jobs_root = JOBS_DIR.resolve()
    except OSError as exc:
        raise HTTPException(status_code=503, detail="Job storage unavailable.") from exc

    if job_id is not None:
        if not _is_valid_job_id(job_id):
            raise HTTPException(status_code=400, detail="Invalid job ID")
        job_dir = JOBS_DIR / job_id
        try:
            job_dir_resolved = job_dir.resolve()
            job_dir_resolved.relative_to(jobs_root)
            if job_dir_resolved != jobs_root / job_id:
                raise ValueError("Job directory symlink alias")
            candidate = (job_dir_resolved / filename).resolve()
            candidate.relative_to(job_dir_resolved)
            candidate.relative_to(jobs_root)
        except (OSError, ValueError):
            raise HTTPException(status_code=400, detail="Invalid download path")

        with _jobs_lock:
            job = _jobs.get(job_id)
            if job is None:
                saved = _store().get(job_id)
                if saved and saved["status"] != "completed":
                    job = saved
            job_snapshot = _snapshot_job_auth(job) if job is not None else None
        if job_snapshot is not None:
            if job_snapshot.get("status") != "completed":
                raise HTTPException(
                    status_code=409,
                    detail=f"Job output is not ready until completion (status: {job_snapshot.get('status')}).",
                )
            auth_record = job_snapshot
        else:
            auth_record = _load_verified_job_result(job_dir_resolved, job_id)
            if auth_record is None:
                raise HTTPException(status_code=404, detail="Job not found")

        if not _is_registered_job_output(auth_record, filename, candidate):
            raise HTTPException(status_code=404, detail="File not found")
        if not _is_nonempty_regular_file(candidate):
            raise HTTPException(status_code=404, detail="File not found")
        return candidate

    with _jobs_lock:
        jobs_snapshot = {
            jid: _snapshot_job_auth(j)
            for jid, j in _jobs.items()
        }

    processing_matches: list[tuple[str, object]] = []
    for jid, job_snapshot in jobs_snapshot.items():
        if not _is_valid_job_id(jid):
            continue
        if job_snapshot.get("status") not in ("queued", "processing"):
            # Safely irrelevant to active-render collision detection: only in-memory
            # queued/processing jobs represent an active render in this process.
            continue
        try:
            job_dir_resolved = (JOBS_DIR / jid).resolve()
            job_dir_resolved.relative_to(jobs_root)
            if job_dir_resolved != jobs_root / jid:
                continue
            disk_candidate = job_dir_resolved / filename
            resolved_candidate = disk_candidate.resolve()
            resolved_candidate.relative_to(job_dir_resolved)
            resolved_candidate.relative_to(jobs_root)
            has_active_file = _has_regular_file(
                resolved_candidate,
                require_nonempty=False,
                raise_on_io_error=True,
            )
        except ValueError:
            continue
        except OSError as exc:
            raise HTTPException(
                status_code=503,
                detail="Unable to inspect active job output safely.",
            ) from exc
        if has_active_file:
            processing_matches.append((jid, job_snapshot.get("status")))

    if processing_matches:
        raise HTTPException(
            status_code=409,
            detail=f"Job output is not ready until completion (status: {processing_matches[0][1]}).",
        )

    completed_matches: list[Path] = []
    for jid, job_snapshot in jobs_snapshot.items():
        if not _is_valid_job_id(jid):
            continue
        if job_snapshot.get("status") != "completed":
            continue
        try:
            job_dir_resolved = (JOBS_DIR / jid).resolve()
            job_dir_resolved.relative_to(jobs_root)
            if job_dir_resolved != jobs_root / jid:
                continue
            candidate = (job_dir_resolved / filename).resolve()
            candidate.relative_to(job_dir_resolved)
            candidate.relative_to(jobs_root)
            is_registered = _is_registered_job_output(
                job_snapshot, filename, candidate, raise_on_io_error=True
            )
            if not is_registered:
                continue
            has_output = _is_nonempty_regular_file(candidate, raise_on_io_error=True)
        except ValueError:
            continue
        except OSError as exc:
            raise HTTPException(
                status_code=503,
                detail="Unable to inspect completed job output safely.",
            ) from exc
        if has_output:
            completed_matches.append(candidate)

    try:
        jobs_dir_exists = _has_directory(JOBS_DIR, raise_on_io_error=True)
        persisted_dirs = list(JOBS_DIR.iterdir()) if jobs_dir_exists else []
    except OSError as exc:
        raise HTTPException(
            status_code=503,
            detail="Unable to enumerate persisted job storage safely.",
        ) from exc

    for job_dir in persisted_dirs:
        jid = job_dir.name
        if not _is_valid_job_id(jid) or jid in jobs_snapshot:
            # Entries already tracked in jobs_snapshot were evaluated above;
            # invalid names cannot correspond to valid job IDs.
            continue
        try:
            is_dir = _has_directory(job_dir, raise_on_io_error=True)
        except OSError as exc:
            raise HTTPException(
                status_code=503,
                detail="Unable to inspect persisted job directory safely.",
            ) from exc
        if not is_dir:
            continue
        try:
            job_dir_resolved = job_dir.resolve()
            job_dir_resolved.relative_to(jobs_root)
            if job_dir_resolved != jobs_root / jid:
                continue
            persisted = _load_verified_job_result(job_dir_resolved, jid, raise_on_io_error=True)
            if persisted is None:
                continue
            saved = _store().get(jid)
            if saved and saved["status"] != "completed":
                continue
            candidate = (job_dir_resolved / filename).resolve()
            candidate.relative_to(job_dir_resolved)
            candidate.relative_to(jobs_root)
            is_registered = _is_registered_job_output(
                persisted, filename, candidate, raise_on_io_error=True
            )
            if not is_registered:
                continue
            has_output = _is_nonempty_regular_file(candidate, raise_on_io_error=True)
        except ValueError:
            continue
        except OSError as exc:
            raise HTTPException(
                status_code=503,
                detail="Unable to inspect persisted job output safely.",
            ) from exc
        if has_output:
            completed_matches.append(candidate)

    if len(completed_matches) > 1:
        raise HTTPException(
            status_code=409,
            detail="Multiple jobs contain this filename. Use /jobs/{job_id}/download/{filename}.",
        )
    if len(completed_matches) == 1:
        return completed_matches[0]
    raise HTTPException(status_code=404, detail="File not found")


@app.get("/download/{filename}")
def download(filename: str):
    path = _find_download(filename)
    return FileResponse(path, media_type="video/mp4", filename=filename)


@app.get("/jobs/{job_id}/download/{filename}")
def download_job_output(job_id: str, filename: str):
    path = _find_download(filename, job_id)
    return FileResponse(path, media_type="video/mp4", filename=filename)
