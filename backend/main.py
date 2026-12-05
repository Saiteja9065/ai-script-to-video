from datetime import datetime, timezone
import inspect
import json
from pathlib import Path
from threading import Thread, Lock
from uuid import uuid4
import traceback
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from backend.models import GenerateRequest
from backend.config import JOBS_DIR, ASSETS_DIR
from backend.script_analyzer import (
    ScenePlanningWarning,
    analyze_script,
    contains_telugu,
    deduplicate_telugu_headlines,
    derive_english_headline,
    derive_telugu_headline,
    is_valid_english_headline,
    is_valid_telugu_headline,
    is_valid_telugu_translation,
    normalize_motion,
    normalize_transition,
)
from backend.voice import generate_voice
from backend.visuals import generate_visual
from backend.renderer import render_video

STORYBOARD_SCHEMA_VERSION = "1.0"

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
    return derive_telugu_headline(str(scene.get("narration_te") or ""), scene_index)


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
            copy["_render_headline"] = _derive_telugu_headline(copy, i)
        else:
            copy["_render_headline"] = _derive_english_headline(copy, i)
        prepared.append(copy)
    return prepared


def _save_storyboard(job_dir: Path, job_id: str, request: GenerateRequest, scenes: list[dict]) -> Path:
    storyboard = {
        "schema_version": STORYBOARD_SCHEMA_VERSION,
        "job_id": job_id,
        "title": request.title,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "original_script": request.script,
        "languages": {
            "english": request.generate_english,
            "telugu": request.generate_telugu,
        },
        "scenes": [
            {
                "scene_number": scene.get("scene_number", idx),
                "narration_en": str(scene.get("narration_en") or ""),
                "narration_te": str(scene.get("narration_te") or ""),
                "headline": str(scene.get("headline") or ""),
                "headline_te": str(scene.get("headline_te") or ""),
                "visual_prompt": str(scene.get("visual_prompt") or ""),
                "motion": normalize_motion(scene.get("motion"), idx),
                "transition": normalize_transition(scene.get("transition")),
            }
            for idx, scene in enumerate(scenes, start=1)
        ],
    }
    path = job_dir / "storyboard.json"
    path.write_text(json.dumps(storyboard, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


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

        with _jobs_lock:
            _jobs[job_id].update(status="processing", message="Analyzing script")

        if request.generate_telugu:
            scenes = analyze_script(request.script, request.max_scenes)
        else:
            sig = inspect.signature(analyze_script)
            if "require_telugu" in sig.parameters:
                scenes = analyze_script(request.script, request.max_scenes, require_telugu=False)
            else:
                scenes = analyze_script(request.script, request.max_scenes)

        normalized_scenes = []
        for idx, scene in enumerate(scenes, start=1):
            raw_en_headline = str(scene.get("headline") or "").strip()
            raw_te_headline = str(scene.get("headline_te") or "").strip()
            if contains_telugu(raw_en_headline) and not is_valid_telugu_headline(raw_te_headline):
                raw_te_headline = raw_en_headline
            normalized_scenes.append({
                **scene,
                "scene_number": scene.get("scene_number", idx),
                "narration_te": str(scene.get("narration_te") or "") if request.generate_telugu else "",
                "headline": raw_en_headline if is_valid_english_headline(raw_en_headline) else derive_english_headline(str(scene.get("narration_en") or ""), idx),
                "headline_te": raw_te_headline if request.generate_telugu else "",
                "motion": normalize_motion(request.motion or scene.get("motion"), idx),
                "transition": normalize_transition(request.transition or scene.get("transition")),
            })
        scenes = deduplicate_telugu_headlines(normalized_scenes) if request.generate_telugu else normalized_scenes

        if request.generate_telugu and any(
            not is_valid_telugu_translation(scene.get("narration_te"), scene.get("narration_en", ""))
            for scene in scenes
        ):
            raise ScenePlanningWarning(
                "Telugu translation is unavailable. No Telugu audio was generated."
            )

        # Persist storyboard immediately after planning and before asset generation/rendering.
        _save_storyboard(job_dir, job_id, request, scenes)

        # Create shared text-free visual assets once, then reuse them for both language exports.
        image_paths = [generate_visual(scene, asset_dir / f"scene_{i:02d}.jpg")
                       for i, scene in enumerate(scenes, start=1)]
        outputs = {}
        for language, label in languages:
            with _jobs_lock:
                _jobs[job_id].update(message=f"Generating {label} narration")
            audio_paths = []
            for i, scene in enumerate(scenes, start=1):
                text = scene["narration_en"] if language == "en" else scene["narration_te"]
                audio_paths.append(generate_voice(text, language, job_dir / f"{label}_{i:02d}.mp3"))
            with _jobs_lock:
                _jobs[job_id].update(message=f"Rendering {label} video")
            output_path = job_dir / f"{label}.mp4"
            render_scenes = _prepare_render_scenes(scenes, language)
            actual_duration = render_video(render_scenes, audio_paths, image_paths, output_path)
            outputs[label] = {
                "path": str(output_path),
                "duration_seconds": round(actual_duration, 3),
                "download_url": f"/jobs/{job_id}/download/{label}.mp4",
                "filename": f"{label}.mp4",
            }
        with _jobs_lock:
            _jobs[job_id].update(
                status="completed", message="Video generation completed", outputs=outputs,
                warnings=[],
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
        _jobs[job_id] = {"job_id": job_id, "status": "queued", "message": "Job queued",
                         "outputs": {}, "error": None, "warnings": []}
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
