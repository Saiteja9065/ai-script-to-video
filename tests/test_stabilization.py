import json
import os
import sys
import time
from pathlib import Path
from threading import Barrier, Event, Thread
from unittest.mock import Mock

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from backend import config, main, renderer, script_analyzer
from backend.models import GenerateRequest


@pytest.fixture
def client(monkeypatch, tmp_path):
    storage_dir = tmp_path / "storage"
    jobs_dir = storage_dir / "jobs"
    assets_dir = storage_dir / "assets"
    jobs_dir.mkdir(parents=True, exist_ok=True)
    assets_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(config, "STORAGE_DIR", storage_dir)
    monkeypatch.setattr(main, "JOBS_DIR", jobs_dir)
    monkeypatch.setattr(main, "ASSETS_DIR", assets_dir)
    main.reset_job_queue()
    try:
        yield TestClient(main.app)
    finally:
        main.shutdown_worker(wait=True, timeout=5.0, cancel_queued=True)
        main.reset_job_queue()


def test_legacy_request_defaults_are_preserved():
    request = GenerateRequest(script="A sufficiently long legacy script.")
    assert request.generate_english is True
    assert request.generate_telugu is True
    assert request.use_ai_images is False
    assert request.max_scenes == 6
    assert request.target_duration_seconds == 60
    assert request.aspect_ratio == "9:16"


def test_api_contract_and_job_not_found(client, monkeypatch):
    enqueued_calls: list[tuple[str, str]] = []

    def fake_executor(job_id: str, request: GenerateRequest):
        enqueued_calls.append((job_id, request.script))
        with main._jobs_lock:
            if job_id in main._jobs:
                main._jobs[job_id].update(status="completed", message="Mock completed")

    monkeypatch.setattr(main, "_process_job", fake_executor)
    response = client.post("/generate", json={"script": "A sufficiently long script."})
    assert response.status_code == 200
    body = response.json()
    assert set(body) >= {"job_id", "status", "message", "outputs"}
    assert body["status"] == "queued"
    assert client.get(f"/jobs/{body['job_id']}").status_code == 200
    assert client.get("/jobs/not-a-job").status_code == 404
    main._job_queue.join()
    assert len(enqueued_calls) == 1
    assert client.get(f"/jobs/{body['job_id']}").json()["status"] == "completed"


def test_api_rejects_short_script(client):
    assert client.post("/generate", json={"script": "short"}).status_code == 422


def test_fallback_plan_splits_sentences_and_does_not_fake_telugu(monkeypatch):
    monkeypatch.setattr(script_analyzer.requests, "post", Mock(side_effect=OSError("offline")))
    scenes = script_analyzer.analyze_script(
        "First event. Second event!", max_scenes=2, require_telugu=False
    )
    assert len(scenes) == 2
    assert scenes[0]["narration_en"] == "First event."
    assert all(scene["narration_te"] == "" for scene in scenes)


def test_missing_telugu_translation_is_explicit_failure(monkeypatch):
    response = Mock()
    response.raise_for_status.return_value = None
    response.json.return_value = {"response": '{"scenes":[{"narration_en":"Hello","narration_te":""}]}' }
    monkeypatch.setattr(script_analyzer.requests, "post", Mock(return_value=response))
    with pytest.raises(script_analyzer.ScenePlanningWarning, match="Telugu translation is unavailable"):
        script_analyzer.analyze_script("A sufficiently long script.", max_scenes=1)


def test_job_failure_reports_translation_warning(client, monkeypatch):
    monkeypatch.setattr(main, "analyze_script", Mock(side_effect=script_analyzer.ScenePlanningWarning("Telugu translation is unavailable")))
    request = GenerateRequest(script="A sufficiently long script.")
    main._jobs["translation-warning-test"] = {
        "job_id": "translation-warning-test", "status": "queued", "outputs": {},
    }
    main._process_job("translation-warning-test", request)
    job = client.get("/jobs/translation-warning-test").json()
    assert job["status"] == "failed"
    assert "Telugu translation is unavailable" in job["error"]
    assert job["warnings"]


def test_successful_job_keeps_legacy_output_fields_and_adds_duration(client, monkeypatch, tmp_path):
    main._jobs["completed-test"] = {
        "job_id": "completed-test", "status": "queued", "outputs": {},
    }
    monkeypatch.setattr(main, "analyze_script", lambda script, max_scenes: [{
        "narration_en": "English", "narration_te": "తెలుగు", "headline": "Headline",
        "visual_prompt": "Prompt",
    }])
    monkeypatch.setattr(main, "generate_visual", lambda scene, path: path)
    monkeypatch.setattr(main, "generate_voice", lambda text, language, path: path)
    monkeypatch.setattr(main, "render_video", lambda scenes, audio, images, output: 61.25)
    monkeypatch.setattr(main, "JOBS_DIR", tmp_path / "jobs")
    monkeypatch.setattr(main, "ASSETS_DIR", tmp_path / "assets")
    request = GenerateRequest(script="A sufficiently long script.")
    main._process_job("completed-test", request)
    job = client.get("/jobs/completed-test").json()
    assert job["status"] == "completed"
    assert job["outputs"]["english"] == "english.mp4"
    assert job["output_details"]["english"]["duration_seconds"] == 61.25
    assert job["output_details"]["english"]["download_url"] == "/jobs/completed-test/download/english.mp4"


def test_download_is_job_scoped_and_legacy_collision_is_reported(client, tmp_path, monkeypatch):
    jobs_dir = tmp_path / "jobs"
    first = jobs_dir / "job-one"
    second = jobs_dir / "job-two"
    first.mkdir(parents=True)
    second.mkdir(parents=True)
    first_mp4 = first / "english.mp4"
    second_mp4 = second / "english.mp4"
    first_mp4.write_bytes(b"first")
    second_mp4.write_bytes(b"second")
    monkeypatch.setattr(main, "JOBS_DIR", jobs_dir)
    monkeypatch.setitem(
        main._jobs,
        "job-one",
        {
            "job_id": "job-one",
            "status": "completed",
            "outputs": {"english": {"path": str(first_mp4), "filename": "english.mp4"}},
        },
    )
    monkeypatch.setitem(
        main._jobs,
        "job-two",
        {
            "job_id": "job-two",
            "status": "completed",
            "outputs": {"english": {"path": str(second_mp4), "filename": "english.mp4"}},
        },
    )

    assert client.get("/jobs/job-two/download/english.mp4").content == b"second"
    assert client.get("/download/english.mp4").status_code == 409
    with pytest.raises(HTTPException) as invalid_job:
        main._find_download("english.mp4", "..")
    assert invalid_job.value.status_code == 400
    with pytest.raises(HTTPException) as invalid_filename:
        main._find_download("../english.mp4", "job-two")
    assert invalid_filename.value.status_code == 400


def test_renderer_validates_inputs_and_reports_actual_output_duration(monkeypatch, tmp_path):
    audio = tmp_path / "voice.mp3"
    image = tmp_path / "scene.jpg"
    output = tmp_path / "result.mp4"
    audio.touch()
    image.touch()
    calls = []

    def fake_run(command):
        calls.append(command)
        target = Path(command[-1])
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"mp4")
        return ""

    monkeypatch.setattr(renderer, "_run", fake_run)
    monkeypatch.setattr(renderer, "media_duration", lambda path: 3.75 if path == audio else 12.5)
    duration = renderer.render_video([{}], [audio], [image], output)
    assert duration == 12.5
    final_target = Path(calls[-1][-1])
    assert final_target.parent == output.parent
    assert final_target.name.startswith("result.")
    assert final_target.name.endswith(".part.mp4")
    assert output.is_file()
    assert not list(tmp_path.glob("*.part.mp4"))

    with pytest.raises(ValueError, match="matching non-zero lengths"):
        renderer.render_video([], [], [], tmp_path / "empty.mp4")


def test_ffprobe_duration_parser(monkeypatch, tmp_path):
    monkeypatch.setattr(renderer, "_run", lambda command: "61.234\n")
    assert renderer.media_duration(Path("video.mp4")) == pytest.approx(61.234)


def test_running_job_cannot_download_partial_output(client, tmp_path, monkeypatch):
    jobs_dir = tmp_path / "jobs"
    monkeypatch.setattr(main, "_jobs", {})
    monkeypatch.setattr(main, "JOBS_DIR", jobs_dir)
    monkeypatch.setattr(main, "ASSETS_DIR", tmp_path / "assets")

    started = Event()
    release = Event()

    def paused_process_job(jid: str, request: GenerateRequest):
        with main._jobs_lock:
            main._jobs[jid]["status"] = "processing"
        started.set()
        release.wait(timeout=5.0)

    monkeypatch.setattr(main, "_process_job", paused_process_job)
    resp = client.post("/generate", json={"script": "A sufficiently long script for running test."})
    assert resp.status_code == 200
    running_jid = resp.json()["job_id"]
    assert started.wait(timeout=3.0)

    running_dir = jobs_dir / running_jid
    running_dir.mkdir(parents=True, exist_ok=True)
    (running_dir / "english.part.mp4").write_bytes(b"PARTIAL_TEMP")
    (running_dir / "english.mp4").write_bytes(b"PARTIAL_FINAL")

    try:
        assert client.get(f"/jobs/{running_jid}/download/english.mp4").status_code == 409
        assert client.get("/download/english.mp4").status_code == 409
        assert client.get(f"/jobs/{running_jid}/download/english.part.mp4").status_code == 400
        assert client.get("/download/english.part.mp4").status_code == 400
    finally:
        release.set()
        main._job_queue.join()


def test_failed_job_cannot_download_incomplete_output(client, tmp_path, monkeypatch):
    monkeypatch.setattr(main, "_jobs", {})
    monkeypatch.setattr(main, "JOBS_DIR", tmp_path / "jobs")
    monkeypatch.setattr(main, "ASSETS_DIR", tmp_path / "assets")
    monkeypatch.setattr(
        main,
        "analyze_script",
        lambda *a, **kw: [
            {
                "scene_number": 1,
                "source_text_en": "Kindness starts early.",
                "narration_en": "Kindness starts early.",
                "narration_te": "దయ త్వరగా మొదలవుతుంది.",
                "visual_prompt": "Sunrise street",
                "headline": "Kindness Starts",
                "headline_te": "దయ ఆరంభం",
            }
        ],
    )
    monkeypatch.setattr(
        main,
        "generate_visual",
        lambda s, p: (p.parent.mkdir(parents=True, exist_ok=True), p.write_bytes(b"img"), p)[2],
    )
    monkeypatch.setattr(
        main,
        "generate_voice",
        lambda text, lang, p: (p.parent.mkdir(parents=True, exist_ok=True), p.write_bytes(b"aud"), p)[2],
    )

    def fail_on_telugu(scenes, audio, images, output_path, **kw):
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if output_path.name == "english.mp4":
            output_path.write_bytes(b"ENGLISH_ONLY_BEFORE_FAILURE")
            return 4.0
        # Simulate failed render leaving partial file behind on disk.
        output_path.write_bytes(b"INCOMPLETE_TELUGU")
        raise RuntimeError("Simulated Telugu render failure")

    monkeypatch.setattr(main, "render_video", fail_on_telugu)

    job_id = "failed-render-job"
    monkeypatch.setitem(
        main._jobs,
        job_id,
        {
            "job_id": job_id,
            "status": "queued",
            "message": "queued",
            "outputs": {},
            "warnings": [],
            "error": None,
        },
    )
    main._process_job(job_id, GenerateRequest(script="Kindness starts early."))

    assert client.get(f"/jobs/{job_id}").json()["status"] == "failed"
    assert not (tmp_path / "jobs" / job_id / "job_result.json").exists()
    assert client.get(f"/jobs/{job_id}/download/english.mp4").status_code == 409
    assert client.get(f"/jobs/{job_id}/download/telugu.mp4").status_code == 409
    assert client.get("/download/english.mp4").status_code == 404
    assert client.get("/download/telugu.mp4").status_code == 404


def test_completed_job_can_download_validated_output(client, tmp_path, monkeypatch):
    monkeypatch.setattr(main, "_jobs", {})
    monkeypatch.setattr(main, "JOBS_DIR", tmp_path / "jobs")
    monkeypatch.setattr(main, "ASSETS_DIR", tmp_path / "assets")
    monkeypatch.setattr(
        main,
        "analyze_script",
        lambda *a, **kw: [
            {
                "scene_number": 1,
                "source_text_en": "Kindness starts early.",
                "narration_en": "Kindness starts early.",
                "narration_te": "దయ త్వరగా మొదలవుతుంది.",
                "visual_prompt": "Sunrise street",
                "headline": "Kindness Starts",
                "headline_te": "దయ ఆరంభం",
            }
        ],
    )
    monkeypatch.setattr(
        main,
        "generate_visual",
        lambda s, p: (p.parent.mkdir(parents=True, exist_ok=True), p.write_bytes(b"img"), p)[2],
    )
    monkeypatch.setattr(
        main,
        "generate_voice",
        lambda text, lang, p: (p.parent.mkdir(parents=True, exist_ok=True), p.write_bytes(b"aud"), p)[2],
    )

    def fake_ffmpeg_run(cmd):
        target = Path(cmd[-1])
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = b"VALIDATED_EN_MP4" if "english" in target.name else (b"VALIDATED_TE_MP4" if "telugu" in target.name else b"SEG")
        target.write_bytes(payload)
        return ""

    monkeypatch.setattr(renderer, "_run", fake_ffmpeg_run)
    monkeypatch.setattr(renderer, "media_duration", lambda path: 4.5)

    job_id = "completed-validated-job"
    monkeypatch.setitem(
        main._jobs,
        job_id,
        {
            "job_id": job_id,
            "status": "queued",
            "message": "queued",
            "outputs": {},
            "warnings": [],
            "error": None,
        },
    )
    main._process_job(job_id, GenerateRequest(script="Kindness starts early."))

    assert client.get(f"/jobs/{job_id}").json()["status"] == "completed"
    dl_en = client.get(f"/jobs/{job_id}/download/english.mp4")
    dl_te = client.get(f"/jobs/{job_id}/download/telugu.mp4")
    assert dl_en.status_code == 200 and dl_en.content == b"VALIDATED_EN_MP4"
    assert dl_te.status_code == 200 and dl_te.content == b"VALIDATED_TE_MP4"
    assert client.get("/download/english.mp4").content == b"VALIDATED_EN_MP4"
    assert client.get("/download/telugu.mp4").content == b"VALIDATED_TE_MP4"
    assert not list((tmp_path / "jobs" / job_id).glob("*.part.mp4"))


def test_failed_render_or_ffprobe_validation_leaves_no_temp_file(tmp_path, monkeypatch):
    audio = tmp_path / "voice.mp3"
    image = tmp_path / "scene.jpg"
    output = tmp_path / "english.mp4"
    audio.touch()
    image.touch()

    # 1) FFmpeg fails mid-composite after creating partial temp output.
    def fake_run_fail_final(cmd):
        target = Path(cmd[-1])
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"PARTIAL_BYTES")
        if target.name.endswith(".part.mp4"):
            raise RuntimeError("ffmpeg exited with code 1")
        return ""

    monkeypatch.setattr(renderer, "_run", fake_run_fail_final)
    monkeypatch.setattr(renderer, "media_duration", lambda path: 3.0 if path == audio else 5.0)
    with pytest.raises(RuntimeError, match="ffmpeg exited with code 1"):
        renderer.render_video([{}], [audio], [image], output)
    assert not output.exists()
    assert not list(tmp_path.glob("*.part.mp4"))

    # 2) FFmpeg exits 0, but FFprobe fails on temp output.
    def fake_run_ok(cmd):
        target = Path(cmd[-1])
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"CORRUPT_MP4")
        return ""

    def fake_probe_fail(path):
        if path == audio:
            return 3.0
        raise RuntimeError("ffprobe failed on corrupt output")

    monkeypatch.setattr(renderer, "_run", fake_run_ok)
    monkeypatch.setattr(renderer, "media_duration", fake_probe_fail)
    with pytest.raises(RuntimeError, match="ffprobe failed"):
        renderer.render_video([{}], [audio], [image], output)
    assert not output.exists()
    assert not list(tmp_path.glob("*.part.mp4"))

    # 3) FFprobe reports zero duration -> rejected and temp file removed.
    monkeypatch.setattr(renderer, "media_duration", lambda path: 3.0 if path == audio else 0.0)
    with pytest.raises(RuntimeError, match="invalid duration"):
        renderer.render_video([{}], [audio], [image], output)
    assert not output.exists()
    assert not list(tmp_path.glob("*.part.mp4"))


def test_failed_replacement_preserves_existing_valid_final_video(tmp_path, monkeypatch):
    audio = tmp_path / "voice.mp3"
    image = tmp_path / "scene.jpg"
    output = tmp_path / "english.mp4"
    audio.touch()
    image.touch()
    output.write_bytes(b"EXISTING_VALID_MP4")

    def fake_run_writes_candidate(cmd):
        target = Path(cmd[-1])
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"NEW_CANDIDATE_MP4")
        return ""

    monkeypatch.setattr(renderer, "_run", fake_run_writes_candidate)
    monkeypatch.setattr(renderer, "media_duration", lambda path: 3.0 if path == audio else 6.0)
    monkeypatch.setattr(
        renderer.os,
        "replace",
        Mock(side_effect=OSError("Simulated replace failure")),
    )

    with pytest.raises(OSError, match="Simulated replace failure"):
        renderer.render_video([{}], [audio], [image], output)

    assert output.read_bytes() == b"EXISTING_VALID_MP4"
    assert not list(tmp_path.glob("*.part.mp4"))


def test_legacy_download_rejects_completed_match_when_incomplete_job_has_same_filename(client, tmp_path, monkeypatch):
    monkeypatch.setattr(main, "_jobs", {})
    jobs_dir = tmp_path / "jobs"
    completed_dir = jobs_dir / "job-completed-a"
    incomplete_dir = jobs_dir / "job-incomplete-b"
    completed_dir.mkdir(parents=True)
    incomplete_dir.mkdir(parents=True)

    completed_mp4 = completed_dir / "english.mp4"
    incomplete_mp4 = incomplete_dir / "english.mp4"
    completed_mp4.write_bytes(b"COMPLETED_A_BYTES")
    incomplete_mp4.write_bytes(b"INCOMPLETE_B_BYTES")
    monkeypatch.setattr(main, "JOBS_DIR", jobs_dir)

    monkeypatch.setitem(
        main._jobs,
        "job-completed-a",
        {
            "job_id": "job-completed-a",
            "status": "completed",
            "outputs": {"english": {"path": str(completed_mp4), "filename": "english.mp4"}},
        },
    )
    monkeypatch.setitem(
        main._jobs,
        "job-incomplete-b",
        {
            "job_id": "job-incomplete-b",
            "status": "processing",
            "outputs": {},
        },
    )

    # Processing job with same filename on disk must force legacy /download/english.mp4 to 409.
    assert client.get("/download/english.mp4").status_code == 409
    # Job-scoped download for the completed job remains unaffected.
    assert client.get("/jobs/job-completed-a/download/english.mp4").content == b"COMPLETED_A_BYTES"

    # Repeat with Job B marked failed -> unregistered leftover output does not block Job A's completed match.
    main._jobs["job-incomplete-b"]["status"] = "failed"
    dl_after_failed = client.get("/download/english.mp4")
    assert dl_after_failed.status_code == 200
    assert dl_after_failed.content == b"COMPLETED_A_BYTES"

    # Once Job B is removed (or has no file / is completed without collision), sole completed job returns 200.
    incomplete_mp4.unlink()
    dl_ok = client.get("/download/english.mp4")
    assert dl_ok.status_code == 200
    assert dl_ok.content == b"COMPLETED_A_BYTES"

    # Multiple completed jobs with the same filename still return 409.
    incomplete_mp4.write_bytes(b"COMPLETED_B_BYTES")
    main._jobs["job-incomplete-b"]["status"] = "completed"
    main._jobs["job-incomplete-b"]["outputs"] = {"english": {"path": str(incomplete_mp4), "filename": "english.mp4"}}
    assert client.get("/download/english.mp4").status_code == 409


def _run_mocked_completed_job(monkeypatch, tmp_path: Path, job_id: str, en_bytes: bytes = b"RESTART_EN", te_bytes: bytes = b"RESTART_TE") -> Path:
    monkeypatch.setattr(main, "JOBS_DIR", tmp_path / "jobs")
    monkeypatch.setattr(main, "ASSETS_DIR", tmp_path / "assets")
    monkeypatch.setattr(
        main,
        "analyze_script",
        lambda *a, **kw: [
            {
                "scene_number": 1,
                "source_text_en": "Kindness starts early.",
                "narration_en": "Kindness starts early.",
                "narration_te": "దయ త్వరగా మొదలవుతుంది.",
                "visual_prompt": "Sunrise street",
                "headline": "Kindness Starts",
                "headline_te": "దయ ఆరంభం",
            }
        ],
    )
    monkeypatch.setattr(
        main,
        "generate_visual",
        lambda s, p: (p.parent.mkdir(parents=True, exist_ok=True), p.write_bytes(b"img"), p)[2],
    )
    monkeypatch.setattr(
        main,
        "generate_voice",
        lambda text, lang, p: (p.parent.mkdir(parents=True, exist_ok=True), p.write_bytes(b"aud"), p)[2],
    )

    def fake_ffmpeg_run(cmd):
        target = Path(cmd[-1])
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = en_bytes if "english" in target.name else (te_bytes if "telugu" in target.name else b"SEG")
        target.write_bytes(payload)
        return ""

    monkeypatch.setattr(renderer, "_run", fake_ffmpeg_run)
    monkeypatch.setattr(renderer, "media_duration", lambda path: 4.5)

    monkeypatch.setitem(
        main._jobs,
        job_id,
        {
            "job_id": job_id,
            "status": "queued",
            "message": "queued",
            "outputs": {},
            "warnings": [],
            "error": None,
        },
    )
    main._process_job(job_id, GenerateRequest(script="Kindness starts early."))
    return tmp_path / "jobs" / job_id


def test_completed_job_download_survives_backend_restart(client, tmp_path, monkeypatch):
    monkeypatch.setattr(main, "_jobs", {})
    job_id = "restart-survive-job"
    job_dir = _run_mocked_completed_job(monkeypatch, tmp_path, job_id)
    result_file = job_dir / "job_result.json"
    assert result_file.is_file()
    assert not list(job_dir.glob("job_result.json.*.tmp"))

    persisted = json.loads(result_file.read_text(encoding="utf-8"))
    assert persisted["schema_version"] == "1.0"
    assert persisted["job_id"] == job_id
    assert persisted["status"] == "completed"
    assert persisted["outputs"]["english"]["filename"] == "english.mp4"
    assert persisted["outputs"]["english"]["relative_path"] == "english.mp4"
    assert persisted["outputs"]["english"]["duration_seconds"] == 4.5

    # Simulate backend restart by clearing in-memory _jobs.
    with main._jobs_lock:
        main._jobs.clear()

    dl_scoped_en = client.get(f"/jobs/{job_id}/download/english.mp4")
    dl_scoped_te = client.get(f"/jobs/{job_id}/download/telugu.mp4")
    dl_legacy_en = client.get("/download/english.mp4")
    dl_legacy_te = client.get("/download/telugu.mp4")
    assert dl_scoped_en.status_code == 200 and dl_scoped_en.content == b"RESTART_EN"
    assert dl_scoped_te.status_code == 200 and dl_scoped_te.content == b"RESTART_TE"
    assert dl_legacy_en.status_code == 200 and dl_legacy_en.content == b"RESTART_EN"
    assert dl_legacy_te.status_code == 200 and dl_legacy_te.content == b"RESTART_TE"


def test_restart_download_rejects_missing_or_corrupt_job_metadata(client, tmp_path, monkeypatch):
    monkeypatch.setattr(main, "_jobs", {})
    job_id = "restart-corrupt-meta-job"
    job_dir = _run_mocked_completed_job(monkeypatch, tmp_path, job_id)
    result_file = job_dir / "job_result.json"

    with main._jobs_lock:
        main._jobs.clear()

    # 1) Corrupt JSON -> rejected (404) on both job-scoped and legacy endpoints.
    result_file.write_text("{not valid json", encoding="utf-8")
    assert client.get(f"/jobs/{job_id}/download/english.mp4").status_code == 404
    assert client.get("/download/english.mp4").status_code == 404

    # 2) Mismatched job_id -> rejected.
    result_file.write_text(
        json.dumps({
            "schema_version": "1.0",
            "job_id": "other-job-id",
            "status": "completed",
            "outputs": {"english": {"filename": "english.mp4", "relative_path": "english.mp4", "duration_seconds": 4.5}},
        }),
        encoding="utf-8",
    )
    assert client.get(f"/jobs/{job_id}/download/english.mp4").status_code == 404
    assert client.get("/download/english.mp4").status_code == 404

    # 3) Path traversal in relative_path -> rejected.
    result_file.write_text(
        json.dumps({
            "schema_version": "1.0",
            "job_id": job_id,
            "status": "completed",
            "outputs": {"english": {"filename": "english.mp4", "relative_path": "../english.mp4", "duration_seconds": 4.5}},
        }),
        encoding="utf-8",
    )
    assert client.get(f"/jobs/{job_id}/download/english.mp4").status_code == 404
    assert client.get("/download/english.mp4").status_code == 404

    # 4) Missing job_result.json -> rejected.
    result_file.unlink()
    assert client.get(f"/jobs/{job_id}/download/english.mp4").status_code == 404
    assert client.get("/download/english.mp4").status_code == 404


def test_restart_download_rejects_unregistered_file(client, tmp_path, monkeypatch):
    monkeypatch.setattr(main, "_jobs", {})
    job_id = "restart-unregistered-job"
    job_dir = _run_mocked_completed_job(monkeypatch, tmp_path, job_id)
    (job_dir / "arbitrary.mp4").write_bytes(b"UNREGISTERED_MP4")

    with main._jobs_lock:
        main._jobs.clear()

    assert client.get(f"/jobs/{job_id}/download/arbitrary.mp4").status_code == 404
    assert client.get("/download/arbitrary.mp4").status_code == 404
    # Registered file remains downloadable.
    assert client.get(f"/jobs/{job_id}/download/english.mp4").status_code == 200


def test_failed_job_does_not_block_completed_legacy_download(client, tmp_path, monkeypatch):
    monkeypatch.setattr(main, "_jobs", {})
    jobs_dir = tmp_path / "jobs"
    completed_dir = jobs_dir / "completed-job"
    failed_dir = jobs_dir / "failed-job"
    completed_dir.mkdir(parents=True)
    failed_dir.mkdir(parents=True)

    completed_mp4 = completed_dir / "english.mp4"
    failed_mp4 = failed_dir / "english.mp4"
    completed_mp4.write_bytes(b"VALID_COMPLETED_BYTES")
    failed_mp4.write_bytes(b"STALE_FAILED_LEFTOVER")
    monkeypatch.setattr(main, "JOBS_DIR", jobs_dir)

    monkeypatch.setitem(
        main._jobs,
        "completed-job",
        {
            "job_id": "completed-job",
            "status": "completed",
            "outputs": {"english": {"path": str(completed_mp4), "filename": "english.mp4"}},
        },
    )
    monkeypatch.setitem(
        main._jobs,
        "failed-job",
        {
            "job_id": "failed-job",
            "status": "failed",
            "outputs": {},
        },
    )

    dl = client.get("/download/english.mp4")
    assert dl.status_code == 200
    assert dl.content == b"VALID_COMPLETED_BYTES"
    assert client.get("/jobs/failed-job/download/english.mp4").status_code == 409


def test_processing_job_still_blocks_ambiguous_legacy_download(client, tmp_path, monkeypatch):
    monkeypatch.setattr(main, "_jobs", {})
    jobs_dir = tmp_path / "jobs"
    completed_dir = jobs_dir / "completed-job"
    processing_dir = jobs_dir / "processing-job"
    completed_dir.mkdir(parents=True)
    processing_dir.mkdir(parents=True)

    completed_mp4 = completed_dir / "english.mp4"
    processing_mp4 = processing_dir / "english.mp4"
    completed_mp4.write_bytes(b"VALID_COMPLETED_BYTES")
    processing_mp4.write_bytes(b"ACTIVE_PARTIAL_BYTES")
    monkeypatch.setattr(main, "JOBS_DIR", jobs_dir)

    monkeypatch.setitem(
        main._jobs,
        "completed-job",
        {
            "job_id": "completed-job",
            "status": "completed",
            "outputs": {"english": {"path": str(completed_mp4), "filename": "english.mp4"}},
        },
    )
    monkeypatch.setitem(
        main._jobs,
        "processing-job",
        {
            "job_id": "processing-job",
            "status": "processing",
            "outputs": {},
        },
    )

    assert client.get("/download/english.mp4").status_code == 409
    assert client.get("/jobs/processing-job/download/english.mp4").status_code == 409
    assert client.get("/jobs/completed-job/download/english.mp4").status_code == 200


def test_find_download_returns_404_when_file_disappears_during_stat(client, tmp_path, monkeypatch):
    monkeypatch.setattr(main, "_jobs", {})
    job_id = "race-disappear-job"
    job_dir = _run_mocked_completed_job(monkeypatch, tmp_path, job_id)
    target_mp4 = (job_dir / "english.mp4").resolve()

    orig_stat = Path.stat

    def vanishing_stat(self, *args, **kwargs):
        if os.path.realpath(self) == str(target_mp4):
            raise FileNotFoundError(2, "No such file or directory", str(self))
        return orig_stat(self, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", vanishing_stat)

    # In-memory completed job: job-scoped and legacy endpoints must return 404, never 500.
    assert client.get(f"/jobs/{job_id}/download/english.mp4").status_code == 404
    assert client.get("/download/english.mp4").status_code == 404

    # Real missing file after unlinking returns 404 without mocking stat.
    # Persisted completed job after restart: generic OSError fails closed with 503 on legacy
    # scans (to avoid masking ambiguity), while job-scoped lookup remains 404 (never 500).
    with main._jobs_lock:
        main._jobs.clear()

    def oserror_stat(self, *args, **kwargs):
        if os.path.realpath(self) == str(target_mp4):
            raise OSError("Simulated filesystem race")
        return orig_stat(self, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", oserror_stat)
    assert client.get(f"/jobs/{job_id}/download/english.mp4").status_code == 404
    assert client.get("/download/english.mp4").status_code == 503

    monkeypatch.setattr(Path, "stat", orig_stat)
    target_mp4.unlink()
    assert client.get(f"/jobs/{job_id}/download/english.mp4").status_code == 404
    assert client.get("/download/english.mp4").status_code == 404


def test_bad_metadata_does_not_hide_valid_download(client, monkeypatch, tmp_path):
    monkeypatch.setattr(main, "_jobs", {})
    good_dir = _run_mocked_completed_job(monkeypatch, tmp_path, "good-job")
    bad_dir = main.JOBS_DIR / "bad-job"
    bad_dir.mkdir()
    with main._jobs_lock:
        main._jobs.clear()
    metadata = bad_dir / main.JOB_RESULT_FILENAME
    record = json.loads((good_dir / main.JOB_RESULT_FILENAME).read_text(encoding="utf-8"))
    record["job_id"] = "bad-job"
    padded = json.dumps(record).encode().ljust(main.MAX_JOB_RESULT_BYTES, b" ")
    metadata.write_bytes(padded)
    assert main._load_verified_job_result(bad_dir, "bad-job") is not None
    metadata.write_bytes(padded + b" ")
    assert main._load_verified_job_result(bad_dir, "bad-job") is None
    assert client.get("/jobs/bad-job/download/english.mp4").status_code == 404
    assert client.get("/download/english.mp4").content == b"RESTART_EN"

    original_loads = json.loads

    def limited_parser(payload, *args, **kwargs):
        if payload == "parser-limit":
            raise RecursionError()
        return original_loads(payload, *args, **kwargs)

    metadata.write_text("parser-limit", encoding="utf-8")
    monkeypatch.setattr(json, "loads", limited_parser)
    assert client.get("/jobs/bad-job/download/english.mp4").status_code == 404
    assert client.get("/download/english.mp4").content == b"RESTART_EN"


def test_render_command_timeout(monkeypatch):
    monkeypatch.setattr(renderer, "RENDER_COMMAND_TIMEOUT_SECONDS", 0.2)
    with pytest.raises(RuntimeError, match="timed out"):
        renderer._run([sys.executable, "-c", "import time; time.sleep(60)"])


def test_shutdown_cancels_running_render(client, monkeypatch, tmp_path):
    marker = tmp_path / "started"

    def render(job_id, request):
        renderer._run([
            sys.executable, "-c",
            "import pathlib, sys, time; pathlib.Path(sys.argv[1]).touch(); time.sleep(60)",
            str(marker),
        ])

    monkeypatch.setattr(main, "_process_job", render)
    response = client.post("/generate", json={"script": "A sufficiently long render script."})
    job_id = response.json()["job_id"]
    deadline = time.monotonic() + 5
    while not marker.exists() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert marker.exists()
    main.shutdown_worker()
    assert main._worker_thread is None
    assert "cancelled" in main._jobs[job_id]["error"]


def test_restart_download_rejects_invalid_duration_metadata(client, tmp_path, monkeypatch):
    monkeypatch.setattr(main, "_jobs", {})
    job_id = "restart-invalid-dur-job"
    job_dir = _run_mocked_completed_job(monkeypatch, tmp_path, job_id)
    result_file = job_dir / "job_result.json"

    with main._jobs_lock:
        main._jobs.clear()

    def write_duration_json(raw_duration_fragment: str | None) -> None:
        if raw_duration_fragment is None:
            entry_json = '{"filename": "english.mp4", "relative_path": "english.mp4"}'
        else:
            entry_json = (
                '{"filename": "english.mp4", "relative_path": "english.mp4", '
                f'"duration_seconds": {raw_duration_fragment}' + "}"
            )
        result_file.write_text(
            '{"schema_version": "1.0", "job_id": "' + job_id + '", "status": "completed", '
            '"outputs": {"english": ' + entry_json + "}}",
            encoding="utf-8",
        )

    # Control: valid positive finite durations remain downloadable on both endpoints.
    for valid_fragment in ("4.5", "5"):
        write_duration_json(valid_fragment)
        dl_scoped = client.get(f"/jobs/{job_id}/download/english.mp4")
        dl_legacy = client.get("/download/english.mp4")
        assert dl_scoped.status_code == 200 and dl_scoped.content == b"RESTART_EN"
        assert dl_legacy.status_code == 200 and dl_legacy.content == b"RESTART_EN"

    invalid_fragments = [
        None,               # missing duration_seconds
        "null",             # null
        "true",             # boolean True
        "false",            # boolean False
        '"4.5"',            # string numeric
        '"bad"',            # string non-numeric
        "0",                # zero int
        "0.0",              # zero float
        "-1",               # negative int
        "-2.5",             # negative float
        "NaN",              # non-finite NaN
        "Infinity",         # positive infinity
        "-Infinity",        # negative infinity
        "1" + ("0" * 400),  # huge int causing OverflowError on float()
    ]
    for fragment in invalid_fragments:
        write_duration_json(fragment)
        assert main._load_verified_job_result(job_dir, job_id) is None
        assert client.get(f"/jobs/{job_id}/download/english.mp4").status_code == 404
        assert client.get("/download/english.mp4").status_code == 404


def test_write_job_result_rejects_invalid_output_duration(client, tmp_path, monkeypatch):
    job_dir = tmp_path / "jobs" / "bad-write-dur"
    job_dir.mkdir(parents=True)
    for bad_dur in (None, True, False, "4.5", 0, 0.0, -3.2, float("nan"), float("inf"), float("-inf"), 10**400):
        with pytest.raises(RuntimeError, match="Invalid output duration"):
            main._write_job_result_atomic(
                job_dir,
                "bad-write-dur",
                {"english": {"path": str(job_dir / "english.mp4"), "filename": "english.mp4", "duration_seconds": bad_dur}},
            )
        assert not (job_dir / "job_result.json").exists()
        assert not list(job_dir.glob("job_result.json.*.tmp"))

    # _process_job must mark job failed (not completed) if render_video returns non-positive duration.
    monkeypatch.setattr(main, "JOBS_DIR", tmp_path / "jobs")
    monkeypatch.setattr(main, "ASSETS_DIR", tmp_path / "assets")
    monkeypatch.setattr(
        main,
        "analyze_script",
        lambda *a, **kw: [{
            "scene_number": 1,
            "source_text_en": "Kindness starts early.",
            "narration_en": "Kindness starts early.",
            "narration_te": "దయ త్వరగా మొదలవుతుంది.",
            "visual_prompt": "Sunrise street",
            "headline": "Kindness Starts",
            "headline_te": "దయ ఆరంభం",
        }],
    )
    monkeypatch.setattr(main, "generate_visual", lambda s, p: (p.parent.mkdir(parents=True, exist_ok=True), p.write_bytes(b"img"), p)[2])
    monkeypatch.setattr(main, "generate_voice", lambda text, lang, p: (p.parent.mkdir(parents=True, exist_ok=True), p.write_bytes(b"aud"), p)[2])
    monkeypatch.setattr(main, "render_video", lambda *a, **kw: 0.0)

    monkeypatch.setattr(main, "_jobs", {})
    jid = "invalid-render-dur-job"
    monkeypatch.setitem(
        main._jobs,
        jid,
        {"job_id": jid, "status": "queued", "message": "queued", "outputs": {}, "warnings": [], "error": None},
    )
    main._process_job(jid, GenerateRequest(script="Kindness starts early."))
    assert client.get(f"/jobs/{jid}").json()["status"] == "failed"
    assert not (tmp_path / "jobs" / jid / "job_result.json").exists()


def test_write_job_result_rejects_empty_outputs_and_mismatched_filename(tmp_path):
    job_dir = tmp_path / "jobs" / "writer-consistency-job"
    job_dir.mkdir(parents=True)

    # 1) Empty outputs rejected without creating job_result.json or temp files.
    with pytest.raises(RuntimeError, match="empty outputs"):
        main._write_job_result_atomic(job_dir, "writer-consistency-job", {})
    assert not (job_dir / "job_result.json").exists()
    assert not list(job_dir.glob("job_result.json.*.tmp"))

    # 2) Filename differing from resolved output path basename rejected without creating files.
    with pytest.raises(RuntimeError, match="does not match resolved path basename"):
        main._write_job_result_atomic(
            job_dir,
            "writer-consistency-job",
            {
                "english": {
                    "path": str(job_dir / "other.mp4"),
                    "filename": "english.mp4",
                    "duration_seconds": 4.5,
                }
            },
        )
    assert not (job_dir / "job_result.json").exists()
    assert not list(job_dir.glob("job_result.json.*.tmp"))

    # 3) Valid output registry still persists cleanly and passes _load_verified_job_result().
    result_path = main._write_job_result_atomic(
        job_dir,
        "writer-consistency-job",
        {
            "english": {
                "path": str(job_dir / "english.mp4"),
                "filename": "english.mp4",
                "duration_seconds": 4.5,
            }
        },
    )
    assert result_path.is_file()
    assert not list(job_dir.glob("job_result.json.*.tmp"))
    loaded = main._load_verified_job_result(job_dir, "writer-consistency-job")
    assert loaded is not None
    assert loaded["outputs"]["english"]["filename"] == "english.mp4"
    assert loaded["outputs"]["english"]["duration_seconds"] == 4.5


def test_legacy_download_fails_closed_on_filesystem_errors(client, tmp_path, monkeypatch):
    monkeypatch.setattr(main, "_jobs", {})
    jobs_dir = tmp_path / "jobs"
    comp_dir = jobs_dir / "completed-fs-job"
    proc_dir = jobs_dir / "processing-fs-job"
    pers_dir = jobs_dir / "persisted-fs-job"
    comp_dir.mkdir(parents=True)
    proc_dir.mkdir(parents=True)
    pers_dir.mkdir(parents=True)

    comp_mp4 = comp_dir / "english.mp4"
    proc_mp4 = proc_dir / "english.mp4"
    pers_mp4 = pers_dir / "english.mp4"
    comp_mp4.write_bytes(b"COMP_BYTES")
    proc_mp4.write_bytes(b"PROC_BYTES")
    pers_mp4.write_bytes(b"PERS_BYTES")
    main._write_job_result_atomic(
        pers_dir,
        "persisted-fs-job",
        {"english": {"path": str(pers_mp4), "filename": "english.mp4", "duration_seconds": 4.0}},
    )
    monkeypatch.setattr(main, "JOBS_DIR", jobs_dir)

    # 1) OSError during candidate stat() on an active processing job -> 503.
    monkeypatch.setitem(
        main._jobs,
        "processing-fs-job",
        {"job_id": "processing-fs-job", "status": "processing", "outputs": {}},
    )
    orig_stat = Path.stat
    proc_mp4_resolved = proc_mp4.resolve()

    def fail_proc_stat(self, *args, **kwargs):
        if self == proc_mp4_resolved or self == proc_mp4:
            raise OSError("Simulated candidate stat error")
        return orig_stat(self, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", fail_proc_stat)
    assert client.get("/download/english.mp4").status_code == 503
    monkeypatch.setattr(Path, "stat", orig_stat)

    # 2) OSError during candidate resolve() on an active processing job -> 503.
    orig_resolve = Path.resolve

    def fail_proc_resolve(self, *args, **kwargs):
        if self == proc_mp4:
            raise OSError("Simulated candidate resolve error")
        return orig_resolve(self, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", fail_proc_resolve)
    assert client.get("/download/english.mp4").status_code == 503
    monkeypatch.setattr(Path, "resolve", orig_resolve)

    # Remove processing job so remaining checks exercise root/persisted scan.
    main._jobs.pop("processing-fs-job", None)
    monkeypatch.setitem(
        main._jobs,
        "completed-fs-job",
        {
            "job_id": "completed-fs-job",
            "status": "completed",
            "outputs": {"english": {"path": str(comp_mp4), "filename": "english.mp4"}},
        },
    )

    # 3) Legacy scan does not rely on root Path.glob at all.
    orig_glob = Path.glob

    def forbid_root_glob(self, pattern, *args, **kwargs):
        if self == jobs_dir:
            raise AssertionError("Path.glob should not be called during legacy scan")
        return orig_glob(self, pattern, *args, **kwargs)

    monkeypatch.setattr(Path, "glob", forbid_root_glob)
    assert client.get("/download/english.mp4").status_code == 409
    monkeypatch.setattr(Path, "glob", orig_glob)

    # 4) OSError during root directory iterdir enumeration -> 503.
    orig_iterdir = Path.iterdir

    def fail_root_iterdir(self, *args, **kwargs):
        if self == jobs_dir:
            raise OSError("Simulated root iterdir failure")
        return orig_iterdir(self, *args, **kwargs)

    monkeypatch.setattr(Path, "iterdir", fail_root_iterdir)
    assert client.get("/download/english.mp4").status_code == 503
    monkeypatch.setattr(Path, "iterdir", orig_iterdir)

    # 5) PermissionError / OSError during persisted job_dir.stat() inspection -> 503.
    def fail_persisted_stat(self, *args, **kwargs):
        if self == pers_dir:
            raise PermissionError("Simulated persisted directory stat failure")
        return orig_stat(self, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", fail_persisted_stat)
    assert client.get("/download/english.mp4").status_code == 503
    monkeypatch.setattr(Path, "stat", orig_stat)

    # 6) OSError during persisted candidate.resolve() -> 503.
    def fail_persisted_resolve(self, *args, **kwargs):
        if self.name == "english.mp4" and self.parent == pers_dir.resolve():
            raise OSError("Simulated persisted candidate resolve failure")
        return orig_resolve(self, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", fail_persisted_resolve)
    assert client.get("/download/english.mp4").status_code == 503


def test_overlapping_renders_use_unique_temp_files_without_interference(tmp_path, monkeypatch):
    from threading import current_thread

    audio = tmp_path / "voice.mp3"
    image = tmp_path / "scene.jpg"
    output = tmp_path / "english.mp4"
    audio.touch()
    image.touch()

    both_created = Barrier(2)
    first_failed = Event()
    temp_paths: dict[str, Path] = {}
    errors: dict[str, BaseException] = {}

    def concurrent_fake_run(cmd):
        target = Path(cmd[-1])
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.name.endswith(".part.mp4"):
            role = current_thread().name
            temp_paths[role] = target
            target.write_bytes(f"RENDER_{role}".encode("utf-8"))
            both_created.wait(timeout=3.0)
            if role == "first-render":
                raise RuntimeError("First render failed")
            assert first_failed.wait(timeout=3.0)
            # First invocation's failure cleanup must NOT have deleted second invocation's temp file.
            assert target.is_file()
        else:
            target.write_bytes(b"SEG")
        return ""

    monkeypatch.setattr(renderer, "_run", concurrent_fake_run)
    monkeypatch.setattr(renderer, "media_duration", lambda path: 3.0 if path == audio else 5.0)

    def run_first():
        try:
            renderer.render_video([{}], [audio], [image], output)
        except BaseException as exc:
            errors["first-render"] = exc
        finally:
            first_failed.set()

    def run_second():
        try:
            renderer.render_video([{}], [audio], [image], output)
        except BaseException as exc:
            errors["second-render"] = exc

    t1 = Thread(target=run_first, name="first-render")
    t2 = Thread(target=run_second, name="second-render")
    t1.start()
    t2.start()
    t1.join(timeout=5.0)
    t2.join(timeout=5.0)

    assert not t1.is_alive()
    assert not t2.is_alive()
    assert set(temp_paths) == {"first-render", "second-render"}
    assert temp_paths["first-render"] != temp_paths["second-render"]
    assert temp_paths["first-render"].name.endswith(".part.mp4")
    assert temp_paths["second-render"].name.endswith(".part.mp4")
    assert isinstance(errors.get("first-render"), RuntimeError)
    assert "First render failed" in str(errors["first-render"])
    assert "second-render" not in errors
    assert output.read_bytes() == b"RENDER_second-render"
    assert not list(tmp_path.glob("*.part.mp4"))


def test_job_scoped_download_enforces_job_dir_containment_on_symlink_resolution(client, tmp_path, monkeypatch):
    monkeypatch.setattr(main, "_jobs", {})
    jobs_dir = tmp_path / "jobs"
    job_a = jobs_dir / "job-a"
    job_b = jobs_dir / "job-b"
    job_a.mkdir(parents=True)
    job_b.mkdir(parents=True)
    outside_mp4 = tmp_path / "outside.mp4"
    outside_mp4.write_bytes(b"OUTSIDE_SECRET")
    job_a_mp4 = job_a / "english.mp4"
    job_b_mp4 = job_b / "english.mp4"
    job_a_mp4.write_bytes(b"JOB_A_VALID")
    job_b_mp4.write_bytes(b"JOB_B_SECRET")

    monkeypatch.setattr(main, "JOBS_DIR", jobs_dir)
    monkeypatch.setitem(
        main._jobs,
        "job-a",
        {
            "job_id": "job-a",
            "status": "completed",
            "outputs": {"english": {"path": str(job_a_mp4), "filename": "english.mp4"}},
        },
    )
    main._write_job_result_atomic(
        job_a,
        "job-a",
        {"english": {"path": str(job_a_mp4), "filename": "english.mp4", "duration_seconds": 4.5}},
    )

    # Normal registered file succeeds.
    assert client.get("/jobs/job-a/download/english.mp4").status_code == 200

    orig_resolve = Path.resolve
    job_a_resolved = orig_resolve(job_a)
    job_b_mp4_resolved = orig_resolve(job_b_mp4)
    outside_resolved = orig_resolve(outside_mp4)

    # 1) Cross-job symlink target (inside jobs_root, outside job-a) -> 400 (in-memory & persisted).
    def cross_job_resolve(self, *args, **kwargs):
        if self.name == "english.mp4" and orig_resolve(self.parent) == job_a_resolved:
            return job_b_mp4_resolved
        return orig_resolve(self, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", cross_job_resolve)
    assert client.get("/jobs/job-a/download/english.mp4").status_code == 400
    with monkeypatch.context() as mp:
        mp.setattr(main, "_jobs", {})
        assert client.get("/jobs/job-a/download/english.mp4").status_code == 400

    # 2) Outside jobs_root symlink target -> 400 (in-memory & persisted).
    def outside_resolve(self, *args, **kwargs):
        if self.name == "english.mp4" and orig_resolve(self.parent) == job_a_resolved:
            return outside_resolved
        return orig_resolve(self, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", outside_resolve)
    assert client.get("/jobs/job-a/download/english.mp4").status_code == 400
    with monkeypatch.context() as mp:
        mp.setattr(main, "_jobs", {})
        assert client.get("/jobs/job-a/download/english.mp4").status_code == 400

    # 3) Symlink resolution error (e.g., symlink loop ELOOP) -> 400 safely, never 500.
    def loop_resolve(self, *args, **kwargs):
        if self.name == "english.mp4" and orig_resolve(self.parent) == job_a_resolved:
            raise OSError("Too many levels of symbolic links")
        return orig_resolve(self, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", loop_resolve)
    assert client.get("/jobs/job-a/download/english.mp4").status_code == 400


def test_job_scoped_download_rejects_real_os_symlinks(client, tmp_path, monkeypatch):
    monkeypatch.setattr(main, "_jobs", {})
    jobs_dir = tmp_path / "jobs"
    job_a = jobs_dir / "real-symlink-a"
    job_b = jobs_dir / "real-symlink-b"
    job_a.mkdir(parents=True)
    job_b.mkdir(parents=True)
    job_b_mp4 = job_b / "english.mp4"
    job_b_mp4.write_bytes(b"JOB_B_REAL")
    outside_mp4 = tmp_path / "outside_real.mp4"
    outside_mp4.write_bytes(b"OUTSIDE_REAL")

    cross_link = job_a / "english.mp4"
    try:
        cross_link.symlink_to(job_b_mp4)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"OS does not allow unprivileged symlink creation: {exc}")

    monkeypatch.setattr(main, "JOBS_DIR", jobs_dir)
    monkeypatch.setitem(
        main._jobs,
        "real-symlink-a",
        {
            "job_id": "real-symlink-a",
            "status": "completed",
            "outputs": {"english": {"path": str(cross_link), "filename": "english.mp4"}},
        },
    )
    assert client.get("/jobs/real-symlink-a/download/english.mp4").status_code == 400

    cross_link.unlink()
    cross_link.symlink_to(outside_mp4)
    assert client.get("/jobs/real-symlink-a/download/english.mp4").status_code == 400


def test_writer_and_loader_reject_invalid_job_id_and_empty_labels(tmp_path):
    job_dir = tmp_path / "jobs" / "f05-valid-job"
    job_dir.mkdir(parents=True)
    valid_mp4 = job_dir / "english.mp4"
    valid_mp4.write_bytes(b"VALID")

    # 1) Invalid job_ids rejected by writer before any file or temp file is created.
    for bad_jid in ("", ".", "..", "a/b", "a\\b", None):
        with pytest.raises(RuntimeError, match="Invalid job ID"):
            main._write_job_result_atomic(
                job_dir,
                bad_jid,  # type: ignore[arg-type]
                {"english": {"path": str(valid_mp4), "filename": "english.mp4", "duration_seconds": 4.5}},
            )
        assert not (job_dir / "job_result.json").exists()
        assert not list(job_dir.glob("job_result.json.*.tmp"))

    # 2) Empty/whitespace output labels rejected by writer.
    for bad_label in ("", "   "):
        with pytest.raises(RuntimeError, match="Invalid output metadata"):
            main._write_job_result_atomic(
                job_dir,
                "f05-valid-job",
                {bad_label: {"path": str(valid_mp4), "filename": "english.mp4", "duration_seconds": 4.5}},
            )
        assert not (job_dir / "job_result.json").exists()

    # 3) Empty/whitespace output labels rejected by loader.
    result_file = job_dir / "job_result.json"
    for bad_label in ("", "   "):
        result_file.write_text(
            json.dumps({
                "schema_version": "1.0",
                "job_id": "f05-valid-job",
                "status": "completed",
                "outputs": {bad_label: {"filename": "english.mp4", "relative_path": "english.mp4", "duration_seconds": 4.5}},
            }),
            encoding="utf-8",
        )
        assert main._load_verified_job_result(job_dir, "f05-valid-job") is None

    # 4) Valid metadata still writes and reloads cleanly.
    result_file.unlink()
    written = main._write_job_result_atomic(
        job_dir,
        "f05-valid-job",
        {"english": {"path": str(valid_mp4), "filename": "english.mp4", "duration_seconds": 4.5}},
    )
    assert written.is_file()
    loaded = main._load_verified_job_result(job_dir, "f05-valid-job")
    assert loaded is not None
    assert loaded["job_id"] == "f05-valid-job"
    assert loaded["outputs"]["english"]["filename"] == "english.mp4"


def test_restart_simulation_does_not_leak_or_erase_other_test_jobs(client, tmp_path, monkeypatch):
    sentinel_key = "preexisting-other-test-job"
    monkeypatch.setitem(
        main._jobs,
        sentinel_key,
        {"job_id": sentinel_key, "status": "completed", "outputs": {}},
    )
    with monkeypatch.context() as mp:
        mp.setattr(main, "_jobs", {})
        job_dir = _run_mocked_completed_job(mp, tmp_path, "isolated-restart-job")
        assert (job_dir / "job_result.json").is_file()
        with main._jobs_lock:
            main._jobs.clear()
        assert client.get("/jobs/isolated-restart-job/download/english.mp4").status_code == 200
    # Original mapping is restored intact after teardown without leaking isolated-restart-job.
    assert sentinel_key in main._jobs
    assert "isolated-restart-job" not in main._jobs


def test_find_download_rejects_job_directory_symlink_alias_in_memory_and_persisted(
    client, tmp_path, monkeypatch
):
    jobs_dir = tmp_path / "jobs"
    job_b_dir = jobs_dir / "job-b"
    job_b_dir.mkdir(parents=True)
    english_b = job_b_dir / "english.mp4"
    english_b.write_bytes(b"JOB_B_MP4")

    # Crafted persisted metadata inside job-b claiming job_id="job-a" (as an alias target might hold).
    (job_b_dir / "job_result.json").write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "job_id": "job-a",
                "status": "completed",
                "outputs": {
                    "english": {
                        "filename": "english.mp4",
                        "relative_path": "english.mp4",
                        "duration_seconds": 3.5,
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(main, "JOBS_DIR", jobs_dir)
    monkeypatch.setattr(main, "_jobs", {})

    orig_resolve = Path.resolve
    jobs_root_real = orig_resolve(jobs_dir)
    job_b_real = orig_resolve(job_b_dir)

    def simulated_alias_resolve(self, strict=False):
        resolved = orig_resolve(self, strict=strict)
        try:
            rel = resolved.relative_to(jobs_root_real)
        except ValueError:
            return resolved
        parts = rel.parts
        if parts and parts[0] == "job-a":
            return job_b_real.joinpath(*parts[1:])
        return resolved

    monkeypatch.setattr(Path, "resolve", simulated_alias_resolve)

    # 1) Job-scoped in-memory with job-a directory resolving to job-b must fail closed with 400.
    monkeypatch.setitem(
        main._jobs,
        "job-a",
        {
            "job_id": "job-a",
            "status": "completed",
            "outputs": {
                "english": {
                    "path": str(english_b),
                    "filename": "english.mp4",
                    "duration_seconds": 3.5,
                }
            },
        },
    )
    assert client.get("/jobs/job-a/download/english.mp4").status_code == 400
    # Legacy in-memory must also skip the symlink-aliased job-a directory (returns 404, not 200).
    assert client.get("/download/english.mp4").status_code == 404

    # 2) Job-scoped persisted and legacy persisted (with job-a dir on disk resolving to job-b)
    # must reject the alias too.
    with main._jobs_lock:
        main._jobs.clear()
    (jobs_dir / "job-a").mkdir()
    assert client.get("/jobs/job-a/download/english.mp4").status_code == 400
    assert client.get("/download/english.mp4").status_code == 404

    # 3) Canonical non-symlinked directory still succeeds on both endpoints.
    main._write_job_result_atomic(
        job_b_dir,
        "job-b",
        {"english": {"path": str(english_b), "filename": "english.mp4", "duration_seconds": 3.5}},
    )
    assert client.get("/jobs/job-b/download/english.mp4").status_code == 200
    assert client.get("/download/english.mp4").status_code == 200


def test_real_os_job_directory_symlink_alias_rejected_when_supported(client, tmp_path, monkeypatch):
    jobs_dir = tmp_path / "jobs"
    job_b_dir = jobs_dir / "real-job-b"
    job_b_dir.mkdir(parents=True)
    english_b = job_b_dir / "english.mp4"
    english_b.write_bytes(b"REAL_JOB_B")
    (job_b_dir / "job_result.json").write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "job_id": "real-job-a",
                "status": "completed",
                "outputs": {
                    "english": {
                        "filename": "english.mp4",
                        "relative_path": "english.mp4",
                        "duration_seconds": 4.0,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    alias_dir = jobs_dir / "real-job-a"
    try:
        alias_dir.symlink_to(job_b_dir, target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"OS directory symlink creation requires elevated privileges: {exc}")

    monkeypatch.setattr(main, "JOBS_DIR", jobs_dir)
    monkeypatch.setattr(main, "_jobs", {})
    assert client.get("/jobs/real-job-a/download/english.mp4").status_code == 400
    assert client.get("/download/english.mp4").status_code == 404


def test_is_registered_job_output_handles_candidate_and_registered_oserror(
    client, tmp_path, monkeypatch
):
    jobs_dir = tmp_path / "jobs"
    job_a_dir = jobs_dir / "job-a"
    job_b_dir = jobs_dir / "job-b"
    job_a_dir.mkdir(parents=True)
    job_b_dir.mkdir(parents=True)
    english_a = job_a_dir / "english.mp4"
    english_b = job_b_dir / "english.mp4"
    english_a.write_bytes(b"VIDEO_A")
    english_b.write_bytes(b"VIDEO_B")

    valid_job = {
        "outputs": {
            "english": {
                "path": str(english_a),
                "filename": "english.mp4",
                "duration_seconds": 2.0,
            }
        }
    }
    assert main._is_registered_job_output(valid_job, "english.mp4", english_a) is True
    assert main._is_registered_job_output(valid_job, "other.mp4", job_a_dir / "other.mp4") is False

    # Simulated OSError on candidate.resolve() and on reg_path.resolve() must not leak unhandled OSError
    # unless raise_on_io_error=True is explicitly requested.
    orig_resolve = Path.resolve

    def fail_on_sentinel_resolve(self, strict=False):
        if self.name == "sentinel_oserror.mp4":
            raise PermissionError("simulated stat/resolve error")
        return orig_resolve(self, strict=strict)

    monkeypatch.setattr(Path, "resolve", fail_on_sentinel_resolve)
    sentinel_candidate = job_a_dir / "sentinel_oserror.mp4"
    assert main._is_registered_job_output(valid_job, "sentinel_oserror.mp4", sentinel_candidate) is False
    with pytest.raises(PermissionError):
        main._is_registered_job_output(
            valid_job,
            "sentinel_oserror.mp4",
            sentinel_candidate,
            raise_on_io_error=True,
        )

    sentinel_reg_job = {
        "outputs": {
            "english": {
                "path": str(job_a_dir / "sentinel_oserror.mp4"),
                "filename": "english.mp4",
                "duration_seconds": 2.0,
            }
        }
    }
    assert main._is_registered_job_output(sentinel_reg_job, "english.mp4", english_a) is False
    with pytest.raises(PermissionError):
        main._is_registered_job_output(
            sentinel_reg_job,
            "english.mp4",
            english_a,
            raise_on_io_error=True,
        )

    # Legacy download must fail closed with 503 (never serve a misleading 200) when another
    # completed job's registered output resolution raises OSError.
    monkeypatch.setattr(main, "JOBS_DIR", jobs_dir)
    monkeypatch.setattr(main, "_jobs", {})
    monkeypatch.setitem(
        main._jobs,
        "job-a",
        {
            "job_id": "job-a",
            "status": "completed",
            "outputs": {
                "english": {
                    "path": str(english_a),
                    "filename": "english.mp4",
                    "duration_seconds": 2.0,
                }
            },
        },
    )
    monkeypatch.setitem(
        main._jobs,
        "job-b",
        {
            "job_id": "job-b",
            "status": "completed",
            "outputs": {
                "english": {
                    "path": str(job_b_dir / "sentinel_oserror.mp4"),
                    "filename": "english.mp4",
                    "duration_seconds": 2.0,
                }
            },
        },
    )
    assert client.get("/download/english.mp4").status_code == 503
    # Job-scoped lookup for job-b returns 404 (not 500) when its registered output errors.
    assert client.get("/jobs/job-b/download/english.mp4").status_code == 404


def test_has_regular_file_and_is_nonempty_regular_file_real_filesystem_behavior(
    tmp_path, monkeypatch
):
    import errno

    missing = tmp_path / "missing.mp4"
    subdir = tmp_path / "subdir"
    subdir.mkdir()
    empty_file = tmp_path / "empty.mp4"
    empty_file.write_bytes(b"")
    valid_file = tmp_path / "valid.mp4"
    valid_file.write_bytes(b"VALID_BYTES")
    child_under_file = valid_file / "nested.mp4"

    # Real FileNotFoundError and NotADirectoryError return False even when raise_on_io_error=True.
    assert main._is_nonempty_regular_file(missing, raise_on_io_error=False) is False
    assert main._is_nonempty_regular_file(missing, raise_on_io_error=True) is False
    assert main._is_nonempty_regular_file(child_under_file, raise_on_io_error=True) is False
    assert main._has_regular_file(missing, require_nonempty=False, raise_on_io_error=True) is False
    assert (
        main._has_regular_file(child_under_file, require_nonempty=False, raise_on_io_error=True)
        is False
    )

    # Real directory and 0-byte vs non-empty regular files.
    assert main._is_nonempty_regular_file(subdir, raise_on_io_error=True) is False
    assert main._has_regular_file(subdir, require_nonempty=False, raise_on_io_error=True) is False
    assert main._is_nonempty_regular_file(empty_file, raise_on_io_error=True) is False
    assert (
        main._has_regular_file(empty_file, require_nonempty=False, raise_on_io_error=True) is True
    )
    assert main._is_nonempty_regular_file(valid_file, raise_on_io_error=True) is True

    # Unexpected OSErrors (PermissionError, EIO) propagate only when raise_on_io_error=True.
    orig_stat = Path.stat
    for err in (
        PermissionError(errno.EACCES, "Permission denied"),
        OSError(errno.EIO, "Input/output error"),
    ):
        def failing_stat(self, *args, _err=err, **kwargs):
            if self == valid_file:
                raise _err
            return orig_stat(self, *args, **kwargs)

        monkeypatch.setattr(Path, "stat", failing_stat)
        assert main._is_nonempty_regular_file(valid_file, raise_on_io_error=False) is False
        with pytest.raises(OSError):
            main._is_nonempty_regular_file(valid_file, raise_on_io_error=True)
        with pytest.raises(OSError):
            main._has_regular_file(valid_file, require_nonempty=False, raise_on_io_error=True)
        monkeypatch.setattr(Path, "stat", orig_stat)


def test_legacy_download_checks_active_jobs_directly_without_glob_and_fails_closed(
    client, tmp_path, monkeypatch
):
    jobs_dir = tmp_path / "jobs"
    comp_a_dir = jobs_dir / "comp-a"
    comp_a_dir.mkdir(parents=True)
    comp_a_mp4 = comp_a_dir / "english.mp4"
    comp_a_mp4.write_bytes(b"COMP_A_BYTES")

    monkeypatch.setattr(main, "JOBS_DIR", jobs_dir)
    monkeypatch.setattr(main, "_jobs", {})

    orig_glob = Path.glob

    def forbid_glob(self, pattern, *args, **kwargs):
        if self == jobs_dir:
            raise AssertionError("Legacy scan must not use JOBS_DIR.glob")
        return orig_glob(self, pattern, *args, **kwargs)

    monkeypatch.setattr(Path, "glob", forbid_glob)

    # 1) Unique completed legacy output succeeds (200), even with an active processing job whose
    # directory/candidate file does not exist yet (real FileNotFoundError -> skipped).
    monkeypatch.setitem(
        main._jobs,
        "comp-a",
        {
            "job_id": "comp-a",
            "status": "completed",
            "outputs": {"english": {"path": str(comp_a_mp4), "filename": "english.mp4"}},
        },
    )
    monkeypatch.setitem(
        main._jobs,
        "proc-job",
        {"job_id": "proc-job", "status": "processing", "outputs": {}},
    )
    resp = client.get("/download/english.mp4")
    assert resp.status_code == 200
    assert resp.content == b"COMP_A_BYTES"

    # Missing file inside existing processing dir still does not block completed download.
    proc_dir = jobs_dir / "proc-job"
    proc_dir.mkdir()
    assert client.get("/download/english.mp4").status_code == 200

    # 2) Active processing job with matching file (even 0-byte partial) blocks legacy download (409)
    # without calling Path.glob.
    proc_mp4 = proc_dir / "english.mp4"
    proc_mp4.write_bytes(b"")
    assert client.get("/download/english.mp4").status_code == 409

    # 3) Generic OSError during active candidate stat -> 503 (never 200 or 500).
    orig_stat = Path.stat
    proc_mp4_resolved = proc_mp4.resolve()

    def oserror_on_proc(self, *args, **kwargs):
        if self == proc_mp4_resolved:
            raise OSError("Simulated active stat failure")
        return orig_stat(self, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", oserror_on_proc)
    assert client.get("/download/english.mp4").status_code == 503
    monkeypatch.setattr(Path, "stat", orig_stat)

    # 4) Generic OSError during completed in-memory candidate stat -> 503 (must NOT skip comp-b
    # and return comp-a as 200). When comp-b's file genuinely disappears (real FileNotFoundError),
    # comp-a returns 200; when both exist, multiple matches return 409.
    proc_mp4.unlink()
    comp_b_dir = jobs_dir / "comp-b"
    comp_b_dir.mkdir()
    comp_b_mp4 = comp_b_dir / "english.mp4"
    comp_b_mp4.write_bytes(b"COMP_B_BYTES")
    monkeypatch.setitem(
        main._jobs,
        "comp-b",
        {
            "job_id": "comp-b",
            "status": "completed",
            "outputs": {"english": {"path": str(comp_b_mp4), "filename": "english.mp4"}},
        },
    )
    assert client.get("/download/english.mp4").status_code == 409

    comp_b_resolved = comp_b_mp4.resolve()

    def oserror_on_comp_b(self, *args, **kwargs):
        if self == comp_b_resolved:
            raise OSError("Simulated completed in-memory stat failure")
        return orig_stat(self, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", oserror_on_comp_b)
    assert client.get("/download/english.mp4").status_code == 503
    monkeypatch.setattr(Path, "stat", orig_stat)

    comp_b_mp4.unlink()
    assert client.get("/download/english.mp4").status_code == 200

    # 5) Generic OSError during persisted completed candidate stat -> 503 (must NOT skip pers-c
    # and return comp-a as 200). When pers-c's file is missing on disk, comp-a still returns 200.
    pers_c_dir = jobs_dir / "pers-c"
    pers_c_dir.mkdir()
    pers_c_mp4 = pers_c_dir / "english.mp4"
    pers_c_mp4.write_bytes(b"PERS_C_BYTES")
    main._write_job_result_atomic(
        pers_c_dir,
        "pers-c",
        {"english": {"path": str(pers_c_mp4), "filename": "english.mp4", "duration_seconds": 3.0}},
    )
    assert client.get("/download/english.mp4").status_code == 409

    pers_c_resolved = pers_c_mp4.resolve()

    def oserror_on_pers_c(self, *args, **kwargs):
        if self == pers_c_resolved:
            raise OSError("Simulated persisted stat failure")
        return orig_stat(self, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", oserror_on_pers_c)
    assert client.get("/download/english.mp4").status_code == 503
    monkeypatch.setattr(Path, "stat", orig_stat)

    pers_c_mp4.unlink()
    assert client.get("/download/english.mp4").status_code == 200

    # When no completed output files exist anywhere, real FileNotFoundError leads cleanly to 404.
    comp_a_mp4.unlink()
    assert client.get("/download/english.mp4").status_code == 404


def test_f10_stat_based_directory_and_metadata_checks_fail_closed_on_permission_error(
    client, tmp_path, monkeypatch
):
    import errno

    jobs_dir = tmp_path / "jobs"
    monkeypatch.setattr(main, "JOBS_DIR", jobs_dir)
    monkeypatch.setattr(main, "_jobs", {})

    # 1) Genuine missing JOBS_DIR -> 404 (not 500) and _has_directory returns False cleanly.
    assert main._has_directory(jobs_dir, raise_on_io_error=True) is False
    assert client.get("/download/english.mp4").status_code == 404

    # Create valid in-memory completed job comp-a inside jobs_dir? Wait: keep comp-a outside
    # non-existent jobs_dir first, OR create jobs_dir and test missing persisted metadata/dirs.
    comp_a_dir = jobs_dir / "comp-a"
    comp_a_dir.mkdir(parents=True)
    comp_a_mp4 = comp_a_dir / "english.mp4"
    comp_a_mp4.write_bytes(b"COMP_A_VALID")
    monkeypatch.setitem(
        main._jobs,
        "comp-a",
        {
            "job_id": "comp-a",
            "status": "completed",
            "outputs": {"english": {"path": str(comp_a_mp4), "filename": "english.mp4"}},
        },
    )

    # Genuine directory missing job_result.json and genuine regular file entry under jobs_dir
    # are missing-path / non-directory conditions, so unique comp-a returns 200.
    empty_pers_dir = jobs_dir / "pers-no-metadata"
    empty_pers_dir.mkdir()
    (jobs_dir / "stray-file.txt").write_text("ignored", encoding="utf-8")
    assert main._has_directory(jobs_dir / "missing-subdir", raise_on_io_error=True) is False
    assert main._has_directory(jobs_dir / "stray-file.txt", raise_on_io_error=True) is False
    resp = client.get("/download/english.mp4")
    assert resp.status_code == 200
    assert resp.content == b"COMP_A_VALID"

    # Real missing JOBS_DIR while comp-a points to non-existent root returns 404 (not 500),
    # and _has_directory(file / "child") catches real NotADirectoryError cleanly.
    assert (
        main._has_directory((jobs_dir / "stray-file.txt") / "child", raise_on_io_error=True)
        is False
    )

    # Set up persisted job pers-b alongside comp-a (without stat failure -> 409 collision).
    pers_b_dir = jobs_dir / "pers-b"
    pers_b_dir.mkdir()
    pers_b_mp4 = pers_b_dir / "english.mp4"
    pers_b_mp4.write_bytes(b"PERS_B_VALID")
    pers_b_result = main._write_job_result_atomic(
        pers_b_dir,
        "pers-b",
        {"english": {"path": str(pers_b_mp4), "filename": "english.mp4", "duration_seconds": 3.0}},
    )
    assert client.get("/download/english.mp4").status_code == 409

    orig_stat = Path.stat
    pers_b_result_resolved = pers_b_result.resolve()

    # 2) PermissionError during JOBS_DIR.stat(): legacy download MUST fail closed with 503
    # instead of returning in-memory comp-a as 200.
    def deny_root_stat(self, *args, **kwargs):
        if self == jobs_dir:
            raise PermissionError(errno.EACCES, "Permission denied on jobs root")
        return orig_stat(self, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", deny_root_stat)
    with pytest.raises(PermissionError):
        main._has_directory(jobs_dir, raise_on_io_error=True)
    assert main._has_directory(jobs_dir, raise_on_io_error=False) is False
    assert client.get("/download/english.mp4").status_code == 503
    monkeypatch.setattr(Path, "stat", orig_stat)

    # 3) PermissionError during persisted job_dir.stat(): legacy download MUST fail closed with 503
    # instead of returning in-memory comp-a as 200.
    def deny_pers_dir_stat(self, *args, **kwargs):
        if self == pers_b_dir:
            raise PermissionError(errno.EACCES, "Permission denied on job dir")
        return orig_stat(self, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", deny_pers_dir_stat)
    assert client.get("/download/english.mp4").status_code == 503
    monkeypatch.setattr(Path, "stat", orig_stat)

    # 4) PermissionError and EIO during persisted job_result.json stat():
    # - Legacy download MUST fail closed with 503 (never return comp-a as 200).
    # - Job-scoped download for pers-b returns 404 (never 500).
    for err in (
        PermissionError(errno.EACCES, "Permission denied on job_result.json"),
        OSError(errno.EIO, "I/O error on job_result.json"),
    ):
        def deny_metadata_stat(self, *args, _err=err, **kwargs):
            if self == pers_b_result_resolved or self == pers_b_result:
                raise _err
            return orig_stat(self, *args, **kwargs)

        monkeypatch.setattr(Path, "stat", deny_metadata_stat)
        assert client.get("/download/english.mp4").status_code == 503
        assert client.get("/jobs/pers-b/download/english.mp4").status_code == 404
        assert main._load_verified_job_result(pers_b_dir, "pers-b", raise_on_io_error=False) is None
        with pytest.raises(OSError):
            main._load_verified_job_result(pers_b_dir, "pers-b", raise_on_io_error=True)
        monkeypatch.setattr(Path, "stat", orig_stat)

    # 5) Once accessible again, legacy collision returns 409 and deleting pers-b's metadata restores 200.
    assert client.get("/download/english.mp4").status_code == 409
    pers_b_result.unlink()
    assert client.get("/jobs/pers-b/download/english.mp4").status_code == 404
    assert client.get("/download/english.mp4").status_code == 200
