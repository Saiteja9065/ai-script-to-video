from pathlib import Path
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
    assert job["outputs"]["english"].endswith("english.mp4")
    assert job["output_details"]["english"]["duration_seconds"] == 61.25
    assert job["output_details"]["english"]["download_url"] == "/jobs/completed-test/download/english.mp4"


def test_download_is_job_scoped_and_legacy_collision_is_reported(client, tmp_path, monkeypatch):
    jobs_dir = tmp_path / "jobs"
    first = jobs_dir / "job-one"
    second = jobs_dir / "job-two"
    first.mkdir(parents=True)
    second.mkdir(parents=True)
    (first / "english.mp4").write_bytes(b"first")
    (second / "english.mp4").write_bytes(b"second")
    monkeypatch.setattr(main, "JOBS_DIR", jobs_dir)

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
        if str(command[-1]) == str(output):
            return ""
        return ""

    monkeypatch.setattr(renderer, "_run", fake_run)
    monkeypatch.setattr(renderer, "media_duration", lambda path: 3.75 if path == audio else 12.5)
    duration = renderer.render_video([{}], [audio], [image], output)
    assert duration == 12.5
    assert any(str(output) in command for command in calls)

    with pytest.raises(ValueError, match="matching non-zero lengths"):
        renderer.render_video([], [], [], tmp_path / "empty.mp4")


def test_ffprobe_duration_parser(monkeypatch, tmp_path):
    monkeypatch.setattr(renderer, "_run", lambda command: "61.234\n")
    assert renderer.media_duration(Path("video.mp4")) == pytest.approx(61.234)
