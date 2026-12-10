import io
from pathlib import Path
import zipfile
from unittest.mock import Mock

from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from backend import main
from backend.models import GenerateRequest
from frontend.downloads import build_videos_zip

APP_PATH = str(Path(__file__).resolve().parent.parent / "frontend" / "app.py")


def _make_mock_requests(jobs_sequence: list[dict]):
    """Build fake requests.post / requests.get handlers tracking backend calls."""
    calls = {"post": [], "get": []}
    post_index = {"i": 0}

    def fake_post(url, json=None, timeout=30):
        calls["post"].append({"url": url, "json": json})
        idx = min(post_index["i"], len(jobs_sequence) - 1)
        post_index["i"] += 1
        job = jobs_sequence[idx]
        resp = Mock()
        resp.raise_for_status.return_value = None
        resp.json.return_value = {"job_id": job["job_id"], "status": "queued"}
        return resp

    def fake_get(url, timeout=30):
        calls["get"].append(url)
        resp = Mock()
        resp.raise_for_status.return_value = None
        for job in jobs_sequence:
            jid = job["job_id"]
            if url.endswith(f"/jobs/{jid}"):
                resp.json.return_value = job
                return resp
            for lang, payload in job["binary_outputs"].items():
                if url.endswith(f"/jobs/{jid}/download/{lang}.mp4"):
                    resp.content = payload
                    return resp
        raise AssertionError(f"Unexpected GET url: {url}")

    return calls, fake_post, fake_get


def _sample_job(job_id: str, en_bytes: bytes, te_bytes: bytes) -> dict:
    return {
        "job_id": job_id,
        "status": "completed",
        "message": "Video generation completed",
        "warnings": [],
        "error": None,
        "outputs": {
            "english": f"storage/jobs/{job_id}/english.mp4",
            "telugu": f"storage/jobs/{job_id}/telugu.mp4",
        },
        "output_details": {
            "english": {
                "duration_seconds": 12.5,
                "download_url": f"/jobs/{job_id}/download/english.mp4",
                "filename": "english.mp4",
            },
            "telugu": {
                "duration_seconds": 11.2,
                "download_url": f"/jobs/{job_id}/download/telugu.mp4",
                "filename": "telugu.mp4",
            },
        },
        "binary_outputs": {
            "english": en_bytes,
            "telugu": te_bytes,
        },
    }


def test_download_buttons_persist_across_reruns_and_downloads_do_not_regenerate(monkeypatch):
    job1 = _sample_job("job-1111-aaaa", b"EN_MP4_JOB1", b"TE_MP4_JOB1")
    calls, fake_post, fake_get = _make_mock_requests([job1])
    monkeypatch.setattr("requests.post", fake_post)
    monkeypatch.setattr("requests.get", fake_get)

    at = AppTest.from_file(APP_PATH, default_timeout=10).run()
    assert not at.exception

    # Submit a script once.
    at.text_area[0].set_value("A small spark of kindness can transform an entire village.")
    at.button(key="FormSubmitter:generate_form-Generate videos").click().run()
    assert not at.exception
    assert len(calls["post"]) == 1
    assert at.session_state["active_job"]["job_id"] == "job-1111-aaaa"

    # Both individual downloads and ZIP download should be visible with ignore_rerun enabled.
    dls = at.get("download_button")
    labels = [d.label for d in dls]
    assert "Download English video" in labels
    assert "Download Telugu video" in labels
    assert "Download both videos" in labels
    assert all(d.proto.ignore_rerun for d in dls)

    # Simulate clicking English download + rerun: buttons stay and no new job is started.
    en_btn = next(d for d in dls if d.label == "Download English video")
    en_btn.click().run()
    assert not at.exception
    assert len(calls["post"]) == 1
    assert at.session_state["active_job"]["job_id"] == "job-1111-aaaa"
    labels_after_en = [d.label for d in at.get("download_button")]
    assert "Download English video" in labels_after_en
    assert "Download Telugu video" in labels_after_en
    assert "Download both videos" in labels_after_en

    # Simulate clicking Telugu download + rerun: buttons stay and no new job is started.
    te_btn = next(d for d in at.get("download_button") if d.label == "Download Telugu video")
    te_btn.click().run()
    assert not at.exception
    assert len(calls["post"]) == 1
    assert at.session_state["active_job"]["job_id"] == "job-1111-aaaa"
    labels_after_te = [d.label for d in at.get("download_button")]
    assert "Download English video" in labels_after_te
    assert "Download Telugu video" in labels_after_te
    assert "Download both videos" in labels_after_te


def test_interrupted_job_stops_polling_and_displays_reason(monkeypatch):
    job = {**_sample_job("interrupted-job", b"", b""), "status": "interrupted",
           "error": "The backend stopped during generation. Submit the script again to retry."}
    calls, post, get = _make_mock_requests([job])
    monkeypatch.setattr("requests.post", post)
    monkeypatch.setattr("requests.get", get)
    at = AppTest.from_file(APP_PATH, default_timeout=10).run()
    at.text_area[0].set_value("A script whose render was interrupted.")
    at.button(key="FormSubmitter:generate_form-Generate videos").click().run()
    assert not at.exception
    assert len(calls["get"]) == 1
    assert at.session_state["active_job"]["status"] == "interrupted"
    assert at.error[0].value == job["error"]


def test_zip_contains_both_videos_from_same_job():
    zip_data = build_videos_zip({
        "english": {"filename": "english.mp4", "data": b"ENGLISH_VIDEO_DATA"},
        "telugu": {"filename": "telugu.mp4", "data": b"TELUGU_VIDEO_DATA"},
    })
    with zipfile.ZipFile(io.BytesIO(zip_data), "r") as zf:
        assert set(zf.namelist()) == {"english.mp4", "telugu.mp4"}
        assert zf.read("english.mp4") == b"ENGLISH_VIDEO_DATA"
        assert zf.read("telugu.mp4") == b"TELUGU_VIDEO_DATA"


def test_new_generation_replaces_previous_job_only_on_explicit_action(monkeypatch):
    job1 = _sample_job("job-first-0001", b"EN1", b"TE1")
    job2 = _sample_job("job-second-0002", b"EN2", b"TE2")
    calls, fake_post, fake_get = _make_mock_requests([job1, job2])
    monkeypatch.setattr("requests.post", fake_post)
    monkeypatch.setattr("requests.get", fake_get)

    at = AppTest.from_file(APP_PATH, default_timeout=10).run()
    at.text_area[0].set_value("First script that is definitely long enough.")
    at.button(key="FormSubmitter:generate_form-Generate videos").click().run()
    assert at.session_state["active_job"]["job_id"] == "job-first-0001"

    # Plain reruns or editing inputs without submitting must NOT replace the active job.
    at.text_area[0].set_value("Edited draft script not submitted yet.").run()
    assert len(calls["post"]) == 1
    assert at.session_state["active_job"]["job_id"] == "job-first-0001"
    assert len(at.get("download_button")) == 3

    # Explicit "New generation / Clear results" clears the previous job.
    at.button(key="clear_results_button").click().run()
    assert not at.exception
    assert at.session_state["active_job"] is None
    assert len(at.get("download_button")) == 0
    assert len(calls["post"]) == 1

    # Explicit new submission creates and displays job 2.
    at.text_area[0].set_value("Second script explicitly submitted for generation.")
    at.button(key="FormSubmitter:generate_form-Generate videos").click().run()
    assert len(calls["post"]) == 2
    assert at.session_state["active_job"]["job_id"] == "job-second-0002"
    with zipfile.ZipFile(io.BytesIO(at.session_state["active_job"]["zip_bytes"]), "r") as zf:
        assert zf.read("english.mp4") == b"EN2"
        assert zf.read("telugu.mp4") == b"TE2"


def test_backend_reuses_single_storyboard_and_ordered_assets_across_downloads(monkeypatch, tmp_path):
    client = TestClient(main.app)
    monkeypatch.setattr(main, "JOBS_DIR", tmp_path / "jobs")
    monkeypatch.setattr(main, "ASSETS_DIR", tmp_path / "assets")

    storyboard = [
        {
            "scene_number": 1,
            "narration_en": "Kindness starts at home.",
            "narration_te": "దయ ఇంటి నుండే మొదలవుతుంది.",
            "visual_prompt": "Warm sunrise over village homes",
            "headline": "Kindness at Home",
            "headline_te": "ఇంటి నుండే దయ",
            "motion": "zoom_in",
            "transition": "fade",
        },
        {
            "scene_number": 2,
            "narration_en": "Neighbors soon join together.",
            "narration_te": "పొరుగువారు త్వరలోనే కలిసి వస్తారు.",
            "visual_prompt": "Neighbors planting trees together",
            "headline": "Neighbors Unite",
            "headline_te": "పొరుగువారి ఐక్యత",
            "motion": "pan_right",
            "transition": "slideleft",
        },
    ]

    analyze_calls = []
    visual_calls = []
    render_calls = []

    def fake_analyze(script, max_scenes):
        analyze_calls.append((script, max_scenes))
        return storyboard

    def fake_visual(scene, path):
        visual_calls.append((scene["scene_number"], path))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(f"ART_{scene['scene_number']}".encode())
        return path

    def fake_voice(text, language, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(f"AUDIO_{language}".encode())
        return path

    def fake_render(scenes, audio_paths, image_paths, output_path):
        render_calls.append((scenes, list(image_paths), output_path))
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(f"MP4_{output_path.stem}".encode())
        return 10.0

    monkeypatch.setattr(main, "analyze_script", fake_analyze)
    monkeypatch.setattr(main, "generate_visual", fake_visual)
    monkeypatch.setattr(main, "generate_voice", fake_voice)
    monkeypatch.setattr(main, "render_video", fake_render)

    job_id = "consistency-job-1"
    main._jobs[job_id] = {
        "job_id": job_id, "status": "queued", "message": "Job queued",
        "outputs": {}, "error": None, "warnings": [],
    }
    main._process_job(job_id, GenerateRequest(script="A sufficiently long consistency test script."))

    # Storyboard and visual assets generated only once per job.
    assert len(analyze_calls) == 1
    assert len(visual_calls) == 2
    assert len(render_calls) == 2

    en_scenes, en_images, _ = render_calls[0]
    te_scenes, te_images, _ = render_calls[1]

    # Exact same ordered visual asset list reused for English and Telugu.
    assert en_images == te_images

    # 1-to-1 per-scene headline correspondence across English and Telugu.
    assert [s["_render_headline"] for s in en_scenes] == ["Kindness at Home", "Neighbors Unite"]
    assert [s["_render_headline"] for s in te_scenes] == ["ఇంటి నుండే దయ", "పొరుగువారి ఐక్యత"]
    assert len({s["_render_headline"] for s in te_scenes}) == 2

    # Downloading both outputs sequentially never triggers another generation.
    dl_en = client.get(f"/jobs/{job_id}/download/english.mp4")
    dl_te = client.get(f"/jobs/{job_id}/download/telugu.mp4")
    assert dl_en.status_code == 200 and dl_en.content == b"MP4_english"
    assert dl_te.status_code == 200 and dl_te.content == b"MP4_telugu"
    assert len(analyze_calls) == 1
    assert len(visual_calls) == 2
    assert len(render_calls) == 2
