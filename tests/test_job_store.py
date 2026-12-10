from fastapi.testclient import TestClient

from backend import main
from backend.models import GenerateRequest


def receipt(job_id):
    directory = main.JOBS_DIR / job_id
    directory.mkdir(parents=True)
    path = directory / "english.mp4"
    path.write_bytes(b"completed legacy video")
    main._write_job_result_atomic(directory, job_id, {
        "english": {"path": str(path), "filename": path.name, "duration_seconds": 4.5}
    })
    return path


def test_startup_recovers_queued_processing_and_terminal_jobs(monkeypatch):
    main.reset_job_queue()
    request = GenerateRequest(script="A saved script for recovery.")
    store = main._store()
    for jid, state in (("queued", "queued"), ("crashed", "processing"), ("published", "processing"),
                       ("finished", "completed"), ("failed", "failed")):
        store.create({"job_id": jid, "status": state, "outputs": {}, "warnings": ["saved warning"]},
                     request.model_dump_json())
    path = receipt("published")
    seen = []

    def worker(jid, req):
        seen.append((jid, req.script))
        with main._jobs_lock:
            main._update_job(jid, status="failed", error="Deliberate test failure")

    monkeypatch.setattr(main, "_process_job", worker)
    with TestClient(main.app) as client:
        main._job_queue.join()
        assert seen == [("queued", request.script)]
        assert client.get("/jobs/crashed").json()["status"] == "interrupted"
        assert client.get("/jobs/finished").json()["warnings"] == ["saved warning"]
        assert client.get("/jobs/failed").json()["status"] == "failed"
        job = client.get("/jobs/published").json()
        assert job["status"] == "completed"
        assert job["outputs"] == {"english": "english.mp4"}
        assert str(path.parent) not in str(job)
        assert client.get(job["output_details"]["english"]["download_url"]).content == path.read_bytes()
    with TestClient(main.app) as client:
        assert client.get("/jobs/queued").json()["status"] == "failed"
        assert seen == [("queued", request.script)]
    main.reset_job_queue()


def test_legacy_status_and_download_across_lifespans():
    main.reset_job_queue()
    path = receipt("old-job")
    with TestClient(main.app) as first:
        before = first.get("/jobs/old-job/download/english.mp4")
        assert before.status_code == 200
    with TestClient(main.app) as restarted:
        status = restarted.get("/jobs/old-job")
        assert status.status_code == 200
        assert status.json()["outputs"] == {"english": "english.mp4"}
        detail = status.json()["output_details"]["english"]
        assert detail == {"filename": "english.mp4", "duration_seconds": 4.5,
                          "download_url": "/jobs/old-job/download/english.mp4"}
        after = restarted.get(detail["download_url"])
        assert after.status_code == 200
        assert after.content == before.content == path.read_bytes()
        (path.parent / "job_result.json").unlink()
        assert restarted.get("/jobs/old-job").status_code == 404
        assert restarted.get(detail["download_url"]).status_code == 404
    main.reset_job_queue()


def test_durable_status_omits_paths_in_errors_warnings_and_outputs():
    main._store().save({"job_id": "private-paths", "status": "failed",
                        "error": "Missing file: C:/Users/example/output.mp4",
                        "warnings": ["Cannot read '/home/example/private file'"], "outputs": {}})
    response = TestClient(main.app).get("/jobs/private-paths")
    assert response.status_code == 200
    assert "example" not in response.text
    assert response.json()["error"]


def test_queued_request_survives_graceful_backend_restart(monkeypatch):
    from threading import Event

    main.reset_job_queue(maxsize=1)
    started = Event()
    release = Event()
    replayed = []
    def worker(jid, request):
        with main._jobs_lock:
            main._update_job(jid, status="processing", message="Working")
        if not started.is_set():
            started.set()
            assert release.wait(5)
        replayed.append((jid, request.script))
        with main._jobs_lock:
            main._update_job(jid, status="failed", message="Finished test", error="Test failure")

    monkeypatch.setattr(main, "_process_job", worker)
    try:
        with TestClient(main.app) as client:
            first = client.post("/generate", json={"script": "First test script."}).json()["job_id"]
            assert started.wait(3)
            queued = client.post("/generate", json={"script": "Second test script."}).json()["job_id"]
            assert client.post("/generate", json={"script": "Too many scripts."}).status_code == 429
            main.shutdown_worker(wait=False, preserve_queued=True)
            assert [job["job_id"] for job, _ in main._store().unfinished() if job["status"] == "queued"] == [queued]
            release.set()
        with TestClient(main.app) as client:
            main._job_queue.join()
            assert client.get(f"/jobs/{first}").json()["error"] == "Test failure"
            assert client.get(f"/jobs/{queued}").json()["status"] == "failed"
        assert replayed == [(first, "First test script."), (queued, "Second test script.")]
    finally:
        release.set()
        main.reset_job_queue()
