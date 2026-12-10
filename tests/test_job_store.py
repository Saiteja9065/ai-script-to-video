from pathlib import Path
import sqlite3
from threading import Event, current_thread
import time

import pytest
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
            assert [job["job_id"] for job, _ in main._store().recover_unfinished() if job["status"] == "queued"] == [queued]
            release.set()
        with TestClient(main.app) as client:
            main._job_queue.join()
            assert client.get(f"/jobs/{first}").json()["error"] == "Test failure"
            assert client.get(f"/jobs/{queued}").json()["status"] == "failed"
        assert replayed == [(first, "First test script."), (queued, "Second test script.")]
    finally:
        release.set()
        main.reset_job_queue()

def test_sqlite_outage_keeps_worker_alive_and_retries_final_state(monkeypatch):
    main.reset_job_queue()
    started, release, unavailable = Event(), Event(), Event()
    attempts = []
    seen = []
    original_save = main.JobStore.save

    def unreliable_save(store, job):
        if unavailable.is_set():
            attempts.append(job["status"])
            raise sqlite3.OperationalError("database is locked")
        original_save(store, job)

    def worker(jid, request):
        seen.append(current_thread())
        with main._jobs_lock:
            main._update_job(jid, status="processing")
        if not started.is_set():
            started.set()
            assert release.wait(5)
            unavailable.set()
            with main._jobs_lock:
                main._update_job(jid, message="Rendering")
        else:
            with main._jobs_lock:
                main._update_job(jid, status="completed")

    monkeypatch.setattr(main.JobStore, "save", unreliable_save)
    monkeypatch.setattr(main, "_process_job", worker)
    try:
        with TestClient(main.app) as client:
            first = client.post("/generate", json={"script": "First queued script."}).json()["job_id"]
            assert started.wait(4)
            second = client.post("/generate", json={"script": "Second queued script."}).json()["job_id"]
            release.set()
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline and client.get(f"/jobs/{second}").json()["status"] != "failed":
                time.sleep(0.02)
            assert client.get(f"/jobs/{first}").json()["status"] == "failed"
            assert client.get(f"/jobs/{second}").json()["status"] == "failed"
            assert len(seen) == 2 and seen[0] is seen[1] and seen[0].is_alive()
            assert attempts.count("failed") >= 2
            unavailable.clear()
            deadline = time.monotonic() + 6
            while time.monotonic() < deadline and main._store().get(second)["status"] != "failed":
                time.sleep(0.05)
            assert main._store().get(first)["status"] == main._store().get(second)["status"] == "failed"
    finally:
        unavailable.clear()
        release.set()
        main.reset_job_queue()


def test_damaged_database_preserved_and_verified_old_download_survives():
    main.reset_job_queue()
    store = main._store()
    path = receipt("existing-video")
    damaged = b"invalid SQLite header"
    store.path.write_bytes(damaged)
    try:
        with TestClient(main.app) as client:
            copies = list(store.path.parent.glob("app.db.corrupt-*"))
            assert len(copies) == 1 and copies[0].read_bytes() == damaged
            with store.connection() as db:
                assert db.execute("PRAGMA journal_mode").fetchone() == ("wal",)
                assert db.execute("PRAGMA busy_timeout").fetchone()[0] > 0
            status = client.get("/jobs/existing-video").json()
            assert status["status"] == "completed"
            assert client.get(status["output_details"]["english"]["download_url"]).content == path.read_bytes()
    finally:
        main.reset_job_queue()


def test_one_invalid_snapshot_does_not_block_other_rows():
    main.reset_job_queue()
    store = main._store()
    with store.connection() as db:
        db.executemany("INSERT INTO jobs VALUES (?, ?, ?, NULL)", [
            ("broken", "queued", "{"), ("wrong-id", "processing", '{"job_id":"other","status":"processing"}'),
            ("valid", "processing", '{"job_id":"valid","status":"processing"}'),
            ("old-bad", "completed", "null")])
    try:
        with TestClient(main.app) as client:
            for jid in ("broken", "wrong-id", "old-bad"):
                assert client.get(f"/jobs/{jid}").json()["status"] == "failed"
            assert client.get("/jobs/valid").json()["status"] == "interrupted"
            assert not list(store.path.parent.glob("app.db.corrupt-*"))
    finally:
        main.reset_job_queue()


def test_busy_database_is_never_quarantined(monkeypatch):
    store = main._store()
    store.save({"job_id": "keep", "status": "completed"})
    def busy():
        raise sqlite3.OperationalError("database is locked")
    monkeypatch.setattr(store, "_unfinished_rows", busy)
    with pytest.raises(sqlite3.OperationalError, match="locked"):
        store.recover_unfinished()
    assert store.get("keep")["status"] == "completed"
    assert not list(store.path.parent.glob("app.db.corrupt-*"))


def test_queued_row_for_an_already_finished_job_is_not_rerun(monkeypatch):
    """A stale queued DB row for a job with verified job_result.json must not re-run."""
    main.reset_job_queue(clear_jobs=True)
    job_id = "11111111-1111-4111-8111-111111111111"
    receipt(job_id)
    request_json = GenerateRequest(script="A sufficiently long script for testing purposes.").model_dump_json()
    main._store().create({"job_id": job_id, "status": "queued", "outputs": {}}, request_json)
    ran = []
    monkeypatch.setattr(main, "_process_job", lambda jid, request: ran.append(jid))
    try:
        main._restore_jobs()
        main._job_queue.join()
        assert ran == []
        assert main._jobs[job_id]["status"] == "completed"
        assert main._store().get(job_id)["status"] == "completed"
    finally:
        main.reset_job_queue(clear_jobs=True)


def test_recovered_completion_handles_oserror_without_crashing_startup(monkeypatch):
    main.reset_job_queue(clear_jobs=True)
    request_json = GenerateRequest(script="A sufficiently long script for testing purposes.").model_dump_json()
    main._store().create({"job_id": "io-err-job", "status": "processing", "outputs": {}}, request_json)
    monkeypatch.setattr(
        main,
        "_legacy_completed_job",
        lambda _jid: (_ for _ in ()).throw(OSError("Permission denied on metadata")),
    )
    try:
        main._restore_jobs()
        assert main._jobs["io-err-job"]["status"] == "interrupted"
    finally:
        main.reset_job_queue(clear_jobs=True)


def test_deeply_nested_snapshot_is_failed_without_blocking_good_jobs(monkeypatch):
    main.reset_job_queue(clear_jobs=True)
    store = main._store()
    request_json = GenerateRequest(script="A sufficiently long script for testing purposes.").model_dump_json()
    store.create({"job_id": "good-nested", "status": "queued", "outputs": {}}, request_json)
    with store.connection() as db:
        db.execute(
            "INSERT INTO jobs VALUES ('nested-bad', 'processing', ?, NULL)",
            ("[" * 200000,),
        )
    ran = []
    monkeypatch.setattr(main, "_process_job", lambda jid, request: ran.append(jid))
    try:
        with TestClient(main.app):
            main._job_queue.join()
            assert ran == ["good-nested"]
            assert store.get("nested-bad")["status"] == "failed"
    finally:
        main.reset_job_queue(clear_jobs=True)


def test_gitignore_covers_the_job_database():
    ignore = (Path(__file__).resolve().parent.parent / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert "storage/app.db*" in ignore
