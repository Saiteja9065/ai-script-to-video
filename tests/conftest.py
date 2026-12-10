import pytest

from backend import main


@pytest.fixture(autouse=True)
def isolated_job_storage(tmp_path, monkeypatch):
    """A test worker must never persist job history in the user's database."""
    monkeypatch.setattr(main, "JOBS_DIR", tmp_path / "jobs")
    monkeypatch.setattr(main, "ASSETS_DIR", tmp_path / "assets")
