"""Durable status and pending requests for the single local job worker."""
from contextlib import closing, contextmanager
import json
from pathlib import Path
import sqlite3


class JobStore:
    def __init__(self, path: Path):
        self.path = path

    @contextmanager
    def connection(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path, timeout=5)) as db, db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS jobs (
                    job_id TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    snapshot TEXT NOT NULL,
                    request TEXT
                )
            """)
            yield db

    def create(self, job: dict, request: str):
        with self.connection() as db:
            db.execute("INSERT INTO jobs VALUES (?, ?, ?, ?)",
                       (job["job_id"], job["status"], json.dumps(job), request))

    def save(self, job: dict):
        with self.connection() as db:
            db.execute("""
                INSERT INTO jobs(job_id, status, snapshot) VALUES (?, ?, ?)
                ON CONFLICT(job_id) DO UPDATE SET status=excluded.status, snapshot=excluded.snapshot,
                    request=CASE WHEN excluded.status='queued' THEN jobs.request ELSE NULL END
            """, (job["job_id"], job["status"], json.dumps(job)))

    def get(self, job_id: str):
        with self.connection() as db:
            row = db.execute("SELECT snapshot FROM jobs WHERE job_id=?", (job_id,)).fetchone()
        return json.loads(row[0]) if row else None

    def unfinished(self):
        with self.connection() as db:
            rows = db.execute("SELECT snapshot, request FROM jobs WHERE status IN ('queued','processing') ORDER BY rowid").fetchall()
        return [(json.loads(snapshot), request) for snapshot, request in rows]
