"""Durable status and pending requests for the single local job worker."""
from contextlib import closing, contextmanager
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import sqlite3


logger = logging.getLogger(__name__)


def _snapshot(job_id: str, status: str, payload: str | bytes) -> dict:
    try:
        job = json.loads(payload)
        if (not isinstance(job, dict) or job.get("job_id") != job_id or job.get("status") != status
                or not isinstance(job.get("outputs", {}), dict)):
            raise ValueError("invalid job snapshot")
        for output in job.get("outputs", {}).values():
            filename = (output.get("filename") or output.get("path")) if isinstance(output, dict) else output
            if not isinstance(filename, str) or not filename:
                raise ValueError("invalid output record")
        return job
    except (TypeError, ValueError, RecursionError):
        logger.warning("Invalid stored snapshot for job %r", job_id)
        return {"job_id": job_id, "status": "failed", "message": "Recovery failed",
                "outputs": {}, "warnings": [], "error": "Saved job metadata is invalid."}


class JobStore:
    def __init__(self, path: Path):
        self.path = path

    @contextmanager
    def connection(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path, timeout=1)) as db, db:
            db.execute("PRAGMA busy_timeout=1000")
            db.execute("PRAGMA journal_mode=WAL")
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
            row = db.execute("SELECT status, CAST(snapshot AS BLOB) FROM jobs WHERE job_id=?", (job_id,)).fetchone()
        return _snapshot(job_id, *row) if row else None

    def _unfinished_rows(self):
        with self.connection() as db:
            check = db.execute("PRAGMA quick_check(1)").fetchone()
            if check != ("ok",):
                raise _IntegrityFailure("SQLite integrity check failed")
            return db.execute(
                "SELECT job_id, status, CAST(snapshot AS BLOB), CAST(request AS BLOB) FROM jobs "
                "WHERE status IN ('queued','processing') ORDER BY rowid"
            ).fetchall()

    def recover_unfinished(self):
        """Only quarantine confirmed corruption at startup, with all connections closed."""
        try:
            rows = self._unfinished_rows()
        except sqlite3.DatabaseError as exc:
            code = getattr(exc, "sqlite_errorcode", 0) & 0xff
            if not isinstance(exc, _IntegrityFailure) and code not in (sqlite3.SQLITE_CORRUPT, sqlite3.SQLITE_NOTADB):
                raise
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
            backup = self.path.with_name(f"{self.path.name}.corrupt-{stamp}")
            moved = []
            try:
                for suffix in ("-wal", "-shm", "-journal", ""):
                    source = Path(str(self.path) + suffix)
                    if suffix and not source.exists():
                        continue
                    target = Path(str(backup) + suffix)
                    source.rename(target)
                    moved.append((source, target))
            except OSError:
                for source, target in reversed(moved):
                    target.rename(source)
                raise
            logger.error("Preserved damaged SQLite database at %s; rebuilding local index", backup)
            rows = self._unfinished_rows()
        return self._decode_unfinished(rows)

    def _decode_unfinished(self, rows):
        result = []
        for job_id, status, payload, request in rows:
            job = _snapshot(job_id, status, payload)
            if job["status"] == "failed":
                self.save(job)
            else:
                result.append((job, request))
        return result


class _IntegrityFailure(sqlite3.DatabaseError):
    """PRAGMA quick_check returned a corruption diagnostic."""
