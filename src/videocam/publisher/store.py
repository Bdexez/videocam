"""État du publisher (VPS) : clips reçus, file de publication par plateforme, jetons OAuth."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS clips (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    file        TEXT NOT NULL,          -- nom du fichier dans data_dir/media (aléatoire, servi publiquement)
    meta        TEXT NOT NULL,
    created_at  REAL NOT NULL,
    purged      INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS jobs (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    clip_id       INTEGER NOT NULL REFERENCES clips(id),
    platform      TEXT NOT NULL,
    scheduled_at  REAL NOT NULL,        -- timestamp UTC
    status        TEXT NOT NULL,        -- queued | running | done | failed
    attempts      INTEGER NOT NULL DEFAULT 0,
    next_try_at   REAL,
    result        TEXT,
    error         TEXT,
    updated_at    REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_jobs_due ON jobs(status, scheduled_at);
CREATE TABLE IF NOT EXISTS tokens (
    platform    TEXT PRIMARY KEY,
    data        TEXT NOT NULL,
    updated_at  REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS oauth_states (
    state       TEXT PRIMARY KEY,
    platform    TEXT NOT NULL,
    created_at  REAL NOT NULL
);
"""


class Store:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.executescript(SCHEMA)

    def _exec(self, sql: str, params: tuple = ()) -> sqlite3.Cursor:
        with self._lock:
            cur = self.conn.execute(sql, params)
            self.conn.commit()
            return cur

    def _all(self, sql: str, params: tuple = ()) -> list[sqlite3.Row]:
        with self._lock:
            return self.conn.execute(sql, params).fetchall()

    # clips & jobs ------------------------------------------------------------
    def add_clip(self, file: str, meta: dict) -> int:
        return int(self._exec("INSERT INTO clips(file, meta, created_at) VALUES (?,?,?)",
                              (file, json.dumps(meta, ensure_ascii=False), time.time())).lastrowid)

    def add_job(self, clip_id: int, platform: str, scheduled_at: float) -> int:
        return int(self._exec(
            "INSERT INTO jobs(clip_id, platform, scheduled_at, status, updated_at) VALUES (?,?,?,?,?)",
            (clip_id, platform, scheduled_at, "queued", time.time())).lastrowid)

    def scheduled_times(self, platform: str) -> list[float]:
        rows = self._all("SELECT scheduled_at FROM jobs WHERE platform=? AND status != 'failed'", (platform,))
        return [r["scheduled_at"] for r in rows]

    def due_jobs(self, now: float, limit: int = 5) -> list[sqlite3.Row]:
        return self._all(
            """SELECT j.*, c.file, c.meta FROM jobs j JOIN clips c ON c.id = j.clip_id
               WHERE j.status='queued' AND j.scheduled_at <= ? AND (j.next_try_at IS NULL OR j.next_try_at <= ?)
               ORDER BY j.scheduled_at LIMIT ?""", (now, now, limit))

    def set_job(self, job_id: int, status: str, *, result: dict | None = None, error: str | None = None,
                attempts: int | None = None, next_try_at: float | None = None) -> None:
        self._exec(
            """UPDATE jobs SET status=?, result=COALESCE(?, result), error=?, attempts=COALESCE(?, attempts),
               next_try_at=?, updated_at=? WHERE id=?""",
            (status, json.dumps(result) if result is not None else None, error, attempts, next_try_at,
             time.time(), job_id))

    def reset_running(self) -> None:
        """Au démarrage : un job resté 'running' (crash) repasse en file."""
        self._exec("UPDATE jobs SET status='queued' WHERE status='running'")

    def list_jobs(self, limit: int = 100) -> list[dict]:
        rows = self._all(
            """SELECT j.id, j.platform, j.scheduled_at, j.status, j.attempts, j.result, j.error,
                      json_extract(c.meta, '$.title') AS title
               FROM jobs j JOIN clips c ON c.id=j.clip_id ORDER BY j.scheduled_at DESC LIMIT ?""", (limit,))
        return [dict(r) for r in rows]

    def purgeable_clips(self, older_than: float) -> list[sqlite3.Row]:
        return self._all(
            """SELECT c.* FROM clips c WHERE c.purged=0 AND c.created_at < ?
               AND NOT EXISTS (SELECT 1 FROM jobs j WHERE j.clip_id=c.id AND j.status IN ('queued','running'))""",
            (older_than,))

    def mark_purged(self, clip_id: int) -> None:
        self._exec("UPDATE clips SET purged=1 WHERE id=?", (clip_id,))

    # tokens ------------------------------------------------------------------
    def get_token(self, platform: str) -> dict | None:
        rows = self._all("SELECT data FROM tokens WHERE platform=?", (platform,))
        return json.loads(rows[0]["data"]) if rows else None

    def save_token(self, platform: str, data: dict) -> None:
        self._exec("""INSERT INTO tokens(platform, data, updated_at) VALUES (?,?,?)
                      ON CONFLICT(platform) DO UPDATE SET data=excluded.data, updated_at=excluded.updated_at""",
                   (platform, json.dumps(data), time.time()))

    def save_state(self, state: str, platform: str) -> None:
        self._exec("INSERT INTO oauth_states(state, platform, created_at) VALUES (?,?,?)",
                   (state, platform, time.time()))

    def pop_state(self, state: str) -> str | None:
        rows = self._all("SELECT platform, created_at FROM oauth_states WHERE state=?", (state,))
        self._exec("DELETE FROM oauth_states WHERE state=? OR created_at < ?", (state, time.time() - 3600))
        if rows and time.time() - rows[0]["created_at"] < 900:
            return rows[0]["platform"]
        return None
