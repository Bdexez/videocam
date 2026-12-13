"""État du worker (PC) : vidéos déjà traitées et clips produits. SQLite en WAL."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS videos (
    id          TEXT PRIMARY KEY,
    url         TEXT NOT NULL,
    channel     TEXT,
    title       TEXT,
    status      TEXT NOT NULL,          -- pending | done | skipped | failed
    error       TEXT,
    attempts    INTEGER NOT NULL DEFAULT 0,
    updated_at  REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS clips (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    video_id    TEXT NOT NULL REFERENCES videos(id),
    start       REAL NOT NULL,
    end         REAL NOT NULL,
    path        TEXT NOT NULL,
    meta        TEXT NOT NULL,          -- JSON : titre, hook, description, hashtags, score, source
    shipped     INTEGER NOT NULL DEFAULT 0,
    created_at  REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_clips_shipped ON clips(shipped);
"""


MIGRATIONS = [
    ("videos", "attempts", "INTEGER NOT NULL DEFAULT 0"),
]


class WorkerDB:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        # check_same_thread=False : les rendus parallèles enregistrent leurs clips depuis des threads
        self._lock = threading.RLock()
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA busy_timeout=5000")
        self.conn.executescript(SCHEMA)
        for table, column, decl in MIGRATIONS:
            cols = {r["name"] for r in self.conn.execute(f"PRAGMA table_info({table})")}
            if column not in cols:
                self.conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {decl}")
        self.conn.commit()

    def video_status(self, video_id: str) -> str | None:
        with self._lock:
            row = self.conn.execute("SELECT status FROM videos WHERE id=?", (video_id,)).fetchone()
            return row["status"] if row else None

    def should_process(self, video_id: str, max_attempts: int) -> bool:
        """Nouvelle vidéo, ou vidéo en échec qui n'a pas épuisé ses tentatives."""
        with self._lock:
            row = self.conn.execute("SELECT status, attempts FROM videos WHERE id=?", (video_id,)).fetchone()
            if row is None:
                return True
            return row["status"] in {"failed", "pending"} and row["attempts"] < max_attempts

    def count_attempt(self, video_id: str) -> None:
        with self._lock:
            self.conn.execute("UPDATE videos SET attempts = attempts + 1 WHERE id=?", (video_id,))
            self.conn.commit()

    def set_video(self, video_id: str, url: str, status: str, *, channel: str | None = None,
                  title: str | None = None, error: str | None = None) -> None:
        with self._lock:
            self.conn.execute(
                """INSERT INTO videos(id, url, channel, title, status, error, updated_at)
                   VALUES (?,?,?,?,?,?,?)
                   ON CONFLICT(id) DO UPDATE SET status=excluded.status, error=excluded.error,
                     channel=COALESCE(excluded.channel, channel), title=COALESCE(excluded.title, title),
                     updated_at=excluded.updated_at""",
                (video_id, url, channel, title, status, error, time.time()),
            )
            self.conn.commit()

    def add_clip(self, video_id: str, start: float, end: float, path: Path, meta: dict) -> int:
        with self._lock:
            # un retraitement (--force) remplace les clips existants au lieu de les dupliquer
            self.conn.execute("DELETE FROM clips WHERE video_id=? AND path=? AND shipped=0", (video_id, str(path)))
            cur = self.conn.execute(
                "INSERT INTO clips(video_id, start, end, path, meta, created_at) VALUES (?,?,?,?,?,?)",
                (video_id, start, end, str(path), json.dumps(meta, ensure_ascii=False), time.time()),
            )
            self.conn.commit()
            return int(cur.lastrowid)

    def unshipped_clips(self) -> list[sqlite3.Row]:
        with self._lock:
            return self.conn.execute("SELECT * FROM clips WHERE shipped=0 ORDER BY id").fetchall()

    def mark_shipped(self, clip_id: int) -> None:
        with self._lock:
            self.conn.execute("UPDATE clips SET shipped=1 WHERE id=?", (clip_id,))
            self.conn.commit()
