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
CREATE TABLE IF NOT EXISTS timings (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    video_id   TEXT NOT NULL,
    clip_id    INTEGER,                -- NULL : étape au niveau de la vidéo
    stage      TEXT NOT NULL,
    seconds    REAL NOT NULL,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS timings_video ON timings(video_id);

CREATE TABLE IF NOT EXISTS llm_usage (
    id                    INTEGER PRIMARY KEY AUTOINCREMENT,
    video_id              TEXT NOT NULL REFERENCES videos(id),
    model                 TEXT NOT NULL,
    calls                 INTEGER NOT NULL DEFAULT 1,
    input_tokens          INTEGER NOT NULL DEFAULT 0,
    output_tokens         INTEGER NOT NULL DEFAULT 0,
    cache_read_tokens     INTEGER NOT NULL DEFAULT 0,
    cache_creation_tokens INTEGER NOT NULL DEFAULT 0,
    estimated_cost_usd    REAL NOT NULL DEFAULT 0,
    created_at            REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_llm_usage_video ON llm_usage(video_id);

CREATE TABLE IF NOT EXISTS clip_variants (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    clip_id     INTEGER NOT NULL REFERENCES clips(id),
    accounts    TEXT NOT NULL,          -- JSON : comptes du VPS qui publieront cette variante
    path        TEXT NOT NULL,
    meta        TEXT NOT NULL,          -- JSON : réglages de la passe (filigrane, musique, crédit)
    shipped     INTEGER NOT NULL DEFAULT 0,
    ship_error  TEXT,
    created_at  REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS source_state (
    key         TEXT PRIMARY KEY,       -- ex. search:<requête>, quota du jour
    value       TEXT NOT NULL,
    updated_at  REAL NOT NULL
);
"""


MIGRATIONS = [
    ("videos", "attempts", "INTEGER NOT NULL DEFAULT 0"),
    ("clips", "ship_error", "TEXT"),       # raison d'un clip jamais envoyé (MP4 non conforme, refus du VPS)
    ("videos", "source", "TEXT"),          # source qui a amené la vidéo (rendement par source)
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
                  title: str | None = None, error: str | None = None, source: str | None = None) -> None:
        with self._lock:
            self.conn.execute(
                """INSERT INTO videos(id, url, channel, title, status, error, source, updated_at)
                   VALUES (?,?,?,?,?,?,?,?)
                   ON CONFLICT(id) DO UPDATE SET status=excluded.status, error=excluded.error,
                     channel=COALESCE(excluded.channel, channel), title=COALESCE(excluded.title, title),
                     source=COALESCE(excluded.source, source), updated_at=excluded.updated_at""",
                (video_id, url, channel, title, status, error, source, time.time()),
            )
            self.conn.commit()

    def source_stats(self) -> dict[str, dict]:
        """Par source : vidéos traitées, écartées, en échec, clips produits et score moyen."""
        rows = self.conn.execute(
            """SELECT v.source,
                      SUM(v.status='done') AS done, SUM(v.status='skipped') AS skipped,
                      SUM(v.status='failed') AS failed, MAX(v.updated_at) AS last,
                      (SELECT COUNT(*) FROM clips c JOIN videos w ON w.id=c.video_id WHERE w.source=v.source) AS clips,
                      (SELECT AVG(json_extract(c.meta, '$.score')) FROM clips c JOIN videos w ON w.id=c.video_id
                       WHERE w.source=v.source) AS avg_score
               FROM videos v WHERE v.source IS NOT NULL GROUP BY v.source""").fetchall()
        return {r["source"]: dict(r) for r in rows}

    def llm_cost_since(self, since: float) -> float:
        row = self.conn.execute("SELECT COALESCE(SUM(estimated_cost_usd), 0) AS c FROM llm_usage WHERE created_at >= ?",
                                (since,)).fetchone()
        return float(row["c"] or 0.0)

    def get_state(self, key: str, default=None):
        row = self.conn.execute("SELECT value FROM source_state WHERE key=?", (key,)).fetchone()
        return json.loads(row["value"]) if row else default

    def set_state(self, key: str, value) -> None:
        with self._lock:
            self.conn.execute("""INSERT INTO source_state(key, value, updated_at) VALUES (?,?,?)
                                 ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at""",
                              (key, json.dumps(value), time.time()))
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
            if cur.lastrowid is None:
                raise sqlite3.DatabaseError("Identifiant du clip introuvable après insertion")
            return cur.lastrowid

    def add_variant(self, clip_id: int, accounts: list[str], path: Path, meta: dict) -> int:
        with self._lock:
            self.conn.execute("DELETE FROM clip_variants WHERE clip_id=? AND path=? AND shipped=0", (clip_id, str(path)))
            cur = self.conn.execute(
                "INSERT INTO clip_variants(clip_id, accounts, path, meta, created_at) VALUES (?,?,?,?,?)",
                (clip_id, json.dumps(accounts), str(path), json.dumps(meta, ensure_ascii=False), time.time()))
            self.conn.commit()
            assert cur.lastrowid is not None
            return cur.lastrowid

    def unshipped_variants(self) -> list[sqlite3.Row]:
        """Variantes à envoyer dont le master est déjà sur le VPS."""
        with self._lock:
            return self.conn.execute(
                """SELECT v.*, c.meta AS clip_meta FROM clip_variants v JOIN clips c ON c.id=v.clip_id
                   WHERE v.shipped=0 AND c.shipped=1 AND c.ship_error IS NULL ORDER BY v.id""").fetchall()

    def mark_variant_shipped(self, variant_id: int, error: str | None = None) -> None:
        with self._lock:
            self.conn.execute("UPDATE clip_variants SET shipped=1, ship_error=? WHERE id=?", (error, variant_id))
            self.conn.commit()

    def unshipped_clips(self) -> list[sqlite3.Row]:
        with self._lock:
            return self.conn.execute("SELECT * FROM clips WHERE shipped=0 ORDER BY id").fetchall()

    def mark_shipped(self, clip_id: int, error: str | None = None) -> None:
        """Retire le clip de la file d'envoi ; `error` : il n'a pas été envoyé, et pourquoi."""
        with self._lock:
            self.conn.execute("UPDATE clips SET shipped=1, ship_error=? WHERE id=?", (error, clip_id))
            self.conn.commit()

    def record_llm_usage(self, video_id: str, model: str, *, calls: int = 1, input_tokens: int = 0,
                         output_tokens: int = 0, cache_read_tokens: int = 0, cache_creation_tokens: int = 0,
                         estimated_cost_usd: float = 0.0) -> None:
        with self._lock:
            self.conn.execute(
                """INSERT INTO llm_usage(video_id, model, calls, input_tokens, output_tokens,
                                         cache_read_tokens, cache_creation_tokens, estimated_cost_usd, created_at)
                   VALUES (?,?,?,?,?,?,?,?,?)""",
                (video_id, model, calls, input_tokens, output_tokens, cache_read_tokens,
                 cache_creation_tokens, estimated_cost_usd, time.time()),
            )
            self.conn.commit()

    def record_timings(self, video_id: str, stages: dict[str, float], clip_id: int | None = None) -> None:
        if not stages:
            return
        now = time.time()
        with self._lock:
            self.conn.executemany(
                "INSERT INTO timings(video_id, clip_id, stage, seconds, created_at) VALUES (?,?,?,?,?)",
                [(video_id, clip_id, stage, float(sec), now) for stage, sec in stages.items()])
            self.conn.commit()

    def timing_summary(self, last_videos: int = 20) -> dict:
        """Moyennes par étape sur les `last_videos` dernières vidéos chronométrées, et détail de la dernière.
        Étapes vidéo : moyenne par vidéo ; étapes clip : moyenne par clip."""
        with self._lock:
            vids = [r["video_id"] for r in self.conn.execute(
                "SELECT video_id, MAX(created_at) AS t FROM timings GROUP BY video_id ORDER BY t DESC LIMIT ?",
                (last_videos,))]
            if not vids:
                return {"videos": 0, "per_video": {}, "per_clip": {}, "clips": 0, "last": None}
            marks = ",".join("?" * len(vids))
            per_video = {r["stage"]: r["s"] / len(vids) for r in self.conn.execute(
                f"SELECT stage, SUM(seconds) AS s FROM timings WHERE clip_id IS NULL AND video_id IN ({marks}) "
                "GROUP BY stage", vids)}
            n_clips = self.conn.execute(
                f"SELECT COUNT(DISTINCT clip_id) AS n FROM timings WHERE clip_id IS NOT NULL AND video_id IN ({marks})",
                vids).fetchone()["n"]
            per_clip = {r["stage"]: r["s"] / max(1, n_clips) for r in self.conn.execute(
                f"SELECT stage, SUM(seconds) AS s FROM timings WHERE clip_id IS NOT NULL AND video_id IN ({marks}) "
                "GROUP BY stage", vids)}
            last = vids[0]
            last_rows = self.conn.execute(
                "SELECT clip_id, stage, seconds FROM timings WHERE video_id=? ORDER BY id", (last,)).fetchall()
        detail: dict = {"video_id": last, "video": {}, "clips": {}}
        for r in last_rows:
            if r["clip_id"] is None:
                detail["video"][r["stage"]] = r["seconds"]
            else:
                detail["clips"].setdefault(r["clip_id"], {})[r["stage"]] = r["seconds"]
        return {"videos": len(vids), "per_video": per_video, "per_clip": per_clip, "clips": n_clips, "last": detail}

    def llm_usage_summary(self, video_id: str | None = None) -> dict:
        with self._lock:
            where = "WHERE video_id=?" if video_id else ""
            params = (video_id,) if video_id else ()
            row = self.conn.execute(
                f"""SELECT COALESCE(SUM(calls), 0) AS calls,
                           COALESCE(SUM(input_tokens), 0) AS input_tokens,
                           COALESCE(SUM(output_tokens), 0) AS output_tokens,
                           COALESCE(SUM(cache_read_tokens), 0) AS cache_read_tokens,
                           COALESCE(SUM(cache_creation_tokens), 0) AS cache_creation_tokens,
                           COALESCE(SUM(estimated_cost_usd), 0.0) AS estimated_cost_usd
                    FROM llm_usage {where}""",
                params,
            ).fetchone()
            return dict(row)
