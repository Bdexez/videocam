"""État du publisher (VPS) : clips reçus, file de publication par compte, jetons OAuth, état des comptes."""

from __future__ import annotations

import base64
import hashlib
import json
import sqlite3
import threading
import time
from pathlib import Path

ENC_PREFIX = "enc:v1:"


def _make_fernet(secret: str):
    try:
        from cryptography.fernet import Fernet
    except ImportError as exc:
        raise RuntimeError("Le paquet 'cryptography' est requis pour chiffrer les jetons OAuth") from exc
    key = base64.urlsafe_b64encode(hashlib.sha256(secret.encode("utf-8")).digest())
    return Fernet(key)

SCHEMA = """
CREATE TABLE IF NOT EXISTS clips (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    file        TEXT NOT NULL,          -- nom du fichier dans data_dir/media (aléatoire, servi publiquement)
    meta        TEXT NOT NULL,
    clip_key    TEXT,                   -- identifiant stable envoyé par le PC (idempotence)
    score       REAL NOT NULL DEFAULT 0,
    created_at  REAL NOT NULL,
    purged      INTEGER NOT NULL DEFAULT 0
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_clips_key ON clips(clip_key) WHERE clip_key IS NOT NULL;
CREATE TABLE IF NOT EXISTS jobs (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    clip_id       INTEGER NOT NULL REFERENCES clips(id),
    account       TEXT NOT NULL,
    status        TEXT NOT NULL,        -- queued | running | done | failed | expired | cancelled
    attempts      INTEGER NOT NULL DEFAULT 0,
    next_try_at   REAL,
    slot_at       REAL,                 -- créneau consommé par cette publication
    published_at  REAL,
    result        TEXT,
    error         TEXT,
    created_at    REAL NOT NULL,
    updated_at    REAL NOT NULL,
    UNIQUE(clip_id, account)
);
CREATE INDEX IF NOT EXISTS idx_jobs_account ON jobs(account, status);
CREATE TABLE IF NOT EXISTS tokens (
    account     TEXT PRIMARY KEY,
    data        TEXT NOT NULL,
    updated_at  REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS accounts (
    name        TEXT PRIMARY KEY,
    platform    TEXT NOT NULL,
    settings    TEXT NOT NULL,          -- AccountConfig en JSON (réglages modifiables depuis le dashboard)
    profile     TEXT,                   -- profil lu après connexion : pseudo, type de compte...
    source      TEXT NOT NULL DEFAULT 'dashboard',   -- yaml | dashboard
    configured  INTEGER NOT NULL DEFAULT 1,          -- 0 : ajouté depuis le dashboard, réglages à valider
    deleted     INTEGER NOT NULL DEFAULT 0,          -- supprimé (gardé pour ne pas le réimporter du YAML)
    created_at  REAL NOT NULL,
    updated_at  REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS clip_variants (
    clip_id     INTEGER NOT NULL REFERENCES clips(id),
    account     TEXT NOT NULL,
    file        TEXT NOT NULL,          -- variante propre au compte (même clip_key que le master)
    meta        TEXT NOT NULL,          -- filigrane, musique, crédit musical
    created_at  REAL NOT NULL,
    PRIMARY KEY (clip_id, account)
);
CREATE TABLE IF NOT EXISTS api_usage (
    day         TEXT NOT NULL,          -- jour du quota (Pacifique pour YouTube)
    bucket      TEXT NOT NULL,          -- ex. youtube.uploads, youtube.units
    used        INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (day, bucket)
);
CREATE TABLE IF NOT EXISTS workers (
    id          TEXT PRIMARY KEY,
    name        TEXT NOT NULL,          -- nom de la machine (PC de rendu)
    token_hash  TEXT NOT NULL UNIQUE,   -- SHA-256 du jeton du PC (le jeton lui-même n'est jamais stocké)
    created_at  REAL NOT NULL,
    last_seen   REAL,
    heartbeat   TEXT,                   -- dernier état envoyé par le PC (JSON)
    revoked     INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS pairing_codes (
    code_hash   TEXT PRIMARY KEY,
    expires_at  REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS settings (
    key         TEXT PRIMARY KEY,
    value       TEXT NOT NULL,
    updated_at  REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS oauth_states (
    state       TEXT PRIMARY KEY,
    account     TEXT NOT NULL,
    created_at  REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS accounts_state (
    account       TEXT PRIMARY KEY,
    paused_until  REAL,
    last_error    TEXT,
    updated_at    REAL NOT NULL,
    analytics_error      TEXT,          -- dernière erreur de récupération des statistiques (NULL = ok)
    analytics_checked_at REAL
);
CREATE TABLE IF NOT EXISTS metrics (
    job_id      INTEGER PRIMARY KEY REFERENCES jobs(id),
    views       INTEGER NOT NULL DEFAULT 0,
    likes       INTEGER NOT NULL DEFAULT 0,
    comments    INTEGER NOT NULL DEFAULT 0,
    fetched_at  REAL NOT NULL
);
"""

ACTIVE = ("queued", "running")


def _columns(conn: sqlite3.Connection, table: str) -> set[str]:
    return {r[1] for r in conn.execute(f"PRAGMA table_info({table})")}


def _migrate_v1(conn: sqlite3.Connection) -> None:
    """Schéma v1 (jobs.platform + horaires fixes) -> v2 (comptes + file à la demande)."""
    if "jobs" in {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")} \
            and "platform" in _columns(conn, "jobs"):
        conn.execute("ALTER TABLE jobs RENAME TO jobs_v1")
        conn.execute("DROP INDEX IF EXISTS idx_jobs_due")
    if "clips" in {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}:
        cols = _columns(conn, "clips")
        if "clip_key" not in cols:
            conn.execute("ALTER TABLE clips ADD COLUMN clip_key TEXT")
        if "score" not in cols:
            conn.execute("ALTER TABLE clips ADD COLUMN score REAL NOT NULL DEFAULT 0")
            conn.execute("UPDATE clips SET score = COALESCE(json_extract(meta, '$.score'), 0)")
    for table, old in (("tokens", "platform"), ("oauth_states", "platform")):
        if table in {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")} \
                and old in _columns(conn, table):
            conn.execute(f"ALTER TABLE {table} RENAME COLUMN {old} TO account")


class Store:
    def __init__(self, path: Path, encryption_key: str | None = None):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._fernet = _make_fernet(encryption_key) if encryption_key else None
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA busy_timeout=5000")
        _migrate_v1(self.conn)
        self.conn.executescript(SCHEMA)
        if "jobs_v1" in {r[0] for r in self.conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}:
            now = time.time()
            self.conn.execute(
                """INSERT OR IGNORE INTO jobs(clip_id, account, status, attempts, result, error, published_at,
                                              created_at, updated_at)
                   SELECT clip_id, platform, CASE status WHEN 'running' THEN 'queued' ELSE status END, attempts,
                          result, error, CASE status WHEN 'done' THEN updated_at END, ?, updated_at FROM jobs_v1""",
                (now,))
            self.conn.execute("DROP TABLE jobs_v1")
        state_cols = _columns(self.conn, "accounts_state")
        for col, decl in (("analytics_error", "TEXT"), ("analytics_checked_at", "REAL")):
            if col not in state_cols:
                self.conn.execute(f"ALTER TABLE accounts_state ADD COLUMN {col} {decl}")
        if self._fernet is not None:
            self._encrypt_plaintext_tokens()
        self.conn.commit()

    def _encrypt_plaintext_tokens(self) -> None:
        """Migration transparente : chiffre les jetons encore en clair si une clé est configurée."""
        assert self._fernet is not None
        rows = self.conn.execute("SELECT account, data FROM tokens").fetchall()
        for row in rows:
            raw: str = row["data"]
            if not raw.startswith(ENC_PREFIX):
                enc = ENC_PREFIX + self._fernet.encrypt(raw.encode("utf-8")).decode("ascii")
                self.conn.execute("UPDATE tokens SET data=? WHERE account=?", (enc, row["account"]))

    def _exec(self, sql: str, params: tuple = ()) -> sqlite3.Cursor:
        with self._lock:
            cur = self.conn.execute(sql, params)
            self.conn.commit()
            return cur

    def _all(self, sql: str, params: tuple = ()) -> list[sqlite3.Row]:
        with self._lock:
            return self.conn.execute(sql, params).fetchall()

    # clips -------------------------------------------------------------------
    def clip_by_id(self, clip_id: int) -> sqlite3.Row | None:
        rows = self._all("SELECT * FROM clips WHERE id=?", (clip_id,))
        return rows[0] if rows else None

    def clip_by_key(self, clip_key: str) -> sqlite3.Row | None:
        rows = self._all("SELECT * FROM clips WHERE clip_key=?", (clip_key,))
        return rows[0] if rows else None

    def add_clip(self, file: str, meta: dict) -> int:
        cur = self._exec(
            "INSERT INTO clips(file, meta, clip_key, score, created_at) VALUES (?,?,?,?,?)",
            (file, json.dumps(meta, ensure_ascii=False), meta.get("clip_key"), float(meta.get("score") or 0),
             time.time()))
        if cur.lastrowid is None:
            raise sqlite3.DatabaseError("Identifiant du clip introuvable après insertion")
        return cur.lastrowid

    def purgeable_clips(self, older_than: float) -> list[sqlite3.Row]:
        return self._all(
            """SELECT c.* FROM clips c WHERE c.purged=0 AND c.created_at < ?
               AND NOT EXISTS (SELECT 1 FROM jobs j WHERE j.clip_id=c.id
                               AND j.status IN ('queued','running','pending_review'))""",
            (older_than,))

    def library_clips(self) -> list[dict]:
        """Clips encore sur le disque, avec leurs jobs actifs (running ne se purge jamais)."""
        return [dict(r) for r in self._all(
            """SELECT c.id, c.file, c.score, c.created_at,
                      (SELECT COUNT(*) FROM jobs j WHERE j.clip_id=c.id AND j.status='running') AS running,
                      (SELECT COUNT(*) FROM jobs j WHERE j.clip_id=c.id AND j.status='pending_review') AS reviewing,
                      (SELECT COUNT(*) FROM jobs j WHERE j.clip_id=c.id AND j.status='queued') AS queued
               FROM clips c WHERE c.purged=0 ORDER BY c.created_at""")]

    def redistribution_candidates(self, account: str, since: float) -> list[dict]:
        """Clips sur le disque, assez récents, jamais proposés à ce compte ni refusés à la validation ;
        `claimed` liste les comptes qui l'ont déjà en file, publié ou en échec."""
        rows = self._all(
            """SELECT c.id, c.file, c.meta, c.score, c.created_at,
                      (SELECT GROUP_CONCAT(j.account, char(31)) FROM jobs j WHERE j.clip_id=c.id
                       AND j.status IN ('queued','pending_review','running','done','failed')) AS claimed
               FROM clips c
               WHERE c.purged=0 AND c.created_at >= ?
                 AND NOT EXISTS (SELECT 1 FROM jobs j WHERE j.clip_id=c.id AND j.account=?)
                 AND NOT EXISTS (SELECT 1 FROM jobs j WHERE j.clip_id=c.id AND j.status='rejected')""",
            (since, account))
        out = []
        for r in rows:
            d = dict(r)
            d["meta"] = json.loads(d["meta"])
            d["claimed"] = d["claimed"].split("\x1f") if d["claimed"] else []
            out.append(d)
        return out

    def stock_sizes(self) -> dict[str, int]:
        rows = self._all("""SELECT account, COUNT(*) AS n FROM jobs WHERE status IN ('queued','pending_review')
                            GROUP BY account""")
        return {r["account"]: r["n"] for r in rows}

    def cancel_clip_jobs(self, clip_id: int, error: str) -> int:
        return self._exec("""UPDATE jobs SET status='cancelled', error=?, updated_at=?
                             WHERE clip_id=? AND status='queued'""", (error, time.time(), clip_id)).rowcount

    # séries « Partie 1/2 » ------------------------------------------------------
    def series_clips(self, series_id: str) -> list[dict]:
        """Parties d'une série encore sur le disque, dans l'ordre."""
        rows = self._all("""SELECT id, file, meta, CAST(json_extract(meta, '$.series.part') AS INTEGER) AS part
                            FROM clips WHERE purged=0 AND json_extract(meta, '$.series.id')=? ORDER BY part""",
                         (series_id,))
        return [dict(r) for r in rows]

    def series_job_status(self, account: str, series_id: str, part: int) -> str | None:
        rows = self._all("""SELECT j.status FROM jobs j JOIN clips c ON c.id=j.clip_id
                            WHERE j.account=? AND json_extract(c.meta, '$.series.id')=?
                              AND CAST(json_extract(c.meta, '$.series.part') AS INTEGER)=?""",
                         (account, series_id, part))
        return rows[0]["status"] if rows else None

    def series_accounts(self, series_id: str, part: int = 1) -> list[str]:
        rows = self._all("""SELECT DISTINCT j.account FROM jobs j JOIN clips c ON c.id=j.clip_id
                            WHERE json_extract(c.meta, '$.series.id')=?
                              AND CAST(json_extract(c.meta, '$.series.part') AS INTEGER)=?
                              AND j.status NOT IN ('cancelled','rejected')""", (series_id, part))
        return [r["account"] for r in rows]

    def save_variant(self, clip_id: int, account: str, file: str, meta: dict) -> str | None:
        """Enregistre la variante d'un compte ; renvoie le fichier qu'elle remplace s'il n'est plus utilisé."""
        with self._lock:
            old = self.conn.execute("SELECT file FROM clip_variants WHERE clip_id=? AND account=?",
                                    (clip_id, account)).fetchone()
            self.conn.execute("""INSERT INTO clip_variants(clip_id, account, file, meta, created_at) VALUES (?,?,?,?,?)
                                 ON CONFLICT(clip_id, account) DO UPDATE SET file=excluded.file, meta=excluded.meta,
                                   created_at=excluded.created_at""",
                              (clip_id, account, file, json.dumps(meta, ensure_ascii=False), time.time()))
            self.conn.commit()
            if old is None or old["file"] == file:
                return None
            used = self.conn.execute("SELECT 1 FROM clip_variants WHERE file=?", (old["file"],)).fetchone()
            return None if used else old["file"]

    def variant_for(self, clip_id: int, account: str) -> dict | None:
        rows = self._all("SELECT file, meta FROM clip_variants WHERE clip_id=? AND account=?", (clip_id, account))
        return {"file": rows[0]["file"], "meta": json.loads(rows[0]["meta"])} if rows else None

    def variant_files(self, clip_id: int) -> list[str]:
        return [r["file"] for r in self._all("SELECT DISTINCT file FROM clip_variants WHERE clip_id=?", (clip_id,))]

    def mark_purged(self, clip_id: int) -> None:
        self._exec("UPDATE clips SET purged=1 WHERE id=?", (clip_id,))

    def update_clip_meta(self, clip_id: int, updates: dict) -> dict | None:
        with self._lock:
            row = self.conn.execute("SELECT meta FROM clips WHERE id=?", (clip_id,)).fetchone()
            if row is None:
                return None
            meta = json.loads(row["meta"])
            for key in ("title", "hook", "description", "hashtags"):
                if key in updates and updates[key] is not None:
                    meta[key] = updates[key]
            for key in ("youtube_title", "tiktok_caption", "instagram_caption"):
                if key in updates and updates[key] is not None:
                    texts = meta.setdefault("texts", {})
                    if updates[key].strip():
                        texts[key] = updates[key].strip()
                    else:
                        texts.pop(key, None)  # vide : retour à la légende construite depuis titre et description
            self.conn.execute("UPDATE clips SET meta=? WHERE id=?",
                              (json.dumps(meta, ensure_ascii=False), clip_id))
            self.conn.commit()
            return meta

    # jobs --------------------------------------------------------------------
    def add_job(self, clip_id: int, account: str, status: str = "queued") -> int:
        now = time.time()
        with self._lock:
            cur = self._exec(
                "INSERT OR IGNORE INTO jobs(clip_id, account, status, created_at, updated_at) VALUES (?,?,?,?,?)",
                (clip_id, account, status, now, now))
            if cur.rowcount and cur.lastrowid is not None:
                return cur.lastrowid
            # Une insertion ignorée peut laisser le dernier identifiant d'un autre job.
            row = self.conn.execute("SELECT id FROM jobs WHERE clip_id=? AND account=?", (clip_id, account)).fetchone()
            if row is None:
                raise sqlite3.DatabaseError("Identifiant du job introuvable après insertion")
            return int(row["id"])

    def jobs_for_clip(self, clip_id: int) -> list[dict]:
        return [dict(r) for r in self._all("SELECT id, account, status FROM jobs WHERE clip_id=?", (clip_id,))]

    def queue_sizes(self) -> dict[str, int]:
        rows = self._all("SELECT account, COUNT(*) AS n FROM jobs WHERE status='queued' GROUP BY account")
        return {r["account"]: r["n"] for r in rows}

    def candidates(self, account: str, now: float) -> list[sqlite3.Row]:
        """Jobs publiables tout de suite pour ce compte (le tri par priorité est fait par l'appelant)."""
        return self._all(
            """SELECT j.*, c.file, c.meta, c.score, c.created_at AS clip_created_at
               FROM jobs j JOIN clips c ON c.id = j.clip_id
               WHERE j.account=? AND j.status='queued' AND (j.next_try_at IS NULL OR j.next_try_at <= ?)""",
            (account, now))

    def job(self, job_id: int) -> sqlite3.Row | None:
        rows = self._all("""SELECT j.*, c.file, c.meta, c.score FROM jobs j JOIN clips c ON c.id=j.clip_id
                            WHERE j.id=?""", (job_id,))
        return rows[0] if rows else None

    def claim(self, job_id: int, slot_at: float) -> bool:
        """Passe un job en cours sur un créneau ; False si quelqu'un l'a pris entre-temps."""
        cur = self._exec("UPDATE jobs SET status='running', slot_at=?, updated_at=? WHERE id=? AND status='queued'",
                         (slot_at, time.time(), job_id))
        return cur.rowcount == 1

    def claim_now(self, job_id: int, slot_at: float) -> bool:
        """Déclenche immédiatement un job `queued` ou `pending_review`."""
        cur = self._exec(
            """UPDATE jobs SET status='running', slot_at=?, next_try_at=NULL, updated_at=?
               WHERE id=? AND status IN ('queued','pending_review')""",
            (slot_at, time.time(), job_id),
        )
        return cur.rowcount == 1

    def approve(self, job_id: int) -> bool:
        cur = self._exec("UPDATE jobs SET status='queued', updated_at=? WHERE id=? AND status='pending_review'",
                         (time.time(), job_id))
        return cur.rowcount == 1

    def reject(self, job_id: int) -> bool:
        cur = self._exec(
            "UPDATE jobs SET status='rejected', updated_at=? WHERE id=? AND status IN ('pending_review','queued')",
            (time.time(), job_id),
        )
        return cur.rowcount == 1

    def finish(self, job_id: int, result: dict, attempts: int, published_at: float | None = None) -> None:
        now = time.time()
        self._exec("""UPDATE jobs SET status='done', result=?, error=NULL, attempts=?, published_at=?, updated_at=?
                      WHERE id=?""", (json.dumps(result), attempts, published_at or now, now, job_id))

    def release(self, job_id: int, *, error: str, attempts: int, next_try_at: float | None) -> None:
        """Échec temporaire : le job retourne en file et rend son créneau."""
        self._exec("""UPDATE jobs SET status='queued', slot_at=NULL, error=?, attempts=?, next_try_at=?, updated_at=?
                      WHERE id=?""", (error, attempts, next_try_at, time.time(), job_id))

    def fail(self, job_id: int, *, error: str, attempts: int, status: str = "failed") -> None:
        self._exec("UPDATE jobs SET status=?, slot_at=NULL, error=?, attempts=?, updated_at=? WHERE id=?",
                   (status, error, attempts, time.time(), job_id))

    def requeue(self, job_id: int) -> bool:
        cur = self._exec("""UPDATE jobs SET status='queued', attempts=0, next_try_at=NULL, error=NULL, updated_at=?
                            WHERE id=? AND status IN ('failed','expired','cancelled','rejected')""",
                         (time.time(), job_id))
        return cur.rowcount == 1

    def cancel(self, job_id: int) -> bool:
        cur = self._exec(
            "UPDATE jobs SET status='cancelled', updated_at=? WHERE id=? AND status IN ('queued','pending_review')",
            (time.time(), job_id),
        )
        return cur.rowcount == 1

    def expire_old(self, account: str, older_than: float) -> int:
        return self._exec(
            """UPDATE jobs SET status='expired', updated_at=? WHERE account=? AND status='queued'
               AND clip_id IN (SELECT id FROM clips WHERE created_at < ?)""",
            (time.time(), account, older_than)).rowcount

    def used_slots(self, account: str, since: float) -> list[sqlite3.Row]:
        """Publications (faites ou en cours) depuis `since` : créneau et date effective."""
        return self._all(
            """SELECT slot_at, published_at, status FROM jobs WHERE account=? AND status IN ('done','running')
               AND COALESCE(slot_at, published_at) >= ?""", (account, since))

    def last_published(self, account: str) -> float | None:
        rows = self._all("SELECT MAX(published_at) AS t FROM jobs WHERE account=? AND status='done'", (account,))
        return rows[0]["t"] if rows else None

    def reset_running(self, account: str | None = None) -> None:
        """Un job resté 'running' (crash au démarrage précédent, thread planté) repasse en file."""
        if account:
            self._exec("UPDATE jobs SET status='queued', slot_at=NULL WHERE status='running' AND account=?",
                       (account,))
        else:
            self._exec("UPDATE jobs SET status='queued', slot_at=NULL WHERE status='running'")

    def list_jobs(self, limit: int = 100, status: str | None = None, account: str | None = None) -> list[dict]:
        where, params = [], []
        if status:
            where.append("j.status=?")
            params.append(status)
        if account:
            where.append("j.account=?")
            params.append(account)
        sql = f"""SELECT j.id, j.clip_id, j.account, j.status, j.attempts, j.slot_at, j.published_at,
                         j.result, j.error, c.file, c.purged, c.score, c.meta,
                         json_extract(c.meta, '$.title') AS title, c.created_at
                  FROM jobs j JOIN clips c ON c.id=j.clip_id
                  {'WHERE ' + ' AND '.join(where) if where else ''}
                  ORDER BY COALESCE(j.published_at, j.updated_at) DESC LIMIT ?"""
        rows = self._all(sql, (*params, limit))
        out = []
        for r in rows:
            d = dict(r)
            meta = json.loads(d.pop("meta") or "{}")
            d["hook"] = meta.get("hook", "")
            d["description"] = meta.get("description", "")
            d["hashtags"] = meta.get("hashtags", [])
            d["texts"] = meta.get("texts") or {}
            d["hook_variants"] = meta.get("hook_variants") or []
            d["result"] = json.loads(d["result"]) if d["result"] else None
            out.append(d)
        return out

    def counts(self) -> dict[str, dict[str, int]]:
        out: dict[str, dict[str, int]] = {}
        for r in self._all("SELECT account, status, COUNT(*) AS n FROM jobs GROUP BY account, status"):
            out.setdefault(r["account"], {})[r["status"]] = r["n"]
        return out

    # comptes -----------------------------------------------------------------
    def pause_account(self, account: str, until: float, error: str | None) -> None:
        self._exec("""INSERT INTO accounts_state(account, paused_until, last_error, updated_at) VALUES (?,?,?,?)
                      ON CONFLICT(account) DO UPDATE SET paused_until=excluded.paused_until,
                        last_error=excluded.last_error, updated_at=excluded.updated_at""",
                   (account, until, error, time.time()))

    def resume_account(self, account: str) -> None:
        self._exec("UPDATE accounts_state SET paused_until=NULL, updated_at=? WHERE account=?", (time.time(), account))

    def account_state(self, account: str) -> dict:
        rows = self._all("""SELECT paused_until, last_error, analytics_error, analytics_checked_at
                            FROM accounts_state WHERE account=?""", (account,))
        return dict(rows[0]) if rows else {"paused_until": None, "last_error": None, "analytics_error": None,
                                           "analytics_checked_at": None}

    def set_analytics_state(self, account: str, error: str | None, checked_at: float | None = None) -> None:
        now = time.time()
        self._exec("""INSERT INTO accounts_state(account, analytics_error, analytics_checked_at, updated_at)
                      VALUES (?,?,?,?)
                      ON CONFLICT(account) DO UPDATE SET analytics_error=excluded.analytics_error,
                        analytics_checked_at=excluded.analytics_checked_at, updated_at=excluded.updated_at""",
                   (account, error, checked_at or now, now))

    # jetons ------------------------------------------------------------------
    def _encode_token(self, data: dict) -> str:
        raw = json.dumps(data)
        if self._fernet is None:
            return raw
        return ENC_PREFIX + self._fernet.encrypt(raw.encode("utf-8")).decode("ascii")

    def _decode_token(self, stored: str) -> dict:
        if stored.startswith(ENC_PREFIX):
            if self._fernet is None:
                raise RuntimeError("Jeton OAuth chiffré dans la base : définir la clé de chiffrement (VIDEOCAM_TOKENS_KEY)")
            raw = self._fernet.decrypt(stored.removeprefix(ENC_PREFIX).encode("ascii")).decode("utf-8")
            return json.loads(raw)
        return json.loads(stored)

    # ------------------------------------------------------------------ comptes (source de vérité)
    def account_rows(self, include_deleted: bool = False) -> list[dict]:
        rows = self._all("SELECT * FROM accounts" + ("" if include_deleted else " WHERE deleted=0") +
                         " ORDER BY created_at, name")
        out = []
        for r in rows:
            d = dict(r)
            d["settings"] = json.loads(d["settings"])
            d["profile"] = json.loads(d["profile"]) if d["profile"] else None
            out.append(d)
        return out

    def account_row(self, name: str) -> dict | None:
        return next((r for r in self.account_rows(include_deleted=True) if r["name"] == name), None)

    def save_account(self, name: str, platform: str, settings: dict, *, source: str = "dashboard",
                     configured: bool = True) -> None:
        now = time.time()
        self._exec("""INSERT INTO accounts(name, platform, settings, source, configured, deleted, created_at,
                                           updated_at) VALUES (?,?,?,?,?,0,?,?)
                      ON CONFLICT(name) DO UPDATE SET platform=excluded.platform, settings=excluded.settings,
                        source=excluded.source, configured=excluded.configured, deleted=0,
                        updated_at=excluded.updated_at""",
                   (name, platform, json.dumps(settings), source, int(configured), now, now))

    def set_account_profile(self, name: str, profile: dict | None) -> None:
        self._exec("UPDATE accounts SET profile=?, updated_at=? WHERE name=?",
                   (json.dumps(profile) if profile else None, time.time(), name))

    def mark_account_deleted(self, name: str) -> int:
        """Supprime un compte : jeton effacé, jobs en attente annulés, ligne gardée (pas de réimport YAML)."""
        now = time.time()
        with self._lock:
            self.conn.execute("UPDATE accounts SET deleted=1, updated_at=? WHERE name=?", (now, name))
            self.conn.execute("DELETE FROM tokens WHERE account=?", (name,))
            cur = self.conn.execute(
                """UPDATE jobs SET status='cancelled', error='compte supprimé', updated_at=?
                   WHERE account=? AND status IN ('queued','pending_review')""", (now, name))
            self.conn.commit()
            return cur.rowcount

    def delete_token(self, account: str) -> None:
        self._exec("DELETE FROM tokens WHERE account=?", (account,))

    def get_token(self, account: str) -> dict | None:
        rows = self._all("SELECT data FROM tokens WHERE account=?", (account,))
        return self._decode_token(rows[0]["data"]) if rows else None

    def save_token(self, account: str, data: dict) -> None:
        self._exec("""INSERT INTO tokens(account, data, updated_at) VALUES (?,?,?)
                      ON CONFLICT(account) DO UPDATE SET data=excluded.data, updated_at=excluded.updated_at""",
                   (account, self._encode_token(data), time.time()))

    # PC appairés ------------------------------------------------------------
    def add_pairing_code(self, code_hash: str, expires_at: float) -> None:
        self._exec("DELETE FROM pairing_codes WHERE expires_at < ?", (time.time(),))
        self._exec("INSERT OR REPLACE INTO pairing_codes(code_hash, expires_at) VALUES (?,?)", (code_hash, expires_at))

    def consume_pairing_code(self, code_hash: str, now: float) -> bool:
        """Un code ne sert qu'une fois, et seulement avant son expiration."""
        with self._lock:
            row = self.conn.execute("SELECT expires_at FROM pairing_codes WHERE code_hash=?", (code_hash,)).fetchone()
            self.conn.execute("DELETE FROM pairing_codes WHERE code_hash=?", (code_hash,))
            self.conn.commit()
        return row is not None and row["expires_at"] >= now

    def add_worker(self, worker_id: str, name: str, token_hash: str) -> None:
        self._exec("INSERT INTO workers(id, name, token_hash, created_at) VALUES (?,?,?,?)",
                   (worker_id, name, token_hash, time.time()))

    def worker(self, worker_id: str) -> dict | None:
        rows = self._all("SELECT * FROM workers WHERE id=? AND revoked=0", (worker_id,))
        return dict(rows[0]) if rows else None

    def worker_by_token(self, token_hash: str) -> dict | None:
        rows = self._all("SELECT * FROM workers WHERE token_hash=? AND revoked=0", (token_hash,))
        return dict(rows[0]) if rows else None

    def workers(self) -> list[dict]:
        out = []
        for r in self._all("SELECT * FROM workers WHERE revoked=0 ORDER BY created_at"):
            d = dict(r)
            d["heartbeat"] = json.loads(d["heartbeat"]) if d["heartbeat"] else None
            d.pop("token_hash", None)
            out.append(d)
        return out

    def worker_heartbeat(self, worker_id: str, data: dict, now: float) -> None:
        self._exec("UPDATE workers SET last_seen=?, heartbeat=? WHERE id=?",
                   (now, json.dumps(data, ensure_ascii=False), worker_id))

    def revoke_worker(self, worker_id: str) -> bool:
        return bool(self._exec("UPDATE workers SET revoked=1 WHERE id=? AND revoked=0", (worker_id,)).rowcount)

    def get_setting(self, key: str) -> dict | None:
        rows = self._all("SELECT value, updated_at FROM settings WHERE key=?", (key,))
        return {"value": rows[0]["value"], "updated_at": rows[0]["updated_at"]} if rows else None

    def set_setting(self, key: str, value: str) -> None:
        self._exec("""INSERT INTO settings(key, value, updated_at) VALUES (?,?,?)
                      ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at""",
                   (key, value, time.time()))

    def add_usage(self, day: str, bucket: str, n: int = 1) -> int:
        with self._lock:
            self.conn.execute("""INSERT INTO api_usage(day, bucket, used) VALUES (?,?,?)
                                 ON CONFLICT(day, bucket) DO UPDATE SET used = used + excluded.used""", (day, bucket, n))
            self.conn.commit()
            return int(self.conn.execute("SELECT used FROM api_usage WHERE day=? AND bucket=?",
                                         (day, bucket)).fetchone()["used"])

    def set_usage(self, day: str, bucket: str, used: int) -> None:
        self._exec("""INSERT INTO api_usage(day, bucket, used) VALUES (?,?,?)
                      ON CONFLICT(day, bucket) DO UPDATE SET used = MAX(used, excluded.used)""", (day, bucket, used))

    def usage(self, day: str, bucket: str) -> int:
        rows = self._all("SELECT used FROM api_usage WHERE day=? AND bucket=?", (day, bucket))
        return int(rows[0]["used"]) if rows else 0

    def published_on(self, account: str, since: float) -> int:
        rows = self._all("SELECT COUNT(*) AS n FROM jobs WHERE account=? AND status='done' AND published_at >= ?",
                         (account, since))
        return int(rows[0]["n"])

    def views_by_publication(self, account: str, since: float) -> list[tuple[float, int]]:
        rows = self._all("""SELECT j.published_at, m.views FROM jobs j JOIN metrics m ON m.job_id=j.id
                            WHERE j.account=? AND j.status='done' AND j.published_at >= ?""", (account, since))
        return [(float(r["published_at"]), int(r["views"])) for r in rows]

    def pending_jobs_for_clip(self, clip_id: int) -> list[int]:
        return [r["id"] for r in self._all("SELECT id FROM jobs WHERE clip_id=? AND status='pending_review'", (clip_id,))]

    def first_published(self, account: str) -> float | None:
        rows = self._all("SELECT MIN(published_at) AS t FROM jobs WHERE account=? AND status='done'", (account,))
        return rows[0]["t"] if rows else None

    def published_count(self, account: str) -> int:
        rows = self._all("SELECT COUNT(*) AS n FROM jobs WHERE account=? AND status='done'", (account,))
        return int(rows[0]["n"]) if rows else 0

    def fingerprints(self, since: float) -> list[tuple[int, str | None, list[str]]]:
        """(id, clip_key, empreintes) des clips de la bibliothèque reçus depuis `since`."""
        out = []
        for r in self._all("SELECT id, clip_key, meta FROM clips WHERE purged=0 AND created_at >= ?", (since,)):
            hashes = json.loads(r["meta"]).get("phash") or []
            if hashes:
                out.append((r["id"], r["clip_key"], hashes))
        return out

    def jobs_created_since(self, since: float) -> dict[str, int]:
        """Clips arrivés dans la file de chaque compte depuis `since` (hors annulations)."""
        rows = self._all("""SELECT account, COUNT(*) AS n FROM jobs WHERE created_at >= ? AND status != 'cancelled'
                            GROUP BY account""", (since,))
        return {r["account"]: r["n"] for r in rows}

    def save_state(self, state: str, account: str) -> None:
        self._exec("INSERT INTO oauth_states(state, account, created_at) VALUES (?,?,?)",
                   (state, account, time.time()))

    def pop_state(self, state: str) -> str | None:
        rows = self._all("SELECT account, created_at FROM oauth_states WHERE state=?", (state,))
        self._exec("DELETE FROM oauth_states WHERE state=? OR created_at < ?", (state, time.time() - 3600))
        if rows and time.time() - rows[0]["created_at"] < 900:
            return rows[0]["account"]
        return None

    # analytics ---------------------------------------------------------------
    def published_jobs_since(self, since: float, limit: int = 200) -> list[sqlite3.Row]:
        return self._all(
            """SELECT id, account, result, published_at FROM jobs
               WHERE status='done' AND result IS NOT NULL AND COALESCE(published_at, updated_at) >= ?
               ORDER BY published_at DESC LIMIT ?""",
            (since, limit),
        )

    def update_result(self, job_id: int, updates: dict, drop: tuple[str, ...] = ()) -> None:
        """Met à jour le résultat JSON d'un job publié (ex. brouillon TikTok publié depuis l'appli)."""
        with self._lock:
            row = self.conn.execute("SELECT result FROM jobs WHERE id=?", (job_id,)).fetchone()
            if row is None:
                return
            res = json.loads(row["result"] or "{}")
            for key in drop:
                res.pop(key, None)
            res.update(updates)
            self.conn.execute("UPDATE jobs SET result=? WHERE id=?", (json.dumps(res), job_id))
            self.conn.commit()

    def mark_metrics_unavailable(self, job_id: int, reason: str) -> None:
        """Annote le résultat d'un job publié dont la plateforme ne donne pas de statistiques."""
        with self._lock:
            row = self.conn.execute("SELECT result FROM jobs WHERE id=?", (job_id,)).fetchone()
            if row is None:
                return
            res = json.loads(row["result"] or "{}")
            res["metrics_unavailable"] = reason
            self.conn.execute("UPDATE jobs SET result=? WHERE id=?", (json.dumps(res), job_id))
            self.conn.commit()

    def save_metrics(self, job_id: int, *, views: int, likes: int, comments: int,
                     fetched_at: float | None = None) -> None:
        self._exec(
            """INSERT INTO metrics(job_id, views, likes, comments, fetched_at) VALUES (?,?,?,?,?)
               ON CONFLICT(job_id) DO UPDATE SET views=excluded.views, likes=excluded.likes,
                 comments=excluded.comments, fetched_at=excluded.fetched_at""",
            (job_id, int(views), int(likes), int(comments), fetched_at or time.time()),
        )

    def top_performers(self, limit: int = 10, account: str | None = None) -> list[dict]:
        where = "WHERE j.account=?" if account else ""
        params: tuple = (account, limit) if account else (limit,)
        rows = self._all(
            f"""SELECT j.id AS job_id, j.account, j.published_at, j.result,
                       c.score, json_extract(c.meta, '$.title') AS title,
                       m.views, m.likes, m.comments, m.fetched_at
                FROM metrics m
                JOIN jobs j ON j.id = m.job_id
                JOIN clips c ON c.id = j.clip_id
                {where}
                ORDER BY m.views DESC, m.likes DESC LIMIT ?""",
            params,
        )
        out = []
        for r in rows:
            d = dict(r)
            res = json.loads(d.pop("result") or "{}")
            d["url"] = res.get("url")
            out.append(d)
        return out

    def analytics_summary(self) -> dict:
        totals = self._all(
            """SELECT COUNT(*) AS tracked, COALESCE(SUM(views), 0) AS views,
                      COALESCE(SUM(likes), 0) AS likes, COALESCE(SUM(comments), 0) AS comments
               FROM metrics"""
        )[0]
        buckets = self._all(
            """SELECT CASE WHEN c.score >= 85 THEN '85+'
                           WHEN c.score >= 70 THEN '70-84'
                           ELSE '<70' END AS bucket,
                      COUNT(*) AS clips,
                      ROUND(AVG(m.views), 1) AS avg_views,
                      ROUND(AVG(m.likes), 1) AS avg_likes
               FROM metrics m
               JOIN jobs j ON j.id = m.job_id
               JOIN clips c ON c.id = j.clip_id
               GROUP BY bucket
               ORDER BY bucket DESC"""
        )
        unavailable = self._all(
            """SELECT COUNT(*) AS n FROM jobs WHERE status='done'
               AND json_extract(result, '$.metrics_unavailable') IS NOT NULL""")[0]["n"]
        return {**dict(totals), "unavailable": unavailable, "by_score": [dict(b) for b in buckets]}
