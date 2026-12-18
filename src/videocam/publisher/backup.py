"""Sauvegarde quotidienne chiffrée de la base du VPS (comptes, jetons, files, statistiques)."""

from __future__ import annotations

import base64
import hashlib
import logging
import sqlite3
import tempfile
import time
from pathlib import Path

log = logging.getLogger(__name__)

SUFFIX = ".db.enc"


def _fernet(secret: str):
    from cryptography.fernet import Fernet

    return Fernet(base64.urlsafe_b64encode(hashlib.sha256(("backup:" + secret).encode("utf-8")).digest()))


def backup_database(conn: sqlite3.Connection, out_dir: Path, secret: str, keep: int = 14,
                    now: float | None = None) -> Path:
    """Copie cohérente de la base (API de sauvegarde SQLite, sans arrêter le service), chiffrée, puis
    suppression des plus anciennes au-delà de `keep`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime(now or time.time()))
    with tempfile.TemporaryDirectory() as tmp:
        snap = Path(tmp) / "snapshot.db"
        dest = sqlite3.connect(snap)
        try:
            conn.backup(dest)
        finally:
            dest.close()
        data = _fernet(secret).encrypt(snap.read_bytes())
    path = out_dir / f"publisher-{stamp}{SUFFIX}"
    tmp_path = path.with_suffix(".part")
    tmp_path.write_bytes(data)
    tmp_path.chmod(0o600)
    tmp_path.replace(path)
    for old in sorted(out_dir.glob(f"publisher-*{SUFFIX}"))[:-keep]:
        old.unlink(missing_ok=True)
    log.info("sauvegarde chiffrée de la base : %s", path.name)
    return path


def restore_backup(path: Path, out: Path, secret: str) -> Path:
    """Déchiffre une sauvegarde vers `out` (à arrêter le service avant de remplacer publisher.db)."""
    data = _fernet(secret).decrypt(path.read_bytes())
    out.write_bytes(data)
    sqlite3.connect(out).execute("PRAGMA integrity_check").fetchone()
    return out
