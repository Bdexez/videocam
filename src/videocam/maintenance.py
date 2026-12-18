"""Maintenance autonome du PC : mise à jour de yt-dlp avec canari et retour arrière, détection des blocages
anti-robot de YouTube (alerte et ralentissement), budget LLM, ménage du disque.

Choix assumé : aucun fournisseur de PO token n'est installé ni piloté ici. Le guide yt-dlp les présente comme
le moyen de passer le contrôle anti-robot de YouTube ; videocam se contente de détecter le blocage, de
ralentir et de prévenir, sans contourner la détection.
"""

from __future__ import annotations

import logging
import shutil
import subprocess
import sys
import time
from importlib import metadata
from pathlib import Path

import httpx

log = logging.getLogger(__name__)

BOT_MARKERS = ("confirm you're not a bot", "confirm you’re not a bot", "sign in to confirm", "http error 429",
               "too many requests", "rate-limited", "rate limited", "try again later")


def is_bot_block(exc: BaseException | str) -> bool:
    """Erreur yt-dlp due à un contrôle anti-robot ou à une limite de débit de YouTube."""
    text = str(exc).lower()
    return any(m in text for m in BOT_MARKERS)


def backoff_hours(strikes: int) -> float:
    """Pause après `strikes` blocages consécutifs : 1 h, 2 h, 4 h… plafonnée à 24 h."""
    return float(min(24, 2 ** max(0, strikes - 1)))


# --------------------------------------------------------------------------- yt-dlp

def installed_ytdlp() -> str | None:
    try:
        return metadata.version("yt-dlp")
    except metadata.PackageNotFoundError:
        return None


def latest_ytdlp(client: httpx.Client | None = None) -> str:
    r = (client or httpx).get("https://pypi.org/pypi/yt-dlp/json", timeout=20)
    r.raise_for_status()
    return str(r.json()["info"]["version"])


def _run(cmd: list[str], timeout: float) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


def pip_install(version: str, run=_run) -> bool:
    res = run([sys.executable, "-m", "pip", "install", "--quiet", f"yt-dlp[default]=={version}"], 600)
    if res.returncode != 0:
        log.error("installation de yt-dlp %s impossible : %s", version, (res.stderr or "")[-500:])
    return res.returncode == 0


def canary(url: str, run=_run, cookies_file: str | None = None) -> tuple[bool, str]:
    """Lit les métadonnées d'une vidéo connue avec le yt-dlp fraîchement installé (nouveau processus)."""
    cmd = [sys.executable, "-m", "yt_dlp", "--dump-single-json", "--skip-download", "--no-warnings", url]
    if cookies_file:
        cmd[4:4] = ["--cookies", cookies_file]
    try:
        res = run(cmd, 180)
    except subprocess.TimeoutExpired:
        return False, "délai dépassé"
    if res.returncode == 0 and '"id"' in (res.stdout or ""):
        return True, ""
    return False, (res.stderr or res.stdout or "").strip()[-300:]


def update_ytdlp(canary_url: str, *, run=_run, latest: str | None = None, current: str | None = None,
                 cookies_file: str | None = None) -> dict:
    """Met yt-dlp à jour si une version plus récente existe, vérifie qu'elle lit une vidéo connue, sinon
    revient à la version précédente. Renvoie {"action": none|updated|rolled_back|failed, ...}."""
    current = current or installed_ytdlp()
    try:
        latest = latest or latest_ytdlp()
    except Exception as exc:
        return {"action": "none", "error": f"PyPI injoignable : {exc}", "current": current}
    if not latest or latest == current:
        return {"action": "none", "current": current}
    if not pip_install(latest, run):
        return {"action": "failed", "current": current, "latest": latest, "error": "installation impossible"}
    ok, detail = canary(canary_url, run, cookies_file)
    if ok:
        log.info("yt-dlp mis à jour : %s -> %s (canari réussi)", current, latest)
        return {"action": "updated", "previous": current, "current": latest}
    log.error("yt-dlp %s échoue sur le canari (%s) : retour à %s", latest, detail, current)
    if current:
        pip_install(current, run)
    return {"action": "rolled_back", "current": current, "rejected": latest, "error": detail}


# --------------------------------------------------------------------------- disque

def _files(root: Path) -> list[Path]:
    return [p for p in root.rglob("*") if p.is_file()] if root.exists() else []


def disk_cleanup(workdir: Path, *, max_gb: float, keep_paths: set[str], keep_media: bool, now: float | None = None,
                 log_removed: bool = True) -> dict:
    """Ménage du dossier de travail : fichiers temporaires de plus d'un jour, sources de plus de deux jours
    (sauf keep_media), MP4 refusés de plus de 14 jours, puis, au-delà de `max_gb`, les plus anciens fichiers
    de media/, clips/ et du cache des transcriptions. Un clip pas encore envoyé (`keep_paths`) n'est jamais
    supprimé. Renvoie {"removed", "freed_mb", "total_gb"}."""
    now = now or time.time()
    removed: list[Path] = []

    def drop(p: Path) -> None:
        if str(p) in keep_paths or str(p.resolve()) in keep_paths:
            return
        try:
            size = p.stat().st_size
            p.unlink()
            removed.append(p)
            freed[0] += size
        except OSError:
            pass

    freed = [0]
    rules = [(workdir / "work", 86400), (workdir / "clips" / "rejected", 14 * 86400)]
    if not keep_media:
        rules.append((workdir / "media", 2 * 86400))
    for folder, age in rules:
        for p in _files(folder):
            if now - p.stat().st_mtime > age:
                drop(p)
    pool = [p for folder in ("media", "clips", "transcripts") for p in _files(workdir / folder)]
    total = sum(p.stat().st_size for p in _files(workdir))
    cap = max_gb * 1024 ** 3
    for p in sorted(pool, key=lambda x: x.stat().st_mtime):
        if total <= cap:
            break
        size = p.stat().st_size
        before = len(removed)
        drop(p)
        if len(removed) > before:
            total -= size
    if removed and log_removed:
        log.info("ménage du disque : %d fichier(s), %.0f Mo libérés", len(removed), freed[0] / 1e6)
    return {"removed": len(removed), "freed_mb": round(freed[0] / 1e6, 1), "total_gb": round(total / 1024 ** 3, 2)}


def free_gb(path: Path) -> float:
    path.mkdir(parents=True, exist_ok=True)
    return round(shutil.disk_usage(path).free / 1024 ** 3, 1)
