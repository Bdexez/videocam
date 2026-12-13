"""Récupération des vidéos avec yt-dlp.

Stratégie pour limiter la bande passante et le temps :
1. métadonnées seules (dont la heatmap « moments les plus revus ») ;
2. piste audio seule -> transcription -> sélection des moments forts ;
3. vidéo complète uniquement si au moins un clip a été retenu.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path

import yt_dlp

from .config import Channel, IngestConfig, SourcesConfig
from .models import VideoMeta

log = logging.getLogger(__name__)


def _base_opts(cfg: IngestConfig) -> dict:
    opts: dict = {
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
        "retries": 5,
        "fragment_retries": 10,
        "concurrent_fragment_downloads": 4,
        "socket_timeout": 30,
    }
    if cfg.cookies_file:
        opts["cookiefile"] = cfg.cookies_file
    return opts


def _channel_videos_url(url: str) -> str:
    url = url.rstrip("/")
    if "list=" in url or url.endswith(("/videos", "/streams")):
        return url
    return url + "/videos"


def list_new_videos(channel: Channel, sources: SourcesConfig, cfg: IngestConfig) -> list[str]:
    """URLs des dernières vidéos longues d'une chaîne (extraction « à plat », très rapide)."""
    opts = _base_opts(cfg) | {
        "extract_flat": "in_playlist",
        "playlistend": max(sources.max_videos_per_poll * 3, 10),
    }
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(_channel_videos_url(channel.url), download=False)
    urls: list[str] = []
    for entry in info.get("entries") or []:
        if not entry or not entry.get("id"):
            continue
        duration = entry.get("duration")
        if duration and not (sources.min_duration_s <= duration <= sources.max_duration_s):
            continue
        if entry.get("live_status") in {"is_live", "is_upcoming"}:
            continue
        urls.append(entry.get("url") or f"https://www.youtube.com/watch?v={entry['id']}")
        if len(urls) >= sources.max_videos_per_poll:
            break
    return urls


def fetch_meta(url: str, cfg: IngestConfig) -> VideoMeta:
    with yt_dlp.YoutubeDL(_base_opts(cfg)) as ydl:
        info = ydl.extract_info(url, download=False)
    return VideoMeta(
        id=info["id"],
        url=info.get("webpage_url") or url,
        title=info.get("title") or "",
        channel=info.get("channel") or info.get("uploader") or "",
        channel_url=info.get("channel_url") or info.get("uploader_url") or "",
        duration=float(info.get("duration") or 0),
        upload_date=info.get("upload_date"),
        heatmap=info.get("heatmap") or [],
    )


def is_too_old(meta: VideoMeta, max_age_days: int) -> bool:
    if not meta.upload_date:
        return False
    uploaded = datetime.strptime(meta.upload_date, "%Y%m%d").replace(tzinfo=timezone.utc)
    return datetime.now(timezone.utc) - uploaded > timedelta(days=max_age_days)


def _download(url: str, opts: dict) -> Path:
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=True)
    downloads = info.get("requested_downloads") or []
    if downloads and downloads[0].get("filepath"):
        return Path(downloads[0]["filepath"])
    return Path(yt_dlp.YoutubeDL(opts).prepare_filename(info))


def download_audio(meta: VideoMeta, out_dir: Path, cfg: IngestConfig) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    opts = _base_opts(cfg) | {
        "format": "bestaudio[ext=m4a]/bestaudio/best",
        "outtmpl": str(out_dir / f"{meta.id}.audio.%(ext)s"),
    }
    path = _download(meta.url, opts)
    log.info("audio téléchargé : %s", path.name)
    return path


def video_format(cfg: IngestConfig) -> str:
    h = cfg.max_height
    avc = f"bv*[height<={h}][vcodec^=avc1]+ba[ext=m4a]/" if cfg.prefer_avc else ""
    return f"{avc}bv*[height<={h}]+ba/b[height<={h}]/b"


def download_video(meta: VideoMeta, out_dir: Path, cfg: IngestConfig) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    opts = _base_opts(cfg) | {
        "format": video_format(cfg),
        "merge_output_format": "mp4",
        "outtmpl": str(out_dir / f"{meta.id}.video.%(ext)s"),
    }
    path = _download(meta.url, opts)
    log.info("vidéo téléchargée : %s", path.name)
    return path


def heatmap_peaks(heatmap: list[dict], top: int = 8, min_gap: float = 30.0) -> list[tuple[float, float, float]]:
    """Pics de la courbe « les plus revus » : (début, fin, intensité 0-1), espacés d'au moins min_gap s."""
    points = sorted(
        (p for p in heatmap if p.get("value") is not None),
        key=lambda p: p["value"],
        reverse=True,
    )
    peaks: list[tuple[float, float, float]] = []
    for p in points:
        start, end = float(p["start_time"]), float(p["end_time"])
        if all(abs(start - s) >= min_gap for s, _, _ in peaks):
            peaks.append((start, end, float(p["value"])))
        if len(peaks) >= top:
            break
    return sorted(peaks)
