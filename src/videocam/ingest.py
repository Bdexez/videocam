"""Récupération des vidéos avec yt-dlp.

Stratégie pour limiter la bande passante et le temps :
1. métadonnées seules (dont la heatmap « moments les plus revus ») ;
2. piste audio seule -> transcription -> sélection des moments forts ;
3. vidéo complète uniquement si au moins un clip a été retenu.
"""

from __future__ import annotations

import hashlib
import json
import logging
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import yt_dlp

from .config import Channel, IngestConfig, LocalSource, SearchSource, SourcesConfig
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
    if "list=" in url or url.endswith(("/videos", "/streams", "/podcasts", "/featured")):
        return url
    return url + "/videos"


@dataclass
class Entry:
    id: str
    url: str


def list_new_videos(channel: Channel, sources: SourcesConfig, cfg: IngestConfig, *, depth: int | None = None,
                    keep: Callable[[str], bool] | None = None) -> list[Entry]:
    """Dernières vidéos longues d'une chaîne ou playlist (extraction « à plat », très rapide). `depth` et
    `keep` servent au fonds de catalogue : on remonte plus loin en ne gardant que les vidéos pas encore vues."""
    opts = _base_opts(cfg) | {
        "extract_flat": "in_playlist",
        "playlistend": depth or max(sources.max_videos_per_poll * 3, 10),
    }
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(_channel_videos_url(channel.url), download=False)
    out: list[Entry] = []
    for entry in info.get("entries") or []:
        if not entry or not entry.get("id"):
            continue
        duration = entry.get("duration")
        if duration and not (sources.min_duration_s <= duration <= sources.max_duration_s):
            continue
        if entry.get("live_status") in {"is_live", "is_upcoming"}:
            continue
        if keep is not None and not keep(entry["id"]):
            continue
        out.append(Entry(entry["id"], entry.get("url") or f"https://www.youtube.com/watch?v={entry['id']}"))
        if len(out) >= sources.max_videos_per_poll:
            break
    return out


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
        description=(info.get("description") or "")[:2000],
        license=info.get("license") or None,
    )


def is_creative_commons(meta: VideoMeta) -> bool:
    """Licence Creative Commons déclarée par l'auteur (yt-dlp : « Creative Commons Attribution license »)."""
    return "creative commons" in (meta.license or "").lower()


YOUTUBE_SEARCH = "https://www.googleapis.com/youtube/v3/search"


def search_creative_commons(src: SearchSource, api_key: str, page_token: str | None = None,
                            client: httpx.Client | None = None) -> tuple[list[Entry], str | None]:
    """Vidéos sous licence Creative Commons d'une recherche, par l'API YouTube Data officielle
    (search.list, 1 unité de quota, 100 appels par jour au plus). Renvoie (vidéos, page suivante)."""
    params: dict = {"part": "snippet", "type": "video", "videoLicense": "creativeCommon", "q": src.query,
                    "maxResults": src.max_results, "safeSearch": "strict", "key": api_key}
    if src.duration != "any":
        params["videoDuration"] = src.duration
    if src.lang:
        params["relevanceLanguage"] = src.lang
    if page_token:
        params["pageToken"] = page_token
    r = (client or httpx).get(YOUTUBE_SEARCH, params=params, timeout=30)
    if r.status_code >= 400:
        raise RuntimeError(f"recherche YouTube refusée ({r.status_code}) : {r.text[:300]}")
    data = r.json()
    out = []
    for item in data.get("items") or []:
        vid = (item.get("id") or {}).get("videoId")
        if vid and (item.get("snippet") or {}).get("liveBroadcastContent", "none") == "none":
            out.append(Entry(vid, f"https://www.youtube.com/watch?v={vid}"))
    return out, data.get("nextPageToken")


def is_too_old(meta: VideoMeta, max_age_days: int) -> bool:
    if not meta.upload_date:
        return False
    uploaded = datetime.strptime(meta.upload_date, "%Y%m%d").replace(tzinfo=timezone.utc)
    return datetime.now(timezone.utc) - uploaded > timedelta(days=max_age_days)


def _extract_with_retry(url: str, opts: dict, attempts: int = 3) -> dict:
    """yt-dlp + nouvelles tentatives : les URL googlevideo renvoient parfois un 403 passager, et en mode
    sections c'est ffmpeg qui télécharge, sans les relances internes de yt-dlp."""
    for attempt in range(1, attempts + 1):
        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                return ydl.extract_info(url, download=True)
        except yt_dlp.utils.DownloadError as exc:
            if attempt == attempts:
                raise
            log.warning("téléchargement en échec (%s), essai %d/%d", str(exc)[:200], attempt + 1, attempts)
            time.sleep(5 * attempt)
    raise AssertionError("inatteignable")


def _download(url: str, opts: dict) -> Path:
    info = _extract_with_retry(url, opts)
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


def video_format(cfg: IngestConfig, max_height: int | None = None) -> str:
    """Sélecteur yt-dlp. Au-dessus de 1080p, YouTube ne propose que du VP9/AV1 : `prefer_avc` ne vaut que
    jusqu'en 1080p, et la chaîne se termine par le choix habituel ≤ 1080p en repli."""
    h = max_height or cfg.max_height
    base = min(h, 1080)
    avc = f"bv*[height<={base}][vcodec^=avc1]+ba[ext=m4a]/" if cfg.prefer_avc else ""
    chain = f"{avc}bv*[height<={base}]+ba/b[height<={base}]/b"
    return f"bv*[height<={h}][height>1080]+ba/{chain}" if h > 1080 else chain


def download_video(meta: VideoMeta, out_dir: Path, cfg: IngestConfig, max_height: int | None = None) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    opts = _base_opts(cfg) | {
        "format": video_format(cfg, max_height),
        "merge_output_format": "mp4",
        "outtmpl": str(out_dir / f"{meta.id}.video.%(ext)s"),
    }
    path = _download(meta.url, opts)
    log.info("vidéo téléchargée : %s", path.name)
    return path


def plan_sections(spans: list[tuple[float, float]], duration: float, cfg: IngestConfig,
                  merge_gap: float = 8.0) -> list[tuple[float, float]] | None:
    """Plages à télécharger (avec marge, fusionnées) ou None s'il vaut mieux prendre la vidéo entière."""
    if cfg.download_mode == "full" or not spans:
        return None
    pad = cfg.section_padding_s
    ranges: list[list[float]] = []
    for a, b in sorted(spans):
        a, b = max(0.0, a - pad), (b + pad if duration <= 0 else min(duration, b + pad))
        if ranges and a - ranges[-1][1] <= merge_gap:
            ranges[-1][1] = max(ranges[-1][1], b)
        else:
            ranges.append([a, b])
    covered = sum(b - a for a, b in ranges)
    if cfg.download_mode == "auto" and (duration <= 0 or covered / duration > cfg.sections_max_ratio):
        return None
    return [(round(a, 3), round(b, 3)) for a, b in ranges]


@dataclass
class MediaPart:
    """Fichier vidéo couvrant [offset, offset + durée] de la vidéo d'origine."""

    path: Path
    offset: float = 0.0
    end: float | None = None

    def covers(self, start: float, end: float) -> bool:
        return start >= self.offset - 0.01 and (self.end is None or end <= self.end + 0.01)


def download_sections(meta: VideoMeta, ranges: list[tuple[float, float]], out_dir: Path,
                      cfg: IngestConfig, max_height: int | None = None) -> list[MediaPart]:
    """Ne télécharge que les plages utiles. yt-dlp passe alors par ffmpeg (`-ss` en entrée + copie) :
    le fichier obtenu démarre exactement à la plage demandée (edit list MP4), à l'image près."""
    out_dir.mkdir(parents=True, exist_ok=True)
    before = {p for p in out_dir.glob(f"{meta.id}.video.*")}
    opts = _base_opts(cfg) | {
        "format": video_format(cfg, max_height),
        "merge_output_format": "mp4",
        "outtmpl": str(out_dir / f"{meta.id}.video.%(section_start)d-%(section_end)d.%(ext)s"),
        "download_ranges": lambda _info, _ydl: [{"start_time": a, "end_time": b} for a, b in ranges],
    }
    parts: list[MediaPart] = []
    try:
        info = _extract_with_retry(meta.url, opts)
        for d in info.get("requested_downloads") or []:
            if d.get("filepath") and Path(d["filepath"]).exists():
                parts.append(MediaPart(Path(d["filepath"]), float(d.get("section_start") or 0.0),
                                       d.get("section_end")))
        if len(parts) != len(ranges):
            raise RuntimeError(f"{len(parts)}/{len(ranges)} sections téléchargées pour {meta.id}")
    except BaseException:
        for part in parts:
            part.path.unlink(missing_ok=True)
        for p in out_dir.glob(f"{meta.id}.video.*"):
            if p not in before:
                p.unlink(missing_ok=True)
        raise
    log.info("%d section(s) téléchargée(s) (%.0f s sur %.0f s)", len(parts),
             sum(b - a for a, b in ranges), meta.duration)
    return parts


# --------------------------------------------------------------------------- sources locales


def _probe_duration(path: Path) -> float:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", str(path)],
                         capture_output=True, text=True, check=True).stdout
    return float(json.loads(out).get("format", {}).get("duration") or 0.0)


def local_id(path: Path) -> str:
    st = path.stat()
    digest = hashlib.sha1(f"{path.resolve()}|{st.st_size}|{int(st.st_mtime)}".encode()).hexdigest()
    return f"local-{digest[:12]}"


def list_local_videos(src: LocalSource, sources: SourcesConfig) -> list[Path]:
    """Vidéos du dossier surveillé assez anciennes pour ne plus être en cours de copie."""
    if not src.path.is_dir():
        log.warning("dossier source introuvable : %s", src.path)
        return []
    now = time.time()
    files = {f for pattern in src.patterns for f in src.path.glob(pattern) if f.is_file()}
    return sorted((f for f in files if now - f.stat().st_mtime >= src.min_age_s), key=lambda f: f.stat().st_mtime)


def local_meta(path: Path) -> VideoMeta:
    path = path.resolve()
    return VideoMeta(id=local_id(path), url=path.as_uri(), title=path.stem.replace("_", " "),
                     channel="", channel_url="", duration=_probe_duration(path), local_path=str(path))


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
