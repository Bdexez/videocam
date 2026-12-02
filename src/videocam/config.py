"""Configuration : un fichier YAML par machine (worker sur le PC, publisher sur le VPS).

Les secrets ne sont jamais dans le YAML : ils viennent des variables d'environnement
(ANTHROPIC_API_KEY, VIDEOCAM_TOKEN, YOUTUBE_*, TIKTOK_*, INSTAGRAM_*).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field


class Channel(BaseModel):
    url: str
    name: str | None = None
    lang: str | None = None  # code ISO ("fr", "en"...). None = détection auto par Whisper


class SourcesConfig(BaseModel):
    channels: list[Channel] = Field(default_factory=list)
    poll_minutes: int = 30
    max_videos_per_poll: int = 3          # par chaîne
    min_duration_s: int = 300             # ignore les vidéos trop courtes (déjà des shorts, etc.)
    max_duration_s: int = 4 * 3600
    max_age_days: int = 7                 # ne remonte pas tout l'historique de la chaîne


class IngestConfig(BaseModel):
    max_height: int = 1080
    prefer_avc: bool = True               # H.264 se décode beaucoup plus vite que l'AV1/VP9
    cookies_file: str | None = None       # cookies.txt exporté du navigateur si YouTube bloque
    keep_media: bool = False              # supprime les vidéos sources après rendu


class TranscribeConfig(BaseModel):
    model: str = "large-v3-turbo"
    device: Literal["auto", "cuda", "cpu"] = "auto"
    compute_type: str = "auto"            # float16 sur GPU, int8 sur CPU
    batch_size: int = 16
    vad_filter: bool = True


class HighlightsConfig(BaseModel):
    model: str = "claude-sonnet-5-5"
    max_clips: int = 5
    min_score: int = 70                   # 0-100, score de potentiel viral donné par le modèle
    min_duration: float = 20.0
    max_duration: float = 60.0
    language_hint: str | None = None      # langue des titres/descriptions générés ; None = celle de la vidéo
    extra_instructions: str = ""          # ligne éditoriale de ton compte


class SubtitleStyle(BaseModel):
    font: str = "Montserrat"
    size: int = 82
    bold: bool = True
    uppercase: bool = True
    color: str = "#FFFFFF"
    highlight_color: str = "#FFE600"
    outline_color: str = "#000000"
    outline: int = 7
    max_words: int = 3
    max_chars: int = 22
    margin_v: int = 560                   # distance depuis le bas (évite l'UI TikTok/Reels)


class RenderConfig(BaseModel):
    width: int = 1080
    height: int = 1920
    fps: int = 30
    layout: Literal["auto", "crop", "blur"] = "auto"
    encoder: Literal["auto", "nvenc", "x264"] = "auto"
    quality: int = 20                     # CRF (x264) / CQ (NVENC)
    loudness_lufs: float = -14.0
    subtitles: SubtitleStyle = Field(default_factory=SubtitleStyle)
    hook_overlay: bool = True
    hook_seconds: float = 3.0
    face_sample_fps: float = 3.0


class ShipperConfig(BaseModel):
    vps_url: str | None = None            # ex. https://clips.mondomaine.fr ; None = pas d'envoi
    token_env: str = "VIDEOCAM_TOKEN"
    platforms: list[Literal["youtube", "tiktok", "instagram"]] = Field(
        default_factory=lambda: ["youtube", "tiktok", "instagram"]
    )


class WorkerConfig(BaseModel):
    workdir: Path = Path("./data")
    sources: SourcesConfig = Field(default_factory=SourcesConfig)
    ingest: IngestConfig = Field(default_factory=IngestConfig)
    transcribe: TranscribeConfig = Field(default_factory=TranscribeConfig)
    highlights: HighlightsConfig = Field(default_factory=HighlightsConfig)
    render: RenderConfig = Field(default_factory=RenderConfig)
    shipper: ShipperConfig = Field(default_factory=ShipperConfig)


# --------------------------------------------------------------------------- publisher (VPS)


class PlatformSchedule(BaseModel):
    enabled: bool = True
    slots: list[str] = Field(default_factory=lambda: ["12:30", "18:00", "21:00"])  # heure locale
    max_per_day: int = 3


class YouTubePublish(PlatformSchedule):
    privacy: Literal["public", "unlisted", "private"] = "public"
    category_id: str = "24"               # Entertainment
    add_shorts_tag: bool = True


class TikTokPublish(PlatformSchedule):
    # Tant que l'app TikTok n'a pas passé l'audit, seul SELF_ONLY est accepté.
    privacy_level: Literal["SELF_ONLY", "MUTUAL_FOLLOW_FRIENDS", "FOLLOWER_OF_CREATOR", "PUBLIC_TO_EVERYONE"] = "SELF_ONLY"
    disable_comment: bool = False
    disable_duet: bool = False
    disable_stitch: bool = False


class InstagramPublish(PlatformSchedule):
    api_version: str = "v25.0"
    share_to_feed: bool = True


class PublisherConfig(BaseModel):
    data_dir: Path = Path("./publisher-data")
    public_base_url: str = "https://clips.example.com"  # URL HTTPS publique du VPS (Instagram télécharge depuis là)
    timezone: str = "Europe/Paris"
    poll_seconds: int = 60
    max_attempts: int = 5
    credit_source: bool = True            # ajoute "Source : <chaîne> <url>" dans la description
    youtube: YouTubePublish = Field(default_factory=YouTubePublish)
    tiktok: TikTokPublish = Field(default_factory=TikTokPublish)
    instagram: InstagramPublish = Field(default_factory=InstagramPublish)


def _load_yaml(path: str | Path | None) -> dict:
    if path is None:
        return {}
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Fichier de config introuvable : {p}")
    return yaml.safe_load(p.read_text(encoding="utf-8")) or {}


def load_worker_config(path: str | Path | None) -> WorkerConfig:
    return WorkerConfig.model_validate(_load_yaml(path))


def load_publisher_config(path: str | Path | None) -> PublisherConfig:
    return PublisherConfig.model_validate(_load_yaml(path))


def require_env(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(f"Variable d'environnement manquante : {name}")
    return value
