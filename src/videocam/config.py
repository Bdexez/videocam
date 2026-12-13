"""Configuration : un fichier YAML par machine (worker sur le PC, publisher sur le VPS).

Les secrets ne sont jamais dans le YAML : ils viennent des variables d'environnement
(ANTHROPIC_API_KEY, VIDEOCAM_TOKEN, YOUTUBE_*, TIKTOK_*, INSTAGRAM_*).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, model_validator


class SourceOptions(BaseModel):
    """Réglages communs aux sources, surchargent ceux de `highlights` / `shipper`."""

    lang: str | None = None               # code ISO ("fr", "en"...). None = détection auto par Whisper
    max_clips: int | None = None          # None = valeur de highlights.max_clips
    extra_instructions: str | None = None  # ligne éditoriale propre à cette source
    accounts: list[str] | None = None     # comptes cibles sur le VPS (None = shipper.accounts)


class Channel(SourceOptions):
    url: str                              # chaîne, onglet /videos /streams /podcasts, ou playlist
    name: str | None = None


class LocalSource(SourceOptions):
    """Dossier surveillé : chaque nouvelle vidéo déposée est découpée (tes propres contenus)."""

    path: Path
    patterns: list[str] = Field(default_factory=lambda: ["*.mp4", "*.mkv", "*.mov", "*.webm"])
    min_age_s: int = 60                   # attend que le fichier ne bouge plus (copie en cours)


class SourcesConfig(BaseModel):
    channels: list[Channel] = Field(default_factory=list)
    local_dirs: list[LocalSource] = Field(default_factory=list)
    poll_minutes: int = 30
    max_videos_per_poll: int = 3          # par chaîne
    min_duration_s: int = 300             # ignore les vidéos trop courtes (déjà des shorts, etc.)
    max_duration_s: int = 4 * 3600
    max_age_days: int = 7                 # ne remonte pas tout l'historique de la chaîne
    max_attempts: int = 3                 # nouvelles tentatives sur une vidéo en échec


class IngestConfig(BaseModel):
    max_height: int = 1080
    prefer_avc: bool = True               # H.264 se décode beaucoup plus vite que l'AV1/VP9
    cookies_file: str | None = None       # cookies.txt exporté du navigateur si YouTube bloque
    keep_media: bool = False              # supprime les vidéos sources après rendu
    # "sections" : ne télécharge que les passages retenus (+ marge) ; "full" : vidéo entière ;
    # "auto" : sections si les clips couvrent moins de `sections_max_ratio` de la vidéo.
    download_mode: Literal["auto", "sections", "full"] = "auto"
    sections_max_ratio: float = 0.35
    section_padding_s: float = 2.0


class TranscribeConfig(BaseModel):
    model: str = "large-v3-turbo"
    device: Literal["auto", "cuda", "cpu"] = "auto"
    compute_type: str = "auto"            # float16 sur GPU, int8 sur CPU
    batch_size: int = 16
    vad_filter: bool = True


class HighlightsConfig(BaseModel):
    model: str = "claude-sonnet-5-5"
    effort: Literal["low", "medium", "high", "xhigh", "max"] = "high"
    fallbacks: bool = True                # repli côté serveur sur un autre modèle en cas de refus
    max_clips: int = 8                    # plafond absolu par vidéo
    minutes_per_clip: float = 2.5         # au plus 1 clip par 2,5 min de vidéo (évite de forcer du remplissage)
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
    # auto : suivi de visage, « split » si deux intervenants côte à côte, sinon fond flouté
    layout: Literal["auto", "crop", "split", "blur"] = "auto"
    allow_split: bool = True              # autorise le split haut/bas en mode auto
    encoder: Literal["auto", "nvenc", "x264"] = "auto"
    quality: int = 20                     # CRF (x264) / CQ (NVENC)
    loudness_lufs: float = -14.0
    subtitles: SubtitleStyle = Field(default_factory=SubtitleStyle)
    hook_overlay: bool = True
    hook_seconds: float = 3.0
    face_sample_fps: float = 3.0
    workers: int = 2                      # clips rendus en parallèle (NVENC grand public : ≤ 5 sessions)


class ShipperConfig(BaseModel):
    vps_url: str | None = None            # ex. https://clips.mondomaine.fr ; None = pas d'envoi
    token_env: str = "VIDEOCAM_TOKEN"
    # Comptes cibles, par nom de compte du publisher (ex. "yt-main") ou par plateforme
    # ("youtube" = tous les comptes YouTube). Vide = tous les comptes actifs du VPS.
    accounts: list[str] = Field(default_factory=list)
    platforms: list[str] | None = None    # ancien nom de `accounts`, conservé pour compatibilité
    # Contre-pression : on ne lance pas de nouvelle vidéo si la file du VPS couvre déjà
    # plus de `max_backlog_days` jours de publications. 0 = désactivé.
    max_backlog_days: float = 4.0

    def targets(self, override: list[str] | None = None) -> list[str]:
        return list(override if override is not None else (self.accounts or self.platforms or []))


class WorkerConfig(BaseModel):
    workdir: Path = Path("./data")
    sources: SourcesConfig = Field(default_factory=SourcesConfig)
    ingest: IngestConfig = Field(default_factory=IngestConfig)
    transcribe: TranscribeConfig = Field(default_factory=TranscribeConfig)
    highlights: HighlightsConfig = Field(default_factory=HighlightsConfig)
    render: RenderConfig = Field(default_factory=RenderConfig)
    shipper: ShipperConfig = Field(default_factory=ShipperConfig)


# --------------------------------------------------------------------------- publisher (VPS)

PLATFORM_NAMES = ("youtube", "tiktok", "instagram")


class PlatformSchedule(BaseModel):
    enabled: bool = True
    # Créneaux explicites (heure locale). Vide = `max_per_day` créneaux répartis dans `window`.
    slots: list[str] = Field(default_factory=list)
    window: tuple[str, str] = ("09:00", "23:00")
    max_per_day: int = 3
    min_gap_minutes: int = 45             # écart minimal entre deux publications du compte
    grace_minutes: int = 180              # un créneau manqué (VPS éteint...) reste rattrapable ce temps-là


class AccountConfig(PlatformSchedule):
    """Un compte connecté. Plusieurs comptes par plateforme sont possibles."""

    name: str                             # identifiant libre : "yt-main", "tiktok-fr"...
    platform: Literal["youtube", "tiktok", "instagram"]
    timezone: str | None = None           # None = celui du publisher
    languages: list[str] | None = None    # ne publie que les clips dans ces langues (None = toutes)
    max_age_days: float = 14              # un clip plus vieux n'est plus publié sur ce compte
    credit_source: bool | None = None     # None = réglage global
    caption_suffix: str = ""              # ajouté aux légendes (hashtags fixes, appel à l'action...)
    # YouTube
    privacy: Literal["public", "unlisted", "private"] = "public"
    category_id: str = "24"               # Entertainment
    add_shorts_tag: bool = True
    refresh_token_env: str | None = None  # ancien mode : refresh token lu dans l'environnement
    # TikTok — tant que l'app n'a pas passé l'audit, seul SELF_ONLY est accepté.
    privacy_level: Literal["SELF_ONLY", "MUTUAL_FOLLOW_FRIENDS", "FOLLOWER_OF_CREATOR",
                           "PUBLIC_TO_EVERYONE"] = "SELF_ONLY"
    disable_comment: bool = False
    disable_duet: bool = False
    disable_stitch: bool = False
    # Instagram
    api_version: str = "v25.0"
    share_to_feed: bool = True


# Anciennes sections par plateforme (un seul compte chacune), toujours acceptées.
class YouTubePublish(PlatformSchedule):
    privacy: Literal["public", "unlisted", "private"] = "public"
    category_id: str = "24"
    add_shorts_tag: bool = True


class TikTokPublish(PlatformSchedule):
    privacy_level: Literal["SELF_ONLY", "MUTUAL_FOLLOW_FRIENDS", "FOLLOWER_OF_CREATOR",
                           "PUBLIC_TO_EVERYONE"] = "SELF_ONLY"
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
    poll_seconds: int = 30
    max_attempts: int = 5
    credit_source: bool = True            # ajoute "Source : <chaîne> <url>" dans la description
    freshness_half_life_hours: float = 48  # priorité = score x 0,5^(âge / demi-vie)
    # Un même clip n'est publié que sur UN compte par plateforme (le moins chargé) : évite le
    # contenu dupliqué entre tes comptes, que les plateformes pénalisent.
    one_account_per_platform: bool = True
    max_upload_mb: int = 512              # taille maximale acceptée sur POST /api/clips
    media_url_ttl_seconds: int = 3600     # durée de validité des URLs signées /media/<fichier>
    session_ttl_seconds: int = 7 * 86400  # durée de validité du cookie de session dashboard/OAuth
    tokens_key_env: str = "VIDEOCAM_TOKENS_KEY"  # clé optionnelle de chiffrement des jetons OAuth au repos
    accounts: list[AccountConfig] = Field(default_factory=list)
    youtube: YouTubePublish | None = None
    tiktok: TikTokPublish | None = None
    instagram: InstagramPublish | None = None

    @model_validator(mode="after")
    def _legacy_accounts(self) -> "PublisherConfig":
        if not self.accounts:
            for platform in PLATFORM_NAMES:
                legacy = getattr(self, platform)  # section absente = valeurs par défaut, comme avant
                data = (legacy or PlatformSchedule()).model_dump()
                if platform == "youtube":
                    data["refresh_token_env"] = "YOUTUBE_REFRESH_TOKEN"
                self.accounts.append(AccountConfig(name=platform, platform=platform, **data))
        names = [a.name for a in self.accounts]
        if len(names) != len(set(names)):
            raise ValueError("deux comptes portent le même nom")
        return self

    def account(self, name: str) -> AccountConfig | None:
        return next((a for a in self.accounts if a.name == name), None)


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
