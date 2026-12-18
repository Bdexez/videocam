"""Configuration : un fichier YAML par machine (worker sur le PC, publisher sur le VPS).

Les secrets ne sont jamais dans le YAML : ils viennent des variables d'environnement
(ANTHROPIC_API_KEY, VIDEOCAM_API_TOKEN / VIDEOCAM_DASHBOARD_PASSWORD / VIDEOCAM_SIGNING_KEY, ou à défaut
VIDEOCAM_TOKEN, YOUTUBE_*, TIKTOK_*, INSTAGRAM_*).
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

HHMM_RE = re.compile(r"^([01]\d|2[0-3]):[0-5]\d$")
HEX_COLOR_RE = re.compile(r"^#[0-9A-Fa-f]{6}$")


def _check_hhmm(value: str) -> str:
    if not HHMM_RE.match(value):
        raise ValueError(f"format horaire HH:MM attendu (00:00–23:59), reçu : {value!r}")
    return value


def _check_hex_color(value: str) -> str:
    if not HEX_COLOR_RE.match(value):
        raise ValueError(f"couleur hexadécimale #RRGGBB attendue, reçu : {value!r}")
    return value


class SourceOptions(BaseModel):
    """Réglages communs aux sources, surchargent ceux de `highlights` / `shipper`."""

    lang: str | None = None               # code ISO ("fr", "en"...). None = détection auto par Whisper
    max_clips: int | None = None          # None = valeur de highlights.max_clips
    extra_instructions: str | None = None  # ligne éditoriale propre à cette source
    accounts: list[str] | None = None     # comptes cibles sur le VPS (None = shipper.accounts)
    niche: str | None = None              # thème des clips de cette source ; un compte avec niche ne reçoit que la sienne
    # Contrôle court par LLM (titre, description) que la vidéo est bien dans la niche, avant tout téléchargement.
    # None = activé pour les recherches Creative Commons, désactivé pour les chaînes et dossiers.
    niche_check: bool | None = None


# own : tes vidéos ; whitelist : chaîne qui t'a autorisé (programme de clipping, accord écrit) ;
# creative_commons : licence CC BY vérifiée vidéo par vidéo avant tout téléchargement.
# clipping_program et permission (anciens noms) restent acceptés et valent whitelist.
Rights = Literal["own", "whitelist", "creative_commons", "clipping_program", "permission"]
WHITELIST_RIGHTS = {"whitelist", "clipping_program", "permission"}
RIGHTS_HELP = ("own (tes propres vidéos), whitelist (chaîne qui t'a autorisé : programme de clipping, accord "
               "écrit) ou creative_commons (licence CC BY vérifiée à chaque vidéo)")


def _require_rights(data, label: str):
    if isinstance(data, dict) and not data.get("rights"):
        where = data.get("url") or data.get("path") or "?"
        raise ValueError(f"{label} {where} : champ `rights` obligatoire, sur quoi reposent tes droits de "
                         f"publication ? {RIGHTS_HELP}")
    return data


class Channel(SourceOptions):
    url: str                              # chaîne, onglet /videos /streams /podcasts, ou playlist
    name: str | None = None
    rights: Rights                        # obligatoire : une source sans droits déclarés est refusée
    # Fonds de catalogue : quand rien de neuf n'est sorti et qu'un compte manque de clips, on remonte
    # jusqu'à `backfill_depth` vidéos plus anciennes (sans limite d'âge).
    backfill: bool = False
    backfill_depth: int = Field(default=200, ge=10, le=2000)

    @model_validator(mode="before")
    @classmethod
    def _rights_declared(cls, data):
        return _require_rights(data, "source")


class LocalSource(SourceOptions):
    """Dossier surveillé : chaque nouvelle vidéo déposée est découpée (tes propres contenus)."""

    path: Path
    rights: Rights

    @model_validator(mode="before")
    @classmethod
    def _rights_declared(cls, data):
        return _require_rights(data, "dossier")

    patterns: list[str] = Field(default_factory=lambda: ["*.mp4", "*.mkv", "*.mov", "*.webm"])
    min_age_s: int = 60                   # attend que le fichier ne bouge plus (copie en cours)


class SearchSource(SourceOptions):
    """Recherche de vidéos sous licence Creative Commons par l'API YouTube Data officielle (search.list,
    videoLicense=creativeCommon) ; la licence est revérifiée sur chaque vidéo avant tout téléchargement."""

    query: str = Field(min_length=2)
    rights: Literal["creative_commons"]   # seule licence vérifiable vidéo par vidéo
    niche: str = Field(min_length=1)      # obligatoire : sert au contrôle de niche et au routage
    max_results: int = Field(default=10, ge=1, le=50)
    duration: Literal["medium", "long", "any"] = "long"   # medium : 4 à 20 min, long : plus de 20 min
    every_hours: float = Field(default=24.0, gt=0.0)      # fréquence de la recherche (quota de l'API)

    @model_validator(mode="before")
    @classmethod
    def _rights_declared(cls, data):
        if isinstance(data, dict) and data.get("rights") != "creative_commons":
            raise ValueError(f"recherche {data.get('query') or '?'} : `rights: creative_commons` obligatoire "
                             "(une recherche ne peut trouver que des vidéos sous licence Creative Commons)")
        return data


class SourcesConfig(BaseModel):
    channels: list[Channel] = Field(default_factory=list)
    local_dirs: list[LocalSource] = Field(default_factory=list)
    searches: list[SearchSource] = Field(default_factory=list)
    youtube_api_key_env: str = "YOUTUBE_API_KEY"   # clé de l'API YouTube Data (recherches Creative Commons)
    max_searches_per_day: int = Field(default=20, ge=0, le=100)  # l'API limite search.list à 100 appels/jour
    niche_check_model: str = "claude-haiku-5-5"   # modèle léger du contrôle de niche
    # Production à la demande : on ne traite une source que si un compte qu'elle alimente (niche, langue,
    # cible) manque de clips ; les sources au meilleur rendement passent d'abord.
    need_driven: bool = True
    poll_minutes: int = Field(default=30, ge=1)
    max_videos_per_poll: int = Field(default=3, ge=1)
    min_duration_s: int = Field(default=300, ge=0)
    max_duration_s: int = Field(default=4 * 3600, ge=1)
    max_age_days: int = Field(default=7, ge=1)
    max_attempts: int = Field(default=3, ge=1)

    @model_validator(mode="after")
    def _check_duration_bounds(self) -> "SourcesConfig":
        if self.min_duration_s >= self.max_duration_s:
            raise ValueError("sources.min_duration_s doit être strictement inférieur à max_duration_s")
        return self


class IngestConfig(BaseModel):
    max_height: int = Field(default=1080, ge=144)
    prefer_avc: bool = True               # H.264 se décode beaucoup plus vite que l'AV1/VP9 (≤ 1080p)
    # Passages téléchargés pour un recadrage (crop, split, dynamic) : 2160 évite d'agrandir un crop de 608 px
    # de large ×1,78 (VP9/AV1 accepté au-dessus de 1080p, repli automatique sur max_height en cas d'échec)
    reframe_max_height: int = Field(default=1080, ge=144)
    cookies_file: str | None = None       # cookies.txt exporté du navigateur si YouTube bloque
    keep_media: bool = False              # supprime les vidéos sources après rendu
    # "sections" : ne télécharge que les passages retenus (+ marge) ; "full" : vidéo entière ;
    # "auto" : sections si les clips couvrent moins de `sections_max_ratio` de la vidéo.
    download_mode: Literal["auto", "sections", "full"] = "auto"
    sections_max_ratio: float = Field(default=0.35, gt=0.0, le=1.0)
    section_padding_s: float = Field(default=2.0, ge=0.0)
    # Mise à jour automatique de yt-dlp : vérifiée toutes les `ytdlp_update_hours` heures (et tout de suite après
    # un blocage), validée sur une vidéo connue (canari), sinon retour à la version précédente
    ytdlp_auto_update: bool = True
    ytdlp_update_hours: float = Field(default=24.0, gt=0.0)
    ytdlp_canary_url: str = "https://www.youtube.com/watch?v=jNQXAC9IVRw"
    workdir_max_gb: float = Field(default=50.0, gt=0.0)   # au-delà : ménage des plus anciens fichiers
    min_free_gb: float = Field(default=5.0, ge=0.0)       # sous ce seuil : production en pause et alerte
    # Passages sponsorisés signalés par SponsorBlock : retirés de ce que lit l'IA, clips qui les chevauchent écartés
    sponsorblock: bool = True
    sponsorblock_categories: list[str] = Field(default_factory=lambda: ["sponsor", "selfpromo", "interaction"])


# Phrases que Whisper invente sur les silences et la musique (comparées sans casse ni ponctuation)
DEFAULT_HALLUCINATIONS: dict[str, list[str]] = {
    "fr": ["merci d'avoir regardé", "merci de nous avoir regardés", "merci d'avoir regardé cette vidéo",
           "sous-titres réalisés par", "sous-titrage", "sous-titres par",
           "sous-titres réalisés par la communauté d'amara.org",
           "abonnez-vous", "société radio-canada", "amara.org"],
    "en": ["thanks for watching", "thank you for watching", "subtitles by", "subtitled by", "transcribed by",
           "please subscribe", "like and subscribe", "amara.org"],
}


class TranscribeConfig(BaseModel):
    model: str = "large-v3-turbo"
    device: Literal["auto", "cuda", "cpu"] = "auto"
    compute_type: str = "auto"            # float16 sur GPU, int8 sur CPU
    batch_size: int = Field(default=16, ge=1)
    vad_filter: bool = True
    # Hallucinations Whisper sur les silences (« Merci d'avoir regardé », « Sous-titres réalisés par... »,
    # boucles de répétition) retirées après transcription, sans toucher au cache
    hallucination_filter: bool = False
    hallucination_phrases: dict[str, list[str]] = Field(default_factory=lambda: {
        k: list(v) for k, v in DEFAULT_HALLUCINATIONS.items()})
    min_word_probability: float = Field(default=0.0, ge=0.0, le=1.0)  # 0 = garder tous les mots
    # Alignement forcé (extra `align` : ctc-forced-aligner) sur les seuls passages retenus
    forced_alignment: bool = False
    align_device: Literal["auto", "cuda", "cpu"] = "auto"


class ModelPricing(BaseModel):
    """Tarif d'un modèle, en USD par million de tokens, et longueur minimale d'un préfixe mis en cache."""

    input: float = Field(ge=0.0)
    output: float = Field(ge=0.0)
    cache_write: float | None = Field(default=None, ge=0.0)  # None = 1,25 × input (écriture 5 min)
    cache_read: float | None = Field(default=None, ge=0.0)   # None = 0,1 × input
    min_cache_tokens: int = Field(default=1024, ge=0)        # en dessous, l'API ne met rien en cache

    @property
    def write_rate(self) -> float:
        return self.input * 1.25 if self.cache_write is None else self.cache_write

    @property
    def read_rate(self) -> float:
        return self.input * 0.1 if self.cache_read is None else self.cache_read


def _p(i: float, o: float, w: float, r: float, m: int) -> ModelPricing:
    return ModelPricing(input=i, output=o, cache_write=w, cache_read=r, min_cache_tokens=m)


# Grille Anthropic de décembre 2026 (USD / million de tokens : entrée, sortie, écriture cache 5 min, lecture
# cache, préfixe minimal). Surcharge ou complète avec `highlights.pricing` dans config.yaml.
# Haiku 5.5 : tarif des prompts ≤ 100 000 tokens (au-delà : 0,50 / 2,50 / 0,625 / 0,05).
DEFAULT_PRICING: dict[str, ModelPricing] = {
    "claude-fable-5-2": _p(8, 40, 10, 0.20, 512),
    "claude-mythos-5-2": _p(8, 40, 10, 0.20, 512),
    "claude-opus-5-5": _p(4, 20, 5, 0.20, 512),
    "claude-sonnet-5-5": _p(2, 10, 2.50, 0.10, 512),
    "claude-haiku-5-5": _p(0.10, 0.50, 0.125, 0.01, 512),
    "claude-opus-5": _p(5, 25, 6.25, 0.50, 512),
    "claude-sonnet-5": _p(2, 10, 2.50, 0.20, 1024),
    "claude-opus-4-8": _p(5, 25, 6.25, 0.50, 1024),
    "claude-sonnet-4-6": _p(3, 15, 3.75, 0.30, 1024),
    "claude-sonnet-4-5": _p(3, 15, 3.75, 0.30, 1024),
    "claude-haiku-4-5": _p(1, 5, 1.25, 0.10, 4096),
}


def pricing_for(model: str, overrides: dict[str, ModelPricing] | None = None) -> ModelPricing | None:
    """Tarif d'un modèle : nom exact, puis plus long préfixe (ex. versions datées « claude-sonnet-5-5-2026... »)."""
    table = {**DEFAULT_PRICING, **(overrides or {})}
    if model in table:
        return table[model]
    for key in sorted(table, key=len, reverse=True):
        if model.startswith(key):
            return table[key]
    return None


class HighlightsConfig(BaseModel):
    provider: str = "anthropic"           # anthropic | openai
    model: str = "claude-sonnet-5-5"
    effort: Literal["low", "medium", "high", "xhigh", "max"] = "high"
    fallbacks: bool = True                # repli côté serveur sur un autre modèle en cas de refus
    # Prompt caching : "auto" = point de cache sur le préfixe commun aux fenêtres d'une même vidéo, seulement
    # s'il y a plusieurs fenêtres et que ce préfixe dépasse le minimum du modèle ; true = toujours ; false = jamais.
    prompt_caching: Literal["auto"] | bool = "auto"
    pricing: dict[str, ModelPricing] = Field(default_factory=dict)  # tarifs ajoutés/surchargés par modèle
    chunk_threshold_minutes: float = Field(default=45.0, ge=1.0)
    chunk_window_minutes: float = Field(default=30.0, gt=0.0)
    chunk_overlap_minutes: float = Field(default=3.0, ge=0.0)
    window_oversample: float = Field(default=1.5, ge=1.0)  # candidats demandés par fenêtre / part du budget
    rerank: bool = True                   # vidéos longues : re-classement final des candidats en un appel court
    audio_cues: bool = False              # indicateurs audio par ligne (volume, débit, réaction) envoyés au LLM
    multi_segment: bool = False           # clips en 2 morceaux (mise en place + chute, digression retirée)
    # Séries « Partie 1/2 » : un moment trop long pour un clip est découpé en parties (aux fins de phrase),
    # publiées dans l'ordre sur le même compte, avec « Partie 1/2 » à l'écran et dans la légende
    series: bool = False
    series_max_parts: int = Field(default=2, ge=2, le=3)
    translation_model: str | None = None  # sous-titres traduits (comptes avec subtitles_lang) ; None = model
    # Modération avant rendu par un modèle léger : « block » écarte le clip, « review » le met en validation
    moderation: bool = True
    moderation_model: str = "claude-haiku-5-5"
    # Budget LLM (coût estimé, en dollars) : la production s'arrête jusqu'au lendemain / mois suivant s'il est atteint
    budget_daily_usd: float | None = Field(default=None, gt=0.0)
    budget_monthly_usd: float | None = Field(default=None, gt=0.0)
    rerank_effort: Literal["low", "medium", "high", "xhigh", "max"] = "low"
    max_clips: int = Field(default=8, ge=1)
    minutes_per_clip: float = Field(default=2.5, ge=0.0)
    min_score: int = Field(default=70, ge=0, le=100)  # 70 = « publiable » dans la grille de notation du prompt
    min_duration: float = Field(default=20.0, gt=0.0)
    max_duration: float = Field(default=60.0, gt=0.0)
    language_hint: str | None = None      # langue des titres/descriptions générés ; None = celle de la vidéo
    extra_instructions: str = ""          # ligne éditoriale de ton compte

    @model_validator(mode="after")
    def _check_duration_bounds(self) -> "HighlightsConfig":
        if self.min_duration >= self.max_duration:
            raise ValueError("highlights.min_duration doit être strictement inférieur à max_duration")
        if self.chunk_overlap_minutes >= self.chunk_window_minutes:
            raise ValueError("highlights.chunk_overlap_minutes doit être inférieur à chunk_window_minutes")
        return self


SUBTITLE_PRESETS: dict[str, dict] = {
    "default": {},
    "hormozi": {
        "size": 88,
        "bold": True,
        "uppercase": True,
        "color": "#FFFFFF",
        "highlight_color": "#00FF88",
        "outline_color": "#000000",
        "outline": 9,
        "max_words": 2,
        "max_chars": 18,
    },
    "clean": {
        "size": 72,
        "bold": True,
        "uppercase": False,
        "color": "#FFFFFF",
        "highlight_color": "#FFD166",
        "outline_color": "#111111",
        "outline": 4,
        "max_words": 4,
        "max_chars": 26,
    },
    "box": {
        "size": 76,
        "bold": True,
        "uppercase": True,
        "color": "#FFFFFF",
        "highlight_color": "#00E5FF",
        "outline_color": "#000000",
        "outline": 14,
        "border_style": 3,
        "max_words": 3,
        "max_chars": 22,
    },
    "neon": {
        "size": 84,
        "bold": True,
        "uppercase": True,
        "color": "#FFFFFF",
        "highlight_color": "#FF2E93",
        "outline_color": "#14002E",
        "outline": 8,
        "max_words": 3,
        "max_chars": 20,
    },
}


class SubtitleStyle(BaseModel):
    preset: Literal["default", "hormozi", "clean", "box", "neon"] = "default"
    font: str = "Montserrat"
    size: int = Field(default=82, ge=8)
    bold: bool = True
    uppercase: bool = True
    color: str = "#FFFFFF"
    highlight_color: str = "#FFE600"
    outline_color: str = "#000000"
    outline: int = Field(default=7, ge=0)
    border_style: Literal[1, 3] = 1
    max_words: int = Field(default=3, ge=1)
    max_chars: int = Field(default=22, ge=1)
    margin_v: int = Field(default=560, ge=0)
    safe_zones: bool = True               # respecte les zones sûres UI TikTok / Reels / Shorts

    @field_validator("color", "highlight_color", "outline_color")
    @classmethod
    def _validate_color(cls, value: str) -> str:
        return _check_hex_color(value)

    @model_validator(mode="after")
    def _apply_preset(self) -> "SubtitleStyle":
        defaults = SUBTITLE_PRESETS.get(self.preset) or {}
        for key, val in defaults.items():
            if key not in self.model_fields_set:
                setattr(self, key, val)
        return self


# Mots de remplissage supprimés par `render.remove_fillers`, par langue (code ISO de la transcription)
DEFAULT_FILLERS: dict[str, list[str]] = {
    "fr": ["euh", "euhh", "heu", "hum", "hmm", "bah"],
    "en": ["um", "umm", "uh", "uhm", "erm", "hmm"],
}


class RenderConfig(BaseModel):
    width: int = Field(default=1080, ge=64)
    height: int = Field(default=1920, ge=64)
    fps: int = Field(default=30, ge=1, le=120)
    # auto : suivi de visage, « split » si deux intervenants côte à côte, sinon fond flouté
    layout: Literal["auto", "crop", "split", "blur"] = "auto"
    allow_split: bool = True              # autorise le split haut/bas en mode auto
    encoder: Literal["auto", "nvenc", "x264"] = "auto"
    quality: int = Field(default=20, ge=0, le=51)
    loudness_lufs: float = Field(default=-14.0, ge=-50.0, le=0.0)
    subtitles: SubtitleStyle = Field(default_factory=SubtitleStyle)
    hook_overlay: bool = True
    hook_seconds: float = Field(default=3.0, ge=0.0)
    face_sample_fps: float = Field(default=3.0, gt=0.0)
    workers: int = Field(default=2, ge=1)
    # Changements de plan : keyframe forcé et suivi du visage réinitialisé à chaque coupe (score de scène ffmpeg)
    scene_detection: bool = True
    scene_threshold: float = Field(default=0.3, gt=0.0, lt=1.0)
    # Suppression douce des longs silences internes (jump-cuts courts)
    trim_silences: bool = False
    # "words" : trous entre les mots horodatés de Whisper ; "silence" : détection de silence ffmpeg (bruit de fond)
    jump_cut_source: Literal["words", "silence"] = "words"
    silence_threshold_db: float = Field(default=-35.0, ge=-80.0, le=0.0)   # source "silence" uniquement
    min_silence_s: float = Field(default=0.8, ge=0.2)
    silence_keep_s: float = Field(default=0.25, ge=0.05)
    remove_fillers: bool = False          # coupe les mots de remplissage (« euh », « um »...) de `filler_words`
    filler_words: dict[str, list[str]] = Field(default_factory=lambda: {k: list(v) for k, v in DEFAULT_FILLERS.items()})
    # Coupes précises au rendu (Lot A) : pré/post-roll, point le plus calme, plans, réaction
    cut_refine: bool = True                                      # bench : plus d'image d'un autre plan au bord
    pre_roll_s: float = Field(default=0.08, ge=0.0, le=1.0)      # avant le premier mot
    post_roll_s: float = Field(default=0.25, ge=0.0, le=2.0)     # après le dernier mot (ou la réaction)
    quiet_cut_window_s: float = Field(default=0.15, ge=0.0, le=0.5)  # recherche du point calme à ±150 ms
    scene_snap_s: float = Field(default=0.4, ge=0.0, le=2.0)     # plan à moins de 0,4 s du bord : coupe dessus
    reaction_max_s: float = Field(default=0.0, ge=0.0, le=10.0)  # rires/applaudissements gardés après la chute
    reaction_threshold_db: float = Field(default=-15.0, ge=-40.0, le=0.0)  # « fort » = parole - 15 dB
    audio_fade_ms: int = Field(default=20, ge=0, le=200)         # fondu au début et à la fin du clip
    jump_cut_fade_ms: int = Field(default=15, ge=0, le=100)      # fondu à chaque jump-cut (bench : clic ×10 → ×1)
    jump_min_keep_s: float = Field(default=0.3, ge=0.0)          # garde-fous des jump-cuts
    jump_max_cut_ratio: float = Field(default=0.35, gt=0.0, le=1.0)
    jump_protect_hook: bool = True                               # aucune coupe pendant l'accroche
    # Mouvement du cadre à l'intérieur d'un plan : "cut" = saut instantané, "ease" = glissement de `ease_s`
    # (le saut reste instantané sur un changement de plan)
    motion: Literal["cut", "ease"] = "cut"
    ease_s: float = Field(default=0.25, ge=0.05, le=1.0)
    cold_open: bool = False                                      # 2 à 3 s de la chute jouées avant le début
    cold_open_s: float = Field(default=2.5, ge=2.0, le=3.0)
    # Diarisation audio pour choisir l'intervenant actif (extra `diarize` : pyannote.audio, jeton Hugging Face)
    diarization: bool = False
    diarization_model: str = "pyannote/speaker-diarization-3.1"
    diarization_token_env: str = "HUGGINGFACE_TOKEN"
    # Filigrane / branding discret (renforce l'originalité éditoriale)
    watermark_text: str | None = None
    watermark_opacity: float = Field(default=0.35, ge=0.05, le=1.0)
    watermark_position: Literal["top_left", "top_right", "bottom_left", "bottom_right"] = "top_right"
    # Piste musicale de fond optionnelle avec ducking automatique sous la voix
    bg_music: str | None = None
    # Banque de musiques libres de droits (dossier avec bank.yaml) pour les comptes qui demandent une musique
    music_bank: str | None = None
    bg_music_volume: float = Field(default=0.12, ge=0.0, le=1.0)
    bg_music_ducking: bool = True


class PlatformLimits(BaseModel):
    """Contraintes d'un MP4 avant envoi (vérifiées avec ffprobe)."""

    min_duration_s: float = Field(default=0.0, ge=0.0)
    max_duration_s: float | None = Field(default=None, gt=0.0)
    max_size_mb: float | None = Field(default=None, gt=0.0)


# Décembre 2026 : Shorts ≤ 3 min ; TikTok ≤ 10 min (le plafond réel du compte est vérifié au moment de publier) ;
# Reels via l'API : 3 s à 15 min, ≤ 300 Mo.
DEFAULT_PLATFORM_LIMITS: dict[str, PlatformLimits] = {
    "youtube": PlatformLimits(max_duration_s=180),
    "tiktok": PlatformLimits(min_duration_s=3, max_duration_s=600, max_size_mb=4096),
    "instagram": PlatformLimits(min_duration_s=3, max_duration_s=900, max_size_mb=300),
}


class ShipperConfig(BaseModel):
    vps_url: str | None = None            # ex. https://clips.mondomaine.fr ; None = pas d'envoi
    token_env: str = "VIDEOCAM_TOKEN"
    # Comptes cibles, par nom de compte du publisher (ex. "yt-main") ou par plateforme
    # ("youtube" = tous les comptes YouTube). Vide = tous les comptes actifs du VPS.
    accounts: list[str] = Field(default_factory=list)
    platforms: list[str] | None = None    # ancien nom de `accounts`, conservé pour compatibilité
    # Contre-pression : on ne lance pas de nouvelle vidéo si la file du VPS couvre déjà
    # plus de `max_backlog_days` jours de publications. 0 = désactivé.
    max_backlog_days: float = Field(default=4.0, ge=0.0)
    # Chaque MP4 rendu est vérifié (1080x1920 selon render, H.264 + AAC, durée et taille par plateforme)
    validate_output: bool = True
    platform_limits: dict[str, PlatformLimits] = Field(
        default_factory=lambda: {k: v.model_copy() for k, v in DEFAULT_PLATFORM_LIMITS.items()})

    # Battement de cœur vers le VPS (état du PC dans le tableau de bord, alerte s'il se tait). 0 = désactivé.
    heartbeat_minutes: float = Field(default=5.0, ge=0.0)
    remote_config: bool = True            # applique la config centrale éditée sur le tableau de bord du VPS

    @model_validator(mode="after")
    def _vps_url_from_env(self) -> "ShipperConfig":
        if not self.vps_url:  # écrit par `videocam pair` dans le .env
            self.vps_url = os.environ.get("VIDEOCAM_VPS_URL") or None
        return self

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


# Réglages propres à la machine : la config centrale du VPS ne les remplace jamais (chemins, GPU, VPS).
WORKER_LOCAL_KEYS: tuple[str, ...] = (
    "workdir", "sources.local_dirs", "ingest.cookies_file", "transcribe.device", "transcribe.compute_type",
    "transcribe.align_device", "render.encoder", "render.bg_music", "render.music_bank", "shipper.vps_url",
    "shipper.token_env",
    "shipper.remote_config", "shipper.heartbeat_minutes",
)


def _pop_path(data: dict, dotted: str):
    *parents, leaf = dotted.split(".")
    node: object = data
    for key in parents:
        node = node.get(key) if isinstance(node, dict) else None
    if not isinstance(node, dict) or leaf not in node:
        return None, False
    return node.pop(leaf), True


def _set_path(data: dict, dotted: str, value) -> None:
    *parents, leaf = dotted.split(".")
    node = data
    for key in parents:
        node = node.setdefault(key, {})
    node[leaf] = value


def _deep_merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for key, value in over.items():
        out[key] = _deep_merge(out[key], value) if isinstance(value, dict) and isinstance(out.get(key), dict) \
            else value
    return out


def strip_local_keys(data: dict) -> dict:
    """Copie de la config sans les réglages propres à la machine (ce qui part dans la config centrale)."""
    data = json.loads(json.dumps(data, default=str))
    for key in WORKER_LOCAL_KEYS:
        _pop_path(data, key)
    return data


def merge_central_config(local: dict, central: dict) -> dict:
    """Config effective du PC : la config centrale l'emporte, sauf pour les réglages propres à la machine,
    qui restent ceux du config.yaml local."""
    merged = _deep_merge(local, strip_local_keys(central))
    for key in WORKER_LOCAL_KEYS:
        value, found = _pop_path(json.loads(json.dumps(local, default=str)), key)
        if found:
            _set_path(merged, key, value)
    return merged


# --------------------------------------------------------------------------- publisher (VPS)

PlatformName = Literal["youtube", "tiktok", "instagram"]
PLATFORM_NAMES: tuple[PlatformName, ...] = ("youtube", "tiktok", "instagram")


class PlatformSchedule(BaseModel):
    enabled: bool = True
    # Créneaux explicites (heure locale). Vide = `max_per_day` créneaux répartis dans `window`.
    slots: list[str] = Field(default_factory=list)
    window: tuple[str, str] = ("09:00", "23:00")
    max_per_day: int = Field(default=3, ge=0)
    min_gap_minutes: int = Field(default=45, ge=0)
    grace_minutes: int = Field(default=180, ge=0)

    @field_validator("slots")
    @classmethod
    def _validate_slots(cls, values: list[str]) -> list[str]:
        return [_check_hhmm(v) for v in values]

    @field_validator("window")
    @classmethod
    def _validate_window(cls, values: tuple[str, str]) -> tuple[str, str]:
        return (_check_hhmm(values[0]), _check_hhmm(values[1]))


class AccountConfig(PlatformSchedule):
    """Un compte connecté. Plusieurs comptes par plateforme sont possibles."""

    name: str                             # identifiant libre : "yt-main", "tiktok-fr"...
    platform: PlatformName
    timezone: str | None = None           # None = celui du publisher
    languages: list[str] | None = None    # ne publie que les clips dans ces langues (None = toutes)
    niche: str = ""                       # thème du compte (texte libre), pour le routage des clips
    max_age_days: float = Field(default=14, gt=0.0)
    require_approval: bool | None = None  # None = réglage global du publisher
    credit_source: bool | None = None     # None = réglage global
    caption_suffix: str = ""              # ajouté aux légendes (hashtags fixes, appel à l'action...)
    # Passe de montage propre au compte : le PC rend une variante du master (même clip_key) avec ces réglages
    watermark: str = ""                   # texte incrusté, ex. « @moncompte » (vide = celui du master)
    music: bool = False                   # musique de fond de la banque du PC, choisie selon l'humeur du clip
    # Sous-titres, accroche et légendes traduits dans cette langue (ex. "en") ; le compte accepte alors les
    # clips de toutes les langues, publiés dans leur variante traduite
    subtitles_lang: str | None = None
    # Démarrage en douceur d'un nouveau compte : plafond quotidien porté progressivement à max_per_day sur
    # ramp_up_days jours à partir de la première publication (0 = plafond plein tout de suite)
    ramp_up_days: int = Field(default=0, ge=0, le=90)
    # Période d'essai : les N premières publications partent en privé (YouTube private, TikTok SELF_ONLY,
    # Instagram trial reel montré aux non-abonnés seulement), le temps de vérifier le rendu
    trial_posts: int = Field(default=0, ge=0, le=20)
    # Créneaux appris : une fois assez de publications mesurées, les heures qui font le plus de vues
    # remplacent `slots` (avec une part d'exploration) ; faute de données, `slots` / `window` restent en vigueur
    learn_slots: bool = False
    # YouTube
    privacy: Literal["public", "unlisted", "private"] = "public"
    category_id: str = "24"               # Entertainment
    add_shorts_tag: bool = True
    refresh_token_env: str | None = None  # ancien mode : refresh token lu dans l'environnement
    # TikTok — tant que l'app n'a pas passé l'audit, seul SELF_ONLY est accepté (mode direct).
    # "inbox" : le clip arrive dans les brouillons du créateur, qui finalise et publie dans l'appli TikTok
    # (droit video.upload, 5 brouillons en attente au plus par 24 h ; privacy_level et disable_* ignorés).
    tiktok_mode: Literal["direct", "inbox"] = "direct"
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
    tiktok_mode: Literal["direct", "inbox"] = "direct"
    privacy_level: Literal["SELF_ONLY", "MUTUAL_FOLLOW_FRIENDS", "FOLLOWER_OF_CREATOR",
                           "PUBLIC_TO_EVERYONE"] = "SELF_ONLY"
    disable_comment: bool = False
    disable_duet: bool = False
    disable_stitch: bool = False


class InstagramPublish(PlatformSchedule):
    api_version: str = "v25.0"
    share_to_feed: bool = True


class NotificationConfig(BaseModel):
    """Notifications légères par webhook (Discord, Telegram, ou webhook JSON générique)."""

    webhook_url: str | None = None
    discord_webhook_url: str | None = None
    telegram_bot_token_env: str = "TELEGRAM_BOT_TOKEN"
    telegram_chat_id: str | None = None
    notify_on_worker_offline: bool = True
    worker_offline_minutes: int = Field(default=30, ge=5)   # PC appairé sans battement de cœur depuis N minutes
    notify_on_low_stock: bool = True
    low_stock_days: float = Field(default=1.0, gt=0.0)      # alerte quand un compte sera à sec sous N jours
    # Telegram : boutons « Publier » / « Refuser » sous chaque clip à valider (webhook déclaré au démarrage)
    telegram_approvals: bool = True
    notify_on_pause: bool = True
    notify_on_failure: bool = True
    notify_on_empty_queue: bool = True
    notify_on_tiktok_draft: bool = True   # brouillon TikTok (mode inbox) prêt : légende à coller dans l'appli
    failure_threshold: int = Field(default=3, ge=1)
    cooldown_minutes: int = Field(default=60, ge=1)
    daily_summary_hour: int | None = Field(default=None, ge=0, le=23)


class AnalyticsConfig(BaseModel):
    """Récupération périodique optionnelle des métriques (vues, likes, commentaires)."""

    enabled: bool = False
    interval_hours: float = Field(default=6.0, gt=0.0)
    lookback_days: int = Field(default=30, ge=1)
    # YouTube : statistiques publiques lues avec une clé API (le jeton OAuth `youtube.upload` ne le permet pas)
    youtube_api_key_env: str = "YOUTUBE_API_KEY"


class LibraryConfig(BaseModel):
    """Bibliothèque de clips du VPS : conservation et redistribution vers les comptes."""

    retention_days: float = Field(default=30, gt=0)   # au-delà, le fichier est supprimé (sauf publication en attente)
    max_gb: float = Field(default=10, gt=0)           # plafond disque : on purge les plus anciens et moins bien notés
    redistribute: bool = True             # crée des jobs pour les clips éligibles (nouveau compte, file qui se vide)
    stock_days: float = Field(default=3, gt=0)        # d'avance visée par compte, en jours de publication


class YouTubeQuotaConfig(BaseModel):
    """Quota de l'API YouTube, partagé par tous les comptes du même projet Google Cloud (remis à zéro à minuit,
    heure du Pacifique) : videos.insert a son propre plafond d'appels par jour, le reste un budget d'unités."""

    uploads_per_day: int = Field(default=100, ge=1)
    units_per_day: int = Field(default=10000, ge=1)


class BackupConfig(BaseModel):
    """Sauvegarde quotidienne chiffrée de publisher.db (clé VIDEOCAM_BACKUP_KEY, sinon clé de signature)."""

    enabled: bool = True
    keep: int = Field(default=14, ge=1)   # nombre de sauvegardes gardées
    dir: Path | None = None               # défaut : <data_dir>/backups
    key_env: str = "VIDEOCAM_BACKUP_KEY"


class PublisherConfig(BaseModel):
    data_dir: Path = Path("./publisher-data")
    login_attempts_per_minute: int = Field(default=5, ge=1)  # échecs de connexion tolérés par IP et par minute
    public_base_url: str = "https://clips.example.com"  # URL HTTPS publique du VPS (Instagram télécharge depuis là)
    timezone: str = "Europe/Paris"
    poll_seconds: int = Field(default=30, ge=1)
    max_attempts: int = Field(default=5, ge=1)
    credit_source: bool = True            # ajoute "Source : <chaîne> <url>" dans la description
    freshness_half_life_hours: float = Field(default=48, ge=0.0)
    # Un même clip n'est publié que sur UN compte par plateforme (le moins chargé) : évite le
    # contenu dupliqué entre tes comptes, que les plateformes pénalisent.
    one_account_per_platform: bool = True
    # Anti-doublon : un clip dont l'empreinte perceptuelle est trop proche d'un clip de la bibliothèque est
    # refusé (distance de Hamming maximale par image ; 0 = désactivé)
    dedupe_distance: int = Field(default=10, ge=0, le=32)
    require_approval: bool = False        # si True, les clips arrivent en `pending_review` avant publication
    max_upload_mb: int = Field(default=512, ge=1)
    media_url_ttl_seconds: int = Field(default=3600, ge=60)
    session_ttl_seconds: int = Field(default=7 * 86400, ge=60)
    tokens_key_env: str = "VIDEOCAM_TOKENS_KEY"  # clé optionnelle de chiffrement des jetons OAuth au repos
    notifications: NotificationConfig = Field(default_factory=NotificationConfig)
    analytics: AnalyticsConfig = Field(default_factory=AnalyticsConfig)
    library: LibraryConfig = Field(default_factory=LibraryConfig)
    backup: BackupConfig = Field(default_factory=BackupConfig)
    youtube_quota: YouTubeQuotaConfig = Field(default_factory=YouTubeQuotaConfig)
    token_expiry_alert_days: int = Field(default=7, ge=1)   # alerte quand un jeton expire dans moins de N jours
    min_free_gb: float = Field(default=2.0, ge=0.0)          # alerte disque du VPS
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
