"""Structures de données partagées entre les étapes du pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class Word:
    start: float
    end: float
    text: str
    probability: float | None = None      # confiance Whisper (absente des anciens caches)


@dataclass
class Segment:
    start: float
    end: float
    text: str
    words: list[Word] = field(default_factory=list)
    no_speech_prob: float | None = None   # probabilité Whisper que le segment soit du silence


@dataclass
class Transcript:
    language: str
    duration: float
    segments: list[Segment]

    @property
    def words(self) -> list[Word]:
        return [w for s in self.segments for w in s.words]

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Transcript":
        return cls(
            language=d["language"],
            duration=d["duration"],
            segments=[
                Segment(
                    start=s["start"],
                    end=s["end"],
                    text=s["text"],
                    words=[Word(**w) for w in s.get("words", [])],
                    no_speech_prob=s.get("no_speech_prob"),
                )
                for s in d["segments"]
            ],
        )


@dataclass
class VideoMeta:
    id: str
    url: str
    title: str
    channel: str
    channel_url: str
    duration: float
    upload_date: str | None = None
    heatmap: list[dict] = field(default_factory=list)  # "les plus revus" YouTube, si dispo
    description: str = ""
    local_path: str | None = None                       # source locale (dossier surveillé)
    license: str | None = None                          # licence déclarée sur YouTube (champ `license` de yt-dlp)

    @property
    def is_local(self) -> bool:
        return self.local_path is not None


@dataclass
class Clip:
    start: float
    end: float
    title: str
    hook: str
    description: str
    hashtags: list[str]
    score: int
    reason: str
    # Textes par plateforme (même appel LLM) ; vides pour les anciens clips : légendes construites comme avant
    youtube_title: str = ""
    tiktok_caption: str = ""
    instagram_caption: str = ""
    hook_variants: list[str] = field(default_factory=list)
    # Clip en plusieurs morceaux (mise en place + chute, digression retirée) ; vide = d'un seul tenant
    segments: list[tuple[float, float]] = field(default_factory=list)
    theme: str = ""                       # sujet du clip en 1 à 3 mots
    # Série « Partie 1/2 » : un moment trop long découpé en parties publiées dans l'ordre sur le même compte
    series: str = ""                      # identifiant de la série (début du moment d'origine), vide = clip seul
    review: dict = field(default_factory=dict)   # modération : {"flags", "reason"} si validation manuelle demandée
    part: int = 0
    parts: int = 0
    mood: str = ""                        # émotion dominante (MOODS), sert au choix de la musique

    @property
    def duration(self) -> float:
        return self.end - self.start
