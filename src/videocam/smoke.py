"""Tests réels minimaux, à lancer à la main : un vrai appel au LLM et un vrai upload de test.

- `videocam smoke llm` : sélection des moments sur une transcription fixture (aucune vidéo à télécharger),
  affiche les clips, les tokens consommés (dont le cache) et le coût estimé ;
- `videocam smoke upload <compte>` : génère un clip de test et le fait envoyer par le VPS sur ce compte,
  en privé / non répertorié (voir `Publisher.smoke_upload`).
"""

from __future__ import annotations

import json
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from .config import HighlightsConfig
from .models import Clip, Transcript, VideoMeta

if TYPE_CHECKING:
    from .highlights import LLMUsage

FIXTURE_TRANSCRIPT = Path(__file__).parent / "fixtures" / "labo_sommeil_fr.json"
SMOKE_TITLE = "videocam — test d'upload (à supprimer)"
SMOKE_DESCRIPTION = "Vidéo de test envoyée par `videocam smoke upload` pour vérifier la connexion du compte."


def load_transcript(path: Path | None = None) -> tuple[VideoMeta, Transcript]:
    """Charge une transcription (format du cache Whisper ou fixture) et des métadonnées minimales."""
    src = path or FIXTURE_TRANSCRIPT
    payload = json.loads(src.read_text(encoding="utf-8"))
    transcript = Transcript.from_dict(payload)
    meta = VideoMeta(
        id=f"smoke-{src.stem}", url="", title=payload.get("title") or "Le Labo du Quotidien — sommeil et énergie",
        channel=payload.get("channel") or "videocam smoke", channel_url="", duration=transcript.duration,
        description=payload.get("description") or "",
    )
    return meta, transcript


@dataclass
class SmokeLLMResult:
    clips: list[Clip]
    usage: LLMUsage
    elapsed_s: float
    meta: VideoMeta
    transcript: Transcript
    errors: list[str] = field(default_factory=list)


def run_llm(cfg: HighlightsConfig, transcript_path: Path | None = None, provider=None,
            max_clips: int | None = None) -> SmokeLLMResult:
    from .highlights import LLMUsage, select_highlights

    meta, transcript = load_transcript(transcript_path)
    usage = LLMUsage(model=cfg.model)
    t0 = time.monotonic()
    clips = select_highlights(meta, transcript, cfg, max_clips=max_clips, provider=provider, usage_out=usage)
    return SmokeLLMResult(clips=clips, usage=usage, elapsed_s=time.monotonic() - t0, meta=meta,
                          transcript=transcript)


def make_test_clip(dest: Path, seconds: float = 6.0, width: int = 1080, height: int = 1920) -> Path:
    """Clip vertical H.264 + AAC généré par ffmpeg (mire animée + bip), accepté par les trois plateformes."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
           "-f", "lavfi", "-i", f"testsrc2=s={width}x{height}:r=30:d={seconds}",
           "-f", "lavfi", "-i", f"sine=frequency=660:d={seconds}",
           "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-profile:v", "high",
           "-c:a", "aac", "-b:a", "128k", "-ac", "2", "-shortest", "-movflags", "+faststart", str(dest)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"génération du clip de test impossible : {proc.stderr[-500:]}")
    return dest
