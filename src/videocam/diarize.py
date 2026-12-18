"""Diarisation audio optionnelle (`render.diarization`) : qui parle, et quand, pour cadrer le bon visage.

On associe chaque locuteur détecté (pyannote.audio) au visage dont la bouche bouge le plus pendant ses tours
de parole, puis on impose ce visage à chaque instant où il parle. Là où la diarisation ne sait pas (silence,
chevauchement, visage absent), le choix par mouvement de bouche reprend la main.
"""

from __future__ import annotations

import logging
import os
import subprocess
import tempfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from .config import RenderConfig
from .reframe import SPEAKER_BUCKET_FRAC, SPEAKER_NEAR_FRAC, Sample

log = logging.getLogger(__name__)


@dataclass
class SpeakerTurn:
    start: float      # secondes depuis le début du clip
    end: float
    speaker: str


def speaker_at(turns: list[SpeakerTurn], t: float) -> str | None:
    active = [tr for tr in turns if tr.start <= t < tr.end]
    return max(active, key=lambda tr: tr.start).speaker if active else None


def assign_speakers(samples: list[Sample], turns: list[SpeakerTurn], src_w: int) -> dict[str, float]:
    """Locuteur -> position horizontale (cx) du visage qui bouge le plus la bouche pendant ses tours."""
    lane = SPEAKER_BUCKET_FRAC * src_w
    stats: dict[str, dict[int, list[float]]] = {}  # locuteur -> couloir -> [somme activité, n, somme cx]
    for s in samples:
        spk = speaker_at(turns, s.t)
        if spk is None:
            continue
        for f in s.faces:
            acc = stats.setdefault(spk, {}).setdefault(int(round(f.cx / lane)), [0.0, 0, 0.0])
            acc[0] += f.activity
            acc[1] += 1
            acc[2] += f.cx
    ranked = sorted(((v[0] / v[1], v[1], spk, b) for spk, lanes in stats.items() for b, v in lanes.items()),
                    reverse=True)
    mapping: dict[str, float] = {}
    taken: set[int] = set()
    for _, _, spk, b in ranked:  # un couloir par locuteur quand c'est possible
        if spk not in mapping and b not in taken:
            v = stats[spk][b]
            mapping[spk] = v[2] / v[1]
            taken.add(b)
    for spk, lanes in stats.items():  # plus de locuteurs que de visages : meilleur couloir quand même
        if spk not in mapping:
            b, v = max(lanes.items(), key=lambda kv: kv[1][0] / kv[1][1])
            mapping[spk] = v[2] / v[1]
    return mapping


def diarized_targets(samples: list[Sample], turns: list[SpeakerTurn], src_w: int) -> list[float | None]:
    """Position imposée à chaque échantillon (cx du visage du locuteur courant), ou None."""
    mapping = assign_speakers(samples, turns, src_w)
    near = SPEAKER_NEAR_FRAC * src_w
    out: list[float | None] = []
    for s in samples:
        spk = speaker_at(turns, s.t)
        target = mapping.get(spk) if spk else None
        if target is None or not s.faces:
            out.append(None)
            continue
        face = min(s.faces, key=lambda f: abs(f.cx - target))
        out.append(face.cx if abs(face.cx - target) <= max(face.w * 1.5, near) else None)
    return out


@lru_cache(maxsize=1)
def _load_pipeline(model: str, token: str | None):
    from pyannote.audio import Pipeline

    try:
        pipeline = Pipeline.from_pretrained(model, token=token)
    except TypeError:  # pyannote.audio 3.x
        pipeline = Pipeline.from_pretrained(model, use_auth_token=token)
    try:
        import torch

        if torch.cuda.is_available():
            pipeline.to(torch.device("cuda"))
    except Exception:
        pass
    return pipeline


def diarize_clip(video: Path, start: float, duration: float, cfg: RenderConfig) -> list[SpeakerTurn]:
    """Tours de parole du clip ; liste vide (et avertissement) si la diarisation est indisponible."""
    try:
        pipeline = _load_pipeline(cfg.diarization_model, os.environ.get(cfg.diarization_token_env) or None)
    except ImportError:
        log.warning("diarisation demandée mais pyannote.audio absent : pip install -e '.[diarize]'")
        return []
    except Exception as exc:
        log.warning("modèle de diarisation indisponible (%s) : jeton %s et conditions du modèle acceptées ?",
                    exc, cfg.diarization_token_env)
        return []
    with tempfile.TemporaryDirectory(prefix="videocam-diar-") as tmp:
        wav = Path(tmp) / "clip.wav"
        proc = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-ss", f"{start:.3f}",
                               "-t", f"{duration:.3f}", "-i", str(video), "-vn", "-ac", "1", "-ar", "16000", str(wav)],
                              capture_output=True, text=True)
        if proc.returncode != 0:
            log.warning("extraction audio pour la diarisation impossible : %s", proc.stderr[-300:])
            return []
        try:
            result = pipeline(str(wav))
        except Exception as exc:
            log.warning("diarisation impossible : %s", exc)
            return []
    annotation = getattr(result, "speaker_diarization", result)  # pyannote 4 : DiarizeOutput
    return [SpeakerTurn(round(turn.start, 3), round(turn.end, 3), str(spk))
            for turn, _, spk in annotation.itertracks(yield_label=True)]
