"""Chronométrage des étapes de la chaîne vidéo (par vidéo et par clip), enregistré dans state.db."""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager

# Étapes mesurées, dans l'ordre de la chaîne, avec leur libellé pour `videocam status` et `videocam bench`
VIDEO_STAGES = {
    "download_audio": "téléchargement audio",
    "transcribe": "transcription",
    "audio_cues": "indicateurs audio",
    "llm": "appel LLM",
    "align": "alignement forcé",
    "download_sections": "téléchargement des passages",
}
CLIP_STAGES = {
    "face_tracking": "suivi de visage",
    "scene_detection": "analyse des plans",
    "diarization": "diarisation",
    "audio_analysis": "analyse audio",
    "render": "rendu ffmpeg",
}
STAGE_LABELS = {**VIDEO_STAGES, **CLIP_STAGES}


class Timings:
    """Durées (s) par étape ; une étape répétée s'additionne."""

    def __init__(self) -> None:
        self.stages: dict[str, float] = {}

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self.add(name, time.perf_counter() - t0)

    def add(self, name: str, seconds: float) -> None:
        self.stages[name] = self.stages.get(name, 0.0) + seconds

    @property
    def total(self) -> float:
        return sum(self.stages.values())

    def rounded(self, digits: int = 3) -> dict[str, float]:
        return {k: round(v, digits) for k, v in self.stages.items()}


@contextmanager
def maybe_stage(timings: Timings | None, name: str) -> Iterator[None]:
    """`timings.stage(name)` si un chronométrage est demandé, sinon rien."""
    if timings is None:
        yield
    else:
        with timings.stage(name):
            yield
