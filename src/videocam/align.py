"""Alignement forcé optionnel des mots (transcribe.forced_alignment, extra `align`).

Appliqué seulement aux passages retenus par la sélection : on réaligne le texte Whisper de chaque clip sur son
audio avec un modèle CTC (ctc-forced-aligner, modèle MMS par défaut), pour des bornes de mots plus fiables
que les timestamps de Whisper. Le premier appel télécharge le modèle d'alignement (de l'ordre du Go) :
l'option est désactivée par défaut. Attention : la licence du modèle par défaut est CC-BY-NC 4.0.

En cas d'échec (bibliothèque absente, langue inconnue, nombre de mots différent), les timestamps Whisper
restent inchangés.
"""

from __future__ import annotations

import logging
import subprocess
import tempfile
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

from .config import TranscribeConfig
from .models import Transcript, Word

log = logging.getLogger(__name__)
MARGIN_S = 1.0
# ctc-forced-aligner attend des codes ISO 639-3
ISO3 = {"fr": "fra", "en": "eng", "es": "spa", "de": "deu", "it": "ita", "pt": "por", "nl": "nld", "ar": "ara",
        "ru": "rus", "ja": "jpn", "zh": "cmn", "ko": "kor", "pl": "pol", "tr": "tur", "uk": "ukr", "hi": "hin"}


class Aligner:
    """Enveloppe minimale autour de ctc-forced-aligner (chargé paresseusement)."""

    def __init__(self, device: str = "auto"):
        import torch
        from ctc_forced_aligner import load_alignment_model

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.model, self.tokenizer = load_alignment_model(
            device, dtype=torch.float16 if device == "cuda" else torch.float32)

    def align(self, wav: Path, text: str, language: str) -> list[dict]:
        from ctc_forced_aligner import (
            generate_emissions,
            get_alignments,
            get_spans,
            load_audio,
            postprocess_results,
            preprocess_text,
        )

        waveform = load_audio(str(wav), self.model.dtype, self.model.device)
        emissions, stride = generate_emissions(self.model, waveform, batch_size=4)
        tokens_starred, text_starred = preprocess_text(text, romanize=True, language=language)
        segments, scores, blank = get_alignments(emissions, tokens_starred, self.tokenizer)
        spans = get_spans(tokens_starred, segments, blank)
        return postprocess_results(text_starred, spans, stride, scores)


@lru_cache(maxsize=1)
def _aligner(device: str) -> Aligner:
    return Aligner(device)


def _extract(audio: Path, start: float, duration: float, dest: Path) -> None:
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-ss", f"{start:.3f}", "-t",
                    f"{duration:.3f}", "-i", str(audio), "-vn", "-ac", "1", "-ar", "16000", str(dest)],
                   check=True, capture_output=True)


def align_spans(audio: Path, transcript: Transcript, spans: list[tuple[float, float]], cfg: TranscribeConfig,
                aligner=None) -> tuple[Transcript, int]:
    """Réaligne les mots des passages `spans` ; renvoie la transcription et le nombre de mots réalignés."""
    lang = ISO3.get((transcript.language or "").split("-")[0].lower())
    if lang is None:
        log.warning("alignement forcé : langue %r non prise en charge, timestamps Whisper conservés",
                    transcript.language)
        return transcript, 0
    try:
        engine = aligner or _aligner(cfg.align_device)
    except ImportError:
        log.warning("alignement forcé demandé mais ctc-forced-aligner absent : pip install -e '.[align]'")
        return transcript, 0
    except Exception as exc:
        log.warning("modèle d'alignement indisponible (%s), timestamps Whisper conservés", exc)
        return transcript, 0

    new_times: dict[int, tuple[float, float]] = {}  # id(mot) -> (début, fin)
    words = transcript.words
    with tempfile.TemporaryDirectory(prefix="videocam-align-") as tmp:
        for n, (a, b) in enumerate(spans):
            a0 = max(0.0, a - MARGIN_S)
            chunk = [w for w in words if w.start >= a0 and w.end <= b + MARGIN_S]
            if not chunk:
                continue
            wav = Path(tmp) / f"span{n}.wav"
            try:
                _extract(audio, a0, b + MARGIN_S - a0, wav)
                result = engine.align(wav, " ".join(w.text for w in chunk), lang)
            except Exception as exc:
                log.warning("alignement du passage %.1f-%.1f s impossible : %s", a, b, exc)
                continue
            if len(result) != len(chunk):
                log.warning("alignement du passage %.1f-%.1f s : %d mots alignés pour %d, ignoré",
                            a, b, len(result), len(chunk))
                continue
            for w, r in zip(chunk, result):
                s, e = round(a0 + float(r["start"]), 3), round(a0 + float(r["end"]), 3)
                if e > s:
                    new_times[id(w)] = (s, e)
    if not new_times:
        return transcript, 0
    segments = []
    for seg in transcript.segments:
        ws = [replace(w, start=new_times[id(w)][0], end=new_times[id(w)][1]) if id(w) in new_times else w
              for w in seg.words]
        segments.append(replace(seg, words=ws))
    return replace(transcript, segments=segments), len(new_times)


__all__ = ["Word", "align_spans"]
