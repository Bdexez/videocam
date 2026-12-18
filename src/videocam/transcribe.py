"""Transcription mot à mot avec faster-whisper (CTranslate2).

Sur GPU NVIDIA : float16 + inférence par lots, ~50-100x le temps réel avec large-v3-turbo.
Le modèle est chargé une seule fois par processus et le résultat est mis en cache en JSON.
"""

from __future__ import annotations

import json
import logging
from functools import lru_cache
from pathlib import Path

from .config import TranscribeConfig
from .models import Segment, Transcript, Word

log = logging.getLogger(__name__)


def _resolve_device(cfg: TranscribeConfig) -> tuple[str, str]:
    device = cfg.device
    if device == "auto":
        try:
            import ctranslate2

            device = "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"
        except Exception:
            device = "cpu"
    compute = cfg.compute_type
    if compute == "auto":
        compute = "float16" if device == "cuda" else "int8"
    return device, compute


@lru_cache(maxsize=1)
def _load_model(model_name: str, device: str, compute_type: str, batched: bool):
    from faster_whisper import BatchedInferencePipeline, WhisperModel

    log.info("chargement de Whisper %s (%s, %s)", model_name, device, compute_type)
    model = WhisperModel(model_name, device=device, compute_type=compute_type)
    return BatchedInferencePipeline(model=model) if batched else model


def _cache_meta(cfg: TranscribeConfig, language: str | None) -> dict:
    return {"model": cfg.model, "language": language, "vad_filter": cfg.vad_filter}


def transcribe(audio: Path, cfg: TranscribeConfig, language: str | None = None,
               cache: Path | None = None) -> Transcript:
    expected_meta = _cache_meta(cfg, language)
    if cache and cache.exists():
        try:
            payload = json.loads(cache.read_text(encoding="utf-8"))
            if payload.get("_meta") == expected_meta:
                return Transcript.from_dict(payload)
            log.info("cache de transcription invalidé (modèle/langue modifié) : %s", cache.name)
        except (ValueError, KeyError):
            log.warning("cache de transcription illisible, recalcul : %s", cache.name)

    device, compute = _resolve_device(cfg)
    batched = cfg.batch_size > 1
    model = _load_model(cfg.model, device, compute, batched)

    kwargs: dict = {
        "language": language,
        "word_timestamps": True,
        "vad_filter": cfg.vad_filter,
        "condition_on_previous_text": False,  # limite les hallucinations en boucle
    }
    if batched:
        kwargs["batch_size"] = cfg.batch_size
    segments_iter, info = model.transcribe(str(audio), **kwargs)

    segments: list[Segment] = []
    for s in segments_iter:
        words = [
            Word(start=round(w.start, 3), end=round(w.end, 3), text=w.word.strip(),
                 probability=round(float(w.probability), 3) if getattr(w, "probability", None) is not None else None)
            for w in (s.words or [])
            if w.word.strip()
        ]
        nsp = getattr(s, "no_speech_prob", None)
        segments.append(Segment(start=round(s.start, 3), end=round(s.end, 3), text=s.text.strip(), words=words,
                                no_speech_prob=round(float(nsp), 3) if nsp is not None else None))

    transcript = Transcript(language=info.language, duration=float(info.duration), segments=segments)
    log.info("transcription : %d segments, langue=%s", len(segments), info.language)
    if cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        payload = {"_meta": expected_meta, **transcript.to_dict()}
        cache.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return transcript
