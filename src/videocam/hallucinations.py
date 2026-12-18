"""Nettoyage des hallucinations de Whisper (transcribe.hallucination_filter), appliqué après la transcription
et sans toucher au cache : on peut l'activer ou le régler sans retranscrire.

Retiré :
- un segment fait essentiellement d'une phrase connue (« Merci d'avoir regardé », « Sous-titres réalisés
  par... »), s'il y a un indice de silence : segment isolé (≥ 1,5 s de blanc autour), en tout début ou fin
  de vidéo, `no_speech_prob` ≥ 0,5 ou confiance moyenne des mots < 0,5 ;
- une boucle : le même segment court répété 3 fois ou plus d'affilée (on garde le premier) ;
- avec `min_word_probability` > 0, les mots dont la confiance Whisper est plus basse (si elle est connue).
"""

from __future__ import annotations

import logging
import re
from dataclasses import replace

from .config import TranscribeConfig
from .models import Segment, Transcript

log = logging.getLogger(__name__)
_PUNCT = re.compile(r"[^\w\s'-]+")


def normalize(text: str) -> str:
    return " ".join(_PUNCT.sub(" ", text.lower().replace("’", "'")).split())


def _mean_prob(seg: Segment) -> float | None:
    probs = [w.probability for w in seg.words if w.probability is not None]
    return sum(probs) / len(probs) if probs else None


def is_known_phrase(seg: Segment, phrases: list[str]) -> bool:
    text = normalize(seg.text)
    if not text:
        return False
    for p in phrases:
        np_ = normalize(p)
        # la phrase occupe l'essentiel du segment, ou l'ouvre (« Sous-titres réalisés par <nom> »)
        if np_ and np_ in text and (len(np_) >= 0.6 * len(text) or text.startswith(np_)):
            return True
    return False


def clean_transcript(tr: Transcript, cfg: TranscribeConfig) -> tuple[Transcript, int]:
    """Transcription nettoyée et nombre d'éléments retirés (segments + mots)."""
    lang = (tr.language or "").split("-")[0].lower()
    phrases = cfg.hallucination_phrases.get(lang, []) + [p for k, v in cfg.hallucination_phrases.items()
                                                          if k != lang for p in v if "." in p]  # amara.org...
    removed = 0
    kept: list[Segment] = []
    segs = tr.segments
    repeat_text, repeat_n = "", 0
    for i, seg in enumerate(segs):
        if cfg.hallucination_filter:
            norm = normalize(seg.text)
            if norm and norm == repeat_text and len(norm) <= 60:
                repeat_n += 1
            else:
                repeat_text, repeat_n = norm, 1
            if repeat_n >= 3 or (repeat_n == 2 and i + 1 < len(segs) and normalize(segs[i + 1].text) == norm):
                removed += 1  # boucle de répétition : on garde la première occurrence
                continue
            if is_known_phrase(seg, phrases):
                gap_before = seg.start - segs[i - 1].end if i > 0 else seg.start
                gap_after = segs[i + 1].start - seg.end if i + 1 < len(segs) else tr.duration - seg.end
                mean_p = _mean_prob(seg)
                silent = (min(gap_before, gap_after) >= 1.5 or i in (0, len(segs) - 1)
                          or (seg.no_speech_prob or 0.0) >= 0.5 or (mean_p is not None and mean_p < 0.5))
                if silent:
                    log.info("hallucination probable retirée à %.1f s : %r", seg.start, seg.text)
                    removed += 1
                    continue
        if cfg.min_word_probability > 0:
            words = [w for w in seg.words if w.probability is None or w.probability >= cfg.min_word_probability]
            if len(words) != len(seg.words):
                removed += len(seg.words) - len(words)
                if not words:
                    continue
                seg = replace(seg, words=words, text=" ".join(w.text for w in words))
        kept.append(seg)
    return replace(tr, segments=kept), removed
