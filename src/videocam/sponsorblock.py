"""Passages sponsorisés signalés par la communauté SponsorBlock (API publique, requête par préfixe de hash :
l'identifiant de la vidéo n'est jamais envoyé en clair). Ces passages sont retirés de ce que lit l'IA et un
clip qui les chevauche est écarté."""

from __future__ import annotations

import hashlib
import json
import logging

import httpx

from .models import Clip, Transcript

log = logging.getLogger(__name__)

SB_API = "https://sponsor.ajay.app/api/skipSegments/"


def fetch_segments(video_id: str, categories: list[str], client: httpx.Client | None = None,
                   timeout: float = 5.0) -> list[tuple[float, float, str]]:
    """Segments (début, fin, catégorie) d'une vidéo YouTube ; vide si aucun ou si l'API ne répond pas."""
    prefix = hashlib.sha256(video_id.encode("utf-8")).hexdigest()[:4]
    try:
        r = (client or httpx).get(SB_API + prefix, params={"categories": json.dumps(categories)}, timeout=timeout)
        if r.status_code == 404:
            return []
        r.raise_for_status()
        items = r.json()
    except Exception as exc:
        log.info("SponsorBlock indisponible pour %s (%s)", video_id, exc)
        return []
    out = []
    for item in items:
        if item.get("videoID") != video_id:
            continue  # même préfixe de hash, autre vidéo
        for seg in item.get("segments") or []:
            a, b = (seg.get("segment") or [0, 0])[:2]
            if b > a:
                out.append((float(a), float(b), str(seg.get("category") or "")))
    return sorted(out)


def _overlap(a: float, b: float, segs: list[tuple[float, float, str]]) -> float:
    return sum(max(0.0, min(b, e) - max(a, s)) for s, e, _ in segs)


def strip_transcript(transcript: Transcript, segs: list[tuple[float, float, str]]) -> Transcript:
    """Transcription sans les phrases qui tombent pour plus de moitié dans un passage sponsorisé."""
    if not segs:
        return transcript
    kept = [s for s in transcript.segments if _overlap(s.start, s.end, segs) <= 0.5 * max(1e-3, s.end - s.start)]
    return Transcript(transcript.language, transcript.duration, kept)


def overlaps_sponsor(clip: Clip, segs: list[tuple[float, float, str]], ratio: float = 0.2) -> bool:
    return _overlap(clip.start, clip.end, segs) > ratio * max(1e-3, clip.end - clip.start)
