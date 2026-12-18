"""Empreinte perceptuelle d'un clip (hash DCT de quelques images) : deux clips du même moment, même ré-encodés
ou sous-titrés autrement, ont des empreintes proches ; le VPS refuse un quasi-doublon."""

from __future__ import annotations

import logging
from pathlib import Path

log = logging.getLogger(__name__)


def frame_hash(frame) -> int:
    """pHash 64 bits : DCT 32×32 en niveaux de gris, 8×8 basses fréquences comparées à leur médiane."""
    import cv2
    import numpy as np

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    low = cv2.dct(small)[:8, :8].flatten()
    med = float(np.median(low[1:]))
    bits = 0
    for v in low:
        bits = (bits << 1) | int(v > med)
    return bits


def video_phashes(path: Path, duration: float, n: int = 5) -> list[str]:
    """Empreintes de `n` images réparties sur le clip (en hexadécimal) ; vide si l'analyse échoue. Seule la
    bande centrale de l'image compte : l'accroche, les mentions et filigranes (haut) et les sous-titres (bas)
    changent d'une version à l'autre du même moment."""
    try:
        from .reframe import iter_frames

        fps = n / max(1.0, duration)
        start = duration / (2 * n)
        h = 284
        band = slice(int(h * 0.15), int(h * 0.70))
        return [f"{frame_hash(f[band]):016x}" for f in iter_frames(path, start, duration - start, fps, 160, h)][:n]
    except Exception as exc:
        log.warning("empreinte perceptuelle impossible pour %s (%s)", path.name, exc)
        return []


def hamming(a: str, b: str) -> int:
    return bin(int(a, 16) ^ int(b, 16)).count("1")


def is_near_duplicate(a: list[str], b: list[str], max_distance: int = 10, min_share: float = 0.6) -> bool:
    """Quasi-doublon : au moins `min_share` des images ont une voisine (même rang ±1) à moins de
    `max_distance` bits."""
    if not a or not b:
        return False
    close = 0
    for i, h in enumerate(a):
        near = [b[j] for j in (i - 1, i, i + 1) if 0 <= j < len(b)]
        if any(hamming(h, x) <= max_distance for x in near):
            close += 1
    return close >= max(1, round(min_share * len(a)))
