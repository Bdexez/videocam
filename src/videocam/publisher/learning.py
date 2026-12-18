"""Créneaux appris : les heures où les clips d'un compte font le plus de vues (normalisées par la médiane du
compte, pour ne pas confondre l'heure et la croissance du compte), avec une part d'exploration pour continuer
d'apprendre."""

from __future__ import annotations

import hashlib
import statistics
from datetime import date, datetime
from zoneinfo import ZoneInfo

MIN_POSTS = 20          # publications mesurées nécessaires avant de remplacer les créneaux configurés
MIN_PER_HOUR = 2        # une heure n'est retenue que si elle a été essayée au moins deux fois
EXPLORE_SHARE = 0.2     # un jour sur cinq environ, le dernier créneau est tiré au hasard dans la plage


def learned_slots(samples: list[tuple[float, int]], zone: ZoneInfo, n: int, window: tuple[str, str],
                  min_gap_hours: int = 2, day: date | None = None, seed: str = "",
                  explore: float = EXPLORE_SHARE) -> list[str] | None:
    """`samples` : (published_at, vues). Renvoie `n` créneaux « HH:00 » ou None si les données manquent."""
    if n <= 0 or len(samples) < MIN_POSTS:
        return None
    med = statistics.median(v for _, v in samples) or 1
    by_hour: dict[int, list[float]] = {}
    for ts, views in samples:
        by_hour.setdefault(datetime.fromtimestamp(ts, zone).hour, []).append(views / med)
    start, end = (int(w.split(":")[0]) for w in window)
    hours = [h for h, v in by_hour.items() if len(v) >= MIN_PER_HOUR and start <= h <= end]
    if len(hours) < min(n, 3):
        return None
    ranked = sorted(hours, key=lambda h: statistics.mean(by_hour[h]), reverse=True)
    chosen: list[int] = []
    for h in ranked:
        if all(abs(h - c) >= min_gap_hours for c in chosen):
            chosen.append(h)
        if len(chosen) == n:
            break
    day = day or date.today()
    digest = int(hashlib.sha256(f"{seed}:{day.isoformat()}".encode()).hexdigest(), 16)
    if chosen and digest % 100 < explore * 100:
        free = [h for h in range(start, end + 1) if all(abs(h - c) >= min_gap_hours for c in chosen[:-1])]
        if free:
            chosen[-1] = free[(digest // 100) % len(free)]
    return [f"{h:02d}:00" for h in sorted(chosen)]
