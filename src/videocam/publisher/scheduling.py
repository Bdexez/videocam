"""Attribution des créneaux de publication et rédaction des légendes par plateforme."""

from __future__ import annotations

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from ..config import PlatformSchedule


def next_slot(schedule: PlatformSchedule, taken: list[float], tz: str, now: datetime | None = None,
              min_delay: timedelta = timedelta(minutes=5), horizon_days: int = 120) -> float:
    """Premier créneau libre (timestamp UTC) respectant les horaires et le plafond quotidien."""
    zone = ZoneInfo(tz)
    now = (now or datetime.now(zone)).astimezone(zone)
    earliest = now + min_delay
    taken_set = {round(t) for t in taken}
    per_day: dict[str, int] = {}
    for t in taken:
        day = datetime.fromtimestamp(t, zone).date().isoformat()
        per_day[day] = per_day.get(day, 0) + 1
    slots = sorted(schedule.slots)
    for offset in range(horizon_days):
        day = (now + timedelta(days=offset)).date()
        if per_day.get(day.isoformat(), 0) >= schedule.max_per_day:
            continue
        for slot in slots:
            hh, mm = (int(x) for x in slot.split(":"))
            dt = datetime(day.year, day.month, day.day, hh, mm, tzinfo=zone)
            if dt < earliest or round(dt.timestamp()) in taken_set:
                continue
            return dt.timestamp()
    raise RuntimeError("aucun créneau libre dans l'horizon de planification")


def _hashtags(meta: dict, limit: int = 5) -> str:
    return " ".join(f"#{h.replace(' ', '')}" for h in meta.get("hashtags", [])[:limit])


def _credit(meta: dict, enabled: bool) -> str:
    if not enabled or not meta.get("source_url"):
        return ""
    return f"Source : {meta.get('source_channel') or 'YouTube'} — {meta['source_url']}"


def youtube_texts(meta: dict, add_shorts_tag: bool, credit: bool) -> tuple[str, str, list[str]]:
    title = meta["title"].replace("<", "").replace(">", "").strip()
    if add_shorts_tag and len(title) <= 91:
        title += " #Shorts"
    parts = [meta.get("description", ""), _hashtags(meta), _credit(meta, credit)]
    description = "\n\n".join(p for p in parts if p)[:4900]
    tags = [h for h in meta.get("hashtags", [])][:10]
    return title[:100], description, tags


def social_caption(meta: dict, credit: bool, max_len: int = 2200) -> str:
    parts = [meta["title"], meta.get("description", ""), _hashtags(meta), _credit(meta, credit)]
    return "\n\n".join(p for p in parts if p)[:max_len]
