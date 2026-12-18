"""Créneaux de publication, priorité des clips en attente et rédaction des légendes par compte.

Modèle « à la demande » : on ne fixe pas l'horaire d'un clip à sa réception. À chaque créneau d'un
compte, on publie le meilleur clip disponible (score de l'IA pondéré par la fraîcheur). Les meilleurs
moments passent donc devant, et une file trop longue ne repousse pas tout à dans trois semaines.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta, tzinfo
from zoneinfo import ZoneInfo

from ..config import AccountConfig, PlatformSchedule


def _hm(value: str) -> tuple[int, int]:
    hh, mm = (int(x) for x in value.split(":"))
    return hh, mm


def day_slots(schedule: PlatformSchedule, day: date, zone: tzinfo | None) -> list[datetime]:
    """Créneaux d'un jour : explicites, sinon `max_per_day` créneaux régulièrement répartis dans la plage."""
    if schedule.slots:
        times = sorted(_hm(s) for s in schedule.slots)
        return [datetime(day.year, day.month, day.day, h, m, tzinfo=zone) for h, m in times]
    n = max(0, schedule.max_per_day)
    (h1, m1), (h2, m2) = _hm(schedule.window[0]), _hm(schedule.window[1])
    start = datetime(day.year, day.month, day.day, h1, m1, tzinfo=zone)
    end = datetime(day.year, day.month, day.day, h2, m2, tzinfo=zone)
    if end <= start:
        end += timedelta(days=1)
    step = (end - start) / max(n, 1)
    return [(start + step * (i + 0.5)).replace(second=0, microsecond=0) for i in range(n)]


def due_slot(schedule: PlatformSchedule, now: datetime, used: list[tuple[float | None, float | None]],
             last_published: float | None) -> float | None:
    """Créneau à honorer maintenant (timestamp), ou None.

    `used` : (slot_at, published_at) des publications récentes du compte. Un créneau est dû s'il est
    passé depuis moins de `grace_minutes`, pas encore consommé, sous le plafond du jour et en respectant
    l'écart minimal avec la publication précédente.
    """
    zone = now.tzinfo
    assert isinstance(zone, ZoneInfo)
    consumed = {round(s) for s, _ in used if s is not None}
    today = now.date()
    timestamps = (slot if slot is not None else published for slot, published in used)
    published_today = sum(
        1 for timestamp in timestamps
        if timestamp is not None and datetime.fromtimestamp(timestamp, zone).date() == today
    )
    if published_today >= schedule.max_per_day:
        return None
    if last_published and now.timestamp() - last_published < schedule.min_gap_minutes * 60:
        return None
    grace = timedelta(minutes=schedule.grace_minutes)
    candidates = [s for d in (today - timedelta(days=1), today) for s in day_slots(schedule, d, zone)]
    for slot in sorted(candidates, reverse=True):  # le plus récent d'abord
        if slot > now or now - slot > grace:
            continue
        if round(slot.timestamp()) in consumed:
            return None  # le dernier créneau passé est déjà pris : on attend le suivant
        if slot.date() != today and published_today:
            return None
        return slot.timestamp()
    return None


def next_slot_time(schedule: PlatformSchedule, now: datetime, horizon_days: int = 3) -> float | None:
    """Prochain créneau à venir (pour l'affichage)."""
    for offset in range(horizon_days + 1):
        for slot in day_slots(schedule, now.date() + timedelta(days=offset), now.tzinfo):
            if slot > now:
                return slot.timestamp()
    return None


def priority(score: float, age_hours: float, half_life_hours: float) -> float:
    if half_life_hours <= 0:
        return score
    return score * 0.5 ** (max(0.0, age_hours) / half_life_hours)


def publications_per_day(account) -> int:
    return min(account.max_per_day, len(account.slots)) if account.slots else account.max_per_day


def stock_forecast(stock: int, per_day: int, inflow_per_day: float, now: float) -> dict:
    """Prévision du stock d'un compte : jours couverts au rythme de publication, et date où la file sera
    vide si les arrivées (clips reçus ou redistribués) ne suivent pas ce rythme (None = la file tient)."""
    days_left = round(stock / per_day, 2) if per_day > 0 else None
    net = per_day - inflow_per_day
    dry_at = now + stock / net * 86400 if per_day > 0 and net > 0 else None
    return {"stock": stock, "per_day": per_day, "inflow_per_day": round(inflow_per_day, 2),
            "days_left": days_left, "dry_at": dry_at}


def _niche_words(text: str | None) -> set[str]:
    import unicodedata
    plain = unicodedata.normalize("NFKD", text or "").encode("ascii", "ignore").decode().lower()
    return {w.strip() for w in plain.replace(";", ",").split(",") if w.strip()}


def niche_matches(account_niche: str | None, clip_niche: str | None) -> bool:
    """Un compte sans niche reçoit tout ; un compte avec niche ne reçoit que les clips d'une de ses niches
    (liste séparée par des virgules, sans tenir compte des accents ni des majuscules)."""
    wanted = _niche_words(account_niche)
    return not wanted or bool(wanted & _niche_words(clip_niche))


# --------------------------------------------------------------------------- légendes


def _hashtags(meta: dict, limit: int = 5) -> str:
    return " ".join(f"#{h.replace(' ', '')}" for h in meta.get("hashtags", [])[:limit])


def _credit(meta: dict, enabled: bool) -> str:
    """Crédit de la source. Toujours présent pour une vidéo Creative Commons : la licence CC BY l'exige."""
    cc = meta.get("rights") == "creative_commons"
    if not meta.get("source_url") or not (enabled or cc):
        return ""
    return f"Source : {meta.get('source_channel') or 'YouTube'} — {meta['source_url']}" + (" (licence CC BY)" if cc else "")


def _music_credit(meta: dict) -> str:
    """Crédit de la musique de fond d'une variante (licence CC BY : obligatoire)."""
    credit = ((meta.get("variant") or {}).get("music_credit") or "").strip()
    return f"Musique : {credit}" if credit else ""


def _series(meta: dict) -> str:
    """« Partie 1/2 » pour un clip d'une série, dans la langue du clip."""
    from ..subtitles import series_label

    sr = meta.get("series") or {}
    return series_label(int(sr.get("part") or 0), int(sr.get("parts") or 0), meta.get("language")) or ""


def _platform_text(meta: dict, key: str) -> str:
    """Texte généré pour une plateforme (clips récents), vide pour les clips reçus avant cette option."""
    return str((meta.get("texts") or {}).get(key) or "").strip()


def youtube_texts(meta: dict, add_shorts_tag: bool, credit: bool, suffix: str = "") -> tuple[str, str, list[str]]:
    title = (_platform_text(meta, "youtube_title") or meta["title"]).replace("<", "").replace(">", "").strip()
    label = _series(meta)
    if label:
        title = f"{title[:100 - len(label) - 12]} ({label})"
    if add_shorts_tag and len(title) <= 91:
        title += " #Shorts"
    parts = [meta.get("description", ""), _hashtags(meta), suffix, _credit(meta, credit), _music_credit(meta)]
    description = "\n\n".join(p for p in parts if p).replace("<", "").replace(">", "")[:4900]
    tags = [h for h in meta.get("hashtags", [])][:10]
    return title[:100], description, tags


def social_caption(meta: dict, credit: bool, max_len: int = 2200, suffix: str = "", platform: str = "") -> str:
    """Légende TikTok / Instagram : texte généré pour la plateforme s'il existe, sinon titre + description."""
    generated = _platform_text(meta, f"{platform}_caption") if platform else ""
    head = [generated] if generated else [meta["title"], meta.get("description", "")]
    label = _series(meta)
    if label:
        head[0] = f"{label} — {head[0]}"
    parts = [*head, _hashtags(meta), suffix, _credit(meta, credit), _music_credit(meta)]
    return "\n\n".join(p for p in parts if p)[:max_len]


def account_texts(account: AccountConfig, meta: dict, default_credit: bool) -> dict:
    credit = default_credit if account.credit_source is None else account.credit_source
    if account.platform == "youtube":
        title, description, tags = youtube_texts(meta, account.add_shorts_tag, credit, account.caption_suffix)
        return {"title": title, "description": description, "tags": tags}
    return {"caption": social_caption(meta, credit, suffix=account.caption_suffix, platform=account.platform)}
