"""Sources automatiques : clé et rendement par source, production à la demande, contrôle de niche par LLM."""

from __future__ import annotations

import json
import logging

from .config import Channel, HighlightsConfig, LocalSource, SearchSource, SourceOptions
from .highlights import LLMUsage, get_provider
from .models import VideoMeta
from .publisher.scheduling import niche_matches

log = logging.getLogger(__name__)

AnySource = Channel | LocalSource | SearchSource


def source_key(src: SourceOptions) -> str:
    if isinstance(src, SearchSource):
        return f"search:{src.query}"
    if isinstance(src, LocalSource):
        return f"dir:{src.path}"
    if isinstance(src, Channel):
        return f"channel:{src.url}"
    return "manual"


def source_label(src: SourceOptions) -> str:
    if isinstance(src, Channel):
        return src.name or src.url
    return source_key(src).split(":", 1)[1]


def source_yield(stats: dict | None) -> float:
    """Clips par vidéo traitée, pondérés par le score moyen. Une source sans historique part avec un a priori
    favorable (2 clips par vidéo, score 75) pour être essayée ; il s'efface à mesure que les vidéos passent."""
    stats = stats or {}
    done, clips = int(stats.get("done") or 0), int(stats.get("clips") or 0)
    skipped = int(stats.get("skipped") or 0)
    per_video = (clips + 2) / (done + skipped + 1)       # une vidéo écartée (hors niche, licence) compte pour rien
    score = float(stats.get("avg_score") or 75) / 100
    return round(per_video * score, 3)


def needy_accounts(status: dict, backlog_days: float) -> list[dict]:
    """Comptes actifs et connectés dont la file couvre moins de `backlog_days` jours."""
    return [a for a in status.get("accounts", [])
            if a.get("enabled") and a.get("connected")
            and (backlog_days <= 0 or float(a.get("backlog_days") or 0) < backlog_days)]


def source_needed(src: SourceOptions, needy: list[dict], targets: list[str]) -> bool:
    """La source alimente-t-elle au moins un compte qui manque de clips (cible, niche, langue) ?"""
    for a in needy:
        if targets and a.get("name") not in targets and a.get("platform") not in targets:
            continue
        if not niche_matches(a.get("niche"), src.niche):
            continue
        langs = [x.lower() for x in (a.get("languages") or [])]
        if langs and src.lang and src.lang.lower() not in langs:
            continue
        return True
    return False


def account_accepts(account: dict, meta: dict) -> bool:
    """Même règle que le VPS : cible demandée par le PC (comptes ou plateformes), langue, niche."""
    wanted = meta.get("accounts") or meta.get("platforms") or []
    if wanted and account.get("name") not in wanted and account.get("platform") not in wanted:
        return False
    lang = (meta.get("language") or "").lower()
    langs = {x.lower() for x in (account.get("languages") or [])}
    if langs and lang and lang not in langs and not (account.get("edit") or {}).get("subtitles_lang"):
        return False
    return niche_matches(account.get("niche"), meta.get("niche"))


def niche_check_enabled(src: SourceOptions) -> bool:
    if src.niche_check is not None:
        return src.niche_check and bool(src.niche)
    return isinstance(src, SearchSource)


NICHE_SCHEMA = {
    "type": "object",
    "properties": {"fits": {"type": "boolean"}, "reason": {"type": "string"}},
    "required": ["fits", "reason"],
    "additionalProperties": False,
}

NICHE_PROMPT = """You check whether a long video belongs to the niche of a short-form video account, from its \
metadata only. Answer fits=true only if most of the video is clearly about the niche; otherwise false. \
Give the reason in one short sentence."""


def niche_fits(meta: VideoMeta, niche: str, cfg: HighlightsConfig, model: str, provider=None,
               usage_out: LLMUsage | None = None) -> tuple[bool, str]:
    """Contrôle court (modèle léger, quelques centaines de tokens) avant tout téléchargement. En cas d'erreur
    du LLM, la vidéo est acceptée : le choix des moments forts reste le vrai filtre."""
    llm = provider or get_provider(cfg.provider)
    light = cfg.model_copy(update={"model": model, "effort": "low", "fallbacks": False})
    user = (f"Niche: {niche}\nTitle: {meta.title}\nChannel: {meta.channel}\nDuration: {int(meta.duration // 60)} min\n"
            f"Description: {meta.description[:1000]}")
    try:
        resp = llm.complete(system=NICHE_PROMPT, user=user, schema=NICHE_SCHEMA, cfg=light)
        data = json.loads(resp.text)
    except Exception as exc:
        log.warning("contrôle de niche indisponible pour %s (%s) : vidéo acceptée", meta.id, exc)
        return True, "contrôle indisponible"
    if usage_out is not None and resp.usage is not None:
        usage_out.add(resp.usage)
    return bool(data.get("fits")), str(data.get("reason") or "")[:300]
