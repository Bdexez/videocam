"""Modération avant envoi : un modèle léger relit chaque clip retenu (textes et transcription) au regard des
règles communautaires des plateformes. « block » : le clip n'est pas rendu ; « review » : il part en
validation manuelle sur le VPS ; « ok » : rien à signaler."""

from __future__ import annotations

import json
import logging

from .config import HighlightsConfig
from .highlights import LLMUsage, get_provider
from .models import Clip, Transcript

log = logging.getLogger(__name__)

FLAGS = ("hate", "harassment", "sexual", "violence", "dangerous", "self_harm", "misinformation", "minors",
         "defamation", "spam")

MODERATION_SCHEMA = {
    "type": "object",
    "properties": {"clips": {"type": "array", "items": {
        "type": "object",
        "properties": {"index": {"type": "integer"}, "verdict": {"type": "string", "enum": ["ok", "review", "block"]},
                       "flags": {"type": "array", "items": {"type": "string", "enum": list(FLAGS)}},
                       "reason": {"type": "string"}},
        "required": ["index", "verdict", "flags", "reason"], "additionalProperties": False}}},
    "required": ["clips"],
    "additionalProperties": False,
}

MODERATION_PROMPT = """You review short clips before they are published on YouTube Shorts, TikTok and Instagram \
Reels. For each clip, judge its texts and transcript against the platforms' community guidelines: hate, \
harassment, sexual content, graphic violence, dangerous acts, self-harm, health or financial misinformation, \
minors at risk, defamation of real people, spam. verdict "block" only for a clear violation, "review" when a \
human should check (borderline, sensitive topic, claims about real people), otherwise "ok". Reason in one \
short sentence, empty when ok."""


def moderate(clips: list[Clip], transcript: Transcript, cfg: HighlightsConfig, model: str, provider=None,
             usage_out: LLMUsage | None = None) -> list[dict]:
    """Un verdict {verdict, flags, reason} par clip, dans l'ordre. Si le modèle ne répond pas, tout passe en
    « review » : mieux vaut une validation manuelle qu'un clip non relu."""
    if not clips:
        return []
    words = transcript.words
    items = []
    for i, c in enumerate(clips):
        text = " ".join(w.text for w in words if c.start <= w.start < c.end)[:1500]
        items.append({"index": i, "title": c.title, "hook": c.hook, "description": c.description, "transcript": text})
    llm = provider or get_provider(cfg.provider)
    light = cfg.model_copy(update={"model": model, "effort": "low", "fallbacks": False})
    try:
        resp = llm.complete(system=MODERATION_PROMPT, user=json.dumps({"clips": items}, ensure_ascii=False),
                            schema=MODERATION_SCHEMA, cfg=light)
        if usage_out is not None and resp.usage is not None:
            usage_out.add(resp.usage)
        by_index = {int(x["index"]): x for x in json.loads(resp.text).get("clips", [])}
    except Exception as exc:
        log.warning("modération indisponible (%s) : clips envoyés en validation manuelle", exc)
        return [{"verdict": "review", "flags": [], "reason": "modération indisponible"} for _ in clips]
    out = []
    for i in range(len(clips)):
        x = by_index.get(i) or {"verdict": "review", "flags": [], "reason": "clip non relu par la modération"}
        out.append({"verdict": x.get("verdict") if x.get("verdict") in ("ok", "review", "block") else "review",
                    "flags": [f for f in x.get("flags") or [] if f in FLAGS], "reason": str(x.get("reason") or "")[:300]})
    return out
