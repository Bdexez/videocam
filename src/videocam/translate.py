"""Sous-titres traduits : un appel LLM traduit les lignes de sous-titres d'un clip, l'accroche et les légendes ;
les mots traduits reprennent le minutage de chaque ligne d'origine, au prorata de leur longueur."""

from __future__ import annotations

import json
import logging

from .config import HighlightsConfig
from .highlights import LLMUsage, get_provider
from .models import Word

log = logging.getLogger(__name__)

TEXT_FIELDS = ("hook", "title", "description", "youtube_title", "tiktok_caption", "instagram_caption")

TRANSLATE_SCHEMA = {
    "type": "object",
    "properties": {"lines": {"type": "array", "items": {"type": "string"}},
                   **{k: {"type": "string"} for k in TEXT_FIELDS}},
    "required": ["lines", *TEXT_FIELDS],
    "additionalProperties": False,
}

TRANSLATE_PROMPT = """You translate the burned-in subtitles and the texts of a short vertical video into {target}. \
Return exactly one translated line for each input line, in the same order (the count must match): natural \
spoken {target}, as short as the original. Translate the other fields with the same constraints: hook at most \
7 words, youtube_title at most 80 characters, tiktok_caption at most 150 characters, instagram_caption at most \
300 characters; keep hashtags out; leave an empty field empty."""


def phrases(words: list[Word], max_words: int = 10, max_gap: float = 0.6) -> list[list[Word]]:
    """Lignes de sous-titres : coupées aux pauses, à la ponctuation forte ou tous les `max_words` mots."""
    out: list[list[Word]] = []
    cur: list[Word] = []
    for w in words:
        if cur and (w.start - cur[-1].end > max_gap or len(cur) >= max_words):
            out.append(cur)
            cur = []
        cur.append(w)
        if w.text.rstrip().endswith((".", "!", "?", "…")):
            out.append(cur)
            cur = []
    if cur:
        out.append(cur)
    return out


def spread(line: str, start: float, end: float) -> list[Word]:
    """Mots d'une ligne traduite répartis sur [start, end] au prorata du nombre de caractères."""
    tokens = line.split()
    if not tokens or end <= start:
        return []
    total = sum(len(t) for t in tokens)
    out, t = [], start
    for tok in tokens:
        d = (end - start) * len(tok) / total
        out.append(Word(round(t, 3), round(t + d, 3), tok))
        t += d
    return out


def translate_clip(words: list[Word], meta: dict, target: str, cfg: HighlightsConfig, provider=None,
                   usage_out: LLMUsage | None = None) -> tuple[list[Word], dict]:
    """Renvoie (mots traduits aux temps absolus, textes traduits à substituer dans la méta de la variante)."""
    groups = phrases(words)
    texts = meta.get("texts") or {}
    payload = {"lines": [" ".join(w.text.strip() for w in g) for g in groups],
               **{k: str(meta.get(k) or texts.get(k) or "") for k in TEXT_FIELDS}}
    llm = provider or get_provider(cfg.provider)
    light = cfg.model_copy(update={"model": cfg.translation_model or cfg.model, "effort": "low"})
    resp = llm.complete(system=TRANSLATE_PROMPT.format(target=target), user=json.dumps(payload, ensure_ascii=False),
                        schema=TRANSLATE_SCHEMA, cfg=light)
    if usage_out is not None and resp.usage is not None:
        usage_out.add(resp.usage)
    data = json.loads(resp.text)
    lines = [str(x) for x in data.get("lines") or []]
    if len(lines) != len(groups):
        raise ValueError(f"traduction incomplète : {len(lines)} ligne(s) pour {len(groups)}")
    translated: list[Word] = []
    for g, line in zip(groups, lines):
        translated += spread(line, g[0].start, g[-1].end)
    overrides: dict[str, object] = {k: str(data.get(k) or "").strip() for k in ("hook", "title", "description")}
    overrides["texts"] = {k: str(data.get(k) or "").strip() for k in ("youtube_title", "tiktok_caption",
                                                                     "instagram_caption") if data.get(k)}
    overrides["language"] = target
    return translated, {k: v for k, v in overrides.items() if v}
