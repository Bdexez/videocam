"""Sélection des moments forts : l'API Claude lit la transcription horodatée (+ la heatmap
YouTube des passages les plus revus) et renvoie des clips en JSON structuré. Les bornes
sont ensuite recalées sur les mots réels pour ne jamais couper au milieu d'une phrase.
"""

from __future__ import annotations

import json
import logging
import math
import re
from dataclasses import dataclass
from typing import Callable, Protocol

from .config import HighlightsConfig
from .ingest import heatmap_peaks
from .models import Clip, Transcript, VideoMeta, Word

log = logging.getLogger(__name__)

# Tarifs indicatifs en USD par million de tokens : (input, output)
_MODEL_PRICING: list[tuple[str, tuple[float, float]]] = [
    ("opus", (15.0, 75.0)),
    ("haiku", (0.8, 4.0)),
    ("sonnet", (3.0, 15.0)),
]


def estimate_cost_usd(model: str, input_tokens: int, output_tokens: int,
                      cache_read_tokens: int = 0, cache_creation_tokens: int = 0) -> float:
    low = model.lower()
    in_rate, out_rate = next((rates for key, rates in _MODEL_PRICING if key in low), (3.0, 15.0))
    cost = (
        input_tokens * in_rate
        + output_tokens * out_rate
        + cache_read_tokens * (in_rate * 0.1)
        + cache_creation_tokens * (in_rate * 1.25)
    ) / 1_000_000.0
    return round(cost, 6)


@dataclass
class LLMUsage:
    model: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_creation_tokens: int = 0
    calls: int = 0

    def add(self, other: "LLMUsage | None") -> None:
        if other is None:
            return
        if other.model and not self.model:
            self.model = other.model
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens
        self.cache_read_tokens += other.cache_read_tokens
        self.cache_creation_tokens += other.cache_creation_tokens
        self.calls += other.calls

    @property
    def estimated_cost_usd(self) -> float:
        return estimate_cost_usd(
            self.model, self.input_tokens, self.output_tokens,
            self.cache_read_tokens, self.cache_creation_tokens,
        )


@dataclass
class LLMResponse:
    text: str
    stop_reason: str | None = None
    stop_details: object = None
    usage: LLMUsage | None = None


class HighlightProvider(Protocol):
    """Interface abstraite permettant de brancher d'autres providers LLM (OpenAI, Gemini, local...)."""

    def complete(self, *, system: str, user: str, schema: dict, cfg: HighlightsConfig) -> LLMResponse: ...

FALLBACK_BETA = "server-side-fallback-2026-07-01"
SENTENCE_END = re.compile(r"[.!?…]['\")\]]*$")

CLIP_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "clips": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "start": {"type": "number"},
                    "end": {"type": "number"},
                    "title": {"type": "string"},
                    "hook": {"type": "string"},
                    "description": {"type": "string"},
                    "hashtags": {"type": "array", "items": {"type": "string"}},
                    "score": {"type": "integer"},
                    "reason": {"type": "string"},
                },
                "required": ["start", "end", "title", "hook", "description", "hashtags", "score", "reason"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["clips"],
    "additionalProperties": False,
}

SYSTEM_PROMPT = """You are a senior short-form video editor. From the timestamped transcript of a long \
video, you select the moments that will work as standalone vertical shorts (TikTok, Instagram Reels, \
YouTube Shorts).

A good clip:
- opens with a hook in its first 2-3 seconds (bold claim, question, conflict, surprising fact, emotional \
peak, setup of a punchline) and starts at the beginning of a sentence;
- is self-contained: a viewer who never saw the video understands it (no "as I said earlier", no \
unexplained "this one");
- ends right after the payoff (answer, conclusion, punchline, reaction) on a complete sentence, with no \
trailing filler;
- lasts between {min_d:.0f} and {max_d:.0f} seconds.

Rules:
- Never select sponsor reads, intros, outros, or calls to subscribe.
- Clips must not overlap. Prefer variety over several clips on the same topic.
- "Most replayed" peaks are a strong signal of audience interest, but confirm them in the transcript.
- start and end are in seconds and must come from the transcript timestamps: start = the start of a \
line, end = the end of a line. Each transcript line is one sentence.
- A clip may span several consecutive lines; do not stitch distant parts together.
- score is an honest 0-100 estimate of short-form potential. Be strict: most moments deserve less than 60.
- Return at most {max_clips} clips, best first. Return an empty list if nothing is good enough.

Writing (in {lang}):
- title: at most 70 characters, curiosity-driven but truthful, no emoji spam;
- hook: on-screen text for the first seconds, at most 7 words;
- description: one or two sentences that make people want to watch, no clickbait lies;
- hashtags: 3 to 5 relevant tags, without the # sign;
- reason: one sentence explaining why this moment works.
{extra}"""


def sentence_lines(transcript: Transcript, max_words: int = 28, gap: float = 0.6) -> list[tuple[float, float, str]]:
    """Découpe la transcription en phrases horodatées à partir des mots.

    Les segments Whisper font souvent 10-30 s : en donnant à l'IA une ligne par phrase, les bornes
    qu'elle choisit tombent directement sur des débuts/fins de phrase réels.
    """
    words = transcript.words
    if not words:
        return [(s.start, s.end, s.text) for s in transcript.segments if s.text]
    lines: list[tuple[float, float, str]] = []
    cur: list[Word] = []
    for i, w in enumerate(words):
        cur.append(w)
        nxt = words[i + 1] if i + 1 < len(words) else None
        if (nxt is None or SENTENCE_END.search(w.text) or len(cur) >= max_words
                or nxt.start - w.end > gap):
            lines.append((cur[0].start, cur[-1].end, " ".join(x.text for x in cur)))
            cur = []
    return lines


def format_lines(lines: list[tuple[float, float, str]]) -> str:
    return "\n".join(f"[{a:.1f}-{b:.1f}] {t}" for a, b, t in lines)


def format_transcript(transcript: Transcript) -> str:
    return format_lines(sentence_lines(transcript))


def chunk_sentence_lines(lines: list[tuple[float, float, str]], window_s: float,
                         overlap_s: float) -> list[tuple[float, float, list[tuple[float, float, str]]]]:
    """Découpe les phrases d'une vidéo longue en fenêtres glissantes avec recouvrement."""
    if not lines:
        return []
    t_min = lines[0][0]
    t_max = lines[-1][1]
    if t_max - t_min <= window_s:
        return [(t_min, t_max, lines)]
    step = max(60.0, window_s - overlap_s)
    windows: list[tuple[float, float, list[tuple[float, float, str]]]] = []
    cur = t_min
    while cur < t_max:
        w_end = min(t_max, cur + window_s)
        chunk = [ln for ln in lines if ln[1] >= cur and ln[0] <= w_end]
        if chunk:
            windows.append((cur, w_end, chunk))
        if w_end >= t_max:
            break
        cur += step
    return windows


def clip_budget(duration_s: float, cfg: HighlightsConfig, override: int | None = None) -> int:
    """Nombre maximal de clips demandé pour une vidéo : proportionnel à sa durée, plafonné."""
    cap = override or cfg.max_clips
    if cfg.minutes_per_clip <= 0 or duration_s <= 0:
        return cap
    return max(1, min(cap, math.ceil(duration_s / 60 / cfg.minutes_per_clip)))


def build_user_prompt(meta: VideoMeta, transcript: Transcript, *,
                      lines: list[tuple[float, float, str]] | None = None,
                      window: tuple[float, float] | None = None) -> str:
    total_dur = meta.duration or transcript.duration
    out = [
        f"Video title: {meta.title}",
        f"Channel: {meta.channel}",
        f"Duration: {total_dur:.0f} s",
        f"Spoken language: {transcript.language}",
    ]
    if window is not None:
        out.append(f"Transcript window: {window[0]:.0f}s to {window[1]:.0f}s (of {total_dur:.0f}s)")
    if meta.description:
        out.append(f"Video description (context only): {meta.description[:600]}")
    peaks = heatmap_peaks(meta.heatmap)
    if window is not None:
        peaks = [p for p in peaks if p[1] >= window[0] and p[0] <= window[1]]
    if peaks:
        out.append("Most replayed moments (start-end s, intensity 0-1): " +
                   ", ".join(f"{s:.0f}-{e:.0f} ({v:.2f})" for s, e, v in peaks))
    formatted = format_lines(lines) if lines is not None else format_transcript(transcript)
    out += ["", "Transcript:", formatted]
    return "\n".join(out)


# --------------------------------------------------------------------------- recalage


def _is_sentence_start(words: list[Word], i: int) -> bool:
    return i == 0 or bool(SENTENCE_END.search(words[i - 1].text)) or words[i].start - words[i - 1].end > 0.6


def _is_sentence_end(words: list[Word], j: int) -> bool:
    return (bool(SENTENCE_END.search(words[j].text)) or j == len(words) - 1
            or words[j + 1].start - words[j].end > 0.6)


def snap_start(words: list[Word], t: float, window: float = 3.0) -> float:
    near = [i for i, w in enumerate(words) if abs(w.start - t) <= window]
    if not near:
        return t
    starts = [i for i in near if _is_sentence_start(words, i)] or near
    i = min(starts, key=lambda k: abs(words[k].start - t))
    return max(0.0, words[i].start - 0.08)


def snap_end(words: list[Word], t: float, window: float = 3.0, limit: float | None = None) -> float:
    near = [j for j, w in enumerate(words) if abs(w.end - t) <= window and (limit is None or w.end <= limit)]
    if not near:
        return t if limit is None else min(t, limit)
    ends = [j for j in near if _is_sentence_end(words, j)] or near
    j = min(ends, key=lambda k: abs(words[k].end - t))
    tail = words[j].end + 0.25
    if j + 1 < len(words):
        tail = min(tail, words[j + 1].start - 0.02)
    return max(words[j].end, tail)


def refine_clips(raw: list[Clip], transcript: Transcript, cfg: HighlightsConfig) -> list[Clip]:
    words = transcript.words
    refined: list[Clip] = []
    for c in sorted(raw, key=lambda c: c.score, reverse=True):
        if c.score < cfg.min_score or c.end <= c.start:
            continue
        start = snap_start(words, c.start)
        end = snap_end(words, c.end)
        if end - start > cfg.max_duration * 1.15:
            end = snap_end(words, start + cfg.max_duration, window=6.0, limit=start + cfg.max_duration * 1.15)
        if end - start < cfg.min_duration * 0.75 or end - start > cfg.max_duration * 1.15:
            log.debug("clip ignoré (durée %.1fs) : %s", end - start, c.title)
            continue
        if any(start < r.end and r.start < end for r in refined):
            continue  # chevauche un clip mieux noté
        refined.append(Clip(start=round(start, 3), end=round(end, 3), title=c.title.strip()[:100],
                            hook=c.hook.strip(), description=c.description.strip(),
                            hashtags=[h.lstrip("#").strip() for h in c.hashtags if h.strip()][:5],
                            score=c.score, reason=c.reason))
        if len(refined) >= cfg.max_clips:
            break
    return refined


def parse_clips(payload: str) -> list[Clip]:
    text = payload.strip()
    if not text.startswith("{"):
        match = re.search(r"\{.*\}", text, re.S)
        text = match.group(0) if match else '{"clips": []}'
    data = json.loads(text)
    clips: list[Clip] = []
    for c in data.get("clips", []):
        try:
            clips.append(Clip(start=float(c["start"]), end=float(c["end"]), title=str(c["title"]),
                              hook=str(c.get("hook", "")), description=str(c.get("description", "")),
                              hashtags=list(c.get("hashtags", [])), score=int(c.get("score", 0)),
                              reason=str(c.get("reason", ""))))
        except (KeyError, TypeError, ValueError):
            continue
    return clips


def _call_model(client, cfg: HighlightsConfig, system: str | list[dict], messages: list[dict]):
    """Appel streamé (transcriptions longues + réflexion adaptative : évite les timeouts HTTP)."""
    import anthropic

    kwargs: dict = dict(
        model=cfg.model, max_tokens=32000, system=system, messages=messages,
        output_config={"effort": cfg.effort, "format": {"type": "json_schema", "schema": CLIP_SCHEMA}},
    )
    if cfg.fallbacks:
        try:
            with client.beta.messages.stream(**kwargs, betas=[FALLBACK_BETA], fallbacks="default") as stream:
                return stream.get_final_message()
        except anthropic.BadRequestError as exc:  # modèle/plateforme sans repli serveur
            log.warning("repli serveur refusé (%s), appel simple", exc)
    with client.messages.stream(**kwargs) as stream:
        return stream.get_final_message()


class AnthropicProvider:
    """Provider Anthropic avec streaming, sortie JSON structurée et Prompt Caching."""

    def __init__(self, client=None):
        self._client = client

    def _get_client(self):
        if self._client is None:
            import anthropic
            self._client = anthropic.Anthropic()
        return self._client

    def complete(self, *, system: str, user: str, schema: dict, cfg: HighlightsConfig) -> LLMResponse:
        sys_payload: str | list[dict] = (
            [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}]
            if cfg.prompt_caching else system
        )
        messages = [{"role": "user", "content": user}]
        resp = _call_model(self._get_client(), cfg, sys_payload, messages)
        text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
        raw_usage = getattr(resp, "usage", None)
        usage = LLMUsage(
            model=cfg.model,
            input_tokens=int(getattr(raw_usage, "input_tokens", 0) or 0),
            output_tokens=int(getattr(raw_usage, "output_tokens", 0) or 0),
            cache_read_tokens=int(getattr(raw_usage, "cache_read_input_tokens", 0) or 0),
            cache_creation_tokens=int(getattr(raw_usage, "cache_creation_input_tokens", 0) or 0),
            calls=1,
        )
        return LLMResponse(
            text=text,
            stop_reason=getattr(resp, "stop_reason", None),
            stop_details=getattr(resp, "stop_details", None),
            usage=usage,
        )


_PROVIDERS: dict[str, Callable[..., HighlightProvider]] = {
    "anthropic": lambda client=None: AnthropicProvider(client=client),
}


def register_provider(name: str, factory: Callable[..., HighlightProvider]) -> None:
    _PROVIDERS[name] = factory


def get_provider(name: str, client=None) -> HighlightProvider:
    factory = _PROVIDERS.get(name)
    if factory is None:
        raise ValueError(f"provider LLM inconnu : {name!r} (disponibles : {', '.join(sorted(_PROVIDERS))})")
    return factory(client=client)


def select_highlights(meta: VideoMeta, transcript: Transcript, cfg: HighlightsConfig, client=None,
                      *, max_clips: int | None = None, extra_instructions: str | None = None,
                      provider: HighlightProvider | None = None,
                      usage_out: LLMUsage | None = None) -> list[Clip]:
    if not transcript.segments:
        return []

    llm = provider or get_provider(cfg.provider, client=client)
    total_dur = meta.duration or transcript.duration
    budget = clip_budget(total_dur, cfg, max_clips)
    extra = "\n".join(x for x in (cfg.extra_instructions, extra_instructions) if x)
    system = SYSTEM_PROMPT.format(
        min_d=cfg.min_duration, max_d=cfg.max_duration, max_clips=budget,
        lang=cfg.language_hint or f"the video's language ({transcript.language})",
        extra=f"\nEditorial line of the account:\n{extra}" if extra else "",
    )

    lines = sentence_lines(transcript)
    threshold_s = cfg.chunk_threshold_minutes * 60.0
    if total_dur > threshold_s and len(lines) > 1:
        windows = chunk_sentence_lines(lines, cfg.chunk_window_minutes * 60.0, cfg.chunk_overlap_minutes * 60.0)
        log.info("%s : vidéo longue (%.0f min), analyse en %d fenêtre(s) glissante(s)",
                 meta.id, total_dur / 60, len(windows))
        prompts = [build_user_prompt(meta, transcript, lines=w_lines, window=(w_a, w_b))
                   for w_a, w_b, w_lines in windows]
    else:
        prompts = [build_user_prompt(meta, transcript, lines=lines)]

    raw: list[Clip] = []
    total_usage = LLMUsage(model=cfg.model)
    for user_prompt in prompts:
        resp = llm.complete(system=system, user=user_prompt, schema=CLIP_SCHEMA, cfg=cfg)
        total_usage.add(resp.usage)
        if resp.stop_reason == "refusal":
            log.warning("%s : sélection refusée par le modèle (%s)", meta.id, getattr(resp.stop_details, "category", None))
            continue
        if resp.stop_reason == "max_tokens":
            log.warning("%s : réponse tronquée (max_tokens), on garde ce qui est lisible", meta.id)
        try:
            raw.extend(parse_clips(resp.text))
        except json.JSONDecodeError:
            log.error("%s : JSON illisible renvoyé par le modèle", meta.id)
            continue

    if usage_out is not None:
        usage_out.add(total_usage)
    if not raw:
        return []
    clips = refine_clips(raw, transcript, cfg.model_copy(update={"max_clips": budget}))
    log.info("%s : %d moments proposés, %d retenus (budget %d, coût estimé $%.4f)",
             meta.id, len(raw), len(clips), budget, total_usage.estimated_cost_usd)
    return clips
