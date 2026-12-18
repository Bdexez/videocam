"""Sélection des moments forts : l'API Claude lit la transcription horodatée (+ la heatmap
YouTube des passages les plus revus) et renvoie des clips en JSON structuré. Les bornes
sont ensuite recalées sur les mots réels pour ne jamais couper au milieu d'une phrase.
"""

from __future__ import annotations

import copy
import json
import logging
import math
import re
from dataclasses import dataclass, replace
from typing import Callable, Protocol

from .config import HighlightsConfig, ModelPricing, pricing_for
from .ingest import heatmap_peaks
from .models import Clip, Transcript, VideoMeta, Word

log = logging.getLogger(__name__)

_warned_models: set[str] = set()


def estimate_cost_usd(model: str, input_tokens: int, output_tokens: int,
                      cache_read_tokens: int = 0, cache_creation_tokens: int = 0,
                      pricing: dict[str, ModelPricing] | None = None) -> float:
    """Coût estimé d'après la grille de `config.DEFAULT_PRICING` (+ `highlights.pricing`).
    Modèle inconnu : avertissement (une fois) et coût 0."""
    rates = pricing_for(model, pricing)
    if rates is None:
        if model and model not in _warned_models:
            _warned_models.add(model)
            log.warning("tarif inconnu pour le modèle %r : coût non estimé (ajoute-le dans highlights.pricing)", model)
        return 0.0
    cost = (input_tokens * rates.input + output_tokens * rates.output
            + cache_read_tokens * rates.read_rate + cache_creation_tokens * rates.write_rate) / 1_000_000.0
    return round(cost, 6)


@dataclass
class LLMUsage:
    model: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_creation_tokens: int = 0
    calls: int = 0
    pricing: dict[str, ModelPricing] | None = None

    def add(self, other: "LLMUsage | None") -> None:
        if other is None:
            return
        if other.model and not self.model:
            self.model = other.model
        if other.pricing and not self.pricing:
            self.pricing = other.pricing
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens
        self.cache_read_tokens += other.cache_read_tokens
        self.cache_creation_tokens += other.cache_creation_tokens
        self.calls += other.calls

    @property
    def cost_known(self) -> bool:
        return pricing_for(self.model, self.pricing) is not None

    @property
    def estimated_cost_usd(self) -> float:
        return estimate_cost_usd(
            self.model, self.input_tokens, self.output_tokens,
            self.cache_read_tokens, self.cache_creation_tokens, self.pricing,
        )


@dataclass
class LLMResponse:
    text: str
    stop_reason: str | None = None
    stop_details: object = None
    usage: LLMUsage | None = None


UserContent = str | list[dict]


class HighlightProvider(Protocol):
    """Interface des providers LLM. `user` : texte, ou blocs {"type": "text", "text", ["cache_control"]}
    (le premier bloc est le préfixe commun aux fenêtres d'une vidéo). `schema` : schéma JSON de la réponse."""

    def complete(self, *, system: str, user: UserContent, schema: dict, cfg: HighlightsConfig) -> LLMResponse: ...


def user_text(user: UserContent) -> str:
    return user if isinstance(user, str) else "\n\n".join(b.get("text", "") for b in user)


FALLBACK_BETA = "server-side-fallback-2026-07-01"
SENTENCE_END = re.compile(r"[.!?…]['\")\]]*$")
PROMPT_VERSION = "2026-12-theme-v4"   # à changer à chaque modification des prompts (comparaisons `videocam eval`)

# Émotion dominante d'un clip (choix de la musique, séries, statistiques par humeur)
MOODS = ("funny", "inspiring", "informative", "emotional", "surprising", "tense")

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
                    "youtube_title": {"type": "string"},
                    "tiktok_caption": {"type": "string"},
                    "instagram_caption": {"type": "string"},
                    "hook_variants": {"type": "array", "items": {"type": "string"}},
                    "theme": {"type": "string"},
                    "mood": {"type": "string", "enum": list(MOODS)},
                },
                "required": ["start", "end", "title", "hook", "description", "hashtags", "score", "reason",
                             "youtube_title", "tiktok_caption", "instagram_caption", "hook_variants", "theme",
                             "mood"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["clips"],
    "additionalProperties": False,
}

SEGMENT_CLIP_SCHEMA: dict = copy.deepcopy(CLIP_SCHEMA)
SEGMENT_CLIP_SCHEMA["properties"]["clips"]["items"]["properties"]["segments"] = {
    "type": "array",
    "items": {"type": "object", "properties": {"start": {"type": "number"}, "end": {"type": "number"}},
              "required": ["start", "end"], "additionalProperties": False},
}
SEGMENT_CLIP_SCHEMA["properties"]["clips"]["items"]["required"].append("segments")


def clip_schema(cfg: HighlightsConfig) -> dict:
    """Schéma de réponse : celui d'origine, ou avec `segments` si highlights.multi_segment."""
    return SEGMENT_CLIP_SCHEMA if cfg.multi_segment else CLIP_SCHEMA


RERANK_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "ranking": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"id": {"type": "integer"}, "score": {"type": "integer"}},
                "required": ["id", "score"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["ranking"],
    "additionalProperties": False,
}

AUDIO_CUES_PROMPT = """- Some transcript lines end with audio cues in braces: "loud +N dB" (peak volume N dB above the \
speaker's usual peak), "fast xN" / "slow xN" (speech rate compared with the usual rate), "reaction N s" \
(loud sound without speech right after the line: probably laughter or applause). They signal energy and \
audience reaction; use them as hints and confirm them with the content.
"""

SEGMENTS_PROMPT = """
- segments: usually an empty list. Only when a digression in the middle weakens an otherwise great moment, \
return exactly 2 segments [{"start", "end"}, {"start", "end"}]: the setup, then the payoff, both inside \
start-end, on line boundaries, each at least 4 seconds; what lies between them is cut. Their total \
duration must respect the duration limits; start is the first segment's start, end the last one's end."""

SCORING_GRID = """Scoring grid (score = short-form potential, 0-100). Use the whole scale and stay consistent \
from one video to the next:
- 85-100 exceptional: a hook that stops the scroll in the first 2 seconds, a complete and satisfying \
payoff, broad appeal, needs no context at all. Rare: at most one or two per long video, often none. \
Example: a guest gives a precise, surprising figure that contradicts a common belief, then says exactly \
what to do about it, in 35 seconds.
- 70-84 good, publishable: clear hook and payoff, fully self-contained, with a minor weakness (start a \
little slow, narrower audience, payoff less striking). Example: a counter-intuitive tip illustrated by \
one concrete situation.
- 50-69 average, not publishable on its own: interesting but the hook is weak, it needs context from \
elsewhere in the video, or the ending is soft. Example: a funny anecdote that only lands if you know \
the guest.
- 30-49 weak: informative but flat, rambling, or without a real payoff.
- 0-29 unusable: sponsor reads, greetings, logistics, calls to subscribe, cut-off thoughts.
Most moments of a typical long video score below 50. A clip is worth returning only from {min_score} \
up: return fewer clips, or none, rather than padding with weaker ones."""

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

{grid}

Rules:
- Never select sponsor reads, intros, outros, or calls to subscribe.
- Clips must not overlap. Prefer variety over several clips on the same topic.
- "Most replayed" peaks are a strong signal of audience interest, but confirm them in the transcript.
- start and end are in seconds and must come from the transcript timestamps: start = the start of a \
line, end = the end of a line. Each transcript line is one sentence.
- A clip may span several consecutive lines; do not stitch distant parts together.
- The user message states how many clips you may return at most. Best first.
{signals}
Writing (in {lang}):
- title: at most 70 characters, curiosity-driven but truthful, no emoji spam;
- hook: on-screen text for the first seconds, at most 7 words;
- description: one or two sentences that make people want to watch, no clickbait lies;
- hashtags: 3 to 5 relevant tags, without the # sign;
- reason: one sentence explaining why this moment works;
- youtube_title: the YouTube Shorts title, at most 80 characters, searchable (main keyword first), \
truthful, without hashtags;
- tiktok_caption: the TikTok caption, at most 150 characters, conversational, may end with a question \
that invites comments, without hashtags (they are added automatically);
- instagram_caption: the Instagram Reels caption, one to three sentences (at most 300 characters) that \
add context or a takeaway, without hashtags;
- hook_variants: exactly 2 alternative on-screen hooks (at most 7 words each), each with a different \
angle from hook (question, number, conflict...);
- theme: the topic of the clip in 1 to 3 words, in the language of the titles;
- mood: the dominant emotion, one of funny, inspiring, informative, emotional, surprising, tense.{segments}
{extra}"""

RERANK_PROMPT = """You are a senior short-form video editor. Candidate clips were selected separately \
in overlapping windows of the same long video, so their scores are not comparable with each other. \
Compare them all together and give each one a final score on the grid below, as if you had found them \
in a single pass. Penalise candidates that repeat the topic of a better one.

{grid}

Return every candidate id exactly once with its final score, best first."""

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


def format_lines(lines: list[tuple[float, float, str]], cues: dict[tuple[float, float], str] | None = None) -> str:
    """Une ligne par phrase ; `cues` : indicateurs audio (audiocues.line_cues) ajoutés en fin de ligne."""
    if not cues:
        return "\n".join(f"[{a:.1f}-{b:.1f}] {t}" for a, b, t in lines)
    return "\n".join(f"[{a:.1f}-{b:.1f}] {t}" + (f" {cues[(round(a, 1), round(b, 1))]}"
                                                 if (round(a, 1), round(b, 1)) in cues else "") for a, b, t in lines)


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


def window_budget(total_budget: int, window_s: float, total_s: float, oversample: float = 1.5) -> int:
    """Candidats demandés à une fenêtre : sa part du budget de la vidéo (au prorata de sa durée), un peu
    sur-échantillonnée pour laisser le choix au re-classement final."""
    if total_s <= 0 or window_s >= total_s:
        return total_budget
    return max(1, min(total_budget, math.ceil(total_budget * oversample * window_s / total_s)))


def video_context(meta: VideoMeta, transcript: Transcript, description_chars: int = 1500) -> str:
    """Préfixe commun à tous les appels d'une même vidéo (point de cache du prompt caching)."""
    total_dur = meta.duration or transcript.duration
    out = [
        f"Video title: {meta.title}",
        f"Channel: {meta.channel}",
        f"Duration: {total_dur:.0f} s",
        f"Spoken language: {transcript.language}",
    ]
    if meta.description:
        out.append(f"Video description (context only): {meta.description[:description_chars]}")
    peaks = heatmap_peaks(meta.heatmap)
    if peaks:
        out.append("Most replayed moments of the whole video (start-end s, intensity 0-1): " +
                   ", ".join(f"{s:.0f}-{e:.0f} ({v:.2f})" for s, e, v in peaks))
    return "\n".join(out)


def window_prompt(lines: list[tuple[float, float, str]], max_clips: int, total_dur: float,
                  window: tuple[float, float] | None = None,
                  cues: dict[tuple[float, float], str] | None = None) -> str:
    out = []
    if window is not None:
        out.append(f"Transcript window: {window[0]:.0f}s to {window[1]:.0f}s (of {total_dur:.0f}s). "
                   "Only use most-replayed peaks that fall inside this window.")
    out.append(f"Return at most {max_clips} clip(s) from this transcript, best first.")
    out += ["", "Transcript:", format_lines(lines, cues)]
    return "\n".join(out)


def build_user_blocks(meta: VideoMeta, transcript: Transcript, *, max_clips: int,
                      lines: list[tuple[float, float, str]] | None = None,
                      window: tuple[float, float] | None = None, cache: bool = False,
                      cues: dict[tuple[float, float], str] | None = None) -> list[dict]:
    """Message utilisateur en deux blocs : contexte de la vidéo (commun, éventuellement mis en cache)
    puis fenêtre de transcription (propre à chaque appel)."""
    ctx: dict = {"type": "text", "text": video_context(meta, transcript)}
    if cache:
        ctx["cache_control"] = {"type": "ephemeral"}
    total_dur = meta.duration or transcript.duration
    win_lines = lines if lines is not None else sentence_lines(transcript)
    return [ctx, {"type": "text", "text": window_prompt(win_lines, max_clips, total_dur, window, cues)}]


def build_user_prompt(meta: VideoMeta, transcript: Transcript, *,
                      lines: list[tuple[float, float, str]] | None = None,
                      window: tuple[float, float] | None = None, max_clips: int = 8) -> str:
    """Version texte du message utilisateur (affichage, providers sans blocs)."""
    return user_text(build_user_blocks(meta, transcript, max_clips=max_clips, lines=lines, window=window))


def estimate_tokens(text: str) -> int:
    """Estimation grossière (≈ 3,6 caractères par token en français/anglais), sans appel réseau."""
    return math.ceil(len(text) / 3.6)


SERIES_PROMPT = """
Series: a story that truly needs more than {max_d:.0f} seconds may last up to {series_max:.0f} seconds; it will be split at sentence boundaries into a numbered series (Part 1/{parts}, ...) published in order. Use this only when every part keeps viewers watching; never pad a moment to make it longer."""

def build_system_prompt(cfg: HighlightsConfig, language: str, extra_instructions: str | None = None) -> str:
    extra = "\n".join(x for x in (cfg.extra_instructions, extra_instructions) if x)
    series = SERIES_PROMPT.format(max_d=cfg.max_duration, series_max=cfg.max_duration * cfg.series_max_parts,
                                  parts=cfg.series_max_parts) if cfg.series else ""
    return SYSTEM_PROMPT.format(
        min_d=cfg.min_duration, max_d=cfg.max_duration, grid=SCORING_GRID.format(min_score=cfg.min_score),
        lang=cfg.language_hint or f"the video's language ({language})",
        extra=series + (f"\nEditorial line of the account:\n{extra}" if extra else ""),
        signals=AUDIO_CUES_PROMPT if cfg.audio_cues else "",
        segments=SEGMENTS_PROMPT if cfg.multi_segment else "",
    )


def should_cache(cfg: HighlightsConfig, n_calls: int, prefix_tokens: int) -> bool:
    """Point de cache sur le préfixe commun seulement s'il sert plusieurs fois (une écriture coûte 1,25×
    l'entrée, une lecture ~0,05-0,1×) et s'il dépasse la longueur minimale du modèle."""
    if cfg.prompt_caching is False or cfg.provider != "anthropic":
        return False
    if cfg.prompt_caching is True:
        return True
    rates = pricing_for(cfg.model, cfg.pricing)
    minimum = rates.min_cache_tokens if rates else 1024
    if n_calls < 2:
        return False
    if prefix_tokens < minimum:
        log.info("prompt caching désactivé : préfixe commun ~%d tokens < minimum %d de %s",
                 prefix_tokens, minimum, cfg.model)
        return False
    return True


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


def refine_segments(segments: list[tuple[float, float]], words: list[Word],
                    cfg: HighlightsConfig) -> list[tuple[float, float]]:
    """Clip en 2 morceaux (mise en place + chute) : bornes recalées sur les phrases, chaque morceau ≥ 3 s,
    au moins 1 s retirée entre les deux, durée gardée dans les limites. Sinon [] (clip d'un seul tenant)."""
    if not cfg.multi_segment or len(segments) != 2:
        return []
    snapped = sorted((snap_start(words, a, window=2.0), snap_end(words, b, window=2.0)) for a, b in segments)
    (a1, b1), (a2, b2) = snapped
    kept = (b1 - a1) + (b2 - a2)
    if (b1 - a1 < 3.0 or b2 - a2 < 3.0 or a2 - b1 < 1.0
            or not cfg.min_duration * 0.75 <= kept <= cfg.max_duration * 1.15):
        return []
    return [(round(a1, 3), round(b1, 3)), (round(a2, 3), round(b2, 3))]


def split_series(words: list[Word], start: float, end: float, cfg: HighlightsConfig) -> list[tuple[float, float]]:
    """Découpe un moment trop long en 2 ou 3 parties de durées voisines, coupées aux fins de phrase. Vide si
    le moment tient en un clip, s'il est trop long même en `series_max_parts` parties, ou si une partie sort
    des bornes de durée."""
    total = end - start
    if total <= cfg.max_duration * 1.15 or total > cfg.max_duration * cfg.series_max_parts * 1.1:
        return []
    n = min(cfg.series_max_parts, max(2, math.ceil(total / (cfg.max_duration * 1.05))))
    bounds, a = [], start
    for k in range(1, n):
        b = snap_end(words, start + total * k / n, window=6.0, limit=a + cfg.max_duration * 1.15)
        nxt = next((w.start for w in words if w.start >= b - 0.05), b)
        bounds.append((round(a, 3), round(b, 3)))
        a = max(b, nxt - 0.08)
    bounds.append((round(a, 3), round(end, 3)))
    if any(not cfg.min_duration * 0.75 <= y - x <= cfg.max_duration * 1.15 for x, y in bounds):
        return []
    return bounds


def refine_clips(raw: list[Clip], transcript: Transcript, cfg: HighlightsConfig) -> list[Clip]:
    words = transcript.words
    refined: list[Clip] = []
    for c in sorted(raw, key=lambda c: c.score, reverse=True):
        if c.score < cfg.min_score or c.end <= c.start:
            continue
        segs = refine_segments(c.segments, words, cfg)
        if segs:
            if any(segs[0][0] < r.end and r.start < segs[1][1] for r in refined):
                continue
            refined.append(replace(c, start=segs[0][0], end=segs[1][1], segments=segs))
            if len(refined) >= cfg.max_clips:
                break
            continue
        start = snap_start(words, c.start)
        end = snap_end(words, c.end)
        parts = split_series(words, start, end, cfg) if cfg.series else []
        if parts:
            if any(parts[0][0] < r.end and r.start < parts[-1][1] for r in refined):
                continue
            series_id = f"{parts[0][0]:.2f}"
            for k, (a, b) in enumerate(parts, 1):
                refined.append(replace(
                    c, start=a, end=b, series=series_id, part=k, parts=len(parts), segments=[],
                    hook=(c.hook if k == 1 else c.title).strip(), title=c.title.strip()[:100],
                    description=c.description.strip(),
                    hashtags=[h.lstrip("#").strip() for h in c.hashtags if h.strip()][:5],
                    youtube_title=c.youtube_title.strip()[:100], tiktok_caption=c.tiktok_caption.strip(),
                    instagram_caption=c.instagram_caption.strip(),
                    hook_variants=[h.strip() for h in c.hook_variants if h.strip()][:2] if k == 1 else []))
            if len(refined) >= cfg.max_clips:
                break
            continue
        if end - start > cfg.max_duration * 1.15:
            end = snap_end(words, start + cfg.max_duration, window=6.0, limit=start + cfg.max_duration * 1.15)
        if end - start < cfg.min_duration * 0.75 or end - start > cfg.max_duration * 1.15:
            log.debug("clip ignoré (durée %.1fs) : %s", end - start, c.title)
            continue
        if any(start < r.end and r.start < end for r in refined):
            continue  # chevauche un clip mieux noté
        refined.append(replace(
            c, start=round(start, 3), end=round(end, 3), title=c.title.strip()[:100], hook=c.hook.strip(),
            description=c.description.strip(), hashtags=[h.lstrip("#").strip() for h in c.hashtags if h.strip()][:5],
            youtube_title=c.youtube_title.strip()[:100], tiktok_caption=c.tiktok_caption.strip(),
            instagram_caption=c.instagram_caption.strip(), segments=[],
            hook_variants=[h.strip() for h in c.hook_variants if h.strip()][:2]))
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
                              reason=str(c.get("reason", "")),
                              youtube_title=str(c.get("youtube_title") or ""),
                              tiktok_caption=str(c.get("tiktok_caption") or ""),
                              instagram_caption=str(c.get("instagram_caption") or ""),
                              hook_variants=[str(h) for h in (c.get("hook_variants") or [])],
                              theme=str(c.get("theme") or "").strip()[:40],
                              mood=str(c.get("mood") or "") if c.get("mood") in MOODS else "",
                              segments=[(float(g["start"]), float(g["end"])) for g in (c.get("segments") or [])
                                        if isinstance(g, dict) and "start" in g and "end" in g]))
        except (KeyError, TypeError, ValueError):
            continue
    return clips


def dedupe_candidates(clips: list[Clip], min_overlap: float = 0.5) -> list[Clip]:
    """Fenêtres qui se recouvrent : un même moment peut être proposé deux fois. On garde le mieux noté
    de chaque groupe de candidats qui se chevauchent sur au moins `min_overlap` du plus court."""
    kept: list[Clip] = []
    for c in sorted(clips, key=lambda c: c.score, reverse=True):
        dup = False
        for k in kept:
            inter = min(c.end, k.end) - max(c.start, k.start)
            shorter = min(c.end - c.start, k.end - k.start)
            if shorter > 0 and inter / shorter >= min_overlap:
                dup = True
                break
        if not dup:
            kept.append(c)
    return kept


def _excerpt(transcript_lines: list[tuple[float, float, str]], start: float, end: float, max_words: int = 70) -> str:
    words = " ".join(t for a, b, t in transcript_lines if b > start and a < end).split()
    return " ".join(words[:max_words]) + (" …" if len(words) > max_words else "")


def rerank_candidates(candidates: list[Clip], lines: list[tuple[float, float, str]], cfg: HighlightsConfig,
                      llm: "HighlightProvider", usage: LLMUsage, video_id: str = "") -> list[Clip]:
    """Re-classement final des candidats de toutes les fenêtres en un appel court : les scores bruts de
    fenêtres différentes ne sont pas comparables. En cas d'échec, on garde les scores bruts."""
    items = []
    for i, c in enumerate(candidates):
        items.append(f"[{i}] {c.start:.1f}-{c.end:.1f}s · window score {c.score} · title: {c.title} · "
                     f"hook: {c.hook} · why: {c.reason}\n    transcript: {_excerpt(lines, c.start, c.end)}")
    system = RERANK_PROMPT.format(grid=SCORING_GRID.format(min_score=cfg.min_score))
    user = f"{len(candidates)} candidates:\n\n" + "\n".join(items)
    try:
        resp = llm.complete(system=system, user=user, schema=RERANK_SCHEMA,
                            cfg=cfg.model_copy(update={"effort": cfg.rerank_effort}))
    except Exception as exc:
        log.warning("%s : re-classement impossible (%s), scores bruts conservés", video_id, exc)
        return candidates
    usage.add(resp.usage)
    _log_usage(video_id, "re-classement", resp.usage)
    try:
        ranking = json.loads(resp.text).get("ranking") or []
        scores = {int(r["id"]): int(r["score"]) for r in ranking}
    except (ValueError, TypeError, KeyError, AttributeError):
        log.warning("%s : re-classement illisible, scores bruts conservés", video_id)
        return candidates
    if not scores:
        return candidates
    out = []
    for i, c in enumerate(candidates):
        new_score = scores.get(i, min(c.score, cfg.min_score - 1))  # oublié par le modèle : relégué
        out.append(replace(c, score=max(0, min(100, new_score))))
    return out


def _log_usage(video_id: str, what: str, usage: LLMUsage | None) -> None:
    if usage is None:
        return
    log.info("%s : %s — entrée %d, sortie %d, cache lu %d (cache_read_input_tokens), cache écrit %d",
             video_id, what, usage.input_tokens, usage.output_tokens, usage.cache_read_tokens,
             usage.cache_creation_tokens)


def _call_model(client, cfg: HighlightsConfig, system: str | list[dict], messages: list[dict], schema: dict):
    """Appel streamé (transcriptions longues + réflexion adaptative : évite les timeouts HTTP)."""
    import anthropic

    kwargs: dict = dict(
        model=cfg.model, max_tokens=32000, system=system, messages=messages,
        output_config={"effort": cfg.effort, "format": {"type": "json_schema", "schema": schema}},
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
    """Provider Anthropic : streaming, sortie JSON structurée, points de cache posés par l'appelant."""

    def __init__(self, client=None):
        self._client = client

    def _get_client(self):
        if self._client is None:
            import anthropic
            self._client = anthropic.Anthropic()
        return self._client

    def complete(self, *, system: str, user: UserContent, schema: dict, cfg: HighlightsConfig) -> LLMResponse:
        messages = [{"role": "user", "content": user}]
        resp = _call_model(self._get_client(), cfg, system, messages, schema)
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


OPENAI_URL = "https://api.openai.com/v1/chat/completions"
_OPENAI_EFFORT = {"low": "low", "medium": "medium", "high": "high", "xhigh": "high", "max": "high"}


class OpenAIProvider:
    """Provider OpenAI minimal (Chat Completions, sortie JSON stricte), sans dépendance : httpx + OPENAI_API_KEY.
    OpenAI met en cache automatiquement les préfixes identiques (≥ 1024 tokens) : rien à poser ici."""

    def __init__(self, client=None, api_key: str | None = None):
        self._client = client
        self._api_key = api_key

    def complete(self, *, system: str, user: UserContent, schema: dict, cfg: HighlightsConfig) -> LLMResponse:
        import os

        import httpx

        key = self._api_key or os.environ.get("OPENAI_API_KEY")
        if not key:
            raise RuntimeError("OPENAI_API_KEY absente")
        body: dict = {
            "model": cfg.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user_text(user)}],
            "response_format": {"type": "json_schema",
                                "json_schema": {"name": "videocam", "schema": schema, "strict": True}},
        }
        if cfg.model.startswith(("o", "gpt-5")):  # modèles de raisonnement
            body["reasoning_effort"] = _OPENAI_EFFORT[cfg.effort]
        client = self._client or httpx.Client(timeout=httpx.Timeout(30, read=600))
        try:
            r = client.post(OPENAI_URL, json=body, headers={"Authorization": f"Bearer {key}"})
        finally:
            if self._client is None:
                client.close()
        if r.status_code >= 400:
            raise RuntimeError(f"OpenAI {r.status_code} : {r.text[:300]}")
        data = r.json()
        choice = (data.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        raw = data.get("usage") or {}
        cached = int((raw.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
        usage = LLMUsage(model=cfg.model, input_tokens=int(raw.get("prompt_tokens") or 0) - cached,
                         output_tokens=int(raw.get("completion_tokens") or 0), cache_read_tokens=cached, calls=1)
        stop = {"length": "max_tokens", "stop": "end_turn"}.get(choice.get("finish_reason"), choice.get("finish_reason"))
        if msg.get("refusal"):
            stop = "refusal"
        return LLMResponse(text=msg.get("content") or "", stop_reason=stop, usage=usage)


_PROVIDERS: dict[str, Callable[..., HighlightProvider]] = {
    "anthropic": lambda client=None: AnthropicProvider(client=client),
    "openai": lambda client=None: OpenAIProvider(client=client),
}
PROVIDER_KEYS = {"anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY"}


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
                      usage_out: LLMUsage | None = None,
                      audio_cues: dict[tuple[float, float], str] | None = None) -> list[Clip]:
    if not transcript.segments:
        return []

    llm = provider or get_provider(cfg.provider, client=client)
    total_dur = meta.duration or transcript.duration
    budget = clip_budget(total_dur, cfg, max_clips)
    system = build_system_prompt(cfg, transcript.language, extra_instructions)

    lines = sentence_lines(transcript)
    threshold_s = cfg.chunk_threshold_minutes * 60.0
    if total_dur > threshold_s and len(lines) > 1:
        windows = chunk_sentence_lines(lines, cfg.chunk_window_minutes * 60.0, cfg.chunk_overlap_minutes * 60.0)
    else:
        windows = [(lines[0][0], lines[-1][1], lines)] if lines else []
    multi = len(windows) > 1
    prefix_tokens = estimate_tokens(system + video_context(meta, transcript))
    cache = should_cache(cfg, len(windows), prefix_tokens)
    if multi:
        log.info("%s : vidéo longue (%.0f min), %d fenêtre(s) glissante(s), préfixe commun ~%d tokens%s",
                 meta.id, total_dur / 60, len(windows), prefix_tokens, ", mis en cache" if cache else "")

    raw: list[Clip] = []
    total_usage = LLMUsage(model=cfg.model, pricing=cfg.pricing or None)
    for i, (w_a, w_b, w_lines) in enumerate(windows, 1):
        n = window_budget(budget, w_b - w_a, total_dur, cfg.window_oversample) if multi else budget
        blocks = build_user_blocks(meta, transcript, max_clips=n, lines=w_lines,
                                   window=(w_a, w_b) if multi else None, cache=cache,
                                   cues=audio_cues if cfg.audio_cues else None)
        resp = llm.complete(system=system, user=blocks, schema=clip_schema(cfg), cfg=cfg)
        total_usage.add(resp.usage)
        _log_usage(meta.id, f"fenêtre {i}/{len(windows)}", resp.usage)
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

    candidates = raw
    if multi and raw:
        candidates = dedupe_candidates(raw)
        if cfg.rerank and len(candidates) > 1:
            candidates = rerank_candidates(candidates, lines, cfg, llm, total_usage, meta.id)

    if usage_out is not None:
        if usage_out.pricing is None and cfg.pricing:
            usage_out.pricing = cfg.pricing
        usage_out.add(total_usage)
    if not candidates:
        return []
    clips = refine_clips(candidates, transcript, cfg.model_copy(update={"max_clips": budget}))
    log.info("%s : %d moments proposés, %d candidats, %d retenus (budget %d, coût estimé $%.4f)",
             meta.id, len(raw), len(candidates), len(clips), budget, total_usage.estimated_cost_usd)
    return clips
