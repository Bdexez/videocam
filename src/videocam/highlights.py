"""Sélection des moments forts : l'API Claude lit la transcription horodatée (+ la heatmap
YouTube des passages les plus revus) et renvoie des clips en JSON structuré. Les bornes
sont ensuite recalées sur les mots réels pour ne jamais couper au milieu d'une phrase.
"""

from __future__ import annotations

import json
import logging
import re

from .config import HighlightsConfig
from .ingest import heatmap_peaks
from .models import Clip, Transcript, VideoMeta, Word

log = logging.getLogger(__name__)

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
- start and end are in seconds and must come from the transcript timestamps.
- score is an honest 0-100 estimate of short-form potential. Be strict: most moments deserve less than 60.
- Return at most {max_clips} clips, best first. Return an empty list if nothing is good enough.

Writing (in {lang}):
- title: at most 70 characters, curiosity-driven but truthful, no emoji spam;
- hook: on-screen text for the first seconds, at most 7 words;
- description: one or two sentences;
- hashtags: 3 to 5 relevant tags, without the # sign;
- reason: one sentence explaining why this moment works.
{extra}"""


def format_transcript(transcript: Transcript) -> str:
    return "\n".join(f"[{s.start:.1f}-{s.end:.1f}] {s.text}" for s in transcript.segments)


def build_user_prompt(meta: VideoMeta, transcript: Transcript) -> str:
    lines = [
        f"Video title: {meta.title}",
        f"Channel: {meta.channel}",
        f"Duration: {meta.duration:.0f} s",
        f"Spoken language: {transcript.language}",
    ]
    peaks = heatmap_peaks(meta.heatmap)
    if peaks:
        lines.append("Most replayed moments (start-end s, intensity 0-1): " +
                     ", ".join(f"{s:.0f}-{e:.0f} ({v:.2f})" for s, e, v in peaks))
    lines += ["", "Transcript:", format_transcript(transcript)]
    return "\n".join(lines)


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


def select_highlights(meta: VideoMeta, transcript: Transcript, cfg: HighlightsConfig, client=None) -> list[Clip]:
    if not transcript.segments:
        return []
    import anthropic

    client = client or anthropic.Anthropic()
    system = SYSTEM_PROMPT.format(
        min_d=cfg.min_duration, max_d=cfg.max_duration, max_clips=cfg.max_clips,
        lang=cfg.language_hint or f"the video's language ({transcript.language})",
        extra=f"\nEditorial line of the account:\n{cfg.extra_instructions}" if cfg.extra_instructions else "",
    )
    messages = [{"role": "user", "content": build_user_prompt(meta, transcript)}]
    try:
        resp = client.messages.create(
            model=cfg.model, max_tokens=8000, system=system, messages=messages,
            output_config={"format": {"type": "json_schema", "schema": CLIP_SCHEMA}},
        )
    except anthropic.BadRequestError as exc:  # modèle sans sorties structurées
        log.warning("sorties structurées refusées (%s), repli sur JSON libre", exc)
        resp = client.messages.create(
            model=cfg.model, max_tokens=8000,
            system=system + "\nAnswer with a single JSON object {\"clips\": [...]} and nothing else.",
            messages=messages,
        )
    text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
    raw = parse_clips(text)
    clips = refine_clips(raw, transcript, cfg)
    log.info("%s : %d moments proposés, %d retenus", meta.id, len(raw), len(clips))
    return clips
