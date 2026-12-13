"""Sous-titres ASS « mot actif » (style shorts) + texte d'accroche en haut de l'écran."""

from __future__ import annotations

import re

from .config import RenderConfig, SubtitleStyle
from .models import Word

BREAK_AFTER = re.compile(r"[.!?…,;:]['\")\]]*$")


def ass_color(hex_color: str, alpha: int = 0) -> str:
    h = hex_color.lstrip("#")
    r, g, b = h[0:2], h[2:4], h[4:6]
    return f"&H{alpha:02X}{b}{g}{r}".upper()


def ass_time(t: float) -> str:
    t = max(0.0, t)
    cs = int(round(t * 100))
    h, cs = divmod(cs, 360000)
    m, cs = divmod(cs, 6000)
    s, cs = divmod(cs, 100)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def _clean(text: str, upper: bool) -> str:
    text = text.replace("\\", "/").replace("{", "(").replace("}", ")").replace("\n", " ").strip()
    return text.upper() if upper else text


def chunk_words(words: list[Word], max_words: int, max_chars: int, max_gap: float = 0.5) -> list[list[Word]]:
    chunks: list[list[Word]] = []
    cur: list[Word] = []
    for w in words:
        if cur and (
            len(cur) >= max_words
            or len(" ".join(x.text for x in cur + [w])) > max_chars
            or w.start - cur[-1].end > max_gap
        ):
            chunks.append(cur)
            cur = []
        cur.append(w)
        if BREAK_AFTER.search(w.text):
            chunks.append(cur)
            cur = []
    if cur:
        chunks.append(cur)
    return chunks


def clip_words(words: list[Word], start: float, end: float) -> list[Word]:
    """Mots du clip, recalés sur t=0 au début du clip."""
    out = []
    for w in words:
        if w.end <= start or w.start >= end:
            continue
        out.append(Word(start=max(0.0, w.start - start), end=min(end, w.end) - start, text=w.text))
    return out


def build_ass(words: list[Word], duration: float, cfg: RenderConfig, hook: str | None = None,
              center: bool = False) -> str:
    """`center` : sous-titres au milieu de l'écran (mise en page split, à la jonction des deux cadres)."""
    st: SubtitleStyle = cfg.subtitles
    bold = -1 if st.bold else 0
    align, margin_v = (5, 0) if center else (2, st.margin_v)
    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {cfg.width}
PlayResY: {cfg.height}
WrapStyle: 0
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Sub,{st.font},{st.size},{ass_color(st.color)},{ass_color(st.highlight_color)},{ass_color(st.outline_color)},{ass_color("#000000", 0x80)},{bold},0,0,0,100,100,0,0,1,{st.outline},2,{align},80,80,{margin_v},1
Style: Hook,{st.font},{int(st.size * 0.78)},{ass_color("#000000")},{ass_color("#000000")},{ass_color("#FFFFFF")},{ass_color("#FFFFFF")},{bold},0,0,0,100,100,0,0,3,18,0,8,90,90,300,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    events: list[str] = []
    if hook and cfg.hook_overlay:
        events.append(
            f"Dialogue: 1,{ass_time(0)},{ass_time(min(cfg.hook_seconds, duration))},Hook,,0,0,0,,"
            f"{{\\fad(120,250)}}{_clean(hook, st.uppercase)}"
        )

    white = ass_color(st.color)
    yellow = ass_color(st.highlight_color)
    chunks = chunk_words(words, st.max_words, st.max_chars)
    for ci, chunk in enumerate(chunks):
        next_start = chunks[ci + 1][0].start if ci + 1 < len(chunks) else duration
        chunk_end = min(next_start, chunk[-1].end + 0.35, duration)
        texts = [_clean(w.text, st.uppercase) for w in chunk]
        for k, w in enumerate(chunk):
            start = chunk[0].start if k == 0 else w.start
            end = chunk[k + 1].start if k + 1 < len(chunk) else chunk_end
            if end - start < 0.01:
                continue
            parts = [
                f"{{\\c{yellow}\\fscx108\\fscy108}}{t}{{\\c{white}\\fscx100\\fscy100}}" if j == k else t
                for j, t in enumerate(texts)
            ]
            events.append(f"Dialogue: 0,{ass_time(start)},{ass_time(end)},Sub,,0,0,0,,{' '.join(parts)}")
    return header + "\n".join(events) + "\n"
