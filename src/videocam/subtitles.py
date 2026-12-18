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


# Safe zones UI normalisées (pour 1080x1920) évitant les boutons/légendes TikTok, Reels et Shorts
SAFE_ZONE_TOP = 260
SAFE_ZONE_BOTTOM = 440
SAFE_ZONE_LEFT = 80
SAFE_ZONE_RIGHT = 150

WATERMARK_ALIGN = {
    "top_left": 7,
    "top_right": 9,
    "bottom_left": 1,
    "bottom_right": 3,
}


def safe_margins(cfg: RenderConfig) -> tuple[int, int, int, int]:
    """Renvoie (margin_l, margin_r, margin_top, margin_bottom) adaptés à la résolution du rendu."""
    sx = cfg.width / 1080.0
    sy = cfg.height / 1920.0
    return (
        int(round(SAFE_ZONE_LEFT * sx)),
        int(round(SAFE_ZONE_RIGHT * sx)),
        int(round(SAFE_ZONE_TOP * sy)),
        int(round(SAFE_ZONE_BOTTOM * sy)),
    )


PART_WORDS = {"fr": "Partie", "es": "Parte", "it": "Parte", "pt": "Parte", "de": "Teil", "nl": "Deel"}


def series_label(part: int, parts: int, language: str | None) -> str | None:
    """« Partie 1/2 » dans la langue du clip (« Part » pour les autres langues) ; None hors série."""
    if parts < 2:
        return None
    return f"{PART_WORDS.get((language or '').split('-')[0].lower(), 'Part')} {part}/{parts}"


def build_ass(words: list[Word], duration: float, cfg: RenderConfig, hook: str | None = None,
              center: bool = False, label: str | None = None) -> str:
    """`center` : sous-titres au milieu de l'écran (mise en page split, à la jonction des deux cadres).
    `label` : mention fixe en haut à gauche pendant tout le clip (« Partie 1/2 »)."""
    st: SubtitleStyle = cfg.subtitles
    bold = -1 if st.bold else 0
    ml, mr, mtop, mbot = safe_margins(cfg)
    if st.safe_zones:
        sub_ml, sub_mr = ml, mr
        sub_mv = 0 if center else max(st.margin_v, mbot)
        hook_mv = max(300, mtop)
        hook_ml, hook_mr = max(90, ml), max(90, mr)
    else:
        sub_ml, sub_mr = 80, 80
        sub_mv = 0 if center else st.margin_v
        hook_mv = 300
        hook_ml, hook_mr = 90, 90

    align = 5 if center else 2
    back_color = ass_color("#000000", 0x60 if st.border_style == 3 else 0x80)
    shadow = 0 if st.border_style == 3 else 2

    # Style d'accroche harmonisé avec le preset
    if st.preset == "neon":
        hook_primary, hook_bg = ass_color("#FFFFFF"), ass_color("#14002E", 0x20)
    elif st.preset == "clean":
        hook_primary, hook_bg = ass_color("#111111"), ass_color("#FFFFFF", 0x10)
    else:
        hook_primary, hook_bg = ass_color("#111111"), ass_color("#FFFFFF", 0x08)

    wm_styles = ""
    if cfg.watermark_text:
        wm_alpha = int(round((1.0 - cfg.watermark_opacity) * 255))
        wm_align = WATERMARK_ALIGN.get(cfg.watermark_position, 9)
        wm_mv = mtop if "top" in cfg.watermark_position else mbot
        wm_size = max(24, int(round(cfg.width * 0.032)))
        wm_styles = (
            f"Style: Watermark,{st.font},{wm_size},{ass_color('#FFFFFF', wm_alpha)},"
            f"{ass_color('#FFFFFF', wm_alpha)},{ass_color('#000000', min(255, wm_alpha + 40))},"
            f"{ass_color('#000000', 0xFF)},-1,0,0,0,100,100,0,0,1,2,0,{wm_align},{ml},{mr},{wm_mv},1\n"
        )

    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {cfg.width}
PlayResY: {cfg.height}
WrapStyle: 0
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Sub,{st.font},{st.size},{ass_color(st.color)},{ass_color(st.highlight_color)},{ass_color(st.outline_color)},{back_color},{bold},0,0,0,100,100,0,0,{st.border_style},{st.outline},{shadow},{align},{sub_ml},{sub_mr},{sub_mv},1
Style: Hook,{st.font},{int(st.size * 0.76)},{hook_primary},{hook_primary},{hook_bg},{hook_bg},{bold},0,0,0,100,100,0,0,3,20,0,8,{hook_ml},{hook_mr},{hook_mv},1
{wm_styles}Style: Label,{st.font},{max(28, int(round(cfg.width * 0.04)))},{ass_color("#FFFFFF")},{ass_color("#FFFFFF")},{ass_color("#000000")},{ass_color("#000000", 0x60)},-1,0,0,0,100,100,0,0,1,4,0,7,{ml},{mr},{mtop},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    events: list[str] = []
    if cfg.watermark_text and duration > 0:
        events.append(
            f"Dialogue: 2,{ass_time(0)},{ass_time(duration)},Watermark,,0,0,0,,"
            f"{_clean(cfg.watermark_text, False)}"
        )
    if label and duration > 0:
        events.append(f"Dialogue: 2,{ass_time(0)},{ass_time(duration)},Label,,0,0,0,,{_clean(label, False)}")
    if hook and cfg.hook_overlay and cfg.hook_seconds > 0:
        # Animation subtile d'entrée (pop doux 92% -> 100% + fondu)
        hook_anim = r"{\fad(120,250)\fscx92\fscy92\t(0,180,\fscx100\fscy100)}"
        events.append(
            f"Dialogue: 1,{ass_time(0)},{ass_time(min(cfg.hook_seconds, duration))},Hook,,0,0,0,,"
            f"{hook_anim}{_clean(hook, st.uppercase)}"
        )

    white = ass_color(st.color)
    yellow = ass_color(st.highlight_color)
    active_scale = 112 if st.preset == "hormozi" else 108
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
                (f"{{\\c{yellow}\\fscx{active_scale}\\fscy{active_scale}}}{t}"
                 f"{{\\c{white}\\fscx100\\fscy100}}") if j == k else t
                for j, t in enumerate(texts)
            ]
            events.append(f"Dialogue: 0,{ass_time(start)},{ass_time(end)},Sub,,0,0,0,,{' '.join(parts)}")
    return header + "\n".join(events) + "\n"
