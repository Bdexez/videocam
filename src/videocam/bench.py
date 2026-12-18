"""`videocam bench` : rend un jeu de vidéos de test générées par ffmpeg et mesure temps, taille et qualité.

Cas fournis (sources de 10 s, générées une fois puis gardées dans <workdir>/bench/sources) :
- visage30 / visage60 : mire 1080p30 / 1080p60, un visage scénarisé qui se déplace (recadrage crop) ;
- deux_sources : deux sources côte à côte, deux visages qui parlent à tour de rôle (split / dynamic) ;
- son_coupe : son pur avec des silences et des mots espacés, jump-cuts actifs (clics aux coupes) ;
- faux_plan : changement de plan à 0,25 s du début du clip (images de l'autre plan au bord) ;
- fichier : un fichier réel optionnel (`--file`), suivi de visage réel.

Les visages des cas synthétiques sont scénarisés (une mire n'a pas de visage) : le détecteur YuNet tourne
quand même sur chaque image, pour mesurer son coût réel, puis ses résultats sont remplacés par le scénario.
"""

from __future__ import annotations

import json
import subprocess
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from .config import RenderConfig
from .models import Clip, Word
from .reframe import Face, Sample
from .timing import CLIP_STAGES, Timings

TONE_HZ = 440.0
SRC_SECONDS = 10.0


def _ffmpeg(args: list[str]) -> None:
    proc = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *args], capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"génération de la source impossible : {proc.stderr[-800:]}")


def _speechlike_audio(d: float = SRC_SECONDS) -> list[str]:
    # bourdonnement modulé (~ syllabes) : un niveau sonore réaliste pour loudnorm, sans paroles
    return ["-f", "lavfi", "-i",
            f"aevalsrc='0.25*sin(2*PI*180*t)*(0.6+0.4*sin(2*PI*4*t))*gt(mod(t,2.5),0.3)':s=48000:d={d}"]


def _make_mire(dest: Path, fps: int, height: int = 1080) -> None:
    size = f"{height * 16 // 9}x{height}"
    _ffmpeg(["-f", "lavfi", "-i", f"testsrc2=s={size}:r={fps}:d={SRC_SECONDS}", *_speechlike_audio(),
             "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", "-c:a", "aac",
             "-shortest", str(dest)])


def _make_side_by_side(dest: Path) -> None:
    _ffmpeg(["-f", "lavfi", "-i", f"testsrc2=s=960x1080:r=30:d={SRC_SECONDS}",
             "-f", "lavfi", "-i", f"testsrc2=s=960x1080:r=30:d={SRC_SECONDS}", *_speechlike_audio(),
             "-filter_complex", "[1:v]negate[r];[0:v][r]hstack=inputs=2,format=yuv420p[v]",
             "-map", "[v]", "-map", "2:a", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
             "-c:a", "aac", "-shortest", str(dest)])


def _make_tone_with_silences(dest: Path) -> None:
    # son pur continu, sauf un vrai silence de 6,0 à 7,5 s : les coupes tombent dans le son
    _ffmpeg(["-f", "lavfi", "-i", f"testsrc2=s=1920x1080:r=30:d={SRC_SECONDS}",
             "-f", "lavfi", "-i",
             f"aevalsrc='0.3*sin(2*PI*{TONE_HZ:.0f}*t)*not(between(t,6,7.5))':s=48000:d={SRC_SECONDS}",
             "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", "-c:a", "aac",
             "-b:a", "256k", "-shortest", str(dest)])


def _make_fake_cut(dest: Path) -> None:
    # plan A (mire) puis plan B (mire en négatif) à 4,0 s
    _ffmpeg(["-f", "lavfi", "-i", f"testsrc2=s=1920x1080:r=30:d={SRC_SECONDS}", *_speechlike_audio(),
             "-filter_complex", "[0:v]split[a][b];[b]negate[n];[a][n]overlay=enable='gte(t,4)',format=yuv420p[v]",
             "-map", "[v]", "-map", "1:a", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
             "-c:a", "aac", "-shortest", str(dest)])


def _one_face(n: int, fps: float) -> list[Sample]:
    """Un visage qui reste à gauche puis glisse à droite à mi-clip (recadrage avec keyframes)."""
    out = []
    for i in range(n):
        t = i / fps
        cx = 640.0 if t < 3.5 else 1250.0
        out.append(Sample(t, cx, [Face(cx, 420.0, 220.0, 270.0, activity=0.03)]))
    return out


def _two_faces(n: int, fps: float) -> list[Sample]:
    """Deux visages (un par source), qui parlent à tour de rôle toutes les 2 s."""
    out = []
    for i in range(n):
        t = i / fps
        left_talks = int(t // 2) % 2 == 0
        faces = [Face(480.0, 430.0, 200.0, 250.0, activity=0.04 if left_talks else 0.002),
                 Face(1440.0, 430.0, 200.0, 250.0, activity=0.002 if left_talks else 0.04)]
        out.append(Sample(t, faces[0].cx, faces))
    return out


def _spaced_words() -> list[Word]:
    """Mots séparés par des blancs de ~1,4 s et ~2,5 s (le second recouvre le vrai silence). Les durées
    coupées ne sont pas des multiples de la période du son, même alignées sur la grille des images (1/30 s) :
    la coupe crée un saut de phase (clic)."""
    spans = [(0.5, 1.0), (1.1, 1.5), (3.01, 3.3), (3.4, 3.8), (3.9, 4.3), (4.4, 4.8), (4.9, 5.5), (8.11, 8.5),
             (8.6, 9.0)]
    return [Word(a, b, f"mot{i}" + ("." if i in (1, 6, 8) else "")) for i, (a, b) in enumerate(spans)]


def _regular_words(start: float, end: float) -> list[Word]:
    words, t, i = [], start + 0.2, 0
    while t + 0.35 < end:
        words.append(Word(round(t, 3), round(t + 0.35, 3), f"mot{i}" + ("." if i % 6 == 5 else "")))
        t += 0.45
        i += 1
    return words


@dataclass
class BenchCase:
    name: str
    description: str
    make: Callable[[Path], None] | None
    clip: Clip
    words: list[Word] = field(default_factory=list)
    faces: Callable[[int, float], list[Sample]] | None = None
    overrides: dict = field(default_factory=dict)
    tone_hz: float | None = None
    source: Path | None = None
    face_scale: float = 1.0               # source plus grande que 1080p : visages scénarisés agrandis d'autant


def default_cases() -> list[BenchCase]:
    clip = Clip(1.0, 9.0, "Bench", "Accroche du bench", "", [], 90, "")
    return [
        BenchCase("visage30", "mire 1080p30, un visage qui se déplace", lambda p: _make_mire(p, 30), clip,
                  _regular_words(1.0, 9.0), _one_face, {"layout": "auto"}),
        BenchCase("visage60", "mire 1080p60, un visage qui se déplace", lambda p: _make_mire(p, 60), clip,
                  _regular_words(1.0, 9.0), _one_face, {"layout": "auto"}),
        BenchCase("visage2160", "mire 2160p30, un visage qui se déplace (source 4K pour le recadrage)",
                  lambda p: _make_mire(p, 30, 2160), clip, _regular_words(1.0, 9.0), _one_face, {"layout": "auto"},
                  face_scale=2.0),
        BenchCase("deux_sources", "deux sources côte à côte, deux visages", _make_side_by_side, clip,
                  _regular_words(1.0, 9.0), _two_faces, {"layout": "auto"}),
        BenchCase("son_coupe", "son pur avec silences, jump-cuts", _make_tone_with_silences,
                  Clip(0.13, 9.37, "Bench", "", "", [], 90, ""), _spaced_words(), None,   # bords en plein son
                  {"layout": "blur", "trim_silences": True}, tone_hz=TONE_HZ),
        BenchCase("faux_plan", "changement de plan 0,25 s après le début", _make_fake_cut,
                  Clip(3.75, 9.75, "Bench", "", "", [], 90, ""), _regular_words(3.75, 9.75), _one_face,
                  {"layout": "crop"}),
    ]


def file_case(path: Path, start: float, end: float) -> BenchCase:
    return BenchCase("fichier", f"fichier réel {path.name}", None, Clip(start, end, "Bench", "", "", [], 90, ""),
                     source=path)


@contextmanager
def scripted_faces(script: Callable[[int, float], list[Sample]] | None, scale: float = 1.0) -> Iterator[None]:
    """Garde le coût réel du suivi de visage mais remplace son résultat par le scénario du cas."""
    from dataclasses import replace

    from . import render

    if script is None:
        yield
        return
    real = render.track_faces

    def patched(video, start, end, model, sample_fps=3.0, src_size=None):
        samples = real(video, start, end, model, sample_fps, src_size=src_size)
        scripted = script(len(samples), sample_fps)
        if scale == 1.0:
            return scripted
        return [Sample(s.t, s.cx * scale if s.cx is not None else None,
                       [replace(f, cx=f.cx * scale, cy=f.cy * scale, w=f.w * scale, h=f.h * scale) for f in s.faces])
                for s in scripted]

    render.track_faces = patched
    try:
        yield
    finally:
        render.track_faces = real


def reframe_metrics(plan, cfg: RenderConfig) -> dict:
    """Agrandissement de l'image source (sortie / cadre ; > 1 : on étire) et plus grand saut du cadre d'une
    image à l'autre (px source, hors changement de plan)."""
    from .render import crop_command_lines, max_frame_step

    if plan.layout in ("crop", "dynamic"):
        upscale: float | None = cfg.height / plan.crop_h
    elif plan.layout == "split" and plan.regions:
        upscale = (cfg.height / 2) / min(r[3] for r in plan.regions)
    else:
        upscale = None
    step = None
    if plan.layout == "crop" and plan.keyframes:
        step = max_frame_step(plan.keyframes, crop_command_lines(plan.keyframes, "cam", cfg.motion, cfg.ease_s, cfg.fps))
    return {"upscale": round(upscale, 2) if upscale else None, "frame_step_px": step}


def run_case(case: BenchCase, base: RenderConfig, root: Path, keep: bool = False) -> dict:
    from .quality import measure
    from .render import render_clip

    sources = root / "sources"
    sources.mkdir(parents=True, exist_ok=True)
    src = case.source or sources / f"{case.name}.mp4"
    if case.source is None and not src.exists():
        assert case.make is not None
        case.make(src)
    cfg = base.model_copy(update=case.overrides)
    out = root / "out" / f"{case.name}.mp4"
    timings = Timings()
    t0 = time.perf_counter()
    with scripted_faces(case.faces, case.face_scale):
        plan = render_clip(src, case.clip, case.words, out, cfg, work_dir=root / "work", models_dir=root / "models",
                           timings=timings)
    total = time.perf_counter() - t0
    clip_dur = case.clip.end - case.clip.start
    m = measure(out, tone_hz=case.tone_hz)
    first_word = next((w.start - case.clip.start for w in case.words if w.end > case.clip.start), None)
    result = {
        "name": case.name, "description": case.description, "layout": plan.layout, "clip_s": round(clip_dur, 3),
        "total_s": round(total, 3), "realtime": round(total / clip_dur, 3), "stages": timings.rounded(),
        "size_mb": round(m["size_bytes"] / 1e6, 3), "first_word_s": round(first_word, 3) if first_word else None,
        "quality": m, **reframe_metrics(plan, cfg),
    }
    if not keep:
        out.unlink(missing_ok=True)
    return result


def run_bench(cases: list[BenchCase], base: RenderConfig, root: Path, keep: bool = False,
              log: Callable[[str], None] = print) -> dict:
    from .reframe import ensure_face_model
    from .render import detect_encoder

    if any(c.faces is not None or c.source is not None for c in cases):
        ensure_face_model(root / "models")  # téléchargé hors chrono
    results = []
    for case in cases:
        log(f"• {case.name} : {case.description}")
        results.append(run_case(case, base, root, keep))
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    return {"created_at": datetime.now().isoformat(timespec="seconds"), "commit": commit or None,
            "encoder": detect_encoder(base.encoder), "fps": base.fps, "cases": results}


COLUMNS = [
    ("cas", lambda r: r["name"], "{}"),
    ("mise en page", lambda r: r["layout"], "{}"),
    ("clip s", lambda r: r["clip_s"], "{:.1f}"),
    ("total s", lambda r: r["total_s"], "{:.2f}"),
    ("×temps réel", lambda r: r["realtime"], "{:.2f}"),
    *[(label, (lambda k: lambda r: r["stages"].get(k))(key), "{:.2f}") for key, label in CLIP_STAGES.items()
      if key != "diarization"],
    ("Mo", lambda r: r["size_mb"], "{:.2f}"),
    ("agrand. ×", lambda r: r.get("upscale"), "{:.2f}"),
    ("saut cadre px", lambda r: r.get("frame_step_px"), "{}"),
    ("LUFS", lambda r: r["quality"]["lufs"], "{:.1f}"),
    ("pic dBTP", lambda r: r["quality"]["true_peak"], "{:.1f}"),
    ("saut max", lambda r: r["quality"]["max_jump"], "{:.3f}"),
    ("clic ×", lambda r: r["quality"]["click_ratio"], "{:.1f}"),
    ("Δ A/V s", lambda r: r["quality"]["av_offset"], "{:.3f}"),
    ("noir s", lambda r: r["quality"]["black_s"], "{:.2f}"),
    ("figé s", lambda r: r["quality"]["freeze_s"], "{:.2f}"),
    ("plan au bord", lambda r: r["quality"]["edge_cuts"], "{}"),
]


def _fmt(fmt: str, v) -> str:
    return "—" if v is None else fmt.format(v)


def format_table(report: dict, markdown: bool = False) -> str:
    head = [c[0] for c in COLUMNS]
    rows = [[_fmt(f, get(r)) for _, get, f in COLUMNS] for r in report["cases"]]
    title = f"bench {report['created_at']} · commit {report.get('commit') or '?'} · encodeur {report['encoder']}"
    if markdown:
        lines = [f"**{title}**", "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        lines += ["| " + " | ".join(r) + " |" for r in rows]
        return "\n".join(lines)
    widths = [max(len(h), *(len(r[i]) for r in rows)) for i, h in enumerate(head)]
    lines = [title, "  ".join(h.ljust(w) for h, w in zip(head, widths))]
    lines += ["  ".join(c.ljust(w) for c, w in zip(r, widths)) for r in rows]
    return "\n".join(lines)


COMPARE = [("total s", "total_s", "{:.2f}"), ("×temps réel", "realtime", "{:.2f}"), ("Mo", "size_mb", "{:.2f}"),
           ("agrand. ×", "upscale", "{:.2f}"), ("saut cadre px", "frame_step_px", "{}"),
           ("clic ×", "quality.click_ratio", "{:.1f}"), ("plan au bord", "quality.edge_cuts", "{}"),
           ("Δ A/V s", "quality.av_offset", "{:.3f}"),
           ("LUFS", "quality.lufs", "{:.1f}"), ("pic dBTP", "quality.true_peak", "{:.1f}")]


def _get(r: dict, path: str):
    for k in path.split("."):
        r = (r or {}).get(k)  # type: ignore[assignment]
    return r


def format_compare(before: dict, after: dict, markdown: bool = True) -> str:
    """Tableau avant → après par cas (pour les descriptions de PR)."""
    old = {c["name"]: c for c in before["cases"]}
    head = ["cas", *[h for h, _, _ in COMPARE]]
    rows = []
    for c in after["cases"]:
        b = old.get(c["name"], {})
        rows.append([c["name"], *[f"{_fmt(f, _get(b, k))} → {_fmt(f, _get(c, k))}" for _, k, f in COMPARE]])
    title = f"avant {before.get('commit') or '?'} → après {after.get('commit') or '?'} (encodeur {after['encoder']})"
    if markdown:
        return "\n".join([f"**{title}**", "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head),
                          *["| " + " | ".join(r) + " |" for r in rows]])
    return "\n".join([title, *["  ".join(r) for r in [head, *rows]]])


def save(report: dict, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return dest
