"""Rendu d'un clip vertical en une seule passe ffmpeg :
découpe précise -> recadrage (suivi de visage) ou fond flouté -> sous-titres ASS ->
normalisation du volume -> H.264 (NVENC si GPU NVIDIA, sinon x264).
"""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path

from .config import RenderConfig
from .models import Clip, Word
from .reframe import CropPlan, ensure_face_model, plan_crop, track_faces
from .subtitles import build_ass, clip_words

log = logging.getLogger(__name__)


def _run(cmd: list[str], cwd: Path | None = None) -> None:
    proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg a échoué ({proc.returncode}) :\n{proc.stderr[-3000:]}")


@lru_cache(maxsize=4)
def detect_encoder(preference: str = "auto") -> str:
    if preference == "x264":
        return "x264"
    test = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i",
            "color=c=black:s=320x240:d=0.2", "-c:v", "h264_nvenc", "-f", "null", "-"]
    ok = subprocess.run(test, capture_output=True).returncode == 0
    if preference == "nvenc" and not ok:
        raise RuntimeError("NVENC demandé mais indisponible (pilote NVIDIA / ffmpeg sans nvenc ?)")
    return "nvenc" if ok else "x264"


def encoder_args(encoder: str, quality: int, fps: int) -> list[str]:
    common = ["-pix_fmt", "yuv420p", "-profile:v", "high", "-g", str(fps * 2)]
    if encoder == "nvenc":
        return ["-c:v", "h264_nvenc", "-preset", "p5", "-tune", "hq", "-rc", "vbr",
                "-cq", str(quality), "-b:v", "0", "-maxrate", "12M", "-bufsize", "24M", *common]
    return ["-c:v", "libx264", "-preset", "faster", "-crf", str(quality), *common]


def probe(video: Path) -> tuple[int, int]:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
         "-of", "json", str(video)], capture_output=True, text=True, check=True,
    ).stdout
    s = json.loads(out)["streams"][0]
    return int(s["width"]), int(s["height"])


def video_filter(plan: CropPlan, cfg: RenderConfig, ass_name: str, cmd_name: str | None) -> str:
    W, H, fps = cfg.width, cfg.height, cfg.fps
    if plan.layout == "crop":
        x0 = plan.keyframes[0][1]
        send = f"sendcmd=f={cmd_name}," if cmd_name else ""
        chain = (f"[0:v]{send}crop@cam=w={plan.crop_w}:h={plan.crop_h}:x={x0}:y=0,"
                 f"scale={W}:{H}:flags=lanczos,setsar=1")
    elif plan.layout == "split":
        half = H // 2
        (x1, y1, w1, h1), (x2, y2, w2, h2) = plan.regions
        chain = (f"[0:v]split=2[s0][s1];"
                 f"[s0]crop={w1}:{h1}:{x1}:{y1},scale={W}:{half}:flags=lanczos,setsar=1[top];"
                 f"[s1]crop={w2}:{h2}:{x2}:{y2},scale={W}:{H - half}:flags=lanczos,setsar=1[bot];"
                 f"[top][bot]vstack=inputs=2,setsar=1")
    elif plan.layout == "fit":
        chain = (f"[0:v]scale={W}:{H}:force_original_aspect_ratio=decrease:flags=lanczos,"
                 f"pad={W}:{H}:(ow-iw)/2:(oh-ih)/2:black,setsar=1")
    else:  # blur : vidéo entière au centre, fond = même vidéo agrandie et floutée
        chain = (f"[0:v]split=2[bgsrc][fgsrc];"
                 f"[bgsrc]scale={W // 4}:{H // 4}:force_original_aspect_ratio=increase,crop={W // 4}:{H // 4},"
                 f"boxblur=10:2,scale={W}:{H},eq=brightness=-0.08[bg];"
                 f"[fgsrc]scale={W}:-2:flags=lanczos[fg];"
                 f"[bg][fg]overlay=(W-w)/2:(H-h)/2-{H // 16},setsar=1")
    return f"{chain},fps={fps},ass={ass_name}[v]"


def render_clip(video: Path, clip: Clip, words: list[Word], out: Path, cfg: RenderConfig,
                work_dir: Path, models_dir: Path, offset: float = 0.0) -> CropPlan:
    """Rend `clip` depuis `video` vers `out`. `words` : mots de toute la vidéo (temps absolus).

    `offset` : position dans la vidéo d'origine du début de `video` (section téléchargée seule).
    """
    work_dir.mkdir(parents=True, exist_ok=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    src_w, src_h = probe(video)
    duration = clip.end - clip.start
    local_start = max(0.0, clip.start - offset)

    if cfg.layout == "blur":
        samples = []
    else:
        model = ensure_face_model(models_dir)
        samples = track_faces(video, local_start, local_start + duration, model, cfg.face_sample_fps)
    plan = plan_crop(samples, src_w, src_h, cfg.layout, allow_split=cfg.allow_split)

    stem = out.stem
    ass_name, cmd_name = f"{stem}.ass", None
    (work_dir / ass_name).write_text(
        build_ass(clip_words(words, clip.start, clip.end), duration, cfg, clip.hook,
                  center=plan.layout == "split"), encoding="utf-8")
    if plan.layout == "crop" and len(plan.keyframes) > 1:
        cmd_name = f"{stem}.cmd"
        (work_dir / cmd_name).write_text(
            "".join(f"{t:.3f} crop@cam x {x};\n" for t, x in plan.keyframes[1:]), encoding="utf-8")

    encoder = detect_encoder(cfg.encoder)
    tmp_out = work_dir / f"{stem}.tmp.mp4"
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-ss", f"{local_start:.3f}", "-t", f"{duration:.3f}", "-i", str(video.resolve()),
        "-filter_complex",
        video_filter(plan, cfg, ass_name, cmd_name)
        + f";[0:a]loudnorm=I={cfg.loudness_lufs}:TP=-1.5:LRA=11,aresample=48000[a]",
        "-map", "[v]", "-map", "[a]",
        *encoder_args(encoder, cfg.quality, cfg.fps),
        "-c:a", "aac", "-b:a", "192k", "-ac", "2",
        "-movflags", "+faststart", str(tmp_out.resolve()),
    ]
    try:
        _run(cmd, cwd=work_dir)  # cwd = work_dir : évite l'échappement des chemins dans le filtergraph
        shutil.move(tmp_out, out)
    finally:
        for name in (ass_name, cmd_name):
            if name:
                (work_dir / name).unlink(missing_ok=True)
        tmp_out.unlink(missing_ok=True)
    log.info("clip rendu : %s (%s, %.1fs, visages %.0f%%, %s)", out.name, plan.layout, duration,
             plan.face_ratio * 100, encoder)
    return plan
