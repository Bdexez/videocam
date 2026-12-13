"""Rendu d'un clip vertical en une seule passe ffmpeg :
découpe précise -> recadrage (suivi de visage) ou fond flouté -> sous-titres ASS ->
normalisation du volume -> H.264 (NVENC si GPU NVIDIA, sinon x264).
"""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
from dataclasses import dataclass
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


HDR_TRANSFERS = {"smpte2084", "arib-std-b67"}


@dataclass
class VideoInfo:
    width: int
    height: int
    has_audio: bool = True
    is_hdr: bool = False
    color_transfer: str | None = None
    color_primaries: str | None = None
    pix_fmt: str | None = None


def probe_video(video: Path) -> VideoInfo:
    out = subprocess.run(
        ["ffprobe", "-v", "error",
         "-show_entries", "stream=codec_type,width,height,pix_fmt,color_transfer,color_primaries",
         "-of", "json", str(video)],
        capture_output=True, text=True, check=True,
    ).stdout
    streams = json.loads(out).get("streams") or []
    vstream = next((s for s in streams if s.get("codec_type") == "video"), None)
    if vstream is None:
        raise RuntimeError(f"aucune piste vidéo trouvée dans {video}")
    has_audio = any(s.get("codec_type") == "audio" for s in streams)
    transfer = (vstream.get("color_transfer") or "").lower() or None
    primaries = (vstream.get("color_primaries") or "").lower() or None
    pix_fmt = (vstream.get("pix_fmt") or "").lower() or None
    is_hdr = (
        transfer in HDR_TRANSFERS
        or primaries == "bt2020"
        or bool(pix_fmt and any(tag in pix_fmt for tag in ("10le", "10be", "12le", "12be", "p010")))
    )
    return VideoInfo(
        width=int(vstream["width"]),
        height=int(vstream["height"]),
        has_audio=has_audio,
        is_hdr=is_hdr,
        color_transfer=transfer,
        color_primaries=primaries,
        pix_fmt=pix_fmt,
    )


def probe(video: Path) -> tuple[int, int]:
    info = probe_video(video)
    return info.width, info.height


def hdr_to_sdr_filter(info: VideoInfo) -> str:
    """Conversion HDR (PQ / HLG / BT.2020 10-bit) -> SDR BT.709 (requis notamment par Instagram Reels)."""
    if not info.is_hdr:
        return ""
    if info.color_transfer in HDR_TRANSFERS:
        tin = info.color_transfer
        pin = info.color_primaries or "bt2020"
        return (f"zscale=tin={tin}:pin={pin}:min=bt2020nc:t=linear:npl=100,"
                "format=gbrpf32le,zscale=p=bt709,"
                "tonemap=tonemap=hable:desat=0,"
                "zscale=t=bt709:m=bt709:r=tv,format=yuv420p")
    return "zscale=p=bt709:t=bt709:m=bt709:r=tv,format=yuv420p"


def video_filter(plan: CropPlan, cfg: RenderConfig, ass_name: str, cmd_name: str | None,
                 hdr_filter: str = "", seg_cmds: dict[int, str] | None = None) -> str:
    W, H, fps = cfg.width, cfg.height, cfg.fps
    prefix = f"[0:v]{hdr_filter}[src];" if hdr_filter else ""
    vin = "[src]" if hdr_filter else "[0:v]"
    if plan.layout == "crop":
        x0 = plan.keyframes[0][1]
        send = f"sendcmd=f={cmd_name}," if cmd_name else ""
        chain = (f"{vin}{send}crop@cam=w={plan.crop_w}:h={plan.crop_h}:x={x0}:y=0,"
                 f"scale={W}:{H}:flags=lanczos,setsar=1")
    elif plan.layout == "split":
        half = H // 2
        (x1, y1, w1, h1), (x2, y2, w2, h2) = plan.regions
        chain = (f"{vin}split=2[s0][s1];"
                 f"[s0]crop={w1}:{h1}:{x1}:{y1},scale={W}:{half}:flags=lanczos,setsar=1[top];"
                 f"[s1]crop={w2}:{h2}:{x2}:{y2},scale={W}:{H - half}:flags=lanczos,setsar=1[bot];"
                 f"[top][bot]vstack=inputs=2,setsar=1")
    elif plan.layout == "dynamic" and plan.segments:
        n = len(plan.segments)
        half = H // 2
        seg_cmds = seg_cmds or {}
        splits = "".join(f"[d{i}]" for i in range(n))
        parts = [f"{vin}split={n}{splits}"]
        concat_in = []
        for i, seg in enumerate(plan.segments):
            trim = f"trim=start={seg.start:.3f}" + (f":end={seg.end:.3f}" if seg.end is not None else "")
            if seg.layout == "split":
                (x1, y1, w1, h1), (x2, y2, w2, h2) = seg.regions
                parts.append(
                    f"[d{i}]{trim},setpts=PTS-STARTPTS,split=2[ds{i}a][ds{i}b];"
                    f"[ds{i}a]crop={w1}:{h1}:{x1}:{y1},scale={W}:{half}:flags=lanczos,setsar=1[dt{i}];"
                    f"[ds{i}b]crop={w2}:{h2}:{x2}:{y2},scale={W}:{H - half}:flags=lanczos,setsar=1[db{i}];"
                    f"[dt{i}][db{i}]vstack=inputs=2,setsar=1[seg{i}]"
                )
            else:
                x0 = seg.keyframes[0][1] if seg.keyframes else 0
                sc = f"sendcmd=f={seg_cmds[i]}," if i in seg_cmds else ""
                parts.append(
                    f"[d{i}]{trim},setpts=PTS-STARTPTS,{sc}"
                    f"crop@cam{i}=w={plan.crop_w}:h={plan.crop_h}:x={x0}:y=0,"
                    f"scale={W}:{H}:flags=lanczos,setsar=1[seg{i}]"
                )
            concat_in.append(f"[seg{i}]")
        chain = ";".join(parts) + f";{''.join(concat_in)}concat=n={n}:v=1:a=0,setsar=1"
    elif plan.layout == "fit":
        chain = (f"{vin}scale={W}:{H}:force_original_aspect_ratio=decrease:flags=lanczos,"
                 f"pad={W}:{H}:(ow-iw)/2:(oh-ih)/2:black,setsar=1")
    else:  # blur : vidéo entière au centre, fond = même vidéo agrandie et floutée
        chain = (f"{vin}split=2[bgsrc][fgsrc];"
                 f"[bgsrc]scale={W // 4}:{H // 4}:force_original_aspect_ratio=increase,crop={W // 4}:{H // 4},"
                 f"boxblur=10:2,scale={W}:{H},eq=brightness=-0.08[bg];"
                 f"[fgsrc]scale={W}:-2:flags=lanczos[fg];"
                 f"[bg][fg]overlay=(W-w)/2:(H-h)/2-{H // 16},setsar=1")
    return f"{prefix}{chain},fps={fps},ass={ass_name}[v]"


def render_clip(video: Path, clip: Clip, words: list[Word], out: Path, cfg: RenderConfig,
                work_dir: Path, models_dir: Path, offset: float = 0.0) -> CropPlan:
    """Rend `clip` depuis `video` vers `out`. `words` : mots de toute la vidéo (temps absolus).

    `offset` : position dans la vidéo d'origine du début de `video` (section téléchargée seule).
    """
    work_dir.mkdir(parents=True, exist_ok=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    info = probe_video(video)
    src_w, src_h = info.width, info.height
    duration = clip.end - clip.start
    local_start = max(0.0, clip.start - offset)

    if cfg.layout == "blur":
        samples = []
    else:
        model = ensure_face_model(models_dir)
        samples = track_faces(video, local_start, local_start + duration, model, cfg.face_sample_fps,
                              src_size=(src_w, src_h))
    plan = plan_crop(samples, src_w, src_h, cfg.layout, allow_split=cfg.allow_split)

    stem = out.stem
    ass_name, cmd_name = f"{stem}.ass", None
    seg_cmds: dict[int, str] = {}
    tmp_files: list[str] = [ass_name]
    (work_dir / ass_name).write_text(
        build_ass(clip_words(words, clip.start, clip.end), duration, cfg, clip.hook,
                  center=plan.layout == "split"), encoding="utf-8")
    if plan.layout == "crop" and len(plan.keyframes) > 1:
        cmd_name = f"{stem}.cmd"
        tmp_files.append(cmd_name)
        (work_dir / cmd_name).write_text(
            "".join(f"{t:.3f} crop@cam x {x};\n" for t, x in plan.keyframes[1:]), encoding="utf-8")
    elif plan.layout == "dynamic":
        for i, seg in enumerate(plan.segments):
            if seg.layout == "crop" and len(seg.keyframes) > 1:
                cname = f"{stem}.seg{i}.cmd"
                seg_cmds[i] = cname
                tmp_files.append(cname)
                (work_dir / cname).write_text(
                    "".join(f"{t:.3f} crop@cam{i} x {x};\n" for t, x in seg.keyframes[1:]), encoding="utf-8")

    encoder = detect_encoder(cfg.encoder)
    tmp_out = work_dir / f"{stem}.tmp.mp4"
    hdr_flt = hdr_to_sdr_filter(info)
    vfilter = video_filter(plan, cfg, ass_name, cmd_name, hdr_filter=hdr_flt, seg_cmds=seg_cmds)
    filter_complex = vfilter
    maps = ["-map", "[v]"]
    audio_args: list[str] = []
    if info.has_audio:
        filter_complex += f";[0:a]loudnorm=I={cfg.loudness_lufs}:TP=-1.5:LRA=11,aresample=48000[a]"
        maps += ["-map", "[a]"]
        audio_args = ["-c:a", "aac", "-b:a", "192k", "-ac", "2"]
    color_args = ["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709"] if info.is_hdr else []

    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-ss", f"{local_start:.3f}", "-t", f"{duration:.3f}", "-i", str(video.resolve()),
        "-filter_complex", filter_complex,
        *maps,
        *encoder_args(encoder, cfg.quality, cfg.fps),
        *color_args,
        *audio_args,
        "-movflags", "+faststart", str(tmp_out.resolve()),
    ]
    try:
        _run(cmd, cwd=work_dir)  # cwd = work_dir : évite l'échappement des chemins dans le filtergraph
        shutil.move(tmp_out, out)
    finally:
        for name in tmp_files:
            (work_dir / name).unlink(missing_ok=True)
        tmp_out.unlink(missing_ok=True)
    log.info("clip rendu : %s (%s, %.1fs, visages %.0f%%, %s%s%s)", out.name, plan.layout, duration,
             plan.face_ratio * 100, encoder, ", HDR->SDR" if info.is_hdr else "",
             ", sans audio" if not info.has_audio else "")
    return plan
