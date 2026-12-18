"""Rendu d'un clip vertical en une seule passe ffmpeg :
découpe précise -> recadrage (suivi de visage) ou fond flouté -> sous-titres ASS ->
normalisation du volume -> H.264 (NVENC si GPU NVIDIA, sinon x264).
"""

from __future__ import annotations

import json
import logging
import math
import re
import shutil
import subprocess
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

from .config import PlatformLimits, RenderConfig
from .cutpoints import guard_jump_cuts, refine_bounds, rms_envelope
from .models import Clip, Word
from .reframe import CropPlan, detect_scene_cuts, ensure_face_model, plan_crop, reset_activity_at_cuts, track_faces
from .subtitles import build_ass, clip_words, series_label
from .timing import Timings, maybe_stage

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


SILENCE_START_RE = re.compile(r"silence_start:\s*([0-9.]+)")
SILENCE_END_RE = re.compile(r"silence_end:\s*([0-9.]+)")


def detect_silences(video: Path, start: float, duration: float, threshold_db: float = -35.0,
                    min_silence_s: float = 0.8) -> list[tuple[float, float]]:
    """Détecte les plages de silence interne (temps relatifs au début du clip) via ffmpeg silencedetect."""
    cmd = [
        "ffmpeg", "-hide_banner", "-nostats",
        "-ss", f"{start:.3f}", "-t", f"{duration:.3f}", "-i", str(video),
        "-vn", "-af", f"silencedetect=noise={threshold_db}dB:d={min_silence_s}",
        "-f", "null", "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    silences: list[tuple[float, float]] = []
    cur_start: float | None = None
    for line in proc.stderr.splitlines():
        m_start = SILENCE_START_RE.search(line)
        if m_start:
            cur_start = float(m_start.group(1))
            continue
        m_end = SILENCE_END_RE.search(line)
        if m_end and cur_start is not None:
            end_t = min(duration, float(m_end.group(1)))
            if end_t > cur_start:
                silences.append((cur_start, end_t))
            cur_start = None
    if cur_start is not None and duration > cur_start:
        silences.append((cur_start, duration))
    return silences


def compute_kept_segments(duration: float, silences: list[tuple[float, float]],
                          keep_s: float = 0.25) -> list[tuple[float, float]]:
    """Calcule les segments à conserver après raccourcissement doux des longs silences internes."""
    if not silences or duration <= 0:
        return [(0.0, duration)]
    cuts: list[tuple[float, float]] = []
    pad = keep_s / 2.0
    for s0, s1 in sorted(silences):
        # On ne raccourcit que les silences internes (évite de couper le début/fin utile)
        if s0 <= 0.1 or s1 >= duration - 0.1:
            continue
        if s1 - s0 > keep_s:
            cuts.append((s0 + pad, s1 - pad))
    if not cuts:
        return [(0.0, duration)]
    kept: list[tuple[float, float]] = []
    cursor = 0.0
    for c0, c1 in cuts:
        if c0 > cursor + 0.02:
            kept.append((round(cursor, 3), round(c0, 3)))
        cursor = max(cursor, c1)
    if duration > cursor + 0.02:
        kept.append((round(cursor, 3), round(duration, 3)))
    return kept or [(0.0, duration)]


FILLER_STRIP = ".,!?…;:\"'«»()[]-– "


def normalize_word(text: str) -> str:
    return text.lower().strip(FILLER_STRIP)


def plan_word_cuts(words: list[Word], duration: float, min_gap: float, keep_s: float = 0.25,
                   fillers: set[str] | frozenset[str] = frozenset()) -> tuple[list[tuple[float, float]], list[Word]]:
    """Jump-cuts calculés depuis les mots Whisper (temps relatifs au clip) au lieu du niveau sonore :
    un trou entre deux mots ≥ `min_gap` est raccourci à `keep_s` ; un mot de remplissage est retiré avec
    les pauses qui l'entourent. Renvoie les segments gardés et les mots restants (pour les sous-titres)."""
    is_filler = [normalize_word(w.text) in fillers for w in words]
    kept_words = [w for w, f in zip(words, is_filler) if not f]
    if not kept_words:
        return [(0.0, duration)], words
    silences: list[tuple[float, float]] = []
    first_kept = next(i for i, f in enumerate(is_filler) if not f)
    if first_kept > 0:  # remplissage en tout début de clip
        silences.append((words[0].start, words[first_kept].start))
    prev = words[first_kept]
    had_filler = False
    for w, filler in zip(words[first_kept + 1:], is_filler[first_kept + 1:]):
        if filler:
            had_filler = True
            continue
        gap = w.start - prev.end
        if gap >= min_gap or (had_filler and gap > keep_s):
            silences.append((prev.end, w.start))
        prev, had_filler = w, False
    if had_filler:  # remplissage en toute fin
        silences.append((prev.end, words[-1].end))
    return compute_kept_segments(duration, silences, keep_s=keep_s), kept_words


def ordered_pieces(kept: list[tuple[float, float]], spans: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Morceaux de la timeline finale, dans l'ordre de `spans` (qui peut revenir en arrière : cold open),
    chacun réduit aux parties gardées par les jump-cuts (`kept`, triés)."""
    out: list[tuple[float, float]] = []
    for sa, sb in spans:
        for ka, kb in kept:
            a, b = max(sa, ka), min(sb, kb)
            if b - a >= 0.05:
                out.append((round(a, 4), round(b, 4)))
    return out


def timeline_words(words: list[Word], pieces: list[tuple[float, float]]) -> list[Word]:
    """Mots recalés sur la timeline finale ; un mot repris deux fois (cold open) apparaît deux fois."""
    out: list[Word] = []
    acc = 0.0
    for a, b in pieces:
        for w in words:
            overlap = min(b, w.end) - max(a, w.start)
            if overlap > 0.5 * max(w.end - w.start, 0.01):
                ns = round(acc + max(0.0, w.start - a), 3)
                ne = round(acc + min(b, w.end) - a, 3)
                out.append(Word(start=ns, end=max(ne, round(ns + 0.05, 3)), text=w.text))
        acc += b - a
    return out


def cold_open_span(words: list[Word], duration: float, target_s: float = 2.5) -> tuple[float, float] | None:
    """Les 2 à 3 dernières secondes de la chute (temps du clip), commencées sur un début de mot, de
    préférence un début de phrase. None s'il n'y a pas assez de mots."""
    tail = [w for w in words if w.end <= duration + 0.05]
    if len(tail) < 2:
        return None
    end = min(duration, tail[-1].end + 0.15)
    cands = [i for i, w in enumerate(tail) if 2.0 <= end - w.start <= 3.0]
    if not cands:
        return None
    sentence = [i for i in cands if i > 0 and tail[i - 1].text.rstrip().endswith((".", "!", "?", "…"))]
    i = min(sentence or cands, key=lambda k: abs(end - tail[k].start - target_s))
    return (round(max(0.0, tail[i].start - 0.05), 3), round(end, 3))


def crop_command_lines(keyframes: list[tuple[float, int]], label: str, motion: str = "cut", ease_s: float = 0.25,
                       fps: float = 30.0, cuts: list[float] | None = None) -> list[tuple[float, int]]:
    """Commandes sendcmd (t, x) du recadrage. En mode « ease », un déplacement à l'intérieur d'un plan devient
    un glissement (courbe en S, une commande par image sur `ease_s`) ; sur un changement de plan il reste
    instantané. Une commande toutes les 1/fps s : c'est ce que ffmpeg applique image par image."""
    out: list[tuple[float, int]] = []
    if not keyframes:
        return out
    prev = keyframes[0][1]
    for k, (t, x) in enumerate(keyframes[1:], start=1):
        nxt = keyframes[k + 1][0] if k + 1 < len(keyframes) else math.inf
        on_cut = any(abs(t - c) < 0.06 for c in (cuts or []))
        if motion == "ease" and not on_cut and x != prev:
            n = max(1, round(ease_s * fps))
            for i in range(1, n + 1):
                ti = t + (i - 1) / fps
                if ti >= nxt - 1e-6:
                    break
                u = i / n
                xi = int(round((prev + (x - prev) * u * u * (3 - 2 * u)) / 2)) * 2
                out.append((round(ti, 3), xi))
            if out and out[-1][1] != x:
                out[-1] = (out[-1][0], x)
        else:
            out.append((round(t, 3), x))
        prev = x
    return out


def max_frame_step(keyframes: list[tuple[float, int]], lines: list[tuple[float, int]],
                   cuts: list[float] | None = None) -> int:
    """Plus grand déplacement du cadre d'une image à la suivante, hors changements de plan (bench)."""
    prev = keyframes[0][1] if keyframes else 0
    worst = 0
    for t, x in lines:
        if not any(abs(t - c) < 0.06 for c in (cuts or [])):
            worst = max(worst, abs(x - prev))
        prev = x
    return worst


def remap_time(t: float, kept: list[tuple[float, float]]) -> float:
    """Projette un instant d'origine dans la timeline compactée après jump-cuts."""
    acc = 0.0
    for a, b in kept:
        if t <= a:
            return round(acc, 3)
        if t <= b:
            return round(acc + (t - a), 3)
        acc += (b - a)
    return round(acc, 3)


def remap_words(words: list[Word], kept: list[tuple[float, float]]) -> list[Word]:
    out: list[Word] = []
    for w in words:
        ns = remap_time(w.start, kept)
        ne = remap_time(w.end, kept)
        if ne <= ns:
            ne = round(ns + 0.05, 3)
        out.append(Word(start=ns, end=ne, text=w.text))
    return out


def hold_filter(head_s: float, tail_s: float, duration: float) -> str:
    """Fige la première image après `head_s` (et la dernière avant `duration - tail_s`) : aucune image de
    l'autre plan au bord du clip, durée inchangée."""
    if head_s <= 0 and tail_s <= 0:
        return ""
    trim = [f"start={head_s:.3f}"] if head_s > 0 else []
    if tail_s > 0:
        trim.append(f"end={duration - tail_s:.3f}")
    pad = []
    if head_s > 0:
        pad.append(f"start_duration={head_s:.3f}:start_mode=clone")
    if tail_s > 0:
        pad.append(f"stop_duration={tail_s:.3f}:stop_mode=clone")
    return f",trim={':'.join(trim)},setpts=PTS-STARTPTS,tpad={':'.join(pad)}"


def edge_fades(fade_ms: int, duration: float) -> str:
    """Micro-fondus audio au début et à la fin du clip (évite le clic d'une coupe en plein son)."""
    f = fade_ms / 1000.0
    if f <= 0 or duration <= 2 * f:
        return "anull"
    return f"afade=t=in:st=0:d={f:.3f},afade=t=out:st={duration - f:.3f}:d={f:.3f}"


def video_filter(plan: CropPlan, cfg: RenderConfig, ass_name: str, cmd_name: str | None,
                 hdr_filter: str = "", seg_cmds: dict[int, str] | None = None,
                 apply_ass: bool = True, out_label: str = "v", hold: str = "") -> str:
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
    ass_part = f",ass={ass_name}" if apply_ass else ""
    return f"{prefix}{chain}{hold},fps={fps}{ass_part}[{out_label}]"


def render_clip(video: Path, clip: Clip, words: list[Word], out: Path, cfg: RenderConfig,
                work_dir: Path, models_dir: Path, offset: float = 0.0, language: str | None = None,
                timings: Timings | None = None, analysis: dict | None = None) -> CropPlan:
    """Rend `clip` depuis `video` vers `out`. `words` : mots de toute la vidéo (temps absolus).

    `offset` : position dans la vidéo d'origine du début de `video` (section téléchargée seule).
    `language` : langue de la transcription (choix de la liste des mots de remplissage).
    `timings` : reçoit la durée de chaque étape (suivi de visage, plans, audio, rendu).
    `analysis` : dictionnaire rempli au premier rendu (coupes, plans, suivi de visage, cadrage) et réutilisé
    tel quel par les rendus suivants du même clip (variantes par compte) : seul l'encodage est refait.
    """
    work_dir.mkdir(parents=True, exist_ok=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    info = probe_video(video)
    src_w, src_h = info.width, info.height
    duration = clip.end - clip.start
    local_start = max(0.0, clip.start - offset)

    cuts: list[float]
    if analysis and "plan" in analysis:  # variante : mêmes coupes et même cadrage que le master
        # bornes et cadrage du master ; l'accroche reste celle de la variante (traduite, par exemple)
        clip = replace(analysis["clip"], hook=clip.hook, part=clip.part, parts=clip.parts)
        local_start, duration = analysis["local_start"], analysis["duration"]
        head_hold, tail_hold, cuts = analysis["head_hold"], analysis["tail_hold"], analysis["cuts"]
        plan, speaker_targets = analysis["plan"], analysis["speaker_targets"]
    else:
        # Coupes précises (Lot A) : point calme, plans, réaction ; une analyse audio et une analyse des plans
        # sur une fenêtre élargie, réutilisée ensuite par le suivi de visage
        head_hold = tail_hold = 0.0
        ext_cuts: list[float] | None = None
        if cfg.cut_refine:
            ext_a = max(0.0, local_start - 0.6)
            ext_len = local_start + duration + cfg.reaction_max_s + 0.6 - ext_a
            env = None
            if info.has_audio and (cfg.quiet_cut_window_s > 0 or cfg.reaction_max_s > 0):
                with maybe_stage(timings, "audio_analysis"):
                    env = rms_envelope(video, ext_a, ext_len)
            if cfg.scene_snap_s > 0 or cfg.scene_detection:
                with maybe_stage(timings, "scene_detection"):
                    ext_cuts = [round(ext_a + c, 3) for c in detect_scene_cuts(video, ext_a, ext_len, cfg.scene_threshold)]
            local_words = [Word(w.start - offset, w.end - offset, w.text) for w in words
                           if w.end - offset > ext_a - 5 and w.start - offset < ext_a + ext_len + 5]
            b = refine_bounds(local_start, local_start + duration, local_words, env=env,
                              scene_cuts=ext_cuts if cfg.scene_snap_s > 0 else None, pre_roll_s=cfg.pre_roll_s,
                              post_roll_s=cfg.post_roll_s, quiet_window_s=cfg.quiet_cut_window_s,
                              scene_snap_s=cfg.scene_snap_s, reaction_max_s=cfg.reaction_max_s,
                              reaction_threshold_db=cfg.reaction_threshold_db)
            if b.notes:
                log.info("coupes de %s : %.2f→%.2f s, %.2f→%.2f s (%s)", out.name, local_start, b.start,
                         local_start + duration, b.end, ", ".join(b.notes))
            local_start = round(round(b.start * cfg.fps) / cfg.fps, 4)          # début et durée sur la grille des
            duration = round(round((b.end - local_start) * cfg.fps) / cfg.fps, 4)  # images : pistes A/V alignées
            clip = replace(clip, start=local_start + offset, end=local_start + duration + offset)
            head_hold, tail_hold = b.head_hold, b.tail_hold

        if cfg.layout == "blur":
            samples = []
        else:
            model = ensure_face_model(models_dir)
            with maybe_stage(timings, "face_tracking"):
                samples = track_faces(video, local_start, local_start + duration, model, cfg.face_sample_fps,
                                      src_size=(src_w, src_h))
        cuts = []
        if samples and cfg.scene_detection:
            if ext_cuts is not None:  # déjà analysés pour les coupes : on réutilise
                cuts = [round(c - local_start, 3) for c in ext_cuts if 0.2 < c - local_start < duration - 0.2]
            else:
                with maybe_stage(timings, "scene_detection"):
                    cuts = detect_scene_cuts(video, local_start, duration, cfg.scene_threshold)
        reset_activity_at_cuts(samples, cuts)
        speaker_targets = None
        if cfg.diarization and samples and info.has_audio:
            from .diarize import diarize_clip, diarized_targets

            with maybe_stage(timings, "diarization"):
                turns = diarize_clip(video, local_start, duration, cfg)
            if turns:
                speaker_targets = diarized_targets(samples, turns, src_w)
        plan = plan_crop(samples, src_w, src_h, cfg.layout, allow_split=cfg.allow_split, cuts=cuts,
                         speaker_targets=speaker_targets)
        if analysis is not None:
            analysis.update(clip=clip, local_start=local_start, duration=duration, head_hold=head_hold,
                            tail_hold=tail_hold, cuts=cuts, plan=plan, speaker_targets=speaker_targets)

    # Optionnel : jump-cuts (trous entre les mots ou silences) et suppression des mots de remplissage
    kept: list[tuple[float, float]] = [(0.0, duration)]
    c_words = clip_words(words, clip.start, clip.end)
    if analysis and "kept" in analysis:  # variante : mêmes coupes que le master (l'audio est le même)
        kept, reordered = analysis["kept"], analysis["reordered"]
    else:
        lang = (language or "").split("-")[0].lower()
        fillers = {normalize_word(f) for f in cfg.filler_words.get(lang, [])} if cfg.remove_fillers else set()
        if (cfg.trim_silences or fillers) and info.has_audio:
            min_gap = cfg.min_silence_s if cfg.trim_silences else math.inf
            all_words = c_words
            if cfg.jump_cut_source == "words" and c_words:
                kept, c_words = plan_word_cuts(c_words, duration, min_gap, cfg.silence_keep_s, fillers)
            elif cfg.trim_silences:
                with maybe_stage(timings, "audio_analysis"):
                    silences = detect_silences(video, local_start, duration, cfg.silence_threshold_db,
                                               cfg.min_silence_s)
                kept = compute_kept_segments(duration, silences, keep_s=cfg.silence_keep_s)
            protect = cfg.hook_seconds if cfg.jump_protect_hook and cfg.hook_overlay and clip.hook else 0.0
            guarded = guard_jump_cuts(kept, duration, min_keep_s=cfg.jump_min_keep_s,
                                      max_cut_ratio=cfg.jump_max_cut_ratio, protect_until=protect)
            if guarded != kept and fillers:  # un mot de remplissage resté dans l'audio garde son sous-titre
                removed = [(a1, b0) for (_, a1), (b0, _) in zip(guarded, guarded[1:])]

                def cut_out(w: Word) -> bool:
                    return any(a <= w.start and w.end <= b for a, b in removed)

                c_words = [w for w in all_words if not (normalize_word(w.text) in fillers and cut_out(w))]
            kept = guarded
        # Clip en 2 morceaux (digression retirée) et cold open (la chute jouée avant le début) : la timeline
        # finale peut revenir en arrière, les sous-titres suivent chaque morceau
        spans = [(round(a - clip.start, 3), round(b - clip.start, 3)) for a, b in clip.segments] or [(0.0, duration)]
        spans[0], spans[-1] = (0.0, spans[0][1]), (spans[-1][0], duration)  # pré/post-roll des coupes précises gardés
        if len(spans) == 1:
            spans = [(0.0, duration)]
        cold = cold_open_span(c_words, duration, cfg.cold_open_s) if cfg.cold_open else None
        reordered = bool(clip.segments) or cold is not None
        if reordered:
            kept = ordered_pieces(kept, ([cold] if cold else []) + spans)
        if len(kept) > 1:  # bornes sur la grille des images : audio et vidéo gardent exactement la même durée
            kept = [(round(round(a * cfg.fps) / cfg.fps, 4), round(round(b * cfg.fps) / cfg.fps, 4)) for a, b in kept]
        if analysis is not None:
            analysis.update(kept=kept, reordered=reordered)
    has_jump_cuts = len(kept) > 1
    out_duration = sum(b - a for a, b in kept) if has_jump_cuts else duration

    if has_jump_cuts:
        c_words = timeline_words(c_words, kept) if reordered else remap_words(c_words, kept)

    stem = out.stem
    ass_name, cmd_name = f"{stem}.ass", None
    seg_cmds: dict[int, str] = {}
    tmp_files: list[str] = [ass_name]
    (work_dir / ass_name).write_text(
        build_ass(c_words, out_duration, cfg, clip.hook, center=plan.layout == "split",
                  label=series_label(clip.part, clip.parts, language)),
        encoding="utf-8",
    )
    if plan.layout == "crop" and len(plan.keyframes) > 1:
        cmd_name = f"{stem}.cmd"
        tmp_files.append(cmd_name)
        (work_dir / cmd_name).write_text("".join(
            f"{t:.3f} crop@cam x {x};\n"
            for t, x in crop_command_lines(plan.keyframes, "cam", cfg.motion, cfg.ease_s, cfg.fps, cuts)),
            encoding="utf-8")
    elif plan.layout == "dynamic":
        for i, seg in enumerate(plan.segments):
            if seg.layout == "crop" and len(seg.keyframes) > 1:
                cname = f"{stem}.seg{i}.cmd"
                seg_cmds[i] = cname
                tmp_files.append(cname)
                seg_cuts = [c - seg.start for c in cuts if c > seg.start]
                (work_dir / cname).write_text("".join(
                    f"{t:.3f} crop@cam{i} x {x};\n"
                    for t, x in crop_command_lines(seg.keyframes, f"cam{i}", cfg.motion, cfg.ease_s, cfg.fps,
                                                   seg_cuts)), encoding="utf-8")

    encoder = detect_encoder(cfg.encoder)
    tmp_out = work_dir / f"{stem}.tmp.mp4"
    hdr_flt = hdr_to_sdr_filter(info)

    bg_music_path = Path(cfg.bg_music) if cfg.bg_music else None
    use_bgm = bool(bg_music_path and bg_music_path.is_file() and cfg.bg_music_volume > 0)

    filters: list[str] = []
    hold = hold_filter(head_hold, tail_hold, duration)
    jf = cfg.jump_cut_fade_ms / 1000.0
    if has_jump_cuts:
        filters.append(video_filter(plan, cfg, ass_name, cmd_name, hdr_filter=hdr_flt,
                                    seg_cmds=seg_cmds, apply_ass=False, out_label="vpre", hold=hold))
        n = len(kept)
        v_splits = "".join(f"[jcv{i}]" for i in range(n))
        a_splits = "".join(f"[jca{i}]" for i in range(n))
        filters.append(f"[vpre]split={n}{v_splits}")
        filters.append(f"[0:a]asplit={n}{a_splits}")
        concat_pairs = []
        for i, (ka, kb) in enumerate(kept):
            filters.append(f"[jcv{i}]trim=start={ka:.3f}:end={kb:.3f},setpts=PTS-STARTPTS[kv{i}]")
            fades = (f",afade=t=in:d={jf:.3f},afade=t=out:st={max(0.0, kb - ka - jf):.3f}:d={jf:.3f}"
                     if jf > 0 and kb - ka > 2 * jf else "")
            filters.append(f"[jca{i}]atrim=start={ka:.3f}:end={kb:.3f},asetpts=PTS-STARTPTS{fades}[ka{i}]")
            concat_pairs.append(f"[kv{i}][ka{i}]")
        filters.append(f"{''.join(concat_pairs)}concat=n={n}:v=1:a=1[vcut][acut]")
        filters.append(f"[vcut]ass={ass_name}[v]")
        speech_in = "[acut]"
    else:
        filters.append(video_filter(plan, cfg, ass_name, cmd_name, hdr_filter=hdr_flt,
                                    seg_cmds=seg_cmds, apply_ass=True, out_label="v", hold=hold))
        speech_in = "[0:a]"

    maps = ["-map", "[v]"]
    audio_args: list[str] = []
    extra_inputs: list[str] = []
    if use_bgm:
        assert bg_music_path is not None
        extra_inputs = ["-stream_loop", "-1", "-t", f"{out_duration:.3f}", "-i", str(bg_music_path.resolve())]

    if info.has_audio:
        if use_bgm:
            filters.append(f"{speech_in}loudnorm=I={cfg.loudness_lufs}:TP=-1.5:LRA=11,aresample=48000[sp]")
            filters.append(f"[1:a]aresample=48000,volume={cfg.bg_music_volume:.3f}[bgm_raw]")
            if cfg.bg_music_ducking:
                filters.append("[sp]asplit=2[sp_mix][sp_sc]")
                filters.append("[bgm_raw][sp_sc]sidechaincompress=threshold=0.02:ratio=6:attack=80:release=400[bgm]")
                filters.append("[sp_mix][bgm]amix=inputs=2:duration=first:normalize=0[araw]")
            else:
                filters.append("[sp][bgm_raw]amix=inputs=2:duration=first:normalize=0[araw]")
        else:
            filters.append(f"{speech_in}loudnorm=I={cfg.loudness_lufs}:TP=-1.5:LRA=11,aresample=48000[araw]")
        # audio coupé à la durée exacte du clip (loudnorm peut rallonger sa sortie), horodatages remis à zéro
        filters.append(f"[araw]asetpts=PTS-STARTPTS,{edge_fades(cfg.audio_fade_ms, out_duration)},"
                       f"atrim=duration={out_duration:.3f}[a]")
        maps += ["-map", "[a]"]
        audio_args = ["-c:a", "aac", "-b:a", "192k", "-ac", "2"]
    elif use_bgm:
        filters.append(f"[1:a]aresample=48000,volume={cfg.bg_music_volume:.3f},"
                       f"{edge_fades(cfg.audio_fade_ms, out_duration)}[a]")
        maps += ["-map", "[a]"]
        audio_args = ["-c:a", "aac", "-b:a", "192k", "-ac", "2"]

    color_args = ["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709"] if info.is_hdr else []

    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-ss", f"{local_start:.3f}", "-t", f"{duration:.3f}", "-i", str(video.resolve()),
        *extra_inputs,
        "-filter_complex", ";".join(filters),
        *maps,
        *encoder_args(encoder, cfg.quality, cfg.fps),
        *color_args,
        *audio_args,
        "-movflags", "+faststart", str(tmp_out.resolve()),
    ]
    try:
        with maybe_stage(timings, "render"):
            _run(cmd, cwd=work_dir)  # cwd = work_dir : évite l'échappement des chemins dans le filtergraph
        shutil.move(tmp_out, out)
    finally:
        for name in tmp_files:
            (work_dir / name).unlink(missing_ok=True)
        tmp_out.unlink(missing_ok=True)
    log.info("clip rendu : %s (%s, %.1fs, visages %.0f%%, %s%s%s%s%s%s)", out.name, plan.layout, out_duration,
             plan.face_ratio * 100, encoder, ", HDR->SDR" if info.is_hdr else "",
             ", sans audio" if not info.has_audio else "",
             ", jump-cuts" if has_jump_cuts else "", f", {len(cuts)} plan(s)" if cuts else "",
             ", diarisation" if speaker_targets else "")
    return plan


def validate_output(path: Path, width: int, height: int, limits: dict[str, PlatformLimits],
                    platforms: list[str] | set[str] | tuple[str, ...]) -> list[str]:
    """Problèmes d'un MP4 rendu avant envoi (liste vide = conforme) : dimensions, H.264, AAC, 4:2:0,
    durée et taille selon les plateformes visées. Une vidéo sans piste audio est acceptée."""
    proc = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries",
         "stream=codec_type,codec_name,width,height,pix_fmt:format=duration,size", "-of", "json", str(path)],
        capture_output=True, text=True)
    if proc.returncode != 0:
        return [f"illisible par ffprobe : {proc.stderr.strip()[:200]}"]
    data = json.loads(proc.stdout or "{}")
    streams = data.get("streams") or []
    fmt = data.get("format") or {}
    problems: list[str] = []
    video = next((st for st in streams if st.get("codec_type") == "video"), None)
    if video is None:
        problems.append("aucune piste vidéo")
    else:
        if video.get("codec_name") != "h264":
            problems.append(f"codec vidéo {video.get('codec_name')} (H.264 attendu)")
        if (video.get("width"), video.get("height")) != (width, height):
            problems.append(f"dimensions {video.get('width')}x{video.get('height')} ({width}x{height} attendu)")
        if video.get("pix_fmt") not in (None, "yuv420p"):
            problems.append(f"format de pixels {video.get('pix_fmt')} (yuv420p attendu)")
    for audio in (st for st in streams if st.get("codec_type") == "audio"):
        if audio.get("codec_name") != "aac":
            problems.append(f"codec audio {audio.get('codec_name')} (AAC attendu)")
    duration = float(fmt.get("duration") or 0.0)
    size_mb = int(fmt.get("size") or path.stat().st_size) / (1024 * 1024)
    for name in sorted(platforms):
        lim = limits.get(name)
        if lim is None:
            continue
        if lim.max_duration_s and duration > lim.max_duration_s:
            problems.append(f"durée {duration:.1f} s > {lim.max_duration_s:.0f} s max sur {name}")
        if duration < lim.min_duration_s:
            problems.append(f"durée {duration:.1f} s < {lim.min_duration_s:.0f} s min sur {name}")
        if lim.max_size_mb and size_mb > lim.max_size_mb:
            problems.append(f"taille {size_mb:.0f} Mo > {lim.max_size_mb:.0f} Mo max sur {name}")
    return problems
