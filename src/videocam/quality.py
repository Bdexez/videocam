"""Indicateurs qualité d'un clip rendu, mesurés avec ffmpeg/ffprobe (bench et contrôle après rendu).

- probe_output : résolution, cadence, codecs, durées vidéo/audio, taille, métadonnées couleur ;
- loudness : loudness intégrée (LUFS) et pic réel (dBTP), filtre ebur128 ;
- black_seconds / freeze_seconds : images noires (blackdetect) et figées (freezedetect) ;
- sample_jumps : plus grand écart entre deux échantillons audio consécutifs (clics aux coupes) ;
- scene_times : changements de plan dans le clip (images d'un autre plan au début ou à la fin).
"""

from __future__ import annotations

import json
import math
import re
import subprocess
from fractions import Fraction
from pathlib import Path

import numpy as np


def _ffmpeg_stderr(args: list[str]) -> str:
    proc = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", *args, "-f", "null", "-"],
                          capture_output=True, text=True)
    return proc.stderr


def probe_output(path: Path) -> dict:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries",
         "stream=codec_type,codec_name,width,height,r_frame_rate,pix_fmt,duration,color_primaries,"
         "color_transfer,color_space,sample_rate:format=duration,size", "-of", "json", str(path)],
        capture_output=True, text=True, check=True).stdout
    data = json.loads(out)
    streams = data.get("streams") or []
    v: dict = next((s for s in streams if s.get("codec_type") == "video"), {})
    a: dict = next((s for s in streams if s.get("codec_type") == "audio"), {})
    fmt = data.get("format") or {}
    fps = float(Fraction(v["r_frame_rate"])) if v.get("r_frame_rate", "0/0") not in ("0/0", "") else 0.0
    return {
        "width": v.get("width"), "height": v.get("height"), "fps": round(fps, 3),
        "vcodec": v.get("codec_name"), "acodec": a.get("codec_name"), "pix_fmt": v.get("pix_fmt"),
        "duration": round(float(fmt.get("duration") or 0.0), 3),
        "v_duration": round(float(v.get("duration") or 0.0), 3),
        "a_duration": round(float(a.get("duration") or 0.0), 3) if a else None,
        "size_bytes": int(fmt.get("size") or path.stat().st_size),
        "color": "/".join(str(v.get(k) or "?") for k in ("color_primaries", "color_transfer", "color_space")),
    }


I_RE = re.compile(r"I:\s+(-?[0-9.]+|-inf) LUFS")
PEAK_RE = re.compile(r"Peak:\s+(-?[0-9.]+|-inf) dBFS")


def loudness(path: Path) -> dict:
    err = _ffmpeg_stderr(["-i", str(path), "-map", "0:a:0", "-af", "ebur128=peak=true"])
    i_vals, p_vals = I_RE.findall(err), PEAK_RE.findall(err)
    lufs = float(i_vals[-1]) if i_vals and i_vals[-1] != "-inf" else None
    tp = float(p_vals[-1]) if p_vals and p_vals[-1] != "-inf" else None
    return {"lufs": lufs, "true_peak": tp}


BLACK_RE = re.compile(r"black_duration:\s*([0-9.]+)")
FREEZE_RE = re.compile(r"freeze_duration:\s*([0-9.]+)")


def black_seconds(path: Path, min_d: float = 0.1, pix_th: float = 0.10) -> float:
    err = _ffmpeg_stderr(["-i", str(path), "-map", "0:v:0", "-vf", f"blackdetect=d={min_d}:pix_th={pix_th}"])
    return round(sum(float(x) for x in BLACK_RE.findall(err)), 3)


FREEZE_START_RE = re.compile(r"freeze_start:\s*([0-9.]+)")


def freeze_seconds(path: Path, min_d: float = 0.5, duration: float | None = None) -> float:
    """Durée totale d'images figées ; une image figée jusqu'à la fin n'a pas de « freeze_end » dans le
    journal de ffmpeg : elle compte jusqu'à la fin du fichier."""
    err = _ffmpeg_stderr(["-i", str(path), "-map", "0:v:0", "-vf", f"freezedetect=n=-60dB:d={min_d}"])
    total = sum(float(x) for x in FREEZE_RE.findall(err))
    starts = FREEZE_START_RE.findall(err)
    if len(starts) > len(FREEZE_RE.findall(err)):
        end = duration if duration is not None else probe_output(path)["duration"]
        total += max(0.0, end - float(starts[-1]))
    return round(total, 3)


def audio_samples(path: Path, sample_rate: int = 48000, start: float = 0.0,
                  duration: float | None = None) -> np.ndarray:
    """Audio mono float32 décodé par ffmpeg."""
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-ss", f"{start:.3f}"]
    if duration is not None:
        cmd += ["-t", f"{duration:.3f}"]
    cmd += ["-i", str(path), "-map", "0:a:0", "-ac", "1", "-ar", str(sample_rate), "-f", "f32le", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.float32)


def sample_jumps(path: Path, tone_hz: float | None = None, sample_rate: int = 48000) -> dict:
    """Plus grand écart entre deux échantillons consécutifs. Pour un son pur de fréquence `tone_hz`,
    l'écart naturel vaut 2π·f/sr × crête : `click_ratio` ≈ 1 sans clic, jusqu'à ~30 avec une coupe franche."""
    x = audio_samples(path, sample_rate)
    if x.size < 2:
        return {"max_jump": 0.0, "expected": None, "click_ratio": None}
    # le lecteur part du silence et y revient : un clip qui commence ou finit en plein son claque aussi
    edged = np.concatenate([[0.0], x, [0.0]]).astype(np.float32)
    max_jump = float(np.max(np.abs(np.diff(edged))))
    out: dict = {"max_jump": round(max_jump, 4), "expected": None, "click_ratio": None}
    if tone_hz:
        peak = float(np.max(np.abs(x)))
        expected = 2 * math.pi * tone_hz / sample_rate * peak
        out["expected"] = round(expected, 4)
        out["click_ratio"] = round(max_jump / expected, 2) if expected > 0 else None
    return out


PTS_RE = re.compile(r"pts_time:([0-9.]+)")


def scene_times(path: Path, threshold: float = 0.3) -> list[float]:
    proc = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(path), "-an", "-sn", "-vf",
                           f"scale=320:-2,select='gt(scene,{threshold})',metadata=print:file=-", "-f", "null", "-"],
                          capture_output=True, text=True)
    return [round(float(t), 3) for t in PTS_RE.findall(proc.stdout)]


def edge_cuts(path: Path, duration: float, window: float = 0.4, threshold: float = 0.3) -> int:
    """Changements de plan à moins de `window` s du début ou de la fin : images d'un autre plan au bord."""
    return sum(1 for t in scene_times(path, threshold) if t < window or t > duration - window)


def measure(path: Path, tone_hz: float | None = None) -> dict:
    info = probe_output(path)
    loud = loudness(path) if info["acodec"] else {"lufs": None, "true_peak": None}
    jumps = sample_jumps(path, tone_hz) if info["acodec"] else {"max_jump": None, "click_ratio": None}
    av = (abs(info["a_duration"] - info["v_duration"]) if info["a_duration"] is not None and info["v_duration"]
          else None)
    return {
        **info, **loud, "max_jump": jumps["max_jump"], "click_ratio": jumps.get("click_ratio"),
        "av_offset": round(av, 3) if av is not None else None,
        "black_s": black_seconds(path), "freeze_s": freeze_seconds(path, duration=info["duration"]),
        "edge_cuts": edge_cuts(path, info["duration"]),
    }
