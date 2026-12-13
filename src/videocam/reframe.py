"""Recadrage 16:9 -> 9:16 qui suit le visage principal.

On échantillonne quelques images par seconde (YuNet, détecteur de visage OpenCV très léger),
puis on produit une trajectoire « caméra fixe par plans » : le cadre ne bouge que lorsque le
visage sort durablement d'une zone morte, et il saute directement à la nouvelle position
(comme un monteur qui recadre), ce qui évite l'effet de tremblement d'un suivi continu.
"""

from __future__ import annotations

import logging
import statistics
import subprocess
import threading
from dataclasses import dataclass, field
from pathlib import Path

log = logging.getLogger(__name__)

YUNET_URL = ("https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/"
             "face_detection_yunet_2023mar.onnx")


@dataclass
class Face:
    cx: float              # centre (px source)
    cy: float
    w: float
    h: float


@dataclass
class Sample:
    t: float               # secondes depuis le début du clip
    cx: float | None       # centre horizontal du visage principal (px source), None si aucun
    faces: list[Face] = field(default_factory=list)   # visages détectés, du plus grand au plus petit


@dataclass
class CropPlan:
    layout: str            # "crop" | "split" | "blur" | "fit"
    crop_w: int
    crop_h: int
    keyframes: list[tuple[float, int]]   # (t, x) : position x du cadre à partir de t
    face_ratio: float
    regions: list[tuple[int, int, int, int]] = field(default_factory=list)  # split : (x, y, w, h) haut puis bas


_model_lock = threading.Lock()


def ensure_face_model(cache_dir: Path) -> Path | None:
    path = cache_dir / "face_detection_yunet_2023mar.onnx"
    with _model_lock:  # rendus parallèles : un seul téléchargement
        if path.exists() and path.stat().st_size > 100_000:
            return path
        tmp = path.with_suffix(".part")
        try:
            import httpx

            cache_dir.mkdir(parents=True, exist_ok=True)
            with httpx.stream("GET", YUNET_URL, follow_redirects=True, timeout=60) as r:
                r.raise_for_status()
                with tmp.open("wb") as f:
                    for chunk in r.iter_bytes():
                        f.write(chunk)
            tmp.replace(path)
            return path
        except Exception as exc:  # pas de réseau : on retombera sur le fond flouté
            log.warning("modèle de détection de visage indisponible (%s)", exc)
            tmp.unlink(missing_ok=True)
            return None


def iter_frames(video: Path, start: float, duration: float, fps: float, width: int, height: int):
    """Images BGR (numpy) échantillonnées à `fps`, réduites à width x height, via un flux ffmpeg.

    Bien plus rapide que de « grab » chaque image avec OpenCV : ffmpeg décode en multi-thread et ne
    met à l'échelle que les images retenues. Respecte aussi les edit lists des sections téléchargées.
    """
    import numpy as np

    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-ss", f"{start:.3f}", "-i", str(video),
           "-t", f"{duration:.3f}", "-an", "-sn", "-vf", f"fps={fps},scale={width}:{height}",
           "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    frame_size = width * height * 3
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=frame_size * 2)
    try:
        assert proc.stdout is not None
        while True:
            buf = proc.stdout.read(frame_size)
            if len(buf) < frame_size:
                break
            yield np.frombuffer(buf, np.uint8).reshape(height, width, 3)
    finally:
        proc.kill()
        proc.wait()


def track_faces(video: Path, start: float, end: float, model: Path | None, sample_fps: float = 3.0,
                src_size: tuple[int, int] | None = None) -> list[Sample]:
    duration = max(0.0, end - start)
    if model is None:  # pas de détecteur : aucun visage connu -> fond flouté
        return [Sample(i / sample_fps, None) for i in range(int(duration * sample_fps))]
    import cv2

    if src_size is None:
        from .render import probe
        src_size = probe(video)
    src_w, src_h = src_size
    det_w = min(640, src_w)
    det_h = max(2, int(round(src_h * det_w / src_w / 2)) * 2)
    sx, sy = src_w / det_w, src_h / det_h
    detector = cv2.FaceDetectorYN.create(str(model), "", (det_w, det_h), 0.7, 0.3, 50)

    samples: list[Sample] = []
    for i, frame in enumerate(iter_frames(video, start, duration, sample_fps, det_w, det_h)):
        _, found = detector.detect(frame)
        faces = sorted(
            (Face(float((f[0] + f[2] / 2) * sx), float((f[1] + f[3] / 2) * sy), float(f[2] * sx), float(f[3] * sy))
             for f in (found if found is not None else [])),
            key=lambda f: f.w * f.h, reverse=True,
        )[:4]
        samples.append(Sample(i / sample_fps, faces[0].cx if faces else None, faces))
    return samples


def _even(v: float) -> int:
    return int(v) // 2 * 2


def plan_split(samples: list[Sample], src_w: int, src_h: int, single_crop_w: int,
               min_ratio: float = 0.5) -> list[tuple[int, int, int, int]] | None:
    """Deux intervenants côte à côte, trop éloignés pour tenir dans un seul cadre 9:16 ?
    Renvoie alors deux régions 9:8 (haut = personne de gauche, bas = personne de droite)."""
    pairs = []
    for s in samples:
        if len(s.faces) < 2:
            continue
        a, b = sorted(s.faces[:2], key=lambda f: f.cx)
        similar = min(a.h, b.h) / max(a.h, b.h) >= 0.55
        if similar and b.cx - a.cx >= single_crop_w * 0.9:
            pairs.append((a, b))
    if not samples or len(pairs) / len(samples) < min_ratio:
        return None
    regions = []
    for side in (0, 1):
        cx = statistics.median(p[side].cx for p in pairs)
        cy = statistics.median(p[side].cy for p in pairs)
        fh = statistics.median(p[side].h for p in pairs)
        rh = min(src_h, max(src_h * 0.45, fh * 3.2))
        rw = min(src_w, rh * 9 / 8)
        rh = rw * 8 / 9
        x = max(0.0, min(src_w - rw, cx - rw / 2))
        y = max(0.0, min(src_h - rh, cy - rh * 0.42))  # visage dans le tiers supérieur du cadre
        regions.append((_even(x), _even(y), _even(rw), _even(rh)))
    return regions


def plan_crop(samples: list[Sample], src_w: int, src_h: int, layout: str = "auto",
              deadzone_ratio: float = 0.12, hold_s: float = 0.6, min_face_ratio: float = 0.5,
              allow_split: bool = True) -> CropPlan:
    crop_h = src_h - src_h % 2
    crop_w = int(round(src_h * 9 / 16)) // 2 * 2
    valid = [s.cx for s in samples if s.cx is not None]
    face_ratio = len(valid) / len(samples) if samples else 0.0

    if src_w <= crop_w:  # source déjà verticale
        return CropPlan("fit", src_w, src_h, [(0.0, 0)], face_ratio)
    if layout == "split" or (layout == "auto" and allow_split):
        regions = plan_split(samples, src_w, src_h, crop_w)
        if regions:
            return CropPlan("split", crop_w, crop_h, [(0.0, 0)], face_ratio, regions)
    if layout == "blur" or (layout in ("auto", "split") and face_ratio < min_face_ratio):
        return CropPlan("blur", crop_w, crop_h, [(0.0, 0)], face_ratio)

    center = (src_w - crop_w) // 2
    if not valid:
        return CropPlan("crop", crop_w, crop_h, [(0.0, center // 2 * 2)], face_ratio)

    # comblement des trous puis lissage médian
    filled: list[float] = []
    last = valid[0]
    for s in samples:
        last = s.cx if s.cx is not None else last
        filled.append(last)
    smooth = [statistics.median(filled[max(0, i - 2): i + 3]) for i in range(len(filled))]

    def to_x(cx: float) -> int:
        x = int(round(cx - crop_w / 2))
        return max(0, min(src_w - crop_w, x)) // 2 * 2

    deadzone = crop_w * deadzone_ratio
    big_jump = crop_w * 0.5
    current = smooth[0]
    keyframes = [(0.0, to_x(current))]
    run_start: int | None = None
    for i, cx in enumerate(smooth):
        if abs(cx - current) <= deadzone:
            run_start = None
            continue
        if run_start is None:
            run_start = i
        held = samples[i].t - samples[run_start].t
        if held >= hold_s or abs(cx - current) >= big_jump:
            current = statistics.median(smooth[run_start: i + 1])
            t_switch = samples[run_start].t
            x = to_x(current)
            if keyframes and t_switch - keyframes[-1][0] < 0.4:
                keyframes[-1] = (keyframes[-1][0], x)
            elif x != keyframes[-1][1]:
                keyframes.append((round(t_switch, 3), x))
            run_start = None
    return CropPlan("crop", crop_w, crop_h, keyframes, face_ratio)
