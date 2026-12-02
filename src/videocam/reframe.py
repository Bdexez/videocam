"""Recadrage 16:9 -> 9:16 qui suit le visage principal.

On échantillonne quelques images par seconde (YuNet, détecteur de visage OpenCV très léger),
puis on produit une trajectoire « caméra fixe par plans » : le cadre ne bouge que lorsque le
visage sort durablement d'une zone morte, et il saute directement à la nouvelle position
(comme un monteur qui recadre), ce qui évite l'effet de tremblement d'un suivi continu.
"""

from __future__ import annotations

import logging
import statistics
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger(__name__)

YUNET_URL = ("https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/"
             "face_detection_yunet_2023mar.onnx")


@dataclass
class Sample:
    t: float               # secondes depuis le début du clip
    cx: float | None       # centre horizontal du visage principal (px source), None si aucun


@dataclass
class CropPlan:
    layout: str            # "crop" | "blur" | "fit"
    crop_w: int
    crop_h: int
    keyframes: list[tuple[float, int]]   # (t, x) : position x du cadre à partir de t
    face_ratio: float


def ensure_face_model(cache_dir: Path) -> Path | None:
    path = cache_dir / "face_detection_yunet_2023mar.onnx"
    if path.exists() and path.stat().st_size > 100_000:
        return path
    try:
        import httpx

        cache_dir.mkdir(parents=True, exist_ok=True)
        with httpx.stream("GET", YUNET_URL, follow_redirects=True, timeout=60) as r:
            r.raise_for_status()
            with path.open("wb") as f:
                for chunk in r.iter_bytes():
                    f.write(chunk)
        return path
    except Exception as exc:  # pas de réseau : on retombera sur le fond flouté
        log.warning("modèle de détection de visage indisponible (%s)", exc)
        path.unlink(missing_ok=True)
        return None


def track_faces(video: Path, start: float, end: float, model: Path | None, sample_fps: float = 3.0) -> list[Sample]:
    import cv2

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"impossible d'ouvrir {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    scale = min(1.0, 640 / max(src_w, 1))
    det_size = (int(src_w * scale), int(src_h * scale))
    detector = None
    if model is not None:
        detector = cv2.FaceDetectorYN.create(str(model), "", det_size, 0.7, 0.3, 50)

    cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000)
    step = max(1, round(fps / sample_fps))
    total = int((end - start) * fps)
    samples: list[Sample] = []
    for i in range(total):
        if not cap.grab():
            break
        if i % step:
            continue
        t = i / fps
        if detector is None:
            samples.append(Sample(t, None))
            continue
        ok, frame = cap.retrieve()
        if not ok:
            break
        small = cv2.resize(frame, det_size) if scale < 1.0 else frame
        _, faces = detector.detect(small)
        if faces is None or len(faces) == 0:
            samples.append(Sample(t, None))
            continue
        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])[:4]
        samples.append(Sample(t, float((x + w / 2) / scale)))
    cap.release()
    return samples


def plan_crop(samples: list[Sample], src_w: int, src_h: int, layout: str = "auto",
              deadzone_ratio: float = 0.12, hold_s: float = 0.6, min_face_ratio: float = 0.5) -> CropPlan:
    crop_h = src_h - src_h % 2
    crop_w = int(round(src_h * 9 / 16)) // 2 * 2
    valid = [s.cx for s in samples if s.cx is not None]
    face_ratio = len(valid) / len(samples) if samples else 0.0

    if src_w <= crop_w:  # source déjà verticale
        return CropPlan("fit", src_w, src_h, [(0.0, 0)], face_ratio)
    if layout == "blur" or (layout == "auto" and face_ratio < min_face_ratio):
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
