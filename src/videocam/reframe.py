"""Recadrage 16:9 -> 9:16 qui suit le visage principal.

On échantillonne quelques images par seconde (YuNet, détecteur de visage OpenCV très léger),
puis on produit une trajectoire « caméra fixe par plans » : le cadre ne bouge que lorsque le
visage sort durablement d'une zone morte, et il saute directement à la nouvelle position
(comme un monteur qui recadre), ce qui évite l'effet de tremblement d'un suivi continu.
"""

from __future__ import annotations

import logging
import re
import statistics
import subprocess
import threading
from dataclasses import dataclass, field
from pathlib import Path

log = logging.getLogger(__name__)

YUNET_URL = ("https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/"
             "face_detection_yunet_2023mar.onnx")
# Fichier stocké en Git LFS : si la redirection de github.com est filtrée, on passe par le miroir LFS direct
YUNET_URLS = (YUNET_URL, "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/"
              "face_detection_yunet/face_detection_yunet_2023mar.onnx")


@dataclass
class Face:
    cx: float              # centre (px source)
    cy: float
    w: float
    h: float
    activity: float = 0.0  # score de mouvement zone bouche/visage (0..1)


@dataclass
class Sample:
    t: float               # secondes depuis le début du clip
    cx: float | None       # centre horizontal du visage principal (px source), None si aucun
    faces: list[Face] = field(default_factory=list)   # visages détectés, du plus grand au plus petit


@dataclass
class CropSegment:
    """Phase homogène au sein d'un plan dynamique (transition crop <-> split dans un même clip)."""

    start: float
    end: float | None      # None = jusqu'à la fin du clip
    layout: str            # "crop" | "split"
    keyframes: list[tuple[float, int]] = field(default_factory=list)
    regions: list[tuple[int, int, int, int]] = field(default_factory=list)


@dataclass
class CropPlan:
    layout: str            # "crop" | "split" | "dynamic" | "blur" | "fit"
    crop_w: int
    crop_h: int
    keyframes: list[tuple[float, int]]   # (t, x) : position x du cadre à partir de t
    face_ratio: float
    regions: list[tuple[int, int, int, int]] = field(default_factory=list)  # split : (x, y, w, h) haut puis bas
    segments: list[CropSegment] = field(default_factory=list)               # dynamic : phases crop / split


_model_lock = threading.Lock()


def ensure_face_model(cache_dir: Path) -> Path | None:
    path = cache_dir / "face_detection_yunet_2023mar.onnx"
    with _model_lock:  # rendus parallèles : un seul téléchargement
        if path.exists() and path.stat().st_size > 100_000:
            return path
        tmp = path.with_suffix(".part")
        import httpx

        cache_dir.mkdir(parents=True, exist_ok=True)
        errors = []
        for url in YUNET_URLS:
            try:
                with httpx.stream("GET", url, follow_redirects=True, timeout=60) as r:
                    r.raise_for_status()
                    with tmp.open("wb") as f:
                        for chunk in r.iter_bytes():
                            f.write(chunk)
                if tmp.stat().st_size > 100_000:
                    tmp.replace(path)
                    return path
                errors.append(f"{url} : fichier tronqué")
            except Exception as exc:
                errors.append(str(exc).splitlines()[0])
            tmp.unlink(missing_ok=True)
        # pas de réseau : on retombera sur le fond flouté
        log.warning("modèle de détection de visage indisponible (%s)", " ; ".join(errors))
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


def _mouth_patch(gray, x: float, y: float, w: float, h: float):
    """Extrait la moitié inférieure du visage (bouche/mâchoire) normalisée en 24x16 pour mesurer la parole."""
    import cv2

    fh, fw = gray.shape[:2]
    x0 = max(0, int(x + 0.15 * w))
    x1 = min(fw, int(x + 0.85 * w))
    y0 = max(0, int(y + 0.52 * h))
    y1 = min(fh, int(y + 0.94 * h))
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None
    return cv2.resize(gray[y0:y1, x0:x1], (24, 16), interpolation=cv2.INTER_AREA)


def track_faces(video: Path, start: float, end: float, model: Path | None, sample_fps: float = 3.0,
                src_size: tuple[int, int] | None = None) -> list[Sample]:
    duration = max(0.0, end - start)
    if model is None:  # pas de détecteur : aucun visage connu -> fond flouté
        return [Sample(i / sample_fps, None) for i in range(int(duration * sample_fps))]
    import cv2
    import numpy as np

    if src_size is None:
        from .render import probe
        src_size = probe(video)
    src_w, src_h = src_size
    det_w = min(640, src_w)
    det_h = max(2, int(round(src_h * det_w / src_w / 2)) * 2)
    sx, sy = src_w / det_w, src_h / det_h
    detector = cv2.FaceDetectorYN.create(str(model), "", (det_w, det_h), 0.7, 0.3, 50)

    samples: list[Sample] = []
    prev_tracks: list[tuple[float, float, float, np.ndarray | None]] = []  # (cx_det, cy_det, size_det, patch)
    for i, frame in enumerate(iter_frames(video, start, duration, sample_fps, det_w, det_h)):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        _, found = detector.detect(frame)
        raw_boxes = list(found) if found is not None else []
        raw_boxes.sort(key=lambda f: float(f[2] * f[3]), reverse=True)
        raw_boxes = raw_boxes[:4]

        faces: list[Face] = []
        cur_tracks: list[tuple[float, float, float, np.ndarray | None]] = []
        for f in raw_boxes:
            fx, fy, fw, fh = float(f[0]), float(f[1]), float(f[2]), float(f[3])
            cx_d, cy_d = fx + fw / 2, fy + fh / 2
            patch = _mouth_patch(gray, fx, fy, fw, fh)
            activity = 0.0
            if patch is not None and prev_tracks:
                best_prev = min(
                    prev_tracks,
                    key=lambda p: (p[0] - cx_d) ** 2 + (p[1] - cy_d) ** 2,
                )
                dist = ((best_prev[0] - cx_d) ** 2 + (best_prev[1] - cy_d) ** 2) ** 0.5
                if dist <= max(fw, fh) * 1.2 and best_prev[3] is not None:
                    diff = np.abs(patch.astype(np.float32) - best_prev[3].astype(np.float32))
                    activity = round(float(np.mean(diff)) / 255.0, 5)
            cur_tracks.append((cx_d, cy_d, max(fw, fh), patch))
            faces.append(Face(cx_d * sx, cy_d * sy, fw * sx, fh * sy, activity=activity))
        prev_tracks = cur_tracks
        samples.append(Sample(i / sample_fps, faces[0].cx if faces else None, faces))
    return samples


SCENE_TIME_RE = re.compile(r"pts_time:([0-9.]+)")


def detect_scene_cuts(video: Path, start: float, duration: float, threshold: float = 0.3,
                      min_gap: float = 0.5) -> list[float]:
    """Changements de plan (score de scène ffmpeg), en secondes depuis le début du clip.

    Analyse en basse résolution : quelques centièmes de seconde par minute de vidéo."""
    cmd = ["ffmpeg", "-hide_banner", "-nostats", "-ss", f"{start:.3f}", "-t", f"{duration:.3f}", "-i", str(video),
           "-an", "-sn", "-vf", f"scale=320:-2,select='gt(scene,{threshold})',metadata=print:file=-",
           "-f", "null", "-"]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    cuts: list[float] = []
    for m in SCENE_TIME_RE.finditer(proc.stdout):
        t = round(float(m.group(1)), 3)
        if 0.2 < t < duration - 0.2 and (not cuts or t - cuts[-1] >= min_gap):
            cuts.append(t)
    return cuts


def reset_activity_at_cuts(samples: list[Sample], cuts: list[float]) -> None:
    """Le mouvement de bouche se mesure entre deux images : de part et d'autre d'un plan, il ne veut rien dire."""
    for cut in cuts:
        first = next((s for s in samples if s.t >= cut), None)
        if first is not None:
            for f in first.faces:
                f.activity = 0.0


def _shots(samples: list[Sample], cuts: list[float] | None) -> list[list[int]]:
    """Indices des échantillons regroupés par plan."""
    groups: list[list[int]] = [[]]
    bounds = sorted(cuts or [])
    k = 0
    for i, s in enumerate(samples):
        while k < len(bounds) and s.t >= bounds[k]:
            if groups[-1]:
                groups.append([])
            k += 1
        groups[-1].append(i)
    return [g for g in groups if g]


def _even(v: float) -> int:
    return int(v) // 2 * 2


def _is_split_pair(faces: list[Face], single_crop_w: int) -> tuple[Face, Face] | None:
    if len(faces) < 2:
        return None
    a, b = sorted(faces[:2], key=lambda f: f.cx)
    similar = min(a.h, b.h) / max(a.h, b.h) >= 0.55
    if similar and b.cx - a.cx >= single_crop_w * 0.9:
        return (a, b)
    return None


SPEAKER_BUCKET_FRAC = 120 / 1920   # largeur d'un « couloir » de visage suivi, en fraction de la largeur source
SPEAKER_NEAR_FRAC = 160 / 1920     # distance max pour considérer que c'est le même visage


def select_active_speaker(samples: list[Sample], min_activity: float = 0.008,
                          switch_margin: float = 1.25, src_w: int | None = None,
                          cuts: list[float] | None = None) -> list[float | None]:
    """Choisit l'intervenant actif à chaque instant (mouvement de bouche avec hystérésis),
    en retombant sur le plus grand visage si aucun mouvement net n'est détecté.

    Les seuils sont des fractions de la largeur source (`src_w`, 1920 par défaut) : le comportement est le
    même en 720p et en 4K. La mémoire est remise à zéro à chaque changement de plan (`cuts`)."""
    width = float(src_w or 1920)
    bucket_px = SPEAKER_BUCKET_FRAC * width
    near_px = SPEAKER_NEAR_FRAC * width
    out: list[float | None] = []
    last_cx: float | None = None
    ema: dict[int, float] = {}  # activité lissée par couloir horizontal
    pending_cuts = sorted(cuts or [])

    def _bucket(cx: float) -> int:
        return int(round(cx / bucket_px))

    for s in samples:
        while pending_cuts and s.t >= pending_cuts[0]:
            pending_cuts.pop(0)
            last_cx, ema = None, {}
        if not s.faces:
            out.append(s.cx)
            continue
        if len(s.faces) == 1:
            last_cx = s.faces[0].cx
            b = _bucket(last_cx)
            ema[b] = 0.5 * s.faces[0].activity + 0.5 * ema.get(b, 0.0)
            out.append(last_cx)
            continue

        scores: list[tuple[Face, float]] = []
        for face in s.faces:
            b = _bucket(face.cx)
            smoothed = 0.6 * face.activity + 0.4 * ema.get(b, 0.0)
            ema[b] = smoothed
            scores.append((face, smoothed))

        best_face, best_score = max(scores, key=lambda x: x[1])
        previous_cx = last_cx
        if best_score < min_activity:
            # Pas d'activité vocale claire : on garde l'interlocuteur précédent s'il est toujours visible
            if previous_cx is not None:
                nearest = min(s.faces, key=lambda f: abs(f.cx - previous_cx))
                chosen = nearest if abs(nearest.cx - previous_cx) < max(nearest.w * 1.5, near_px) else s.faces[0]
            else:
                chosen = s.faces[0]
        else:
            chosen = best_face
            if previous_cx is not None:
                prev_pair = min(scores, key=lambda x: abs(x[0].cx - previous_cx))
                if (abs(prev_pair[0].cx - previous_cx) < max(prev_pair[0].w * 1.5, near_px)
                        and prev_pair[1] >= min_activity
                        and best_score < prev_pair[1] * switch_margin):
                    chosen = prev_pair[0]
        last_cx = chosen.cx
        out.append(chosen.cx)
    return out


def plan_split(samples: list[Sample], src_w: int, src_h: int, single_crop_w: int,
               min_ratio: float = 0.5) -> list[tuple[int, int, int, int]] | None:
    """Deux intervenants côte à côte, trop éloignés pour tenir dans un seul cadre 9:16 ?
    Renvoie alors deux régions 9:8 (haut = personne de gauche, bas = personne de droite)."""
    pairs = []
    for s in samples:
        pair = _is_split_pair(s.faces, single_crop_w)
        if pair is not None:
            pairs.append(pair)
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


def _shot_keyframes(samples: list[Sample], targets: list[float | None], src_w: int, crop_w: int,
                    deadzone_ratio: float, hold_s: float, shot_start: float,
                    initial: float | None) -> tuple[list[tuple[float, int]], float | None]:
    """Trajectoire d'un plan : position au début du plan, puis sauts quand le visage sort durablement de
    la zone morte. Temps absolus (depuis le début du clip). Renvoie aussi la position finale (cx)."""
    def to_x(cx: float) -> int:
        x = int(round(cx - crop_w / 2))
        return max(0, min(src_w - crop_w, x)) // 2 * 2

    valid = [cx for cx in targets if cx is not None]
    if not valid:  # plan sans visage (plan de coupe) : le cadre ne bouge pas
        return ([(shot_start, to_x(initial))] if initial is not None else []), initial
    filled: list[float] = []
    last = valid[0]
    for cx in targets:
        last = cx if cx is not None else last
        filled.append(last)
    smooth = [statistics.median(filled[max(0, i - 2): i + 3]) for i in range(len(filled))]  # médiane intra-plan

    deadzone = crop_w * deadzone_ratio
    big_jump = crop_w * 0.5
    current = smooth[0]
    keyframes = [(shot_start, to_x(current))]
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
            t_switch = max(shot_start, samples[run_start].t)
            x = to_x(current)
            if keyframes and t_switch - keyframes[-1][0] < 0.4:
                keyframes[-1] = (keyframes[-1][0], x)
            elif x != keyframes[-1][1]:
                keyframes.append((t_switch, x))
            run_start = None
    return keyframes, current


def _build_crop_keyframes(samples: list[Sample], targets: list[float | None], src_w: int, crop_w: int,
                          deadzone_ratio: float = 0.12, hold_s: float = 0.6,
                          t_origin: float = 0.0, cuts: list[float] | None = None) -> list[tuple[float, int]]:
    """Keyframes (t relatif à `t_origin`, x) : à chaque changement de plan, keyframe forcé à la nouvelle
    position et suivi réinitialisé (pas de zone morte ni de délai, la médiane ne traverse pas la coupe)."""
    center = (src_w - crop_w) // 2 // 2 * 2
    if not any(cx is not None for cx in targets):
        return [(0.0, center)]
    raw: list[tuple[float, int]] = []
    position: float | None = None
    for n, idx in enumerate(_shots(samples, cuts)):
        start = t_origin if n == 0 else samples[idx[0]].t
        if n > 0 and cuts:  # le plan commence à la coupe, pas au premier échantillon qui la suit
            start = max((c for c in cuts if c <= samples[idx[0]].t), default=start)
        kf, position = _shot_keyframes([samples[i] for i in idx], [targets[i] for i in idx], src_w, crop_w,
                                       deadzone_ratio, hold_s, start, position)
        raw.extend(kf)
    if not raw:
        return [(0.0, center)]
    out: list[tuple[float, int]] = []
    for t, x in raw:
        rel = round(max(0.0, t - t_origin), 3)
        if out and rel - out[-1][0] < 1e-6:
            out[-1] = (out[-1][0], x)
        elif not out or x != out[-1][1]:
            out.append((rel, x))
    if out[0][0] > 0:  # plans sans visage au début : on démarre sur la première position connue
        out[0] = (0.0, out[0][1])
    return out


def _snap_to_cut(t: float, cuts: list[float] | None, tolerance: float = 0.7) -> float:
    """Une bascule crop <-> split tombe sur le changement de plan voisin s'il y en a un."""
    near = [c for c in (cuts or []) if abs(c - t) <= tolerance]
    return round(min(near, key=lambda c: abs(c - t)), 3) if near else t


def _plan_dynamic_segments(samples: list[Sample], targets: list[float | None], src_w: int, src_h: int,
                           crop_w: int, deadzone_ratio: float, hold_s: float,
                           min_segment_s: float = 2.0, cuts: list[float] | None = None) -> list[CropSegment] | None:
    """Détecte les transitions stables entre plans 1 personne (crop) et 2 personnes (split)."""
    if len(samples) < 4:
        return None
    dt = max(0.05, samples[1].t - samples[0].t) if len(samples) > 1 else 1 / 3.0
    modes = ["split" if _is_split_pair(s.faces, crop_w) is not None else "crop" for s in samples]

    # Découpe en runs contigus [start_idx, end_idx)
    runs: list[list] = []
    for i, m in enumerate(modes):
        if not runs or runs[-1][0] != m:
            runs.append([m, i, i + 1])
        else:
            runs[-1][2] = i + 1

    # Absorbe les micro-segments (< min_segment_s) dans le voisin
    changed = True
    while changed and len(runs) > 1:
        changed = False
        for idx, (m, a, b) in enumerate(runs):
            dur = (samples[b - 1].t - samples[a].t) + dt
            if dur < min_segment_s:
                if idx > 0:
                    runs[idx - 1][2] = b
                else:
                    runs[1][1] = a
                runs.pop(idx)
                # Fusionne si les deux voisins autour ont maintenant le même mode
                if 0 < idx < len(runs) and runs[idx - 1][0] == runs[idx][0]:
                    runs[idx - 1][2] = runs[idx][2]
                    runs.pop(idx)
                changed = True
                break

    if len(runs) < 2 or len({r[0] for r in runs}) < 2:
        return None

    segments: list[CropSegment] = []
    for idx, (mode, a, b) in enumerate(runs):
        seg_samples = samples[a:b]
        seg_targets = targets[a:b]
        t_start = 0.0 if idx == 0 else _snap_to_cut(round(samples[a].t, 3), cuts)
        t_end = None if idx == len(runs) - 1 else _snap_to_cut(round(samples[b].t, 3), cuts)
        if mode == "split":
            regions = plan_split(seg_samples, src_w, src_h, crop_w, min_ratio=0.4)
            if regions:
                segments.append(CropSegment(start=t_start, end=t_end, layout="split", regions=regions))
                continue
        kf = _build_crop_keyframes(seg_samples, seg_targets, src_w, crop_w,
                                   deadzone_ratio=deadzone_ratio, hold_s=hold_s, t_origin=t_start,
                                   cuts=[c for c in (cuts or []) if c > t_start])
        segments.append(CropSegment(start=t_start, end=t_end, layout="crop", keyframes=kf))

    # Fusionne d'éventuels segments adjacents retombés tous les deux sur "crop"
    merged: list[CropSegment] = []
    for seg in segments:
        if merged and merged[-1].layout == seg.layout == "crop":
            prev = merged[-1]
            offset = seg.start - prev.start
            extra_kf = [(round(t + offset, 3), x) for t, x in seg.keyframes if t > 0 or x != prev.keyframes[-1][1]]
            prev.keyframes.extend(extra_kf)
            prev.end = seg.end
        else:
            merged.append(seg)

    if len(merged) < 2 or len({s.layout for s in merged}) < 2:
        return None
    return merged


def plan_crop(samples: list[Sample], src_w: int, src_h: int, layout: str = "auto",
              deadzone_ratio: float = 0.12, hold_s: float = 0.6, min_face_ratio: float = 0.5,
              allow_split: bool = True, allow_dynamic: bool = True, cuts: list[float] | None = None,
              speaker_targets: list[float | None] | None = None) -> CropPlan:
    """`cuts` : changements de plan (s depuis le début du clip). `speaker_targets` : position de
    l'intervenant actif imposée par la diarisation (None là où elle ne sait pas)."""
    crop_h = src_h - src_h % 2
    crop_w = int(round(src_h * 9 / 16)) // 2 * 2
    targets = select_active_speaker(samples, src_w=src_w, cuts=cuts)
    if speaker_targets is not None:
        targets = [d if d is not None else t for d, t in zip(speaker_targets, targets)]
    valid = [cx for cx in targets if cx is not None]
    face_ratio = len(valid) / len(samples) if samples else 0.0

    if src_w <= crop_w:  # source déjà verticale
        return CropPlan("fit", src_w, src_h, [(0.0, 0)], face_ratio)
    if layout == "auto" and allow_split and allow_dynamic and face_ratio >= min_face_ratio:
        dyn = _plan_dynamic_segments(samples, targets, src_w, src_h, crop_w, deadzone_ratio, hold_s, cuts=cuts)
        if dyn:
            return CropPlan("dynamic", crop_w, crop_h, [(0.0, 0)], face_ratio, segments=dyn)
    if layout == "split" or (layout == "auto" and allow_split):
        regions = plan_split(samples, src_w, src_h, crop_w)
        if regions:
            return CropPlan("split", crop_w, crop_h, [(0.0, 0)], face_ratio, regions)
    if layout == "blur" or (layout in ("auto", "split") and face_ratio < min_face_ratio):
        return CropPlan("blur", crop_w, crop_h, [(0.0, 0)], face_ratio)

    keyframes = _build_crop_keyframes(samples, targets, src_w, crop_w, deadzone_ratio=deadzone_ratio, hold_s=hold_s,
                                      cuts=cuts)
    return CropPlan("crop", crop_w, crop_h, keyframes, face_ratio)
