"""Choix de l'image de couverture d'un clip rendu : nette, bien exposée, de préférence avec un visage."""

from __future__ import annotations

import logging
from pathlib import Path

log = logging.getLogger(__name__)


def frame_score(frame, faces: int = 0, face_area: float = 0.0) -> float:
    """Netteté (variance du laplacien) × exposition correcte × bonus visage."""
    import cv2

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    sharp = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    bright = float(gray.mean())
    exposure = 1.0 if 50 <= bright <= 210 else 0.4
    face_bonus = 1.0 + 8.0 * min(face_area, 0.25) if faces else 1.0   # jusqu'à ×3 pour un visage en gros plan
    return sharp * exposure * face_bonus


def choose_cover_ms(video: Path, duration: float, models_dir: Path | None = None, window_s: float = 12.0,
                    fps: float = 2.0) -> int:
    """Instant (ms) de la meilleure image dans les premières secondes du clip, là où l'accroche est affichée.
    Renvoie 1000 si l'analyse échoue (couverture par défaut des plateformes)."""
    try:
        import cv2

        from .reframe import ensure_face_model, iter_frames

        width, height = 270, 480
        detector = None
        model = ensure_face_model(models_dir) if models_dir else None
        if model is not None:
            detector = cv2.FaceDetectorYN.create(str(model), "", (width, height), 0.7)
        start = min(0.3, duration / 4)
        span = max(0.5, min(window_s, duration - start - 0.2))
        best_t, best = 1.0, -1.0
        for i, frame in enumerate(iter_frames(video, start, span, fps, width, height)):
            faces, area = 0, 0.0
            if detector is not None:
                _, found = detector.detect(frame)
                if found is not None and len(found):
                    faces = len(found)
                    area = max(float(f[2] * f[3]) for f in found) / (width * height)
            score = frame_score(frame, faces, area)
            if score > best:
                best, best_t = score, start + i / fps
        return int(round(best_t * 1000))
    except Exception as exc:
        log.warning("choix de la couverture impossible pour %s (%s) : 1 s par défaut", video.name, exc)
        return 1000
