"""Indicateurs audio compacts par ligne de transcription envoyée au LLM (highlights.audio_cues).

Une passe ffmpeg en flux sur l'audio de transcription (8 kHz mono, quelques Mo de mémoire même pour une
vidéo de plusieurs heures), puis, pour chaque phrase, seulement ce qui sort de l'ordinaire :
- `loud +N dB` : pic de volume au-dessus du pic habituel des phrases de la vidéo ;
- `fast xN` / `slow xN` : débit de parole (mots par seconde) par rapport au débit habituel ;
- `reaction N s` : son fort sans parole juste après la phrase (rires, applaudissements probables).
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np

from .cutpoints import Envelope

CUE_HOP_S = 0.05


def audio_envelope(audio: Path, hop: float = CUE_HOP_S, sample_rate: int = 8000) -> Envelope:
    """RMS (dBFS) par fenêtres de `hop` secondes de tout le fichier, lu en flux."""
    n = int(round(sample_rate * hop))
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(audio), "-vn", "-ac", "1",
           "-ar", str(sample_rate), "-f", "s16le", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    assert proc.stdout is not None
    out: list[np.ndarray] = []
    rest = np.zeros(0, dtype=np.float32)
    chunk_bytes = n * 2 * 1200  # une minute à la fois
    while True:
        buf = proc.stdout.read(chunk_bytes)
        if not buf:
            break
        x = np.concatenate([rest, np.frombuffer(buf[: len(buf) // 2 * 2], dtype=np.int16).astype(np.float32) / 32768])
        frames = len(x) // n
        if frames:
            block = x[: frames * n].reshape(frames, n)
            out.append(20 * np.log10(np.maximum(np.sqrt(np.mean(block * block, axis=1)), 1e-6)))
        rest = x[frames * n:]
    proc.wait()
    db = np.concatenate(out) if out else np.full(1, -120.0)
    return Envelope(0.0, db, hop)


def line_cues(lines: list[tuple[float, float, str]], env: Envelope, loud_db: float = 6.0, fast_ratio: float = 1.35,
              reaction_min_s: float = 0.4) -> dict[tuple[float, float], str]:
    """{(début, fin) arrondis à 0,1 s : "{loud +7dB, fast x1.4, reaction 1.2s}"} pour les lignes notables."""
    if not lines:
        return {}

    def window(a: float, b: float) -> np.ndarray:
        i, j = max(0, env.index(a)), min(len(env.db), env.index(b) + 1)
        return env.db[i:j]

    peaks = [float(np.percentile(w, 95)) if len(w) else -120.0 for w in (window(a, b) for a, b, _ in lines)]
    levels = [float(np.median(w)) if len(w) else -120.0 for w in (window(a, b) for a, b, _ in lines)]
    rates = [len(t.split()) / (b - a) for a, b, t in lines if b - a >= 1.0]
    ref_peak = float(np.median(peaks))
    ref_level = float(np.median(levels))
    ref_rate = float(np.median(rates)) if rates else 0.0
    out: dict[tuple[float, float], str] = {}
    for k, (a, b, text) in enumerate(lines):
        cues = []
        if peaks[k] - ref_peak >= loud_db:
            cues.append(f"loud +{peaks[k] - ref_peak:.0f}dB")
        if ref_rate > 0 and b - a >= 1.0:
            ratio = len(text.split()) / (b - a) / ref_rate
            if ratio >= fast_ratio:
                cues.append(f"fast x{ratio:.1f}")
            elif ratio <= 1 / fast_ratio:
                cues.append(f"slow x{ratio:.1f}")
        nxt = lines[k + 1][0] if k + 1 < len(lines) else b + 4.0
        if nxt - b >= reaction_min_s:
            gap = window(b + 0.1, nxt - 0.05)
            loud = float(np.sum(gap >= ref_level - 6.0)) * env.hop
            if loud >= reaction_min_s:
                cues.append(f"reaction {loud:.1f}s")
        if cues:
            out[(round(a, 1), round(b, 1))] = "{" + ", ".join(cues) + "}"
    return out
