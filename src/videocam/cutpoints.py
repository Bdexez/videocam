"""Placement précis des coupes d'un clip (Lot A) : énergie audio, changements de plan, réaction, jump-cuts.

- A1 : pré-roll / post-roll, puis coupe au point le plus calme (RMS par fenêtres de 10 ms) à ±`window`
  autour de la frontière du mot, sans jamais entrer dans un mot ;
- A2 : un changement de plan à moins de `scene_snap_s` du bord devient la coupe. Si caler l'audio dessus
  tronquerait un mot, on garde l'audio et on fige la première (ou dernière) image du bon plan : plus aucune
  image de l'autre plan au bord ;
- A3 : après le dernier mot, la fin suit le son fort sans parole (rires, applaudissements) jusqu'à
  `reaction_max_s`, et s'arrête au mot suivant ou au silence ;
- A5 : garde-fous des jump-cuts (morceau gardé minimal, plafond de durée coupée, rien pendant l'accroche).
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .models import Word

HOP_S = 0.01            # fenêtres RMS de 10 ms
MIN_WORD_GAP_S = 0.03   # une coupe reste au moins à 30 ms d'un mot


@dataclass
class Envelope:
    """Énergie RMS (dBFS) par fenêtres de 10 ms, à partir de `start` (s, timeline de la vidéo)."""

    start: float
    db: np.ndarray
    hop: float = HOP_S

    def index(self, t: float) -> int:
        return int(round((t - self.start) / self.hop))

    def time(self, i: int) -> float:
        return self.start + i * self.hop

    def level(self, a: float, b: float) -> float:
        i, j = max(0, self.index(a)), min(len(self.db), self.index(b))
        return float(np.median(self.db[i:j])) if j > i else -120.0


def rms_envelope(video: Path, start: float, duration: float, hop: float = HOP_S, sample_rate: int = 16000) -> Envelope:
    """Une passe ffmpeg (mono 16 kHz) puis RMS par fenêtres de `hop` secondes."""
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-ss", f"{max(0.0, start):.3f}", "-t", f"{duration:.3f}",
           "-i", str(video), "-vn", "-ac", "1", "-ar", str(sample_rate), "-f", "f32le", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    return envelope_from_samples(np.frombuffer(raw, dtype=np.float32), sample_rate, max(0.0, start), hop)


def envelope_from_samples(x: np.ndarray, sample_rate: int, start: float = 0.0, hop: float = HOP_S) -> Envelope:
    n = int(round(sample_rate * hop))
    frames = len(x) // n
    if frames == 0:
        return Envelope(start, np.full(1, -120.0), hop)
    rms = np.sqrt(np.mean(np.square(x[: frames * n].reshape(frames, n), dtype=np.float64), axis=1))
    return Envelope(start, 20 * np.log10(np.maximum(rms, 1e-6)), hop)


def quietest(env: Envelope, target: float, window: float, lo: float, hi: float) -> float:
    """Instant le plus calme dans [target - window, target + window] ∩ [lo, hi] (sinon `target` borné)."""
    a, b = max(lo, target - window), min(hi, target + window)
    if b <= a:
        return min(max(target, lo), hi)
    i, j = max(0, env.index(a)), min(len(env.db) - 1, env.index(b))
    if j <= i:
        return min(max(target, lo), hi)
    seg = env.db[i: j + 1]
    best = np.flatnonzero(seg <= seg.min() + 0.5)  # à 0,5 dB près, le plus proche de la cible
    k = min(best, key=lambda m: abs(env.time(i + int(m)) - target))
    return round(min(max(env.time(i + int(k)), lo), hi), 3)


def reaction_end(env: Envelope, after: float, limit: float, max_s: float, speech_db: float,
                 threshold_db: float = -15.0, quiet_s: float = 0.15) -> float:
    """Fin d'une réaction (son fort sans parole) qui suit `after` : on avance tant que l'énergie dépasse
    `speech_db + threshold_db`, jusqu'à `quiet_s` de calme, au plus `max_s`, jamais au-delà de `limit`."""
    if max_s <= 0:
        return after
    loud = speech_db + threshold_db
    stop = min(limit, after + max_s)
    i, j = max(0, env.index(after)), min(len(env.db), env.index(stop))
    last_loud = None
    quiet_run = 0
    need = max(1, int(round(quiet_s / env.hop)))
    for k in range(i, j):
        if env.db[k] >= loud:
            last_loud, quiet_run = k, 0
        else:
            quiet_run += 1
            if quiet_run >= need and last_loud is not None:
                break
            if quiet_run >= need and last_loud is None:
                return after  # silence tout de suite : pas de réaction
    return round(env.time(last_loud + 1), 3) if last_loud is not None else after


@dataclass
class Bounds:
    start: float
    end: float
    head_hold: float = 0.0   # s du début du clip où l'on fige la première image du bon plan
    tail_hold: float = 0.0   # s de la fin du clip où l'on fige la dernière image du bon plan
    notes: tuple[str, ...] = ()


def _word_at(words: list[Word], t: float) -> Word | None:
    return next((w for w in words if w.start < t < w.end), None)


def refine_bounds(start: float, end: float, words: list[Word], *, env: Envelope | None = None,
                  scene_cuts: list[float] | None = None, pre_roll_s: float = 0.08, post_roll_s: float = 0.25,
                  quiet_window_s: float = 0.0, scene_snap_s: float = 0.0, reaction_max_s: float = 0.0,
                  reaction_threshold_db: float = -15.0, min_duration: float = 1.0,
                  word_reach_s: float = 0.5) -> Bounds:
    """Bornes affinées d'un clip (temps de la vidéo). Ne coupe jamais dans un mot.

    Une borne n'est recalée sur un mot (pré/post-roll, point calme, réaction) que si elle en est à moins de
    `word_reach_s` ou tombe dedans : une fin sans paroles (musique, plan muet) reste où le montage l'a mise."""
    inside = [w for w in words if w.end > start and w.start < end]
    notes: list[str] = []
    if not inside:
        return Bounds(start, end)
    first, last = inside[0], inside[-1]
    prev = next((w for w in reversed(words) if w.end <= first.start - 1e-6), None)
    nxt = next((w for w in words if w.start >= last.end + 1e-6), None)
    lo_s = prev.end if prev else 0.0                       # le début ne reprend pas la fin du mot précédent
    hi_s = first.start - MIN_WORD_GAP_S
    hi_e = nxt.start - 0.02 if nxt else last.end + max(post_roll_s, reaction_max_s) + 1.0
    lo_e = last.end + MIN_WORD_GAP_S

    lo_s = max(lo_s, 0.0)
    snap_s = first.start - start <= word_reach_s + pre_roll_s     # début proche du premier mot (ou dedans)
    snap_e = end - last.end <= word_reach_s + post_roll_s         # fin proche du dernier mot (ou dedans)
    s, e = start, end
    tail_from = last.end
    if snap_s:
        s = min(max(first.start - pre_roll_s, lo_s), hi_s)
        if env is not None and quiet_window_s > 0:
            s = quietest(env, s, quiet_window_s, lo_s, hi_s)
    if snap_e:
        if env is not None and reaction_max_s > 0:
            speech = env.level(first.start, last.end)
            r_end = reaction_end(env, last.end, hi_e, reaction_max_s, speech, reaction_threshold_db)
            if r_end > last.end + 0.05:
                notes.append(f"réaction +{r_end - last.end:.2f}s")
                tail_from = r_end
        e = min(max(tail_from + post_roll_s, lo_e), hi_e)
        if env is not None and quiet_window_s > 0:
            e = quietest(env, e, quiet_window_s, max(lo_e, tail_from), hi_e)
    if not snap_s and not snap_e and not scene_cuts:
        return Bounds(start, end)

    head_hold = tail_hold = 0.0
    for c in sorted(scene_cuts or []):
        if scene_snap_s <= 0:
            break
        if abs(c - s) <= scene_snap_s:
            if (lo_s <= c <= hi_s or not snap_s) and _word_at(words, c) is None and c < e - min_duration:
                s = c                                      # la coupe audio et vidéo tombe sur le plan
                notes.append("début sur le plan")
            elif c > s:
                head_hold = round(c - s, 3)                # mot à cheval : on fige le bon plan
                notes.append("début figé sur le plan")
        if abs(c - e) <= scene_snap_s:
            if (max(lo_e, tail_from) <= c <= hi_e or not snap_e) and _word_at(words, c) is None \
                    and c > s + min_duration:
                e = c
                notes.append("fin sur le plan")
            elif c < e:
                tail_hold = round(e - c, 3)
                notes.append("fin figée sur le plan")
    if e - s < min_duration:
        return Bounds(start, end)
    return Bounds(round(s, 3), round(e, 3), head_hold, tail_hold, tuple(notes))


def guard_jump_cuts(kept: list[tuple[float, float]], duration: float, *, min_keep_s: float = 0.3,
                    max_cut_ratio: float = 1.0, protect_until: float = 0.0) -> list[tuple[float, float]]:
    """Garde-fous des jump-cuts (temps relatifs au clip) : aucune coupe avant `protect_until` (accroche),
    aucun morceau gardé plus court que `min_keep_s`, au plus `max_cut_ratio` de la durée retirée."""
    if len(kept) <= 1:
        return kept
    cuts = [(kept[i][1], kept[i + 1][0]) for i in range(len(kept) - 1)]
    cuts = [c for c in cuts if c[0] >= protect_until]

    def rebuild(cs: list[tuple[float, float]]) -> list[tuple[float, float]]:
        out, cursor = [], 0.0
        for a, b in cs:
            out.append((round(cursor, 3), round(a, 3)))
            cursor = b
        out.append((round(cursor, 3), round(duration, 3)))
        return out

    changed = True
    while changed and cuts:
        changed = False
        pieces = rebuild(cuts)
        for i, (a, b) in enumerate(pieces):
            if b - a < min_keep_s:
                # on retire la plus petite des coupes voisines : le morceau se recolle à son voisin
                around = [k for k in (i - 1, i) if 0 <= k < len(cuts)]
                drop = min(around, key=lambda k: cuts[k][1] - cuts[k][0])
                cuts.pop(drop)
                changed = True
                break
    while cuts and sum(b - a for a, b in cuts) > max_cut_ratio * duration:
        cuts.pop(min(range(len(cuts)), key=lambda k: cuts[k][1] - cuts[k][0]))
    return rebuild(cuts) if cuts else [(0.0, duration)]
