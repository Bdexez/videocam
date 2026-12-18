"""Lot A (A1–A5) : point calme, plans, réaction, micro-fondus et garde-fous des jump-cuts."""

import shutil

import numpy as np
import pytest

from videocam.config import RenderConfig
from videocam.cutpoints import Envelope, envelope_from_samples, guard_jump_cuts, quietest, reaction_end, refine_bounds
from videocam.models import Clip, Word

needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg absent")


def env_from(levels: list[tuple[float, float, float]], total: float, start: float = 0.0) -> Envelope:
    """Enveloppe synthétique : [(début, fin, dB)], -60 dB ailleurs."""
    db = np.full(int(round(total / 0.01)), -60.0)
    for a, b, v in levels:
        db[int(round((a - start) / 0.01)): int(round((b - start) / 0.01))] = v
    return Envelope(start, db)


WORDS = [Word(1.0, 1.4, "Avant."), Word(2.0, 2.4, "Bonjour"), Word(2.5, 3.0, "tout"), Word(3.1, 3.6, "le"),
         Word(3.7, 4.2, "monde."), Word(6.0, 6.4, "Suite.")]


def test_envelope_from_samples():
    sr = 16000
    x = np.concatenate([np.zeros(sr // 10), 0.5 * np.ones(sr // 10)]).astype(np.float32)
    env = envelope_from_samples(x, sr)
    assert len(env.db) == 20 and env.db[0] < -100 and abs(env.db[-1] - 20 * np.log10(0.5)) < 0.1


def test_quietest_stays_in_bounds():
    env = env_from([(0.0, 1.90, -20), (1.90, 1.92, -55), (1.92, 3.0, -20)], 3.0)
    assert 1.90 <= quietest(env, 1.98, 0.15, 1.4, 2.1) <= 1.91
    assert quietest(env, 1.92, 0.15, 1.95, 1.97) == 1.95        # borne basse respectée


def test_refine_bounds_pre_post_roll_and_quiet_point():
    # rien d'actif : comportement de pré/post-roll pur
    b = refine_bounds(1.9, 4.5, WORDS, pre_roll_s=0.08, post_roll_s=0.25)
    assert (b.start, b.end) == (1.92, 4.45)
    # point calme : un souffle à 1,88-1,96, du bruit ailleurs ; jamais dans un mot
    env = env_from([(1.4, 2.0, -30), (1.88, 1.96, -58), (2.0, 4.2, -18), (4.2, 6.0, -35), (4.5, 4.55, -59)], 7.0)
    b = refine_bounds(1.9, 4.5, WORDS, env=env, quiet_window_s=0.15)
    assert 1.88 <= b.start <= 1.96 and b.start <= 2.0 - 0.03
    assert 4.5 <= b.end <= 4.55 and b.end > 4.2


def test_refine_bounds_leaves_far_boundaries_alone():
    # fin 1,8 s après le dernier mot (plan muet, musique) : on ne raccourcit pas le clip
    b = refine_bounds(1.9, 6.0 - 0.05, WORDS[:5], pre_roll_s=0.08, post_roll_s=0.25)
    assert b.start == 1.92 and b.end == 5.95
    # début dans un mot : recalé avant ce mot
    assert refine_bounds(2.2, 4.5, WORDS).start == 1.92


def test_refine_bounds_never_cuts_inside_a_word():
    b = refine_bounds(1.9, 4.5, WORDS, pre_roll_s=0.9, post_roll_s=3.0)
    assert b.start >= 1.4 and b.end <= 6.0 - 0.02                 # ni mot précédent, ni mot suivant


def test_scene_cut_snap_or_hold():
    b = refine_bounds(1.9, 4.5, WORDS, scene_cuts=[1.75], scene_snap_s=0.4)
    assert b.start == 1.75 and b.head_hold == 0                  # plan juste avant : la coupe recule dessus
    b = refine_bounds(1.9, 4.5, WORDS, scene_cuts=[2.2], scene_snap_s=0.4)
    assert b.start == 1.92 and b.head_hold == pytest.approx(0.28)  # mot à cheval : image figée 0,28 s
    b = refine_bounds(1.9, 4.5, WORDS, scene_cuts=[4.3], scene_snap_s=0.4)
    assert b.end == 4.3 and b.tail_hold == 0
    b = refine_bounds(1.9, 4.5, WORDS, scene_cuts=[4.1], scene_snap_s=0.4)
    assert b.end == 4.45 and b.tail_hold == pytest.approx(0.35)   # plan pendant « monde » : fin figée
    assert refine_bounds(1.9, 4.5, WORDS, scene_cuts=[3.0], scene_snap_s=0.4).head_hold == 0


def test_reaction_is_kept_until_silence_or_next_word():
    # parole -20 dB, rires -25 dB de 4,2 à 5,3 s puis silence
    env = env_from([(2.0, 4.2, -20), (4.2, 5.3, -25)], 7.0)
    assert reaction_end(env, 4.2, 5.98, 3.0, speech_db=-20) == 5.3
    b = refine_bounds(1.9, 4.5, WORDS, env=env, reaction_max_s=3.0, post_roll_s=0.1)
    assert b.end == pytest.approx(5.4) and any("réaction" in n for n in b.notes)
    long_laugh = env_from([(2.0, 4.2, -20), (4.2, 6.5, -25)], 7.0)
    assert refine_bounds(1.9, 4.5, WORDS, env=long_laugh, reaction_max_s=3.0).end <= 6.0 - 0.02  # mot suivant
    quiet = env_from([(2.0, 4.2, -20)], 7.0)
    assert reaction_end(quiet, 4.2, 5.98, 3.0, speech_db=-20) == 4.2


def test_guard_jump_cuts():
    kept = [(0.0, 1.0), (1.5, 1.7), (2.5, 5.0), (5.5, 10.0)]          # un morceau de 0,2 s
    out = guard_jump_cuts(kept, 10.0, min_keep_s=0.3)
    assert all(b - a >= 0.3 for a, b in out) and len(out) == 3
    assert guard_jump_cuts(kept, 10.0, min_keep_s=0.0, protect_until=3.0) == [(0.0, 5.0), (5.5, 10.0)]
    capped = guard_jump_cuts([(0.0, 1.0), (3.0, 4.0), (4.5, 10.0)], 10.0, max_cut_ratio=0.2)
    assert capped == [(0.0, 1.0), (3.0, 10.0)]                       # 2,5 s > 2 s : la plus petite coupe saute
    assert guard_jump_cuts([(0.0, 10.0)], 10.0) == [(0.0, 10.0)]


def _tone_clip(tmp_path):
    from videocam.bench import _make_tone_with_silences, _spaced_words

    src = tmp_path / "tone.mp4"
    _make_tone_with_silences(src)
    return src, _spaced_words()


@needs_ffmpeg
def test_fades_remove_clicks_on_a_cut_pure_tone(tmp_path, monkeypatch):
    from videocam import render
    from videocam.quality import sample_jumps

    src, words = _tone_clip(tmp_path)
    monkeypatch.setattr(render, "ensure_face_model", lambda d: None)
    clip = Clip(0.13, 9.37, "t", "", "", [], 90, "")   # bords en plein son
    base = RenderConfig(layout="blur", encoder="x264", trim_silences=True, subtitles={"enabled": False},
                        audio_fade_ms=0, jump_cut_fade_ms=0, cut_refine=False)   # comportement d'avant
    render.render_clip(src, clip, words, tmp_path / "raw.mp4", base, tmp_path / "w", tmp_path / "m")
    raw = sample_jumps(tmp_path / "raw.mp4", tone_hz=440)
    faded = base.model_copy(update={"audio_fade_ms": 20, "jump_cut_fade_ms": 15})
    render.render_clip(src, clip, words, tmp_path / "fade.mp4", faded, tmp_path / "w", tmp_path / "m")
    smooth = sample_jumps(tmp_path / "fade.mp4", tone_hz=440)
    assert raw["click_ratio"] > 5 and smooth["click_ratio"] < 1.6     # proche de l'écart naturel du sinus


@needs_ffmpeg
def test_render_snaps_or_holds_on_scene_cut(tmp_path, monkeypatch):
    from videocam import render
    from videocam.bench import _make_fake_cut
    from videocam.quality import edge_cuts, probe_output

    src = tmp_path / "cut.mp4"
    _make_fake_cut(src)                                               # plan B à partir de 4,0 s
    monkeypatch.setattr(render, "ensure_face_model", lambda d: None)
    words = [Word(3.95, 4.3, "mot"), Word(4.4, 4.8, "suivant."), Word(5.0, 8.5, "fin.")]
    clip = Clip(3.75, 9.0, "t", "", "", [], 90, "")
    cfg = RenderConfig(layout="blur", encoder="x264", cut_refine=True, subtitles={"enabled": False})
    render.render_clip(src, clip, words, tmp_path / "o.mp4", cfg, tmp_path / "w", tmp_path / "m")
    info = probe_output(tmp_path / "o.mp4")
    assert edge_cuts(tmp_path / "o.mp4", info["duration"]) == 0       # plus d'image du plan A au début
    assert abs(info["duration"] - (8.75 - 3.87)) < 0.15               # audio gardé dès le mot à cheval
    plain = cfg.model_copy(update={"cut_refine": False})
    render.render_clip(src, clip, words, tmp_path / "p.mp4", plain, tmp_path / "w", tmp_path / "m")
    assert edge_cuts(tmp_path / "p.mp4", probe_output(tmp_path / "p.mp4")["duration"]) == 1
