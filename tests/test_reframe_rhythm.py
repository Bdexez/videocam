"""Lot 5 : changements de plan, seuils relatifs, jump-cuts sur les mots, diarisation (données synthétiques)."""

import shutil
import subprocess
from pathlib import Path

import pytest

from videocam.config import RenderConfig
from videocam.models import Clip, Word
from videocam.reframe import (
    Face,
    Sample,
    _build_crop_keyframes,
    detect_scene_cuts,
    plan_crop,
    reset_activity_at_cuts,
    select_active_speaker,
)
from videocam.render import plan_word_cuts

needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg absent")


@pytest.fixture(scope="module")
def three_shots(tmp_path_factory) -> Path:
    """6 s : mire 2 s, bleu 2 s, barres 2 s (coupes franches à 2 s et 4 s), avec un bip."""
    path = tmp_path_factory.mktemp("shots") / "shots.mp4"
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                    "-f", "lavfi", "-i", "testsrc2=s=1280x720:r=30:d=2",
                    "-f", "lavfi", "-i", "color=c=blue:s=1280x720:r=30:d=2",
                    "-f", "lavfi", "-i", "smptebars=s=1280x720:r=30:d=2",
                    "-f", "lavfi", "-i", "sine=frequency=440:d=6",
                    "-filter_complex", "[0:v][1:v][2:v]concat=n=3:v=1:a=0,format=yuv420p[v]",
                    "-map", "[v]", "-map", "3:a", "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac",
                    "-shortest", str(path)], check=True)
    return path


# ------------------------------------------------------------------ changements de plan


@needs_ffmpeg
def test_detect_scene_cuts_relative_to_clip_start(three_shots):
    cuts = detect_scene_cuts(three_shots, 1.0, 4.5)
    assert len(cuts) == 2 and abs(cuts[0] - 1.0) < 0.05 and abs(cuts[1] - 3.0) < 0.05


def _samples(cxs: list[float]) -> list[Sample]:
    return [Sample(i / 3, cx, [Face(cx, 400, 160, 200)] if cx is not None else []) for i, cx in enumerate(cxs)]


def test_cut_forces_keyframe_even_inside_deadzone():
    cxs = [500.0] * 15 + [540.0] * 15                          # 40 px : dans la zone morte (12 % de 608 px)
    samples = _samples(cxs)
    assert len(_build_crop_keyframes(samples, cxs, 1920, 608)) == 1
    kf = _build_crop_keyframes(samples, cxs, 1920, 608, cuts=[5.0])
    assert kf == [(0.0, 196), (5.0, 236)]                      # recadrage net, pile sur la coupe


def test_median_filter_does_not_cross_a_cut():
    cxs = [500.0] * 15 + [1400.0] * 2 + [500.0] * 13          # plan de 0,6 s sur l'autre intervenant
    samples = _samples(cxs)
    assert len(_build_crop_keyframes(samples, cxs, 1920, 608)) == 1   # sans coupes : lissé, jamais montré
    kf = _build_crop_keyframes(samples, cxs, 1920, 608, cuts=[5.0, 5.6])
    assert [t for t, _ in kf] == [0.0, 5.0, 5.6] and kf[1][1] == 1096 and kf[2][1] == kf[0][1]


def test_reset_activity_after_cut():
    samples = [Sample(i / 3, 400, [Face(400, 400, 100, 120, activity=0.05)]) for i in range(9)]
    reset_activity_at_cuts(samples, [1.0])
    assert samples[3].faces[0].activity == 0.0 and samples[2].faces[0].activity == 0.05


def test_dynamic_switch_snaps_to_cut():
    solo = Face(600, 400, 160, 200, activity=0.03)
    a, b = Face(420, 400, 160, 200, activity=0.02), Face(1480, 420, 150, 190, activity=0.03)
    samples = [Sample(i / 3, (solo if i < 12 else a).cx, [solo] if i < 12 else [a, b]) for i in range(30)]
    plan = plan_crop(samples, 1920, 1080, cuts=[3.6])         # la bascule détectée vers 4,0 s tombe sur la coupe
    assert plan.layout == "dynamic" and plan.segments[1].start == 3.6 and plan.segments[0].end == 3.6


@needs_ffmpeg
def test_render_uses_scene_cuts(three_shots, tmp_path, monkeypatch):
    from videocam import reframe, render

    monkeypatch.setattr(render, "ensure_face_model", lambda d: None)
    monkeypatch.setattr(render, "track_faces", lambda v, s, e, m, f, src_size=None: [
        reframe.Sample(i / f, 400.0 if i / f < 2 else 430.0, [reframe.Face(400.0 if i / f < 2 else 430.0, 300, 90, 110)])
        for i in range(int((e - s) * f))])
    plan = render.render_clip(three_shots, Clip(0.5, 5.5, "t", "", "", [], 90, ""), [], tmp_path / "o.mp4",
                              RenderConfig(layout="crop", encoder="x264"), tmp_path / "w", tmp_path / "m")
    assert [round(t, 1) for t, _ in plan.keyframes] == [0.0, 1.5]  # coupe à 2 s = 1,5 s dans le clip
    off = render.render_clip(three_shots, Clip(0.5, 5.5, "t", "", "", [], 90, ""), [], tmp_path / "p.mp4",
                             RenderConfig(layout="crop", encoder="x264", scene_detection=False), tmp_path / "w",
                             tmp_path / "m")
    assert len(off.keyframes) == 1


# ------------------------------------------------------------------ intervenant actif : seuils relatifs


def test_active_speaker_thresholds_scale_with_width():
    def scene(k: float) -> list[Sample]:
        return [Sample(0.0, 1000 * k, [Face(1000 * k, 400 * k, 60 * k, 70 * k)]),
                Sample(1 / 3, 400 * k, [Face(400 * k, 400 * k, 200 * k, 240 * k), Face(1150 * k, 400 * k, 60 * k, 70 * k)])]

    hd = select_active_speaker(scene(1), src_w=1920)
    uhd = select_active_speaker(scene(2), src_w=3840)
    assert hd == [1000, 1150] and uhd == [2000, 2300]         # même décision en 4K (l'ancien seuil de 160 px échouait)


def test_active_speaker_memory_resets_at_cut():
    left, right = Face(400, 400, 150, 180), Face(1400, 400, 150, 180)
    samples = [Sample(0.0, 1400, [right]), Sample(1 / 3, 400, [left, right]), Sample(2 / 3, 400, [left, right])]
    assert select_active_speaker(samples)[1:] == [1400, 1400]          # garde l'intervenant précédent
    assert select_active_speaker(samples, cuts=[0.3])[1:] == [400, 400]  # nouveau plan : plus grand visage


# ------------------------------------------------------------------ jump-cuts sur les mots


WORDS = [Word(0.0, 0.3, "Alors"), Word(0.5, 0.8, "euh,"), Word(1.0, 1.4, "voilà."),
         Word(3.0, 3.4, "Ensuite"), Word(3.5, 3.9, "fin.")]


def test_word_gaps_and_fillers():
    kept, words = plan_word_cuts(WORDS, 4.2, min_gap=0.8, keep_s=0.25)
    assert kept == [(0.0, 1.525), (2.875, 4.2)] and len(words) == 5          # seul le trou de 1,6 s
    kept, words = plan_word_cuts(WORDS, 4.2, min_gap=0.8, keep_s=0.25, fillers={"euh"})
    assert kept == [(0.0, 0.425), (0.875, 1.525), (2.875, 4.2)]               # « euh » et ses pauses retirés
    assert [w.text for w in words] == ["Alors", "voilà.", "Ensuite", "fin."]
    kept, _ = plan_word_cuts(WORDS, 4.2, min_gap=float("inf"), keep_s=0.25, fillers={"euh"})
    assert kept == [(0.0, 0.425), (0.875, 4.2)]                               # remplissage seul


@needs_ffmpeg
def test_render_word_jump_cuts_and_fillers(tmp_path, monkeypatch):
    from videocam import render

    src = tmp_path / "talk.mp4"
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                    "testsrc2=s=1280x720:r=30:d=5", "-f", "lavfi", "-i", "sine=frequency=300:d=5",
                    "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", "-shortest", str(src)], check=True)
    monkeypatch.setattr(render, "ensure_face_model", lambda d: None)
    captured = []
    real_build = render.build_ass
    monkeypatch.setattr(render, "build_ass", lambda w, *a, **k: captured.append([x.text for x in w]) or real_build(w, *a, **k))
    cfg = RenderConfig(layout="blur", encoder="x264", trim_silences=True, remove_fillers=True,
                       jump_max_cut_ratio=1.0)   # ce clip synthétique coupe 43 % de sa durée
    out = tmp_path / "cut.mp4"
    render.render_clip(src, Clip(0.0, 4.2, "t", "", "", [], 90, ""), WORDS, out, cfg, tmp_path / "w",
                       tmp_path / "m", language="fr-FR")
    dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                                str(out)], capture_output=True, text=True).stdout)
    assert abs(dur - (0.425 + 0.65 + 1.325)) < 0.15                            # 4,2 s → ~2,4 s
    assert captured[-1] == ["Alors", "voilà.", "Ensuite", "fin."]


def test_filler_lists_are_per_language():
    cfg = RenderConfig()
    assert "euh" in cfg.filler_words["fr"] and "um" in cfg.filler_words["en"]
    custom = RenderConfig.model_validate({"filler_words": {"fr": ["genre"]}})
    assert custom.filler_words == {"fr": ["genre"]}


# ------------------------------------------------------------------ diarisation


def _two_people(activity_left_first: bool = True) -> list[Sample]:
    out = []
    for i in range(30):
        t = i / 3
        left_talks = (t < 5) == activity_left_first
        out.append(Sample(t, 400, [Face(400, 400, 150, 180, activity=0.05 if left_talks else 0.0),
                                   Face(1400, 400, 150, 180, activity=0.0 if left_talks else 0.05)]))
    return out


def test_assign_speakers_and_targets():
    from videocam.diarize import SpeakerTurn, assign_speakers, diarized_targets

    turns = [SpeakerTurn(0.0, 5.0, "SPEAKER_00"), SpeakerTurn(5.0, 10.0, "SPEAKER_01")]
    samples = _two_people()
    assert assign_speakers(samples, turns, 1920) == {"SPEAKER_00": 400.0, "SPEAKER_01": 1400.0}
    targets = diarized_targets(samples, turns + [SpeakerTurn(20, 21, "SPEAKER_00")], 1920)
    assert targets[0] == 400 and targets[-1] == 1400


def test_diarization_overrides_misleading_mouth_motion():
    from videocam.diarize import SpeakerTurn, diarized_targets

    calib = _two_people()
    turns = [SpeakerTurn(0.0, 5.0, "A"), SpeakerTurn(5.0, 10.0, "B")]
    targets = diarized_targets(calib, turns, 1920)
    # même scène, mais le mouvement de bouche est trompeur (inversé) : la diarisation l'emporte
    misleading = _two_people(activity_left_first=False)
    plan_motion = plan_crop(misleading, 1920, 1080, allow_split=False)
    plan_diar = plan_crop(misleading, 1920, 1080, allow_split=False, speaker_targets=targets)
    assert plan_motion.keyframes[0][1] > 900 and plan_diar.keyframes[0][1] < 400


def test_diarize_clip_without_pyannote_returns_nothing(tmp_path, monkeypatch, caplog):
    from videocam import diarize

    def missing(*a):
        raise ImportError("pyannote")

    monkeypatch.setattr(diarize, "_load_pipeline", missing)
    assert diarize.diarize_clip(tmp_path / "x.mp4", 0, 5, RenderConfig(diarization=True)) == []
    assert "pip install -e '.[diarize]'" in caplog.text
