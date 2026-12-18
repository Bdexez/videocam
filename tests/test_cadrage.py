"""Lot B1 : passages jusqu'en 2160p quand on recadre (avec repli) et glissement du cadre (motion: ease)."""

import pytest

from videocam.config import IngestConfig, RenderConfig, WorkerConfig
from videocam.ingest import video_format
from videocam.render import crop_command_lines, max_frame_step


def test_video_format_default_unchanged_and_4k_accepts_vp9_av1():
    cfg = IngestConfig()
    assert video_format(cfg) == ("bv*[height<=1080][vcodec^=avc1]+ba[ext=m4a]/bv*[height<=1080]+ba/"
                                 "b[height<=1080]/b")
    tall = video_format(cfg, 2160)
    assert tall.startswith("bv*[height<=2160][height>1080]+ba/")             # tout codec au-dessus de 1080p
    assert tall.endswith(video_format(cfg))                                    # repli : choix habituel ≤ 1080p
    assert "vcodec^=avc1" not in video_format(IngestConfig(prefer_avc=False), 2160)


def test_fetch_video_downloads_4k_for_reframing_with_fallback(tmp_path, monkeypatch):
    from videocam import ingest, pipeline
    from videocam.ingest import MediaPart
    from videocam.models import Clip, VideoMeta

    calls = []

    def fake_sections(meta, ranges, media, cfg, max_height=None):
        calls.append(max_height)
        if max_height == 2160:
            raise RuntimeError("Requested format is not available")
        f = tmp_path / f"part{len(calls)}.mp4"
        f.write_bytes(b"x" * 1000)
        return [MediaPart(f)]

    monkeypatch.setattr(ingest, "download_sections", fake_sections)
    monkeypatch.setattr(ingest, "download_video", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("non")))
    meta = VideoMeta("v", "https://youtu.be/v", "T", "C", "", 600.0)
    clips = [Clip(100, 130, "t", "", "", [], 90, "")]
    cfg = WorkerConfig.model_validate({"workdir": str(tmp_path / "d"), "ingest": {"reframe_max_height": 2160}})
    parts = pipeline.Pipeline(cfg)._fetch_video(meta, clips)
    assert calls == [2160, None] and parts[0].path.name == "part2.mp4"        # 4K demandée, repli en 1080p

    calls.clear()
    blur = cfg.model_copy(update={"render": RenderConfig(layout="blur")})
    pipeline.Pipeline(blur)._fetch_video(meta, clips)
    assert calls == [None]                                                     # pas de recadrage : pas de 4K
    calls.clear()
    pipeline.Pipeline(WorkerConfig.model_validate({"workdir": str(tmp_path / "e")}))._fetch_video(meta, clips)
    assert calls == [None]                                                     # défaut inchangé


KF = [(0.0, 100), (3.0, 700), (6.0, 100)]


def test_cut_mode_is_unchanged():
    assert crop_command_lines(KF, "cam") == [(3.0, 700), (6.0, 100)]
    assert max_frame_step(KF, crop_command_lines(KF, "cam")) == 600


def test_ease_mode_glides_over_250ms_inside_a_shot():
    lines = crop_command_lines(KF, "cam", motion="ease", ease_s=0.25, fps=30)
    first = [x for t, x in lines if 3.0 <= t < 3.3]
    assert len(first) == 8 and first[-1] == 700 and first == sorted(first)       # 8 images, courbe montante
    assert all(x % 2 == 0 for _, x in lines)
    assert max_frame_step(KF, lines) < 120                                        # 600 px étalés sur 8 images


def test_ease_keeps_cuts_instant_and_respects_next_keyframe():
    lines = crop_command_lines(KF, "cam", motion="ease", fps=30, cuts=[3.0])
    assert (3.0, 700) in lines and not any(3.0 < t < 3.3 for t, _ in lines)      # coupe : saut instantané
    close = crop_command_lines([(0.0, 100), (1.0, 700), (1.1, 300)], "cam", motion="ease", fps=30)
    assert all(t < 1.1 for t, x in close if t < 1.1) and close[-1][1] == 300
    assert max_frame_step(KF, crop_command_lines(KF, "cam", motion="ease", fps=30, cuts=[3.0]), cuts=[3.0]) < 120


def test_render_writes_eased_commands(tmp_path, monkeypatch):
    import shutil

    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg absent")
    from videocam import render
    from videocam.bench import _one_face, scripted_faces
    from videocam.models import Clip
    from videocam.smoke import make_test_clip

    src = make_test_clip(tmp_path / "src.mp4", seconds=8, width=1920, height=1080)
    seen = []
    real = render.crop_command_lines
    monkeypatch.setattr(render, "crop_command_lines", lambda *a, **k: seen.append(real(*a, **k)) or seen[-1])
    monkeypatch.setattr(render, "ensure_face_model", lambda d: None)
    monkeypatch.setattr(render, "track_faces", lambda v, s, e, m, f, src_size=None: [None] * int((e - s) * f))
    cfg = RenderConfig(layout="crop", encoder="x264", motion="ease", cut_refine=False, scene_detection=False)
    with scripted_faces(lambda n, fps: _one_face(n, fps)):
        plan = render.render_clip(src, Clip(0.5, 7.5, "t", "", "", [], 90, ""), [], tmp_path / "o.mp4", cfg,
                                  tmp_path / "w", tmp_path / "m")
    assert plan.layout == "crop" and len(plan.keyframes) == 2 and len(seen[-1]) == 8
    assert (tmp_path / "o.mp4").stat().st_size > 0


def test_bench_reframe_metrics():
    from videocam.bench import reframe_metrics
    from videocam.reframe import CropPlan

    hd = CropPlan("crop", 608, 1080, [(0.0, 100), (3.0, 700)], 1.0)
    uhd = CropPlan("crop", 1216, 2160, [(0.0, 200), (3.0, 1400)], 1.0)
    cfg = RenderConfig()
    assert reframe_metrics(hd, cfg) == {"upscale": 1.78, "frame_step_px": 600}
    assert reframe_metrics(uhd, cfg)["upscale"] == 0.89
    assert reframe_metrics(hd, cfg.model_copy(update={"motion": "ease"}))["frame_step_px"] < 120
    assert reframe_metrics(CropPlan("blur", 0, 0, [], 0.0), cfg) == {"upscale": None, "frame_step_px": None}
