"""Lot 0 (chaîne vidéo) : chronos par étape dans state.db, indicateurs qualité et `videocam bench`."""

import json
import shutil
import subprocess

import pytest
from typer.testing import CliRunner

from videocam.cli import app
from videocam.db import WorkerDB
from videocam.timing import Timings, maybe_stage

needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg absent")


def test_timings_accumulate():
    t = Timings()
    with t.stage("render"):
        pass
    t.add("render", 1.0)
    t.add("llm", 2.0)
    assert t.stages["render"] >= 1.0 and t.total >= 3.0
    with maybe_stage(None, "x"):
        pass
    with maybe_stage(t, "x"):
        pass
    assert "x" in t.stages


def test_db_timing_summary(tmp_path):
    db = WorkerDB(tmp_path / "state.db")
    db.record_timings("v1", {"download_audio": 4.0, "transcribe": 20.0, "llm": 6.0})
    db.record_timings("v1", {"face_tracking": 2.0, "render": 10.0}, clip_id=1)
    db.record_timings("v1", {"face_tracking": 4.0, "render": 14.0}, clip_id=2)
    db.record_timings("v2", {"transcribe": 10.0})
    db.record_timings("v2", {"render": 6.0}, clip_id=3)
    s = db.timing_summary()
    assert s["videos"] == 2 and s["clips"] == 3
    assert s["per_video"]["transcribe"] == 15.0 and s["per_clip"]["render"] == 10.0
    assert s["last"]["video_id"] == "v2" and s["last"]["clips"] == {3: {"render": 6.0}}
    assert WorkerDB(tmp_path / "vide.db").timing_summary()["videos"] == 0


@needs_ffmpeg
def test_pipeline_records_stage_timings_and_status_shows_them(tmp_path, monkeypatch):
    from videocam import pipeline
    from videocam.config import WorkerConfig
    from videocam.models import Clip, Segment, Transcript, Word
    from videocam.smoke import make_test_clip

    src = make_test_clip(tmp_path / "src.mp4", seconds=4)
    words = [Word(0.5, 0.9, "un"), Word(1.0, 1.4, "moment.")]
    monkeypatch.setattr(pipeline, "transcribe", lambda *a, **k: Transcript("fr", 4.0, [Segment(0.5, 1.4, "x", words)]))
    monkeypatch.setattr(pipeline, "select_highlights", lambda *a, **k: [Clip(0.5, 3.5, "Un", "", "", [], 90, "")])
    cfg = WorkerConfig.model_validate({"workdir": str(tmp_path / "data"),
                                       "render": {"encoder": "x264", "layout": "blur"}})
    pipeline.Pipeline(cfg).process(str(src))
    rows = WorkerDB(tmp_path / "data" / "state.db").conn.execute(
        "SELECT clip_id, stage, seconds FROM timings").fetchall()
    video_stages = {r["stage"] for r in rows if r["clip_id"] is None}
    clip_stages = {r["stage"] for r in rows if r["clip_id"] is not None}
    assert {"transcribe", "llm", "download_sections"} <= video_stages and "render" in clip_stages
    assert all(r["seconds"] >= 0 for r in rows)

    conf = tmp_path / "config.yaml"
    conf.write_text(f"workdir: {tmp_path / 'data'}\n", encoding="utf-8")
    res = CliRunner().invoke(app, ["status", "--config", str(conf)])
    assert res.exit_code == 0, res.output
    assert "Temps par étape" in res.output and "rendu ffmpeg" in res.output and "VPS non configuré" in res.output


@needs_ffmpeg
def test_render_clip_reports_clip_stages(tmp_path, monkeypatch):
    from videocam import reframe, render
    from videocam.config import RenderConfig
    from videocam.models import Clip
    from videocam.smoke import make_test_clip

    src = make_test_clip(tmp_path / "s.mp4", seconds=4, width=1280, height=720)
    monkeypatch.setattr(render, "ensure_face_model", lambda d: None)
    monkeypatch.setattr(render, "track_faces", lambda v, s, e, m, f, src_size=None: [
        reframe.Sample(i / f, 500.0, [reframe.Face(500.0, 300, 90, 110)]) for i in range(int((e - s) * f))])
    t = Timings()
    render.render_clip(src, Clip(0.5, 3.5, "t", "", "", [], 90, ""), [], tmp_path / "o.mp4",
                       RenderConfig(layout="crop", encoder="x264"), tmp_path / "w", tmp_path / "m", timings=t)
    assert {"face_tracking", "scene_detection", "render"} <= set(t.stages)


# ------------------------------------------------------------------ indicateurs qualité


def _ff(args):
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *args], check=True)


@needs_ffmpeg
def test_quality_indicators(tmp_path):
    from videocam.quality import edge_cuts, freeze_seconds, loudness, measure, probe_output, sample_jumps

    tone = tmp_path / "tone.mp4"
    _ff(["-f", "lavfi", "-i", "color=c=gray:s=320x240:r=30:d=3", "-f", "lavfi", "-i", "sine=frequency=440:d=3",
         "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "pcm_s16le", "-shortest", str(tone.with_suffix(".mov"))])
    clean = sample_jumps(tone.with_suffix(".mov"), tone_hz=440)
    assert clean["click_ratio"] < 1.5

    # même son recollé un quart de période plus loin (saut de phase) : clic
    clicky = tmp_path / "clicky.wav"
    _ff(["-f", "lavfi", "-i", "sine=frequency=440:d=1", "-f", "lavfi", "-i", "sine=frequency=440:d=1",
         "-filter_complex", "[1:a]atrim=start=0.00057,asetpts=PTS-STARTPTS[b];[0:a][b]concat=n=2:v=0:a=1",
         str(clicky)])
    assert sample_jumps(clicky, tone_hz=440)["click_ratio"] > 5

    info = probe_output(tone.with_suffix(".mov"))
    assert (info["width"], info["height"], info["fps"]) == (320, 240, 30.0) and info["vcodec"] == "h264"
    assert loudness(tone.with_suffix(".mov"))["lufs"] is not None
    assert freeze_seconds(tone.with_suffix(".mov")) > 2.0                     # image grise fixe

    cut = tmp_path / "cut.mp4"
    _ff(["-f", "lavfi", "-i", "testsrc2=s=320x240:r=30:d=3", "-vf", "split[a][b];[b]negate[n];"
         "[a][n]overlay=enable='gte(t,0.2)'", "-c:v", "libx264", "-preset", "ultrafast", str(cut)])
    assert edge_cuts(cut, 3.0) == 1
    m = measure(cut)
    assert m["acodec"] is None and m["lufs"] is None and m["edge_cuts"] == 1


# ------------------------------------------------------------------ videocam bench


@needs_ffmpeg
def test_bench_cli_runs_a_case_and_compares(tmp_path):
    conf = tmp_path / "config.yaml"
    conf.write_text(f"workdir: {tmp_path / 'data'}\nrender:\n  encoder: x264\n", encoding="utf-8")
    out = tmp_path / "apres.json"
    res = CliRunner().invoke(app, ["bench", "--config", str(conf), "-k", "son_coupe", "--out", str(out)])
    assert res.exit_code == 0, res.output
    report = json.loads(out.read_text())
    case = report["cases"][0]
    assert case["name"] == "son_coupe" and case["stages"]["render"] > 0 and case["size_mb"] > 0
    q = case["quality"]
    assert q["width"] == 1080 and q["height"] == 1920 and q["click_ratio"] is not None
    assert (tmp_path / "data" / "bench" / "sources" / "son_coupe.mp4").exists()
    assert not (tmp_path / "data" / "bench" / "out" / "son_coupe.mp4").exists()

    before = json.loads(out.read_text())
    before["commit"], before["cases"][0]["total_s"] = "avant", 99.0
    old = tmp_path / "avant.json"
    old.write_text(json.dumps(before))
    res = CliRunner().invoke(app, ["bench", "--config", str(conf), "-k", "son_coupe", "--compare", str(old),
                                   "--markdown", "--out", str(tmp_path / "x.json")])
    assert res.exit_code == 0 and "| son_coupe |" in res.output and "99.00 →" in res.output
    assert CliRunner().invoke(app, ["bench", "--config", str(conf), "-k", "inconnu"]).exit_code != 0


def test_bench_cases_cover_the_spec():
    from videocam.bench import default_cases

    names = {c.name for c in default_cases()}
    assert names == {"visage30", "visage60", "visage2160", "deux_sources", "son_coupe", "faux_plan"}


def test_yunet_download_falls_back_to_lfs_mirror(tmp_path, monkeypatch):
    import httpx

    from videocam import reframe

    asked = []

    class Resp:
        def __init__(self, url):
            self.url = url

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def raise_for_status(self):
            if "github.com/opencv" in self.url:
                raise httpx.HTTPError("403 Forbidden")

        def iter_bytes(self):
            yield b"\x00" * 200_000

    monkeypatch.setattr(httpx, "stream", lambda method, url, **kw: asked.append(url) or Resp(url))
    path = reframe.ensure_face_model(tmp_path)
    assert path is not None and path.stat().st_size == 200_000
    assert len(asked) == 2 and "media.githubusercontent.com" in asked[1]
