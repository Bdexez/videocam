"""Tests d'intégration : rendu ffmpeg réel sur une vidéo synthétique, et API du publisher."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from videocam.config import RenderConfig
from videocam.models import Clip, Word

needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg absent")


@pytest.fixture(scope="module")
def source_video(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("src") / "src.mp4"
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                    "-f", "lavfi", "-i", "testsrc2=s=1280x720:r=30:d=12",
                    "-f", "lavfi", "-i", "sine=frequency=440:d=12",
                    "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", "-shortest", str(path)], check=True)
    return path


def _probe(path: Path) -> dict:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,width,height:format=duration",
                          "-of", "json", str(path)], capture_output=True, text=True, check=True).stdout
    return json.loads(out)


@needs_ffmpeg
@pytest.mark.parametrize("layout", ["crop", "blur", "split"])
def test_render_vertical_clip(source_video, tmp_path, monkeypatch, layout):
    from videocam import reframe, render

    a, b = reframe.Face(250, 300, 90, 110), reframe.Face(1050, 320, 85, 105)
    monkeypatch.setattr(render, "ensure_face_model", lambda d: None)
    monkeypatch.setattr(render, "track_faces", lambda v, s, e, m, f: [
        reframe.Sample(i / f, 300.0 if i < 9 else 900.0, [a, b] if layout == "split" else [])
        for i in range(int((e - s) * f))])
    words = [Word(2.2 + i * 0.4, 2.5 + i * 0.4, w) for i, w in enumerate("un test de rendu vertical".split())]
    clip = Clip(2.0, 8.0, "t", "Accroche", "", [], 90, "")
    out = tmp_path / f"{layout}.mp4"
    plan = render.render_clip(source_video, clip, words, out, RenderConfig(layout=layout, encoder="x264"),
                              tmp_path / "work", tmp_path / "models")
    info = _probe(out)
    video = next(s for s in info["streams"] if s["codec_type"] == "video")
    assert (video["width"], video["height"]) == (1080, 1920)
    assert any(s["codec_type"] == "audio" for s in info["streams"])
    assert abs(float(info["format"]["duration"]) - 6.0) < 0.15
    assert plan.layout == layout
    if layout == "crop":
        assert len(plan.keyframes) == 2
    if layout == "split":
        assert len(plan.regions) == 2


@needs_ffmpeg
def test_iter_frames_samples_at_requested_rate(source_video):
    from videocam.reframe import iter_frames

    frames = list(iter_frames(source_video, 2.0, 3.0, 3.0, 320, 180))
    assert 8 <= len(frames) <= 10 and frames[0].shape == (180, 320, 3)


@needs_ffmpeg
def test_render_from_section_with_offset(source_video, tmp_path, monkeypatch):
    """Une section [4 s, 11 s] téléchargée seule : le clip 5-8 s doit en sortir avec la bonne durée."""
    from videocam import render

    section = tmp_path / "section.mp4"
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-ss", "4", "-t", "7",
                    "-i", str(source_video), "-c", "copy", str(section)], check=True)
    monkeypatch.setattr(render, "ensure_face_model", lambda d: None)
    out = tmp_path / "off.mp4"
    clip = Clip(5.0, 8.0, "t", "", "", [], 90, "")
    render.render_clip(section, clip, [], out, RenderConfig(layout="blur", encoder="x264"),
                       tmp_path / "work", tmp_path / "models", offset=4.0)
    assert abs(float(_probe(out)["format"]["duration"]) - 3.0) < 0.15
    assert not list((tmp_path / "work").glob("*.ass"))          # fichiers temporaires nettoyés


@needs_ffmpeg
def test_pipeline_on_local_file(source_video, tmp_path, monkeypatch):
    from videocam import pipeline
    from videocam.config import WorkerConfig
    from videocam.models import Segment, Transcript

    words = [Word(1.0 + i * 0.5, 1.4 + i * 0.5, w) for i, w in enumerate("voici un moment fort.".split())]
    monkeypatch.setattr(pipeline, "transcribe", lambda *a, **k: Transcript("fr", 12.0, [Segment(1.0, 3.0, "x", words)]))
    monkeypatch.setattr(pipeline, "select_highlights", lambda *a, **k: [
        Clip(1.0, 4.0, "Premier", "", "", ["a"], 90, ""), Clip(6.0, 9.0, "Second", "", "", [], 80, "")])
    monkeypatch.setattr("videocam.render.ensure_face_model", lambda d: None)
    cfg = WorkerConfig.model_validate({"workdir": str(tmp_path / "data"),
                                       "render": {"encoder": "x264", "layout": "blur", "workers": 2}})
    pipe = pipeline.Pipeline(cfg)
    outputs = pipe.process(str(source_video))
    assert len(outputs) == 2 and all(o.exists() for o in outputs)
    assert source_video.exists()                                   # une source locale n'est jamais supprimée
    rows = pipe.db.unshipped_clips()
    meta = json.loads(rows[0]["meta"])
    assert meta["source_url"] is None and meta["clip_key"].startswith("local-")
    assert pipe.process(str(source_video)) == []                   # déjà traitée


def test_publisher_receives_and_schedules(tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    cfg = tmp_path / "publisher.yaml"
    cfg.write_text(f"data_dir: {tmp_path / 'pub'}\npoll_seconds: 3600\n"
                   "tiktok:\n  enabled: false\n", encoding="utf-8")
    monkeypatch.setenv("VIDEOCAM_PUBLISHER_CONFIG", str(cfg))
    monkeypatch.setenv("VIDEOCAM_TOKEN", "secret")
    from videocam.publisher import server

    with TestClient(server.app) as client:
        meta = {"title": "Mon clip", "hashtags": ["a"], "platforms": ["youtube", "tiktok", "instagram"]}
        r = client.post("/api/clips", data={"meta": json.dumps(meta)},
                        files={"file": ("c.mp4", b"fake-mp4", "video/mp4")})
        assert r.status_code == 401
        r = client.post("/api/clips", headers={"Authorization": "Bearer secret"},
                        data={"meta": json.dumps(meta)}, files={"file": ("c.mp4", b"fake-mp4", "video/mp4")})
        assert r.status_code == 200, r.text
        body = r.json()
        assert sorted(j["platform"] for j in body["jobs"]) == ["instagram", "youtube"]  # tiktok désactivé
        assert client.get(f"/media/{body['file']}").content == b"fake-mp4"
        jobs = client.get("/api/jobs", headers={"Authorization": "Bearer secret"}).json()
        assert {j["status"] for j in jobs} == {"queued"}
