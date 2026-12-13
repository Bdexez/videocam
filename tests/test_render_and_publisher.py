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
@pytest.mark.parametrize("layout", ["crop", "blur"])
def test_render_vertical_clip(source_video, tmp_path, monkeypatch, layout):
    from videocam import reframe, render

    monkeypatch.setattr(render, "ensure_face_model", lambda d: None)
    monkeypatch.setattr(render, "track_faces", lambda v, s, e, m, f: [
        reframe.Sample(i / f, 300.0 if i < 9 else 900.0) for i in range(int((e - s) * f))])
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
