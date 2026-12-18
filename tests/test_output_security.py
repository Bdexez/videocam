"""Lot 6 : validation des MP4, secrets séparés, limite de /login, droits par source, services durcis."""

import json
import shutil
import subprocess
import tomllib
from pathlib import Path

import pytest
from pydantic import ValidationError

from videocam.config import Channel, LocalSource, PlatformLimits, WorkerConfig, load_worker_config
from videocam.render import validate_output

ROOT = Path(__file__).parent.parent
needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg absent")
FAKE_MP4 = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom"
LIMITS = WorkerConfig().shipper.platform_limits


# ------------------------------------------------------------------ validation des MP4


@pytest.fixture(scope="module")
def good_clip(tmp_path_factory) -> Path:
    from videocam.smoke import make_test_clip

    return make_test_clip(tmp_path_factory.mktemp("clips") / "ok.mp4", seconds=4)


@needs_ffmpeg
def test_valid_clip_passes(good_clip):
    assert validate_output(good_clip, 1080, 1920, LIMITS, {"youtube", "tiktok", "instagram"}) == []


@needs_ffmpeg
def test_validation_reports_each_problem(good_clip, tmp_path):
    from videocam.smoke import make_test_clip

    small = make_test_clip(tmp_path / "small.mp4", seconds=4, width=720, height=1280)
    assert any("720x1280" in p for p in validate_output(small, 1080, 1920, LIMITS, {"youtube"}))
    strict = {"tiktok": PlatformLimits(min_duration_s=5, max_size_mb=0.001),
              "youtube": PlatformLimits(max_duration_s=3)}
    problems = validate_output(good_clip, 1080, 1920, strict, {"tiktok", "youtube"})
    assert any("< 5 s min sur tiktok" in p for p in problems)
    assert any("max sur tiktok" in p and "Mo" in p for p in problems)
    assert any("> 3 s max sur youtube" in p for p in problems)
    assert validate_output(good_clip, 1080, 1920, strict, {"instagram"}) == []   # plateforme non visée

    bad = tmp_path / "bad.mkv"
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                    "testsrc2=s=1080x1920:r=30:d=4", "-f", "lavfi", "-i", "sine=d=4",
                    "-c:v", "mpeg4", "-c:a", "flac", "-shortest", str(bad)], check=True)
    problems = validate_output(bad, 1080, 1920, LIMITS, {"youtube"})
    assert any("codec vidéo mpeg4" in p for p in problems) and any("codec audio flac" in p for p in problems)
    assert validate_output(tmp_path / "absent.mp4", 1080, 1920, LIMITS, {"youtube"})[0].startswith("illisible")


@needs_ffmpeg
def test_pipeline_rejects_invalid_render_and_skips_invalid_ship(tmp_path, monkeypatch, good_clip):
    from videocam import pipeline
    from videocam.models import Clip, Segment, Transcript, Word
    from videocam.shipper import Shipper

    src = tmp_path / "src.mp4"
    shutil.copy(good_clip, src)
    words = [Word(0.5, 0.9, "un"), Word(1.0, 1.4, "moment.")]
    monkeypatch.setattr(pipeline, "transcribe", lambda *a, **k: Transcript("fr", 4.0, [Segment(0.5, 1.4, "x", words)]))
    monkeypatch.setattr(pipeline, "select_highlights", lambda *a, **k: [Clip(0.5, 3.5, "Un", "", "", [], 90, "")])
    monkeypatch.setattr("videocam.render.ensure_face_model", lambda d: None)
    monkeypatch.setattr(pipeline, "validate_output", lambda *a, **k: ["codec audio mp3 (AAC attendu)"])
    cfg = WorkerConfig.model_validate({"workdir": str(tmp_path / "data"),
                                       "render": {"encoder": "x264", "layout": "blur"}})
    pipe = pipeline.Pipeline(cfg)
    with pytest.raises(RuntimeError, match="MP4 non conforme"):
        pipe.process(str(src))
    assert pipe.db.unshipped_clips() == []
    assert len(list((tmp_path / "data" / "clips" / "rejected").glob("*.mp4"))) == 1

    # clip déjà en base (rendu avant la mise à jour) : non envoyé, raison enregistrée
    monkeypatch.setenv("VIDEOCAM_TOKEN", "secret")
    sent = []
    monkeypatch.setattr(Shipper, "send", lambda self, path, meta: sent.append(path))
    monkeypatch.setattr(Shipper, "platforms_for", lambda self, targets: {"youtube"})
    cfg2 = cfg.model_copy(update={"shipper": cfg.shipper.model_copy(update={"vps_url": "https://vps.test"})})
    pipe2 = pipeline.Pipeline(cfg2)
    clip_file = tmp_path / "old.mp4"
    shutil.copy(good_clip, clip_file)
    pipe2.db.set_video("v", "u", "done")
    pipe2.db.add_clip("v", 0, 3, clip_file, {"title": "Ancien", "accounts": []})
    assert pipe2.ship_pending() == 0 and sent == []
    row = pipe2.db.conn.execute("SELECT shipped, ship_error FROM clips").fetchone()
    assert row["shipped"] == 1 and "MP4 non conforme" in row["ship_error"]


def test_worker_db_migrates_ship_error(tmp_path):
    import sqlite3

    from videocam.db import WorkerDB

    db = tmp_path / "state.db"
    conn = sqlite3.connect(db)
    conn.executescript("""CREATE TABLE videos (id TEXT PRIMARY KEY, url TEXT NOT NULL, channel TEXT, title TEXT,
                          status TEXT NOT NULL, error TEXT, updated_at REAL NOT NULL);
                          CREATE TABLE clips (id INTEGER PRIMARY KEY AUTOINCREMENT, video_id TEXT NOT NULL,
                          start REAL NOT NULL, end REAL NOT NULL, path TEXT NOT NULL, meta TEXT NOT NULL,
                          shipped INTEGER NOT NULL DEFAULT 0, created_at REAL NOT NULL);""")
    conn.close()
    w = WorkerDB(db)
    cols = {r["name"] for r in w.conn.execute("PRAGMA table_info(clips)")}
    assert "ship_error" in cols


def test_shipper_prefers_api_token_and_resolves_platforms(monkeypatch):
    from videocam.config import ShipperConfig
    from videocam.shipper import Shipper

    monkeypatch.setenv("VIDEOCAM_TOKEN", "legacy")
    monkeypatch.setenv("VIDEOCAM_API_TOKEN", "api")
    sh = Shipper(ShipperConfig(vps_url="https://vps.test"))
    assert sh.client.headers["authorization"] == "Bearer api"
    monkeypatch.setattr(Shipper, "status", lambda self: {"accounts": [{"name": "yt-main", "platform": "youtube"},
                                                                      {"name": "tt-fr", "platform": "tiktok"}]})
    assert sh.platforms_for(["yt-main", "instagram"]) == {"youtube", "instagram"}
    assert sh.platforms_for(["inconnu"]) == {"youtube", "tiktok", "instagram"}
    assert sh.platforms_for([]) == {"youtube", "tiktok", "instagram"}


# ------------------------------------------------------------------ secrets et /login


def _client(tmp_path, monkeypatch, **env):
    from fastapi.testclient import TestClient

    cfg = tmp_path / "publisher.yaml"
    cfg.write_text(f"data_dir: {tmp_path / 'pub'}\npoll_seconds: 3600\npublic_base_url: http://testserver\n"
                   "accounts:\n  - name: yt\n    platform: youtube\n", encoding="utf-8")
    monkeypatch.setenv("VIDEOCAM_PUBLISHER_CONFIG", str(cfg))
    for k in ("VIDEOCAM_TOKEN", "VIDEOCAM_API_TOKEN", "VIDEOCAM_DASHBOARD_PASSWORD", "VIDEOCAM_SIGNING_KEY"):
        monkeypatch.delenv(k, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    from videocam.publisher import server

    return TestClient(server.app), server


def test_three_separate_secrets(tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    client, server = _client(tmp_path, monkeypatch, VIDEOCAM_API_TOKEN="api-tok",
                             VIDEOCAM_DASHBOARD_PASSWORD="mot-de-passe", VIDEOCAM_SIGNING_KEY="cle-hmac")
    with client:
        assert client.get("/api/status", headers={"Authorization": "Bearer api-tok"}).status_code == 200
        assert client.get("/api/status", headers={"Authorization": "Bearer mot-de-passe"}).status_code == 401
        assert client.post("/login", data={"token": "api-tok"}).status_code == 401      # le jeton d'API n'ouvre pas le tableau de bord
        assert client.post("/login", data={"token": "mot-de-passe"}, follow_redirects=False).status_code == 303
        assert client.get("/dashboard", follow_redirects=False).status_code == 200
        url = server.publisher.sign_media_url("x.mp4")
        sig = url.split("sig=")[1]
        assert server._valid_media_sig("x.mp4", int(url.split("exp=")[1].split("&")[0]), sig)
        monkeypatch.setenv("VIDEOCAM_API_TOKEN", "autre")          # changer le jeton d'API ne casse ni sessions ni URLs
        assert client.get("/dashboard", follow_redirects=False).status_code == 200
        assert server._valid_media_sig("x.mp4", int(url.split("exp=")[1].split("&")[0]), sig)
        monkeypatch.setenv("VIDEOCAM_SIGNING_KEY", "nouvelle")      # changer la clé de signature les invalide
        assert client.get("/dashboard", follow_redirects=False).status_code == 303


def test_legacy_single_token_still_works(tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    client, _ = _client(tmp_path, monkeypatch, VIDEOCAM_TOKEN="unique")
    with client:
        assert client.get("/api/status", headers={"Authorization": "Bearer unique"}).status_code == 200
        assert client.post("/login", data={"token": "unique"}, follow_redirects=False).status_code == 303


def test_login_is_rate_limited_per_ip(tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    client, server = _client(tmp_path, monkeypatch, VIDEOCAM_TOKEN="unique")
    with client:
        for _ in range(5):
            assert client.post("/login", data={"token": "faux"}).status_code == 401
        r = client.post("/login", data={"token": "unique"})            # même le bon mot de passe attend
        assert r.status_code == 429 and 0 < int(r.headers["retry-after"]) <= 60 and "réessaie dans" in r.text


def test_login_limiter_window_and_ips():
    from videocam.publisher.server import LoginLimiter

    now = [0.0]
    lim = LoginLimiter(limit=5, window_s=60, clock=lambda: now[0])
    for _ in range(5):
        lim.record_failure("1.2.3.4")
    assert lim.retry_after("1.2.3.4") == 60 and lim.retry_after("5.6.7.8") == 0
    now[0] = 45.0
    assert lim.retry_after("1.2.3.4") == 15
    now[0] = 61.0
    assert lim.retry_after("1.2.3.4") == 0


# ------------------------------------------------------------------ droits par source


def test_sources_must_declare_rights(tmp_path):
    with pytest.raises(ValidationError, match="champ `rights` obligatoire"):
        Channel(url="https://www.youtube.com/@a")
    with pytest.raises(ValidationError, match="rights"):
        LocalSource(path=tmp_path)
    with pytest.raises(ValidationError):
        Channel(url="https://www.youtube.com/@a", rights="fair_use")
    cfg = tmp_path / "config.yaml"
    cfg.write_text("sources:\n  channels:\n    - url: https://www.youtube.com/@a\n", encoding="utf-8")
    with pytest.raises(ValidationError, match="https://www.youtube.com/@a"):
        load_worker_config(cfg)
    assert Channel(url="https://www.youtube.com/@a", rights="permission").rights == "permission"


def test_rights_travel_with_clip_meta():
    from videocam.models import Clip, Transcript, VideoMeta
    from videocam.pipeline import clip_meta

    meta = VideoMeta("id", "https://youtu.be/id?x=1", "T", "C", "", 60.0)
    m = clip_meta(meta, Clip(1, 20, "t", "h", "d", [], 80, "r"), Transcript("fr", 60, []), [], "crop",
                  rights="clipping_program")
    assert m["rights"] == "clipping_program"


# ------------------------------------------------------------------ dépendances et déploiement


def test_publisher_extra_declares_cryptography():
    extras = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["optional-dependencies"]
    assert any(dep.startswith("cryptography") for dep in extras["publisher"])
    assert any(dep.startswith("pyannote.audio") for dep in extras["diarize"])


def test_systemd_units_are_hardened():
    pub = (ROOT / "deploy" / "videocam-publisher.service").read_text()
    for directive in ("NoNewPrivileges=yes", "ProtectSystem=strict", "ReadWritePaths=/opt/videocam/publisher-data",
                      "PrivateTmp=yes", "CapabilityBoundingSet="):
        assert directive in pub
    worker = (ROOT / "deploy" / "videocam-worker.service").read_text()
    assert "NoNewPrivileges=yes" in worker and "ProtectSystem=strict" in worker and "ReadWritePaths=" in worker
    assert "mkdir -p \"$DEST/publisher-data\"" in (ROOT / "deploy" / "install-vps.sh").read_text()


def test_example_meta_json_has_no_secret():
    assert "VIDEOCAM_SIGNING_KEY" not in json.dumps(WorkerConfig().model_dump(mode="json"))
