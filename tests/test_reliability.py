"""Tests de fiabilité : concurrence SQLite, arrêt propre, nettoyage des téléchargements partiels."""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from videocam import ingest
from videocam.config import IngestConfig, WorkerConfig
from videocam.db import WorkerDB
from videocam.models import VideoMeta
from videocam.pipeline import Pipeline


def test_worker_db_concurrency_and_busy_timeout(tmp_path):
    db = WorkerDB(tmp_path / "state.db")
    timeout = db.conn.execute("PRAGMA busy_timeout").fetchone()[0]
    assert timeout == 5000

    errors: list[Exception] = []

    def worker(i: int) -> None:
        try:
            vid = f"v{i}"
            db.set_video(vid, f"https://youtu.be/{vid}", "pending", title=f"T{i}")
            db.count_attempt(vid)
            assert db.video_status(vid) == "pending"
            assert db.should_process(vid, max_attempts=3)
            cid = db.add_clip(vid, 0.0, 10.0, tmp_path / f"c{i}.mp4", {"title": f"Clip {i}"})
            _ = db.unshipped_clips()
            db.mark_shipped(cid)
            db.set_video(vid, f"https://youtu.be/{vid}", "done")
        except Exception as exc:
            errors.append(exc)

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(worker, range(40)))

    assert errors == []
    assert db.unshipped_clips() == []
    assert db.video_status("v39") == "done"


def test_store_busy_timeout(tmp_path):
    pytest.importorskip("fastapi")
    from videocam.publisher.store import Store

    store = Store(tmp_path / "publisher.db")
    assert store.conn.execute("PRAGMA busy_timeout").fetchone()[0] == 5000


def test_duplicate_job_returns_its_own_id_after_another_insert(tmp_path):
    from videocam.publisher.store import Store

    store = Store(tmp_path / "publisher.db")
    clip = store.add_clip("test.mp4", {})
    original = store.add_job(clip, "yt-main", status="pending_review")
    assert store.add_job(clip, "tt-main") != original
    assert store.add_job(clip, "yt-main") == original
    jobs = store.jobs_for_clip(clip)
    assert len(jobs) == 2
    assert next(job["status"] for job in jobs if job["id"] == original) == "pending_review"


def test_pipeline_graceful_stop(tmp_path, monkeypatch):
    cfg = WorkerConfig.model_validate({"workdir": str(tmp_path / "data")})
    pipe = Pipeline(cfg)
    runs = threading.Event()
    monkeypatch.setattr(pipe, "run_once", lambda: runs.set())

    t = threading.Thread(target=pipe.run_forever, daemon=True)
    t.start()
    assert runs.wait(timeout=2.0)
    t0 = time.monotonic()
    pipe.stop()
    t.join(timeout=2.0)
    assert not t.is_alive()
    assert time.monotonic() - t0 < 1.5


def test_publisher_stop_waits_for_inflight_upload(tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    from datetime import datetime
    from zoneinfo import ZoneInfo

    from videocam.config import PublisherConfig
    from videocam.publisher.server import Publisher

    pub = Publisher(PublisherConfig.model_validate({
        "data_dir": str(tmp_path / "pub"),
        "timezone": "Europe/Paris",
        "accounts": [{"name": "yt-a", "platform": "youtube", "slots": ["12:00"], "max_per_day": 2}],
    }))
    pub.enqueue("clip.mp4", {"title": "In flight", "score": 90, "clip_key": "v:1"})

    started = threading.Event()
    finished = threading.Event()

    def slow_publish(acc, job):
        started.set()
        time.sleep(0.25)
        finished.set()
        return {"id": "yt123", "url": "https://youtube.com/shorts/yt123"}

    monkeypatch.setattr(pub, "publish", slow_publish)
    noon = datetime(2026, 12, 2, 12, 5, tzinfo=ZoneInfo("Europe/Paris")).timestamp()
    pub.clock = lambda: noon
    assert len(pub.tick(noon)) == 1
    assert started.wait(timeout=2.0)

    pub.stop(timeout=5.0)
    assert finished.is_set()
    jobs = pub.store.list_jobs()
    assert jobs[0]["status"] == "done"


def test_download_sections_cleans_up_partial_files(tmp_path, monkeypatch):
    meta = VideoMeta("vid123", "https://youtu.be/vid123", "T", "C", "", 600.0)
    out_dir = tmp_path / "media"
    out_dir.mkdir()
    existing = out_dir / "vid123.audio.m4a"
    existing.write_bytes(b"keep-audio")

    # Cas 1 : seulement 1/2 sections téléchargées
    def partial_extract(url, opts, attempts=3):
        p1 = out_dir / "vid123.video.10-40.mp4"
        p1.write_bytes(b"partial-1")
        (out_dir / "vid123.video.100-130.mp4.part").write_bytes(b"partial-2")
        return {"requested_downloads": [{"filepath": str(p1), "section_start": 10.0, "section_end": 40.0}]}

    monkeypatch.setattr(ingest, "_extract_with_retry", partial_extract)
    with pytest.raises(RuntimeError, match="1/2 sections"):
        ingest.download_sections(meta, [(10.0, 40.0), (100.0, 130.0)], out_dir, IngestConfig())
    assert list(out_dir.glob("vid123.video.*")) == []
    assert existing.exists()

    # Cas 2 : exception en cours de téléchargement
    def failing_extract(url, opts, attempts=3):
        (out_dir / "vid123.video.10-40.mp4.part").write_bytes(b"partial")
        raise RuntimeError("network drop")

    monkeypatch.setattr(ingest, "_extract_with_retry", failing_extract)
    with pytest.raises(RuntimeError, match="network drop"):
        ingest.download_sections(meta, [(10.0, 40.0)], out_dir, IngestConfig())
    assert list(out_dir.glob("vid123.video.*")) == []


def test_transcribe_cache_invalidates_on_model_or_language_change(tmp_path, monkeypatch):
    from videocam import transcribe as tr_mod
    from videocam.config import TranscribeConfig

    calls: list[tuple[str, str | None]] = []

    class FakeModel:
        def __init__(self, name):
            self.name = name

        def transcribe(self, path, **kwargs):
            calls.append((self.name, kwargs.get("language")))
            w = type("W", (), {"start": 0.0, "end": 0.5, "word": "bonjour"})()
            seg = type("S", (), {"start": 0.0, "end": 0.5, "text": "bonjour", "words": [w]})()
            info = type("I", (), {"language": kwargs.get("language") or "fr", "duration": 1.0})()
            return [seg], info

    monkeypatch.setattr(tr_mod, "_resolve_device", lambda cfg: ("cpu", "int8"))
    monkeypatch.setattr(tr_mod, "_load_model", lambda name, d, c, b: FakeModel(name))

    audio = tmp_path / "a.m4a"
    audio.write_bytes(b"fake")
    cache = tmp_path / "cache.json"

    cfg1 = TranscribeConfig(model="large-v3-turbo")
    tr_mod.transcribe(audio, cfg1, language="fr", cache=cache)
    assert len(calls) == 1
    # Même config -> hit cache
    tr_mod.transcribe(audio, cfg1, language="fr", cache=cache)
    assert len(calls) == 1
    # Changement de langue -> invalidation
    tr_mod.transcribe(audio, cfg1, language="en", cache=cache)
    assert len(calls) == 2
    # Changement de modèle -> invalidation
    cfg2 = TranscribeConfig(model="medium")
    tr_mod.transcribe(audio, cfg2, language="en", cache=cache)
    assert len(calls) == 3


def test_config_validation_rejects_invalid_values():
    from pydantic import ValidationError

    from videocam.config import HighlightsConfig, PlatformSchedule, RenderConfig, SourcesConfig, SubtitleStyle

    # HH:MM invalides
    for bad in ("25:00", "9:00", "12:60", "midi"):
        with pytest.raises(ValidationError):
            PlatformSchedule(slots=[bad])
        with pytest.raises(ValidationError):
            PlatformSchedule(window=(bad, "23:00"))
    # Couleurs #RRGGBB invalides
    for bad_col in ("#FFF", "yellow", "#GGGGGG", "FFE600"):
        with pytest.raises(ValidationError):
            SubtitleStyle(color=bad_col)
        with pytest.raises(ValidationError):
            SubtitleStyle(highlight_color=bad_col)
    # min_duration >= max_duration
    with pytest.raises(ValidationError):
        HighlightsConfig(min_duration=60.0, max_duration=60.0)
    with pytest.raises(ValidationError):
        HighlightsConfig(min_duration=70.0, max_duration=30.0)
    with pytest.raises(ValidationError):
        SourcesConfig(min_duration_s=500, max_duration_s=300)
    # Bornes numériques
    with pytest.raises(ValidationError):
        HighlightsConfig(min_score=105)
    with pytest.raises(ValidationError):
        RenderConfig(workers=0)
    with pytest.raises(ValidationError):
        RenderConfig(quality=60)


def test_doctor_checks_font_and_disk_space(tmp_path):
    from typer.testing import CliRunner

    from videocam.cli import app

    res = CliRunner().invoke(app, ["doctor", "--config", str(tmp_path / "missing.yaml")])
    assert res.exit_code == 0, res.output
    assert "espace disque libre" in res.output
    assert "police sous-titres (Montserrat)" in res.output


def test_example_configs_validate_cleanly():
    from pathlib import Path

    from videocam.config import load_publisher_config, load_worker_config

    root = Path(__file__).parent.parent
    w = load_worker_config(root / "config.example.yaml")
    p = load_publisher_config(root / "publisher.example.yaml")
    assert w.highlights.prompt_caching == "auto"
    assert w.render.subtitles.safe_zones is True
    assert len(p.accounts) == 3


