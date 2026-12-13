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
