"""Maintenance autonome : yt-dlp (canari, retour arrière), blocages YouTube, budget LLM, disque, jetons,
sauvegardes chiffrées."""

import os
import subprocess
import time
from pathlib import Path

import pytest

from videocam import maintenance
from videocam.config import WorkerConfig
from videocam.maintenance import backoff_hours, disk_cleanup, is_bot_block, update_ytdlp

BOT = "ERROR: [youtube] abc: Sign in to confirm you're not a bot. Use --cookies-from-browser"


def test_bot_block_detection_and_backoff():
    assert is_bot_block(RuntimeError(BOT)) and is_bot_block("HTTP Error 429: Too Many Requests")
    assert not is_bot_block("Video unavailable. This video is private")
    assert [backoff_hours(n) for n in (1, 2, 3, 6, 10)] == [1, 2, 4, 24, 24]


class Runner:
    def __init__(self, canary_ok=True, pip_ok=True):
        self.calls, self.canary_ok, self.pip_ok = [], canary_ok, pip_ok

    def __call__(self, cmd, timeout):
        self.calls.append(cmd)
        if "pip" in cmd:
            return subprocess.CompletedProcess(cmd, 0 if self.pip_ok else 1, "", "erreur pip")
        return subprocess.CompletedProcess(cmd, 0 if self.canary_ok else 1, '{"id": "x"}' if self.canary_ok else "",
                                           "" if self.canary_ok else BOT)


def test_ytdlp_update_keeps_new_version_only_if_the_canary_passes():
    run = Runner()
    res = update_ytdlp("https://y/v", run=run, latest="2026.12.10", current="2026.11.01", cookies_file="c.txt")
    assert res == {"action": "updated", "previous": "2026.11.01", "current": "2026.12.10"}
    assert run.calls[0][-1] == "yt-dlp[default]==2026.12.10" and "--cookies" in run.calls[1]

    run = Runner(canary_ok=False)
    res = update_ytdlp("https://y/v", run=run, latest="2026.12.10", current="2026.11.01")
    assert res["action"] == "rolled_back" and res["rejected"] == "2026.12.10" and "not a bot" in res["error"]
    assert run.calls[-1][-1] == "yt-dlp[default]==2026.11.01"            # retour à la version précédente

    assert update_ytdlp("u", run=Runner(), latest="1.0", current="1.0")["action"] == "none"
    assert update_ytdlp("u", run=Runner(pip_ok=False), latest="2.0", current="1.0")["action"] == "failed"


def test_disk_cleanup_respects_ages_cap_and_unshipped_clips(tmp_path):
    now = time.time()

    def mk(rel, days, size=1000):
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"x" * size)
        os.utime(p, (now - days * 86400, now - days * 86400))
        return p

    old_work, new_work = mk("work/a.ass", 2), mk("work/b.ass", 0.1)
    old_media = mk("media/src.mp4", 3)
    old_rejected = mk("clips/rejected/r.mp4", 20)
    unshipped = mk("clips/pas-envoye.mp4", 30, 5000)
    shipped = mk("clips/envoye.mp4", 10, 5000)
    transcript = mk("transcripts/t.json", 5, 5000)
    res = disk_cleanup(tmp_path, max_gb=12000 / 1024 ** 3, keep_paths={str(unshipped)}, keep_media=False, now=now)
    assert not old_work.exists() and new_work.exists() and not old_media.exists() and not old_rejected.exists()
    assert unshipped.exists()                                            # jamais un clip pas encore envoyé
    assert not shipped.exists() and transcript.exists()                  # plafond : le plus ancien part d'abord
    assert res["removed"] == 4 and res["total_gb"] <= 12000 / 1024 ** 3


def _pipe(tmp_path, **extra):
    from videocam.pipeline import Pipeline

    return Pipeline(WorkerConfig.model_validate({"workdir": str(tmp_path / "w"), "sources": {
        "channels": [{"url": "https://www.youtube.com/@a", "rights": "own"}],
        "local_dirs": [{"path": str(tmp_path / "videos"), "rights": "own"}]}} | extra))


def test_bot_block_pauses_youtube_sources_and_raises_an_alert(tmp_path):
    pipe = _pipe(tmp_path)
    pipe.note_ytdlp_error(RuntimeError(BOT))
    assert pipe.youtube_paused() and pipe._update_now
    assert [type(s).__name__ for s in pipe.plan_sources()] == ["LocalSource"]
    alert = pipe.heartbeat_state()["alerts"][0]
    assert alert["kind"] == "youtube_bot_check" and "1 h" in alert["message"]
    pipe.note_ytdlp_error(RuntimeError(BOT))
    assert "2 h" in pipe.alerts["youtube_bot_check"]["message"]
    pipe.note_ytdlp_error(RuntimeError("Video unavailable"))            # autre erreur : rien de plus
    assert pipe._bot_strikes == 2
    pipe.note_ytdlp_success()
    assert pipe.alerts == {}


def test_llm_budget_stops_production(tmp_path):
    pipe = _pipe(tmp_path, highlights={"budget_daily_usd": 1.0, "budget_monthly_usd": 20.0})
    pipe.db.record_llm_usage("v", "m", estimated_cost_usd=0.6)
    assert pipe.budget_exceeded() is None and len(pipe.plan_sources()) == 2
    pipe.db.record_llm_usage("v", "m", estimated_cost_usd=0.5)
    assert "budget LLM du jour" in pipe.budget_exceeded() and pipe.plan_sources() == []
    hb = pipe.heartbeat_state()
    assert hb["llm_cost"]["today"] == pytest.approx(1.1) and hb["alerts"][0]["kind"] == "llm_budget"


def test_maintenance_updates_ytdlp_on_schedule_and_after_a_block(tmp_path, monkeypatch):
    from videocam import pipeline as pipeline_mod

    pipe = _pipe(tmp_path)
    calls = []
    results = [{"action": "rolled_back", "current": "1.0", "rejected": "2.0", "error": "canari"},
               {"action": "updated", "previous": "1.0", "current": "2.1"}]
    monkeypatch.setattr(pipeline_mod, "update_ytdlp", lambda url, cookies_file=None: calls.append(url) or results.pop(0))
    now = time.time()
    pipe.maintenance(now)
    assert calls == ["https://www.youtube.com/watch?v=jNQXAC9IVRw"] and "refusée" in pipe.alerts["ytdlp"]["message"]
    pipe.maintenance(now + 3600)                                         # pas encore l'heure
    assert len(calls) == 1
    pipe.note_ytdlp_error(RuntimeError(BOT))
    pipe.maintenance(now + 7 * 3600)                                     # blocage : vérification anticipée
    assert len(calls) == 2 and pipe.restart_requested and "ytdlp" not in pipe.alerts
    assert pipe.db.get_state("cleanup")["at"] == now                     # ménage quotidien fait

    stops = []
    monkeypatch.setattr(pipe, "run_once", lambda: stops.append(1))
    monkeypatch.setattr(pipe, "send_heartbeat", lambda: None)
    pipe.run_forever()                                                   # s'arrête pour redémarrer sur le nouveau yt-dlp
    assert stops == [1]


def _pub(tmp_path, accounts, **extra):
    from videocam.config import PublisherConfig
    from videocam.publisher.server import Publisher

    return Publisher(PublisherConfig.model_validate({"data_dir": str(tmp_path / "pub"), "accounts": accounts,
                                                     "analytics": {"enabled": False}} | extra))


def test_token_expiry_alerts_after_trying_to_renew(tmp_path, monkeypatch):
    from videocam.publisher import platforms

    pub = _pub(tmp_path, [{"name": "tt", "platform": "tiktok"}, {"name": "tt2", "platform": "tiktok"},
                          {"name": "ig", "platform": "instagram"}, {"name": "yt", "platform": "youtube"}])
    now = time.time()
    pub.store.save_token("tt", {"access_token": "a", "refresh_expires_at": now + 3 * 86400})
    pub.store.save_token("tt2", {"access_token": "a", "refresh_expires_at": now + 60 * 86400})
    pub.store.save_token("ig", {"access_token": "a", "user_id": "1", "expires_at": now + 5 * 86400})
    pub.store.save_token("yt", {"refresh_token": "r"})
    sent = []
    pub.notifier.send = lambda event, title, msg, **kw: sent.append((event, title)) or True

    def renew(acc, store):
        store.save_token(acc.name, store.get_token(acc.name) | {"expires_at": now + 60 * 86400})
        return {}

    monkeypatch.setattr(platforms, "_instagram_token", renew)
    assert pub.check_token_expiry(now) == ["tt"]                          # Instagram renouvelé, rien à signaler
    assert sent == [("token_expiring", "Connexion de tt à renouveler")]
    pub.store.save_token("ig", {"access_token": "a", "user_id": "1", "expires_at": now + 2 * 86400})
    monkeypatch.setattr(platforms, "_instagram_token", lambda acc, store: (_ for _ in ()).throw(RuntimeError("190")))
    assert pub.check_token_expiry(now) == ["tt", "ig"]


def test_encrypted_daily_backup_and_restore(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from videocam.cli import app

    monkeypatch.setenv("VIDEOCAM_BACKUP_KEY", "cle-de-sauvegarde")
    pub = _pub(tmp_path, [{"name": "tt", "platform": "tiktok"}], backup={"keep": 2})
    now = time.time()
    first = pub.backup(now)
    assert first is not None and first.suffixes[-2:] == [".db", ".enc"]
    assert b"SQLite format" not in first.read_bytes()                      # chiffrée
    assert pub.backup(now + 3600) is None                                  # une fois par jour
    for d in (1, 2, 3):
        pub.backup(now + d * 86400 + 1)
    assert len(list((tmp_path / "pub" / "backups").glob("*.enc"))) == 2    # rotation
    latest = sorted((tmp_path / "pub" / "backups").glob("*.enc"))[-1]
    out = tmp_path / "restaure.db"
    res = CliRunner().invoke(app, ["restore-backup", str(latest), str(out)])
    assert res.exit_code == 0, res.output
    import sqlite3
    assert sqlite3.connect(out).execute("SELECT name FROM accounts").fetchall() == [("tt",)]
    monkeypatch.setenv("VIDEOCAM_BACKUP_KEY", "mauvaise")
    assert CliRunner().invoke(app, ["restore-backup", str(latest), str(out)]).exit_code != 0


def test_worker_alerts_become_notifications_and_vps_disk_is_watched(tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    cfg = tmp_path / "publisher.yaml"
    cfg.write_text(f"data_dir: {tmp_path / 'pub'}\npoll_seconds: 3600\npublic_base_url: https://vps.test\n"
                   "min_free_gb: 100000\n", encoding="utf-8")
    monkeypatch.setenv("VIDEOCAM_PUBLISHER_CONFIG", str(cfg))
    monkeypatch.setenv("VIDEOCAM_TOKEN", "secret")
    from videocam.publisher import server

    with TestClient(server.app) as client:
        pub = server.publisher
        sent = []
        pub.notifier.send = lambda event, title, msg, **kw: sent.append((event, title, kw.get("key"))) or True
        state = {"name": "pc", "alerts": [{"kind": "youtube_bot_check", "message": "bloqué", "since": 123}]}
        client.post("/api/worker/heartbeat", headers={"Authorization": "Bearer secret"}, json=state)
        relayed = [x for x in sent if x[0] == "worker_alert"]   # (la boucle du VPS tourne aussi en fond)
        assert relayed[0][1] == "PC pc : youtube_bot_check" and relayed[0][2].endswith(":123")
        pub.check_disk()
        assert sent[-1][0] == "vps_disk"


def test_backup_without_any_key_is_skipped(tmp_path, monkeypatch):
    for k in ("VIDEOCAM_BACKUP_KEY", "VIDEOCAM_SIGNING_KEY", "VIDEOCAM_TOKEN"):
        monkeypatch.delenv(k, raising=False)
    assert _pub(tmp_path, []).backup() is None
    assert not Path(tmp_path / "pub" / "backups").exists()
    assert maintenance.free_gb(tmp_path) > 0
