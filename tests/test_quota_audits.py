"""Plateformes : quota YouTube partagé par le projet Google, démarches (audits) détectées automatiquement."""

import time
from datetime import datetime
from zoneinfo import ZoneInfo

import httpx
import pytest

pytest.importorskip("fastapi")

from videocam.config import AccountConfig, PublisherConfig  # noqa: E402
from videocam.publisher import platforms  # noqa: E402
from videocam.publisher.platforms import AccountError, PermanentError  # noqa: E402
from videocam.publisher.server import Publisher  # noqa: E402


def _pub(tmp_path, accounts, **extra) -> Publisher:
    return Publisher(PublisherConfig.model_validate({"data_dir": str(tmp_path / "pub"), "accounts": accounts,
                                                     "analytics": {"enabled": False}} | extra))


def _noon(day=2, hh=12, mm=5):
    return datetime(2026, 12, day, hh, mm, tzinfo=ZoneInfo("Europe/Paris")).timestamp()


YT = {"platform": "youtube", "slots": ["12:00"], "max_per_day": 3, "min_gap_minutes": 0}


def test_youtube_quota_is_shared_by_the_project_and_fairly_split(tmp_path, monkeypatch):
    pub = _pub(tmp_path, [YT | {"name": "yt-a"}, YT | {"name": "yt-b"}], one_account_per_platform=False,
               youtube_quota={"uploads_per_day": 3})
    now = _noon()
    pub.clock = lambda: now
    for i in range(2):  # yt-a a déjà publié deux fois aujourd'hui
        pub.enqueue(f"old{i}.mp4", {"title": f"o{i}", "score": 10, "clip_key": f"o{i}", "accounts": ["yt-a"]})
    for j in pub.store.list_jobs():
        pub.store.conn.execute("UPDATE jobs SET status='done', published_at=? WHERE id=?", (now - 3600, j["id"]))
    pub.store.conn.commit()
    pub.store.add_usage(platforms.pacific_day(now), "youtube.uploads", 2)
    pub.enqueue("new.mp4", {"title": "Nouveau", "score": 90, "clip_key": "n"})
    published = []
    monkeypatch.setattr(pub, "publish", lambda acc, job: published.append(acc.name) or
                        {"id": "v", "privacy": "public", "requested_privacy": "public"})
    assert len(pub.tick(now)) == 1                                   # 1 seul envoi restant pour tout le projet
    for fut in pub._inflight.values():
        fut.result(5)
    assert published == ["yt-b"]                                     # le compte le moins servi passe d'abord
    assert pub.youtube_quota_left(now) == 0 and pub.status()["youtube_quota"]["uploads"] == 3
    tomorrow = _noon(day=3)
    assert pub.youtube_quota_left(tomorrow) == 3                     # remis à zéro à minuit (Pacifique)


def test_quota_exceeded_on_one_account_blocks_all_youtube_accounts(tmp_path, monkeypatch):
    pub = _pub(tmp_path, [YT | {"name": "yt-a"}, YT | {"name": "yt-b"}], one_account_per_platform=False)
    now = time.time()
    pub.enqueue("c.mp4", {"title": "c", "score": 80, "clip_key": "c"})

    def quota(acc, job):
        raise AccountError("quota YouTube épuisé (quotaExceeded)", 3600)

    monkeypatch.setattr(pub, "publish", quota)
    job = next(j for j in pub.store.list_jobs() if j["account"] == "yt-a")
    pub.run_job(pub.cfg.account("yt-a"), pub.store.job(job["id"]))
    assert pub.youtube_quota_left(now) == 0                          # vaut pour tout le projet


def test_audits_are_detected_from_platform_answers(tmp_path):
    pub = _pub(tmp_path, [])
    sent = []
    pub.notifier.send = lambda event, title, msg, **kw: sent.append((event, kw.get("key"))) or True
    tt, yt, ig = (AccountConfig(name=n, platform=p) for n, p in (("tt", "tiktok"), ("yt", "youtube"),
                                                                ("ig", "instagram")))
    pub.detect_audits(tt, result={"privacy_options": ["SELF_ONLY"]})
    pub.detect_audits(tt, result={"privacy_options": ["SELF_ONLY"]})
    assert sent == [("audit_required", "audit:tiktok")]              # une seule notification
    pub.detect_audits(yt, result={"requested_privacy": "public", "privacy": "private"})
    pub.detect_audits(ig, error="publication : (#10) Application does not have permission for this action")
    audits = {a["key"]: a for a in pub.audits()}
    assert {k: a["status"] for k, a in audits.items()} == {"tiktok": "required", "youtube": "required",
                                                           "instagram": "required"}
    assert audits["youtube"]["link"].startswith("https://support.google.com/youtube/")
    pub.detect_audits(tt, result={"privacy_options": ["PUBLIC_TO_EVERYONE", "SELF_ONLY"]})
    pub.detect_audits(yt, result={"requested_privacy": "public", "privacy": "public"})
    assert {a["key"]: a["status"] for a in pub.audits()}["tiktok"] == "ok"
    pub.detect_audits(tt, error="TikTok : unaudited_client_can_only_post_to_private_accounts")
    assert {a["key"]: a["status"] for a in pub.audits()}["tiktok"] == "required"
    pub.store.add_usage(platforms.pacific_day(), "youtube.uploads", 85)
    pub.detect_audits(yt, result={"requested_privacy": "public", "privacy": "public"})
    assert {a["key"]: a["status"] for a in pub.audits()}["youtube_quota"] == "required"


def test_run_job_feeds_audits_and_dashboard_shows_the_checklist(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    cfg = tmp_path / "publisher.yaml"
    cfg.write_text(f"data_dir: {tmp_path / 'pub'}\npoll_seconds: 3600\npublic_base_url: http://testserver\n"
                   "accounts:\n  - name: ig\n    platform: instagram\n  - name: yt\n    platform: youtube\n",
                   encoding="utf-8")
    monkeypatch.setenv("VIDEOCAM_PUBLISHER_CONFIG", str(cfg))
    monkeypatch.setenv("VIDEOCAM_TOKEN", "secret")
    from videocam.publisher import server

    with TestClient(server.app) as client:
        pub = server.publisher
        pub.enqueue("c.mp4", {"title": "c", "score": 80, "clip_key": "c"})

        def refuse(acc, job):
            raise PermanentError("création du conteneur Instagram : (#10) Application does not have permission")

        monkeypatch.setattr(pub, "publish", refuse)
        job = next(j for j in pub.store.list_jobs() if j["account"] == "ig")
        pub.run_job(pub.cfg.account("ig"), pub.store.job(job["id"]))
        client.post("/login", data={"token": "secret", "next": "/dashboard"})
        dash = client.get("/dashboard").text
        assert "À faire de ton côté" in dash and "Examen de l&#x27;app par Meta" in dash
        assert "Quota YouTube du projet : 0/100" in dash


def test_tiktok_result_reports_the_privacy_options(tmp_path, monkeypatch):
    from videocam.publisher.store import Store

    store = Store(tmp_path / "p.db")
    store.save_token("tt", {"access_token": "tok", "refresh_token": "r", "expires_at": 4e9})

    def handler(req):
        path = req.url.path
        if path.endswith("/creator_info/query/"):
            return httpx.Response(200, json={"data": {"privacy_level_options": ["SELF_ONLY"]}, "error": {"code": "ok"}})
        if path.endswith("/video/init/"):
            return httpx.Response(200, json={"data": {"publish_id": "p", "upload_url": "https://up/x"},
                                             "error": {"code": "ok"}})
        return httpx.Response(200, json={"data": {"status": "PUBLISH_COMPLETE", "publicaly_available_post_id": []},
                                         "error": {"code": "ok"}})

    real = httpx.Client
    monkeypatch.setattr(platforms.httpx, "Client", lambda **kw: real(transport=httpx.MockTransport(handler), **kw))
    monkeypatch.setattr(platforms.httpx, "put", lambda url, **kw: httpx.Response(201))
    clip = tmp_path / "c.mp4"
    clip.write_bytes(b"\x00" * 1000)
    res = platforms.publish_tiktok(clip, {"caption": "c"}, AccountConfig(name="tt", platform="tiktok"), store, 10)
    assert res["privacy_options"] == ["SELF_ONLY"]
    assert platforms.pacific_day(_noon(day=2, hh=8)) == "2026-12-01"  # 8 h à Paris = la veille en Californie
