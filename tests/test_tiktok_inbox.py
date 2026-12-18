"""Lot 2 : mode TikTok « inbox » (brouillons à finaliser dans l'appli), réponses HTTP simulées."""

import json

import httpx
import pytest

pytest.importorskip("fastapi")

from videocam.config import AccountConfig, PublisherConfig  # noqa: E402
from videocam.publisher import platforms  # noqa: E402
from videocam.publisher.platforms import AccountError  # noqa: E402
from videocam.publisher.store import Store  # noqa: E402

REAL_CLIENT = httpx.Client
INBOX = AccountConfig(name="tt-draft", platform="tiktok", tiktok_mode="inbox", max_per_day=3)


def mock_http(monkeypatch, handler):
    seen: list[httpx.Request] = []

    def wrapped(req):
        seen.append(req)
        return handler(req)

    monkeypatch.setattr(platforms.httpx, "Client",
                        lambda **kw: REAL_CLIENT(transport=httpx.MockTransport(wrapped), **kw))
    monkeypatch.setattr(platforms.httpx, "put", lambda url, **kw: httpx.Response(201))
    return seen


def _store(tmp_path, scopes=("user.info.basic", "video.upload", "video.list")):
    store = Store(tmp_path / "p.db")
    store.save_token(INBOX.name, {"access_token": "tok", "refresh_token": "r", "expires_at": 4e9,
                                  "scopes": list(scopes)})
    return store


def _ok(data):
    return httpx.Response(200, json={"data": data, "error": {"code": "ok"}})


def test_authorize_url_requests_video_upload_in_inbox_mode(monkeypatch):
    monkeypatch.setenv("TIKTOK_CLIENT_KEY", "k")
    inbox_url = platforms.authorize_url(INBOX, "https://vps/oauth/tiktok/callback", "st")
    direct_url = platforms.authorize_url(AccountConfig(name="tt", platform="tiktok"), "https://vps/cb", "st")
    assert "video.upload" in inbox_url and "video.publish" not in inbox_url and "video.list" in inbox_url
    assert "video.publish" in direct_url and "video.upload" not in direct_url


def test_inbox_publish_uses_inbox_endpoint_without_post_info(tmp_path, monkeypatch):
    clip = tmp_path / "c.mp4"
    clip.write_bytes(b"\x00" * 2048)

    def handler(req):
        if req.url.path == "/v2/post/publish/inbox/video/init/":
            body = json.loads(req.content)
            assert set(body) == {"source_info"} and body["source_info"]["video_size"] == 2048
            return _ok({"publish_id": "v_inbox_1", "upload_url": "https://up.tiktok/x"})
        if req.url.path == "/v2/post/publish/status/fetch/":
            return _ok({"status": "SEND_TO_USER_INBOX"})
        return httpx.Response(404, json={"error": {"code": "not_found"}})

    seen = mock_http(monkeypatch, handler)
    res = platforms.publish_tiktok(clip, {"caption": "Ma légende #tag"}, INBOX, _store(tmp_path), duration=30)
    assert res == {"id": None, "publish_id": "v_inbox_1", "mode": "inbox", "draft": True,
                   "caption": "Ma légende #tag"}
    paths = [r.url.path for r in seen]
    assert "/v2/post/publish/creator_info/query/" not in paths and "/v2/post/publish/video/init/" not in paths


def test_inbox_pending_limit_pauses_account(tmp_path, monkeypatch):
    clip = tmp_path / "c.mp4"
    clip.write_bytes(b"\x00" * 10)
    mock_http(monkeypatch, lambda req: httpx.Response(403, json={"error": {
        "code": "spam_risk_too_many_pending_share", "message": "too many pending"}}))
    with pytest.raises(AccountError) as e:
        platforms.publish_tiktok(clip, {"caption": "c"}, INBOX, _store(tmp_path))
    assert e.value.pause_s >= 3600 and not e.value.reconnect


def test_check_inbox_account(tmp_path, monkeypatch):
    def handler(req):
        assert req.url.path == "/v2/user/info/"
        return _ok({"user": {"open_id": "o1", "display_name": "Bdex"}})

    mock_http(monkeypatch, handler)
    res = platforms.check_account(INBOX, _store(tmp_path))
    assert res["ok"] and "Bdex" in res["detail"] and "brouillon" in res["detail"]
    busy = INBOX.model_copy(update={"max_per_day": 8})
    assert "5 brouillons" in platforms.check_account(busy, _store(tmp_path / "b"))["detail"]
    # connecté avant le passage en inbox (droits du mode direct) : reconnexion demandée
    res = platforms.check_account(INBOX, _store(tmp_path / "old", scopes=("user.info.basic", "video.publish")))
    assert not res["ok"] and "reconnexion nécessaire" in res["detail"] and "video.upload" in res["detail"]


def _publisher(tmp_path):
    from videocam.publisher.server import Publisher

    return Publisher(PublisherConfig.model_validate({
        "data_dir": str(tmp_path / "pub"), "public_base_url": "https://vps.test", "timezone": "Europe/Paris",
        "analytics": {"enabled": True},
        "accounts": [{"name": "tt-draft", "platform": "tiktok", "tiktok_mode": "inbox", "slots": ["12:00"]}]}))


def test_draft_notifies_caption_and_shows_in_dashboard(tmp_path, monkeypatch):
    from datetime import datetime
    from zoneinfo import ZoneInfo

    pub = _publisher(tmp_path)
    events: list[tuple[str, str]] = []
    monkeypatch.setattr(pub.notifier, "send", lambda ev, title, msg, **kw: events.append((ev, msg)) or True)
    monkeypatch.setattr(pub, "publish", lambda acc, job: {"id": None, "publish_id": "v1", "mode": "inbox",
                                                          "draft": True, "caption": "Légende à coller #x"})
    pub.enqueue("a.mp4", {"title": "Clip", "score": 90})
    noon = datetime(2026, 12, 2, 12, 5, tzinfo=ZoneInfo("Europe/Paris")).timestamp()
    pub.clock = lambda: noon
    assert len(pub.tick(noon)) == 1
    pub._inflight["tt-draft"].result()
    assert events and events[0][0] == "tiktok_draft" and "Légende à coller #x" in events[0][1]
    assert pub.status()["accounts"][0]["tiktok_mode"] == "inbox"
    assert pub.store.list_jobs()[0]["result"]["draft"] is True


def test_dashboard_renders_draft(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    cfg = tmp_path / "publisher.yaml"
    cfg.write_text(f"data_dir: {tmp_path / 'pub'}\npoll_seconds: 3600\npublic_base_url: http://testserver\n"
                   "accounts:\n  - name: tt-draft\n    platform: tiktok\n    tiktok_mode: inbox\n", encoding="utf-8")
    monkeypatch.setenv("VIDEOCAM_PUBLISHER_CONFIG", str(cfg))
    monkeypatch.setenv("VIDEOCAM_TOKEN", "secret")
    from videocam.publisher import server

    with TestClient(server.app) as client:
        c = server.publisher.store.add_clip("a.mp4", {"title": "Clip brouillon", "score": 80})
        j = server.publisher.store.add_job(c, "tt-draft")
        server.publisher.store.finish(j, {"id": None, "publish_id": "v1", "mode": "inbox", "draft": True,
                                          "caption": "Légende <copiable>"}, 1)
        client.post("/login", data={"token": "secret"})
        dash = client.get("/dashboard").text
        assert "(brouillons)" in dash and "brouillon TikTok" in dash
        assert "Légende &lt;copiable&gt;" in dash


def test_sync_analytics_picks_up_published_drafts(tmp_path, monkeypatch):
    pub = _publisher(tmp_path)
    pub.store.save_token("tt-draft", {"access_token": "t", "refresh_token": "r", "expires_at": 4e9,
                                      "scopes": ["video.upload", "video.list"]})
    jobs = []
    for pid in ("posted", "pending", "cancelled"):
        j = pub.store.add_job(pub.store.add_clip(f"{pid}.mp4", {"title": pid}), "tt-draft")
        pub.store.finish(j, {"id": None, "publish_id": pid, "mode": "inbox", "draft": True, "caption": "c"}, 1)
        jobs.append(j)
    statuses = {"posted": {"status": "PUBLISH_COMPLETE", "publicaly_available_post_id": [7400000000000000001]},
                "pending": {"status": "SEND_TO_USER_INBOX"},
                "cancelled": {"status": "FAILED", "fail_reason": "publish_cancelled"}}
    monkeypatch.setattr(platforms, "tiktok_publish_status", lambda acc, store, pid: statuses[pid])
    asked = []
    monkeypatch.setattr(platforms, "fetch_metrics", lambda acc, rids, store, **kw: asked.append(rids) or {
        "7400000000000000001": {"views": 42, "likes": 4, "comments": 1}})
    assert pub.sync_analytics() == 1
    assert asked == [["7400000000000000001"]]
    res = {j["id"]: j["result"] for j in pub.store.list_jobs()}
    assert res[jobs[0]]["id"] == "7400000000000000001" and res[jobs[0]]["draft"] is False
    assert "caption" not in res[jobs[0]]
    assert res[jobs[1]]["draft"] is True
    assert "publish_cancelled" in res[jobs[2]]["metrics_unavailable"]


def test_config_tiktok_mode():
    from pydantic import ValidationError

    assert AccountConfig(name="t", platform="tiktok").tiktok_mode == "direct"
    with pytest.raises(ValidationError):
        AccountConfig(name="t", platform="tiktok", tiktok_mode="brouillon")
    legacy = PublisherConfig.model_validate({"tiktok": {"tiktok_mode": "inbox"}})
    assert legacy.account("tiktok").tiktok_mode == "inbox"
