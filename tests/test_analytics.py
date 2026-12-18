"""Lot 1 : statistiques YouTube (clé API), TikTok (video.list), Instagram (insights), réponses HTTP simulées."""

import json

import httpx
import pytest

pytest.importorskip("fastapi")

from videocam.config import AccountConfig, PublisherConfig  # noqa: E402
from videocam.publisher import platforms  # noqa: E402
from videocam.publisher.platforms import MetricsError  # noqa: E402
from videocam.publisher.store import Store  # noqa: E402

REAL_CLIENT = httpx.Client


def mock_http(monkeypatch, handler):
    """Toutes les requêtes httpx.Client de platforms passent par `handler` ; renvoie la liste des requêtes."""
    seen: list[httpx.Request] = []

    def wrapped(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        return handler(req)

    monkeypatch.setattr(platforms.httpx, "Client",
                        lambda **kw: REAL_CLIENT(transport=httpx.MockTransport(wrapped), **kw))
    return seen


# ------------------------------------------------------------------ YouTube


def test_youtube_metrics_use_api_key_not_oauth(tmp_path, monkeypatch):
    store = Store(tmp_path / "p.db")
    yt = AccountConfig(name="yt", platform="youtube")

    def handler(req):
        assert req.url.host == "www.googleapis.com" and req.url.params["key"] == "AIza-test"
        assert req.url.params["part"] == "statistics"
        return httpx.Response(200, json={"items": [
            {"id": "a1", "statistics": {"viewCount": "1200", "likeCount": "80", "commentCount": "7"}}]})

    seen = mock_http(monkeypatch, handler)
    # « b2 » est privée (projet non audité) : absente de la réponse, donc pas de métrique
    assert platforms.fetch_metrics(yt, ["a1", "b2"], store, youtube_api_key="AIza-test") == {
        "a1": {"views": 1200, "likes": 80, "comments": 7}}
    assert len(seen) == 1 and "authorization" not in seen[0].headers

    with pytest.raises(MetricsError, match="YOUTUBE_API_KEY absente") as e:
        platforms.fetch_metrics(yt, ["a1"], store, youtube_api_key=None)
    assert not e.value.reconnect


def test_youtube_bad_key_is_reported(tmp_path, monkeypatch):
    mock_http(monkeypatch, lambda req: httpx.Response(400, json={
        "error": {"message": "API key not valid", "errors": [{"reason": "keyInvalid"}]}}))
    with pytest.raises(MetricsError, match="keyInvalid"):
        platforms.fetch_metrics(AccountConfig(name="yt", platform="youtube"), ["a1"], Store(tmp_path / "p.db"),
                                youtube_api_key="bad")


# ------------------------------------------------------------------ TikTok


def _tiktok_store(tmp_path, scopes):
    store = Store(tmp_path / "p.db")
    tok = {"access_token": "tok", "refresh_token": "r", "expires_at": 4e9}
    if scopes is not None:
        tok["scopes"] = scopes
    store.save_token("tt", tok)
    return store


def test_tiktok_metrics_need_video_list_scope(tmp_path, monkeypatch):
    tt = AccountConfig(name="tt", platform="tiktok")
    seen = mock_http(monkeypatch, lambda req: httpx.Response(500))
    for scopes in (None, ["user.info.basic", "video.publish"]):        # jeton antérieur, ou droit refusé
        with pytest.raises(MetricsError, match="video.list") as e:
            platforms.fetch_metrics(tt, ["v1"], _tiktok_store(tmp_path / str(scopes is None), scopes))
        assert e.value.reconnect and "reconnexion nécessaire" in e.value.user_message
    assert seen == []                                                    # aucun appel inutile


def test_tiktok_metrics_query_and_scope_refusal(tmp_path, monkeypatch):
    tt = AccountConfig(name="tt", platform="tiktok")
    store = _tiktok_store(tmp_path, ["user.info.basic", "video.publish", "video.list"])

    def handler(req):
        assert req.url.path == "/v2/video/query/" and "view_count" in req.url.params["fields"]
        assert req.headers["authorization"] == "Bearer tok"
        ids = json.loads(req.content)["filters"]["video_ids"]
        assert len(ids) <= 20
        return httpx.Response(200, json={"data": {"videos": [
            {"id": i, "view_count": 10, "like_count": 2, "comment_count": 1} for i in ids]},
            "error": {"code": "ok"}})

    seen = mock_http(monkeypatch, handler)
    ids = [f"v{i}" for i in range(25)]
    res = platforms.fetch_metrics(tt, ids, store)
    assert len(res) == 25 and res["v0"] == {"views": 10, "likes": 2, "comments": 1} and len(seen) == 2

    mock_http(monkeypatch, lambda req: httpx.Response(401, json={
        "error": {"code": "scope_not_authorized", "message": "video.list"}}))
    with pytest.raises(MetricsError) as e:
        platforms.fetch_metrics(tt, ["v1"], store)
    assert e.value.reconnect


def test_tiktok_publish_without_public_id_marks_metrics_unavailable(tmp_path, monkeypatch):
    tt = AccountConfig(name="tt", platform="tiktok")
    store = _tiktok_store(tmp_path, ["video.publish"])
    clip = tmp_path / "c.mp4"
    clip.write_bytes(b"\x00" * 1000)

    def handler(req):
        path = req.url.path
        if path.endswith("/creator_info/query/"):
            return httpx.Response(200, json={"data": {"privacy_level_options": ["SELF_ONLY"]}, "error": {"code": "ok"}})
        if path.endswith("/video/init/"):
            return httpx.Response(200, json={"data": {"publish_id": "v_pub_1", "upload_url": "https://up.tiktok/x"},
                                             "error": {"code": "ok"}})
        if path.endswith("/status/fetch/"):
            return httpx.Response(200, json={"data": {"status": "PUBLISH_COMPLETE",
                                                      "publicaly_available_post_id": []}, "error": {"code": "ok"}})
        return httpx.Response(404)

    mock_http(monkeypatch, handler)
    monkeypatch.setattr(platforms.httpx, "put", lambda url, **kw: httpx.Response(201))
    res = platforms.publish_tiktok(clip, {"caption": "c"}, tt, store, duration=10)
    assert res["id"] is None and res["publish_id"] == "v_pub_1"
    assert "identifiant public" in res["metrics_unavailable"]


def test_tiktok_token_exchange_and_refresh_keep_scopes(tmp_path, monkeypatch):
    monkeypatch.setenv("TIKTOK_CLIENT_KEY", "k")
    monkeypatch.setenv("TIKTOK_CLIENT_SECRET", "s")
    responses = [{"access_token": "a", "refresh_token": "r", "scope": "user.info.basic,video.publish,video.list"},
                 {"access_token": "b", "refresh_token": "r2"}]
    monkeypatch.setattr(platforms.httpx, "post", lambda url, **kw: httpx.Response(
        200, json=responses.pop(0), request=httpx.Request("POST", url)))
    tok = platforms.tiktok_exchange_code("code", "https://vps/oauth/tiktok/callback")
    assert tok["scopes"] == ["user.info.basic", "video.publish", "video.list"]
    store = Store(tmp_path / "p.db")
    store.save_token("tt", tok | {"expires_at": 0})                      # expiré : renouvellement
    assert platforms._tiktok_access_token(AccountConfig(name="tt", platform="tiktok"), store) == "b"
    assert "video.list" in store.get_token("tt")["scopes"]


# ------------------------------------------------------------------ Instagram


def _ig_store(tmp_path, scopes):
    store = Store(tmp_path / "p.db")
    store.save_token("ig", {"access_token": "tok", "user_id": "99", "expires_at": 4e9, "scopes": scopes})
    return store


def test_instagram_metrics_views_and_permission_error(tmp_path, monkeypatch):
    ig = AccountConfig(name="ig", platform="instagram")
    store = _ig_store(tmp_path, platforms.IG_SCOPES.split(","))

    def handler(req):
        if req.url.path.endswith("/insights"):
            assert req.url.params["metric"] == "views"
            return httpx.Response(200, json={"data": [{"name": "views", "values": [{"value": 9500}]}]})
        if req.url.path.endswith("/gone"):
            return httpx.Response(400, json={"error": {"code": 100, "message": "does not exist"}})
        return httpx.Response(200, json={"like_count": 640, "comments_count": 25})

    mock_http(monkeypatch, handler)
    assert platforms.fetch_metrics(ig, ["ig1", "gone"], store) == {"ig1": {"views": 9500, "likes": 640, "comments": 25}}

    def no_insights(req):
        if req.url.path.endswith("/insights"):
            return httpx.Response(403, json={"error": {"code": 10, "message": "permission not granted"}})
        return httpx.Response(200, json={"like_count": 1, "comments_count": 0})

    mock_http(monkeypatch, no_insights)
    with pytest.raises(MetricsError, match="instagram_business_manage_insights") as e:
        platforms.fetch_metrics(ig, ["ig1"], store)
    assert e.value.reconnect

    old = _ig_store(tmp_path / "old", ["instagram_business_basic", "instagram_business_content_publish"])
    with pytest.raises(MetricsError, match="non accordé"):
        platforms.fetch_metrics(ig, ["ig1"], old)


def test_instagram_exchange_records_permissions(monkeypatch):
    monkeypatch.setenv("INSTAGRAM_APP_ID", "id")
    monkeypatch.setenv("INSTAGRAM_APP_SECRET", "s")
    monkeypatch.setattr(platforms.httpx, "post", lambda url, **kw: httpx.Response(200, json={"data": [
        {"access_token": "short", "user_id": "1", "permissions": platforms.IG_SCOPES}]},
        request=httpx.Request("POST", url)))

    def fake_get(url, **kw):
        body = {"user_id": "99", "username": "moi"} if url.endswith("/me") else {"access_token": "long",
                                                                                 "expires_in": 5184000}
        return httpx.Response(200, json=body, request=httpx.Request("GET", url))

    monkeypatch.setattr(platforms.httpx, "get", fake_get)
    tok = platforms.instagram_exchange_code("code", "https://vps/oauth/instagram/callback", "v25.0")
    assert platforms.IG_METRICS_SCOPE in tok["scopes"] and tok["username"] == "moi"


# ------------------------------------------------------------------ publisher : erreurs visibles


def _pub(tmp_path, **analytics):
    from videocam.publisher.server import Publisher

    return Publisher(PublisherConfig.model_validate({
        "data_dir": str(tmp_path / "pub"), "public_base_url": "https://vps.test",
        "analytics": {"enabled": True, **analytics},
        "accounts": [{"name": "tt", "platform": "tiktok"}, {"name": "yt", "platform": "youtube"}]}))


def test_sync_analytics_records_errors_and_skips_unavailable(tmp_path, monkeypatch):
    monkeypatch.delenv("YOUTUBE_API_KEY", raising=False)
    pub = _pub(tmp_path)
    pub.store.save_token("tt", {"access_token": "tok", "refresh_token": "r", "expires_at": 4e9,
                                "scopes": ["video.publish"]})
    st = {a["name"]: a for a in pub.status()["accounts"]}
    assert "reconnexion nécessaire" in st["tt"]["analytics_error"]       # visible avant toute récupération
    assert "YOUTUBE_API_KEY" in st["yt"]["analytics_error"]

    c = pub.store.add_clip("a.mp4", {"title": "A", "score": 80})
    ok_job = pub.store.add_job(c, "tt")
    pub.store.finish(ok_job, {"id": "v1", "publish_id": "p1"}, 1)
    legacy = pub.store.add_job(pub.store.add_clip("b.mp4", {"title": "B"}), "tt")
    pub.store.finish(legacy, {"id": "p2", "publish_id": "p2"}, 1)         # ancien format : id = publish_id
    new_style = pub.store.add_job(pub.store.add_clip("c.mp4", {"title": "C"}), "tt")
    pub.store.finish(new_style, {"id": None, "publish_id": "p3", "metrics_unavailable": "x"}, 1)

    asked: list[list[str]] = []

    def fail(acc, rids, store, **kw):
        asked.append(rids)
        raise MetricsError("droit video.list non accordé", reconnect=True)

    monkeypatch.setattr(platforms, "fetch_metrics", fail)
    events: list[str] = []
    monkeypatch.setattr(pub.notifier, "send", lambda ev, *a, **k: events.append(ev) or True)
    assert pub.sync_analytics() == 0
    assert asked == [["v1"]] and events == ["analytics_error"]
    assert pub.store.account_state("tt")["analytics_error"].startswith("reconnexion nécessaire")
    jobs = {j["id"]: j for j in pub.store.list_jobs()}
    assert jobs[legacy]["result"]["metrics_unavailable"]                 # ancien job annoté une fois
    assert pub.store.analytics_summary()["unavailable"] == 2

    monkeypatch.setattr(platforms, "fetch_metrics", lambda acc, rids, store, **kw: {"v1": {
        "views": 5, "likes": 1, "comments": 0}})
    pub.store.save_token("tt", {"access_token": "tok", "refresh_token": "r", "expires_at": 4e9,
                                "scopes": ["video.publish", "video.list"]})
    assert pub.sync_analytics() == 1
    assert pub.store.account_state("tt")["analytics_error"] is None
    assert next(a for a in pub.status()["accounts"] if a["name"] == "tt")["analytics_error"] is None


def test_check_and_dashboard_show_reconnect_needed(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    monkeypatch.setenv("TIKTOK_CLIENT_KEY", "k")
    monkeypatch.setenv("TIKTOK_CLIENT_SECRET", "s")
    cfg = tmp_path / "publisher.yaml"
    cfg.write_text(f"data_dir: {tmp_path / 'pub'}\npoll_seconds: 3600\npublic_base_url: http://testserver\n"
                   "analytics:\n  enabled: true\naccounts:\n  - name: tt\n    platform: tiktok\n", encoding="utf-8")
    monkeypatch.setenv("VIDEOCAM_PUBLISHER_CONFIG", str(cfg))
    monkeypatch.setenv("VIDEOCAM_TOKEN", "secret")
    from videocam.publisher import server

    monkeypatch.setattr(platforms, "check_account", lambda a, s: {"ok": True, "detail": "@moi"})
    with TestClient(server.app) as client:
        server.publisher.store.save_token("tt", {"access_token": "t", "refresh_token": "r", "expires_at": 4e9})
        res = client.get("/api/check", headers={"Authorization": "Bearer secret"}).json()[0]
        assert res["ok"] and not res["analytics"]["ok"] and res["analytics"]["reconnect"]
        assert res["connect"] == "http://testserver/oauth/tt/start"
        client.post("/login", data={"token": "secret"})
        dash = client.get("/dashboard").text
        assert "reconnexion nécessaire" in dash and 'href="/oauth/tt/start">reconnecter' in dash


def test_cli_check_prints_analytics_warning(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from videocam.cli import app
    from videocam.shipper import Shipper

    monkeypatch.setattr(Shipper, "check", lambda self: [{
        "account": "tt", "platform": "tiktok", "ok": True, "detail": "@moi",
        "analytics": {"ok": False, "detail": "reconnexion nécessaire : droit video.list non accordé"},
        "connect": "https://vps/oauth/tt/start"}])
    monkeypatch.setenv("VIDEOCAM_TOKEN", "secret")
    cfg = tmp_path / "config.yaml"
    cfg.write_text("shipper:\n  vps_url: https://vps.test\n", encoding="utf-8")
    res = CliRunner().invoke(app, ["check", "--config", str(cfg)])
    assert res.exit_code == 0, res.output                      # la publication marche : pas d'échec global
    assert "⚠ statistiques : reconnexion nécessaire" in res.output and "oauth/tt/start" in res.output


def test_store_migrates_accounts_state_for_analytics(tmp_path):
    import sqlite3

    db = tmp_path / "publisher.db"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE accounts_state (account TEXT PRIMARY KEY, paused_until REAL, last_error TEXT, "
                 "updated_at REAL NOT NULL)")
    conn.execute("INSERT INTO accounts_state VALUES ('yt', 5, 'quota', 1)")
    conn.commit()
    conn.close()
    store = Store(db)
    assert store.account_state("yt") == {"paused_until": 5, "last_error": "quota", "analytics_error": None,
                                         "analytics_checked_at": None}
    store.set_analytics_state("yt", "clé absente", checked_at=10)
    assert store.account_state("yt")["analytics_error"] == "clé absente"
    assert store.account_state("yt")["paused_until"] == 5
