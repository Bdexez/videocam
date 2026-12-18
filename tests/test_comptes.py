"""Comptes gérés en base : import du YAML, CRUD depuis le dashboard, prise en compte à chaud, profil."""

import threading
import time
from datetime import datetime
from zoneinfo import ZoneInfo

import httpx
import pytest

pytest.importorskip("fastapi")

from videocam.config import AccountConfig, PublisherConfig  # noqa: E402
from videocam.publisher import platforms  # noqa: E402
from videocam.publisher.server import Publisher  # noqa: E402

YAML_ACCOUNTS = [
    {"name": "yt-a", "platform": "youtube", "slots": ["12:00", "18:00"], "max_per_day": 2},
    {"name": "yt-b", "platform": "youtube", "slots": ["12:00"], "max_per_day": 1},
    {"name": "tt", "platform": "tiktok", "slots": ["12:00"], "max_per_day": 1, "languages": ["fr"]},
]


def _pub(tmp_path, accounts=None) -> Publisher:
    return Publisher(PublisherConfig.model_validate({
        "data_dir": str(tmp_path / "pub"), "timezone": "Europe/Paris",
        "accounts": YAML_ACCOUNTS if accounts is None else accounts,
        "analytics": {"enabled": False}}))


def _noon(hh=12, mm=5) -> float:
    return datetime(2026, 12, 2, hh, mm, tzinfo=ZoneInfo("Europe/Paris")).timestamp()


def _resp(body: dict) -> httpx.Response:
    return httpx.Response(200, json=body, request=httpx.Request("GET", "https://x"))


def test_yaml_is_imported_then_dashboard_wins(tmp_path):
    pub = _pub(tmp_path)
    rows = {r["name"]: r for r in pub.store.account_rows()}
    assert set(rows) == {"yt-a", "yt-b", "tt"} and {r["source"] for r in rows.values()} == {"yaml"}
    assert [a.name for a in pub.cfg.accounts] == ["yt-a", "yt-b", "tt"]  # ordre du YAML conservé
    pub.update_account("yt-b", {"max_per_day": 3, "niche": "science"})
    pub.delete_account("tt")

    changed = [dict(YAML_ACCOUNTS[0], max_per_day=4), *YAML_ACCOUNTS[1:]]
    pub2 = _pub(tmp_path, changed)                          # redémarrage avec un YAML modifié
    accounts = {a.name: a for a in pub2.cfg.accounts}
    assert accounts["yt-a"].max_per_day == 4                # jamais touché au dashboard : le YAML fait foi
    assert accounts["yt-b"].max_per_day == 3 and accounts["yt-b"].niche == "science"  # le dashboard l'emporte
    assert "tt" not in accounts                             # supprimé : pas réimporté


def test_account_crud_api_and_dashboard(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    cfg = tmp_path / "publisher.yaml"
    cfg.write_text(f"data_dir: {tmp_path / 'pub'}\npoll_seconds: 3600\npublic_base_url: http://testserver\n"
                   "accounts:\n  - name: yt-a\n    platform: youtube\n", encoding="utf-8")
    monkeypatch.setenv("VIDEOCAM_PUBLISHER_CONFIG", str(cfg))
    monkeypatch.setenv("VIDEOCAM_TOKEN", "secret")
    from videocam.publisher import server

    auth = {"Authorization": "Bearer secret"}
    with TestClient(server.app) as client:
        assert client.post("/api/accounts", json={"name": "tt-fr", "platform": "tiktok"}).status_code == 401
        r = client.post("/api/accounts", headers=auth, json={"name": "tt-fr", "platform": "tiktok"})
        assert r.status_code == 200 and r.json()["connect"] == "/oauth/tt-fr/start"
        assert client.post("/api/accounts", headers=auth, json={"name": "tt-fr", "platform": "tiktok"}).status_code == 409
        assert client.post("/api/accounts", headers=auth, json={"name": "Pas Bon!", "platform": "tiktok"}).status_code == 400
        assert client.post("/api/accounts", headers=auth, json={"name": "fb", "platform": "facebook"}).status_code == 400

        new = next(a for a in client.get("/api/accounts", headers=auth).json() if a["name"] == "tt-fr")
        assert not new["configured"] and not new["connected"] and not new["settings"]["enabled"]
        assert new["settings"]["max_per_day"] == 5 and new["settings"]["timezone"] == "Europe/Paris"  # préremplis

        r = client.patch("/api/accounts/tt-fr", headers=auth,
                         json={"enabled": True, "niche": "cuisine", "slots": ["12:00"], "max_per_day": 2,
                               "name": "pirate", "platform": "youtube"})
        assert r.status_code == 200, r.text
        assert r.json()["settings"]["name"] == "tt-fr" and r.json()["settings"]["platform"] == "tiktok"
        assert client.patch("/api/accounts/tt-fr", headers=auth, json={"max_per_day": "beaucoup"}).status_code == 400
        assert client.patch("/api/accounts/inconnu", headers=auth, json={}).status_code == 404
        acc = server.publisher.cfg.account("tt-fr")
        assert acc is not None and acc.enabled and acc.niche == "cuisine"  # pris en compte sans redémarrage

        client.post("/login", data={"token": "secret", "next": "/dashboard"})
        dash = client.get("/dashboard").text
        assert "Ajouter un compte" in dash and "/dashboard/accounts/tt-fr" in dash
        page = client.get("/dashboard/accounts/tt-fr?setup=1").text
        assert "Étape 3/3" in page and 'name="niche"' in page and "cuisine" in page and 'name="tiktok_mode"' in page

        server.publisher.enqueue("c.mp4", {"title": "Clip", "score": 70, "accounts": ["tt-fr"], "niche": "Cuisine"})
        r = client.delete("/api/accounts/tt-fr", headers=auth)
        assert r.status_code == 200 and r.json()["cancelled_jobs"] == 1
        assert server.publisher.cfg.account("tt-fr") is None
        assert client.get("/dashboard/accounts/tt-fr").status_code == 404
        assert [j["status"] for j in server.publisher.store.list_jobs() if j["account"] == "tt-fr"] == ["cancelled"]


def test_account_added_while_loop_runs_is_published(tmp_path, monkeypatch):
    pub = _pub(tmp_path, [])
    pub.cfg.poll_seconds = 1
    published = []
    monkeypatch.setattr(pub, "publish", lambda acc, job: published.append((acc.name, job["file"])) or {"id": "x"})
    pub.clock = lambda: _noon()
    loop = threading.Thread(target=pub.loop, daemon=True)
    loop.start()
    try:
        pub.create_account("tt-new", "tiktok")
        pub.update_account("tt-new", {"enabled": True, "slots": ["12:00"], "max_per_day": 1})
        pub.enqueue("a.mp4", {"title": "A", "score": 80, "accounts": ["tt-new"]})
        deadline = time.time() + 10
        while not published and time.time() < deadline:
            time.sleep(0.05)
    finally:
        pub.stop(timeout=5)
        loop.join(5)
    assert published == [("tt-new", "a.mp4")]


def test_disabling_an_account_lets_the_running_upload_finish(tmp_path, monkeypatch):
    pub = _pub(tmp_path, YAML_ACCOUNTS[:1])
    release, started = threading.Event(), threading.Event()

    def slow_publish(acc, job):
        started.set()
        assert release.wait(5)
        return {"id": "x", "url": "u"}

    monkeypatch.setattr(pub, "publish", slow_publish)
    pub.enqueue("a.mp4", {"title": "A", "score": 80, "clip_key": "v:1"})
    pub.enqueue("b.mp4", {"title": "B", "score": 70, "clip_key": "v:2"})
    pub.clock = lambda: _noon()
    assert len(pub.tick(_noon())) == 1
    assert started.wait(5)
    executor = pub._executors["yt-a"]
    pub.update_account("yt-a", {"enabled": False})
    assert "yt-a" not in pub._executors and not executor._shutdown  # l'upload en cours n'est pas coupé
    release.set()
    pub._inflight["yt-a"].result(timeout=5)
    for _ in range(100):
        if executor._shutdown:
            break
        time.sleep(0.01)
    assert executor._shutdown
    assert {j["title"]: j["status"] for j in pub.store.list_jobs()} == {"A": "done", "B": "queued"}
    pub.clock = lambda: _noon(hh=18)
    assert pub.tick(_noon(hh=18)) == []                     # compte désactivé : plus rien ne part


def test_oauth_callback_reads_profile_and_refuses_personal_instagram(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    cfg = tmp_path / "publisher.yaml"
    cfg.write_text(f"data_dir: {tmp_path / 'pub'}\npoll_seconds: 3600\npublic_base_url: http://testserver\n"
                   "accounts:\n  - name: ig\n    platform: instagram\n", encoding="utf-8")
    monkeypatch.setenv("VIDEOCAM_PUBLISHER_CONFIG", str(cfg))
    monkeypatch.setenv("VIDEOCAM_TOKEN", "secret")
    from videocam.publisher import server

    monkeypatch.setattr(platforms, "exchange_code", lambda acc, code, uri: {"access_token": "t", "refresh_token": "r"})
    profiles = {"ig": platforms.NotProfessionalError("perso", "PERSONAL"),
                "yt-new": {"username": "@machaine", "display_name": "Ma chaîne", "account_type": "channel"}}

    def fake_profile(acc, store):
        p = profiles[acc.name]
        if isinstance(p, Exception):
            raise p
        return p

    monkeypatch.setattr(platforms, "fetch_profile", fake_profile)
    auth = {"Authorization": "Bearer secret"}
    with TestClient(server.app) as client:
        pub = server.publisher
        pub.store.save_state("s1", "ig")
        r = client.get("/oauth/instagram/callback?code=c&state=s1")
        assert r.status_code == 400 and "pas professionnel" in r.text and "Créateur ou Entreprise" in r.text
        assert pub.store.get_token("ig") is None

        client.post("/api/accounts", headers=auth, json={"name": "yt-new", "platform": "youtube"})
        pub.store.save_state("s2", "yt-new")
        r = client.get("/oauth/youtube/callback?code=c&state=s2", follow_redirects=False)
        assert r.status_code == 303 and r.headers["location"] == "/dashboard/accounts/yt-new?setup=1"
        assert pub.store.account_row("yt-new")["profile"]["username"] == "@machaine"
        st = next(a for a in pub.status()["accounts"] if a["name"] == "yt-new")
        assert st["connected"] and not st["configured"] and st["profile"]["display_name"] == "Ma chaîne"


def test_fetch_profile_parses_each_platform(tmp_path, monkeypatch):
    from videocam.publisher.store import Store

    store = Store(tmp_path / "s.db")
    monkeypatch.setattr(platforms, "_instagram_token", lambda acc, st: {"access_token": "x"})
    monkeypatch.setattr(platforms, "_youtube_access_token", lambda acc, st: "x")
    ig = AccountConfig(name="ig", platform="instagram")
    monkeypatch.setattr(platforms.httpx, "get", lambda url, **kw: _resp(
        {"user_id": 17, "username": "moi", "account_type": "MEDIA_CREATOR"}))
    assert platforms.fetch_profile(ig, store) == {"username": "moi", "display_name": "moi",
                                                  "account_type": "MEDIA_CREATOR", "id": "17"}
    monkeypatch.setattr(platforms.httpx, "get", lambda url, **kw: _resp(
        {"user_id": 17, "username": "moi", "account_type": "PERSONAL"}))
    with pytest.raises(platforms.NotProfessionalError):
        platforms.fetch_profile(ig, store)

    seen = {}

    def yt_get(url, **kw):
        seen.update(kw["params"])
        return _resp({"items": [{"id": "UC1", "snippet": {"title": "Ma chaîne", "customUrl": "@machaine"}}]})

    monkeypatch.setattr(platforms.httpx, "get", yt_get)
    prof = platforms.fetch_profile(AccountConfig(name="yt", platform="youtube"), store)
    assert prof["username"] == "@machaine" and prof["id"] == "UC1" and seen == {"part": "snippet", "mine": "true"}


def test_youtube_readonly_is_only_asked_at_authorization(monkeypatch):
    monkeypatch.setenv("YOUTUBE_CLIENT_ID", "cid")
    assert platforms.YOUTUBE_SCOPES == ["https://www.googleapis.com/auth/youtube.upload"]  # rafraîchissement inchangé
    url = platforms.youtube_authorize_url("http://testserver/cb", "st")
    assert "youtube.readonly" in url and "youtube.upload" in url
