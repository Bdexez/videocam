"""Bout en bout, sans compte réel : faux YouTube, TikTok et Instagram. Un compte est ajouté depuis le
tableau de bord, connecté par OAuth, reçoit des clips de la bibliothèque et publie à son premier créneau."""

import json
from datetime import datetime
from urllib.parse import urlparse
from zoneinfo import ZoneInfo

import httpx
import pytest

pytest.importorskip("fastapi")

from videocam.fakes import FakePlatforms  # noqa: E402
from videocam.publisher import platforms  # noqa: E402

FAKE_MP4 = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom" + b"\x00" * 2000
ADMIN = {"Authorization": "Bearer secret"}


@pytest.fixture
def fake(monkeypatch):
    srv = FakePlatforms().start()
    saved = platforms.use_base_url(srv.url)
    for k in ("YOUTUBE_CLIENT_ID", "YOUTUBE_CLIENT_SECRET", "TIKTOK_CLIENT_KEY", "TIKTOK_CLIENT_SECRET",
              "INSTAGRAM_APP_ID", "INSTAGRAM_APP_SECRET"):
        monkeypatch.setenv(k, "faux")
    yield srv
    platforms.restore_urls(saved)
    srv.stop()


@pytest.fixture
def app(tmp_path, monkeypatch):
    cfg = tmp_path / "publisher.yaml"
    cfg.write_text(f"data_dir: {tmp_path / 'pub'}\npoll_seconds: 3600\npublic_base_url: https://vps.test\n"
                   "one_account_per_platform: false\n"   # le compte TikTok existant ne garde pas les clips pour lui
                   "accounts:\n  - name: tt-ancien\n    platform: tiktok\n    slots: ['06:00']\n    max_per_day: 1\n",
                   encoding="utf-8")
    monkeypatch.setenv("VIDEOCAM_PUBLISHER_CONFIG", str(cfg))
    monkeypatch.setenv("VIDEOCAM_TOKEN", "secret")
    from videocam.publisher import server
    return server


def _at(hh, mm=5):
    return datetime(2026, 12, 2, hh, mm, tzinfo=ZoneInfo("Europe/Paris")).timestamp()


def _connect(client, name, platform):
    """Parcours du tableau de bord : ajout, autorisation (faux écran OAuth), retour, étape 3."""
    r = client.post("/api/accounts", headers=ADMIN, json={"name": name, "platform": platform})
    assert r.status_code == 200, r.text
    start = client.get(r.json()["connect"], follow_redirects=False)
    assert start.status_code in (302, 303, 307), start.text
    consent = httpx.get(start.headers["location"], follow_redirects=False)      # « Autoriser » sur la plateforme
    back = urlparse(consent.headers["location"])
    done = client.get(f"{back.path}?{back.query}", follow_redirects=False)
    assert done.status_code == 303 and done.headers["location"] == f"/dashboard/accounts/{name}?setup=1"


@pytest.mark.parametrize("platform", ["youtube", "tiktok", "instagram"])
def test_new_account_publishes_a_library_clip_at_its_first_slot(fake, app, platform):
    from fastapi.testclient import TestClient

    with TestClient(app.app, base_url="https://testserver") as client:
        pub = app.publisher
        pub.clock = lambda: _at(9)
        client.post("/login", data={"token": "secret", "next": "/dashboard"})

        # 1. le PC a déjà envoyé trois clips : ils sont dans la bibliothèque, en file sur le compte existant
        for i, score in enumerate((70, 95, 80)):
            meta = {"title": f"Clip {i}", "score": score, "clip_key": f"vid:{i}", "language": "fr",
                    "description": "d", "hashtags": ["test"], "cover_ms": 1500}
            r = client.post("/api/clips", headers=ADMIN, data={"meta": json.dumps(meta)},
                            files={"file": (f"c{i}.mp4", FAKE_MP4, "video/mp4")})
            assert r.status_code == 200, r.text

        # 2. nouveau compte ajouté depuis le tableau de bord et connecté
        name = f"{platform[:2]}-nouveau"
        _connect(client, name, platform)
        profile = pub.store.account_row(name)["profile"]
        assert profile["username"] or profile["display_name"]
        r = client.patch(f"/api/accounts/{name}", headers=ADMIN,
                         json={"enabled": True, "slots": ["12:00"], "max_per_day": 1, "niche": ""})
        assert r.status_code == 200, r.text

        # 3. redistribution : la bibliothèque remplit sa file avant même le premier créneau
        queued = [j for j in pub.store.list_jobs(account=name) if j["status"] == "queued"]
        assert len(queued) == 3

        # 4. premier créneau : le meilleur clip part sur la plateforme (simulée), en privé (période d'essai)
        pub.clock = lambda: _at(12)
        started = pub.tick(_at(12))
        assert len(started) == 1
        pub._inflight[name].result(30)
        job = pub.store.job(started[0])
        assert job["status"] == "done", job["error"]
        sent = [p for p in fake.published if p["platform"] == platform]
        assert len(sent) == 1 and "Clip 1" in sent[0]["title"]                 # le mieux noté (95) part d'abord
        if platform == "youtube":
            assert sent[0]["privacy"] == "private" and sent[0]["bytes"] == len(FAKE_MP4)
        elif platform == "tiktok":
            assert sent[0]["privacy"] == "SELF_ONLY" and sent[0]["cover_ms"] == 1500
        else:
            assert sent[0]["trial"] and sent[0]["thumb_offset"] == "1500"
            assert sent[0]["video_url"].startswith("https://vps.test/media/")

        # 5. le tableau de bord le montre, et la démarche d'audit TikTok est détectée
        dash = client.get("/dashboard").text
        assert name in dash and "essai" in dash
        if platform == "tiktok":
            assert {a["key"] for a in pub.audits()} == {"tiktok"}


def test_youtube_resumable_upload_resumes_after_a_partial_chunk(fake, tmp_path, monkeypatch):
    from videocam.config import AccountConfig
    from videocam.publisher.store import Store

    store = Store(tmp_path / "p.db")
    store.save_token("yt", {"refresh_token": "r"})
    monkeypatch.setattr(platforms, "YOUTUBE_CHUNK", 256 * 1024)
    clip = tmp_path / "gros.mp4"
    clip.write_bytes(b"\x00" * (256 * 1024 * 3 + 10))
    res = platforms.publish_youtube(clip, {"title": "Gros", "description": "", "tags": []},
                                    AccountConfig(name="yt", platform="youtube"), store)
    assert res["privacy"] == "public" and fake.published[-1]["bytes"] == clip.stat().st_size
    fake.youtube_verified = False
    res = platforms.publish_youtube(clip, {"title": "Non vérifié", "description": "", "tags": []},
                                    AccountConfig(name="yt", platform="youtube"), store)
    assert res["privacy"] == "private" and res["requested_privacy"] == "public"
