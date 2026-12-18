"""Lot 0 : `videocam smoke llm` / `videocam smoke upload`, avec LLM et plateformes simulés."""

import json
import shutil
import subprocess

import httpx
import pytest
from typer.testing import CliRunner

from videocam import highlights
from videocam.cli import app
from videocam.config import HighlightsConfig
from videocam.highlights import LLMResponse, LLMUsage

FAKE_MP4 = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom"


class FakeProvider:
    def __init__(self):
        self.calls = 0

    def complete(self, *, system: str, user: str, schema: dict, cfg: HighlightsConfig) -> LLMResponse:
        self.calls += 1
        payload = {"clips": [{"start": 39.9, "end": 81.2, "title": "Le café de 16 h", "hook": "Ton café te suit au lit",
                              "description": "d", "hashtags": ["sommeil"], "score": 88, "reason": "chiffre choc"}]}
        return LLMResponse(text=json.dumps(payload), stop_reason="end_turn",
                           usage=LLMUsage(model=cfg.model, input_tokens=3100, output_tokens=420,
                                          cache_read_tokens=1500, cache_creation_tokens=0, calls=1))


def test_smoke_llm_prints_clips_tokens_and_cost(tmp_path, monkeypatch):
    fake = FakeProvider()
    monkeypatch.setitem(highlights._PROVIDERS, "anthropic", lambda client=None: fake)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    res = CliRunner().invoke(app, ["smoke", "llm", "--config", str(tmp_path / "absent.yaml")])
    assert res.exit_code == 0, res.output
    assert fake.calls == 1
    assert "1 clip(s) retenu(s)" in res.output and "Le café de 16 h" in res.output
    assert "entrée 3100" in res.output and "cache lu 1500" in res.output and "cache écrit 0" in res.output
    assert "coût estimé : $" in res.output


def test_smoke_llm_requires_api_key(tmp_path, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    res = CliRunner().invoke(app, ["--env-file", str(tmp_path / "none.env"), "smoke", "llm",
                                   "--config", str(tmp_path / "absent.yaml")])
    assert res.exit_code == 1 and "ANTHROPIC_API_KEY absente" in res.output


def test_smoke_fixture_is_a_usable_transcript():
    from videocam.smoke import load_transcript

    meta, tr = load_transcript()
    assert tr.language == "fr" and tr.duration > 200 and len(tr.words) > 400
    assert meta.duration == tr.duration and all(w.end > w.start for w in tr.words)


def _publisher(tmp_path):
    from videocam.config import PublisherConfig
    from videocam.publisher.server import Publisher

    return Publisher(PublisherConfig.model_validate({
        "data_dir": str(tmp_path / "pub"), "public_base_url": "https://vps.test",
        "accounts": [{"name": "yt", "platform": "youtube", "privacy": "public"},
                     {"name": "tt", "platform": "tiktok", "privacy_level": "PUBLIC_TO_EVERYONE"},
                     {"name": "ig", "platform": "instagram"}]}))


def test_publisher_smoke_upload_forces_private(tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    from videocam.publisher import platforms
    from videocam.publisher.platforms import AccountError

    monkeypatch.setenv("VIDEOCAM_TOKEN", "secret")          # signe l'URL média lue par Instagram
    pub = _publisher(tmp_path)
    seen: dict = {}
    monkeypatch.setattr(platforms, "publish_youtube", lambda p, t, a, s: seen.update(yt=a.privacy) or {"id": "y1"})
    monkeypatch.setattr(platforms, "publish_tiktok",
                        lambda p, t, a, s, duration=0: seen.update(tt=a.privacy_level) or {"id": "t1",
                                                                                        "publish_id": "p1"})
    monkeypatch.setattr(platforms, "publish_instagram",
                        lambda url, t, a, s, publish=True: seen.update(ig=publish, url=url) or {"id": "c1"})
    (pub.media_dir / "f.mp4").write_bytes(FAKE_MP4)

    assert pub.smoke_upload(pub.cfg.account("yt"), "f.mp4", "unlisted")["ok"]
    assert pub.smoke_upload(pub.cfg.account("tt"), "f.mp4")["ok"]
    res_ig = pub.smoke_upload(pub.cfg.account("ig"), "f.mp4")
    assert res_ig["ok"] and "non publié" in res_ig["detail"]
    assert seen["yt"] == "unlisted" and seen["tt"] == "SELF_ONLY" and seen["ig"] is False
    assert seen["url"].startswith("https://vps.test/media/f.mp4?exp=")
    assert pub.cfg.account("yt").privacy == "public"            # la config du compte n'est pas modifiée

    monkeypatch.setattr(platforms, "publish_youtube", lambda p, t, a, s: (_ for _ in ()).throw(
        AccountError("jeton refusé", reconnect=True)))
    res = pub.smoke_upload(pub.cfg.account("yt"), "f.mp4")
    assert not res["ok"] and res["reconnect"] and "jeton refusé" in res["detail"]
    assert pub.store.list_jobs() == []                           # rien dans la file de publication


def test_smoke_upload_endpoint(tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    cfg = tmp_path / "publisher.yaml"
    cfg.write_text(f"data_dir: {tmp_path / 'pub'}\npoll_seconds: 3600\npublic_base_url: http://testserver\n"
                   "accounts:\n  - name: yt\n    platform: youtube\n", encoding="utf-8")
    monkeypatch.setenv("VIDEOCAM_PUBLISHER_CONFIG", str(cfg))
    monkeypatch.setenv("VIDEOCAM_TOKEN", "secret")
    from videocam.publisher import platforms, server

    monkeypatch.setattr(platforms, "publish_youtube", lambda p, t, a, s: {"id": "y1", "url": "https://youtu.be/y1",
                                                                           "privacy": a.privacy})
    auth = {"Authorization": "Bearer secret"}
    files = {"file": ("c.mp4", FAKE_MP4, "video/mp4")}
    with TestClient(server.app) as client:
        assert client.post("/api/accounts/yt/smoke-upload", files=files).status_code == 401
        assert client.post("/api/accounts/nope/smoke-upload", headers=auth, files=files).status_code == 404
        assert client.post("/api/accounts/yt/smoke-upload", headers=auth, files=files,
                           data={"privacy": "public"}).status_code == 400
        r = client.post("/api/accounts/yt/smoke-upload", headers=auth, files=files, data={"privacy": "unlisted"})
        assert r.status_code == 200, r.text
        assert r.json()["ok"] and r.json()["result"]["privacy"] == "unlisted"
        assert list(server.publisher.media_dir.iterdir()) == []   # fichier de test supprimé


def test_publish_instagram_container_only_never_publishes(tmp_path, monkeypatch):
    from videocam.config import AccountConfig
    from videocam.publisher import platforms
    from videocam.publisher.store import Store

    store = Store(tmp_path / "p.db")
    store.save_token("ig", {"access_token": "a", "user_id": "42", "expires_at": 4e9})
    calls: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        calls.append(f"{req.method} {req.url.path}")
        if req.url.path.endswith("/content_publishing_limit"):
            return httpx.Response(200, json={"data": [{"quota_usage": 0, "config": {"quota_total": 50}}]})
        if req.url.path.endswith("/media"):
            return httpx.Response(200, json={"id": "cont1"})
        if req.url.path.endswith("/cont1"):
            return httpx.Response(200, json={"status_code": "FINISHED"})
        return httpx.Response(500, json={})

    real_client = httpx.Client
    monkeypatch.setattr(platforms.httpx, "Client",
                        lambda **kw: real_client(transport=httpx.MockTransport(handler), **kw))
    res = platforms.publish_instagram("https://vps/media/x.mp4", {"caption": "c"},
                                      AccountConfig(name="ig", platform="instagram"), store, publish=False)
    assert res == {"id": "cont1", "url": None, "container_only": True}
    assert not any("media_publish" in c for c in calls)


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg absent")
def test_smoke_upload_cli_generates_vertical_clip(tmp_path, monkeypatch):
    from videocam.shipper import Shipper

    sent: dict = {}

    def fake_smoke(self, path, account, privacy="private", publish_instagram=False):
        out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_name,width,height",
                              "-of", "json", str(path)], capture_output=True, text=True, check=True).stdout
        sent.update(account=account, privacy=privacy, streams=json.loads(out)["streams"])
        return {"ok": True, "account": account, "platform": "youtube", "detail": "vidéo envoyée en private",
                "result": {"url": "https://youtu.be/y1"}}

    monkeypatch.setattr(Shipper, "smoke_upload", fake_smoke)
    monkeypatch.setenv("VIDEOCAM_TOKEN", "secret")
    cfg = tmp_path / "config.yaml"
    cfg.write_text("shipper:\n  vps_url: https://vps.test\n", encoding="utf-8")
    res = CliRunner().invoke(app, ["smoke", "upload", "yt-main", "--config", str(cfg)])
    assert res.exit_code == 0, res.output
    assert sent["account"] == "yt-main" and sent["privacy"] == "private"
    codecs = {s["codec_name"] for s in sent["streams"]}
    video = next(s for s in sent["streams"] if s["codec_name"] == "h264")
    assert codecs == {"h264", "aac"} and (video["width"], video["height"]) == (1080, 1920)
    assert "https://youtu.be/y1" in res.output
    assert CliRunner().invoke(app, ["smoke", "upload", "yt-main", "--config", str(cfg),
                                    "--privacy", "public"]).exit_code != 0
