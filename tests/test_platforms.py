"""Classification des erreurs des plateformes et vérification des comptes, avec des réponses HTTP simulées."""

import httpx
import pytest

pytest.importorskip("fastapi")

from videocam.config import AccountConfig  # noqa: E402
from videocam.publisher import platforms  # noqa: E402
from videocam.publisher.platforms import AccountError, PermanentError  # noqa: E402
from videocam.publisher.store import Store  # noqa: E402


def _resp(status: int, body: dict) -> httpx.Response:
    return httpx.Response(status, json=body, request=httpx.Request("GET", "https://x"))


def test_instagram_errors_are_classified():
    platforms._ig_raise(_resp(200, {}), "ok")  # pas d'exception
    with pytest.raises(AccountError) as e:
        platforms._ig_raise(_resp(400, {"error": {"code": 190, "message": "token expired"}}), "x")
    assert e.value.reconnect
    with pytest.raises(AccountError):
        platforms._ig_raise(_resp(400, {"error": {"code": 4, "message": "rate"}}), "x")
    with pytest.raises(RuntimeError) as e:
        platforms._ig_raise(_resp(500, {"error": {"code": 2}}), "x")
    assert not isinstance(e.value, (AccountError, PermanentError))
    with pytest.raises(PermanentError):
        platforms._ig_raise(_resp(400, {"error": {"code": 100, "message": "bad video"}}), "x")


def test_tiktok_errors_are_classified():
    def client(status, code):
        transport = httpx.MockTransport(lambda req: httpx.Response(status, json={"error": {"code": code, "message": "m"}}))
        return httpx.Client(base_url="https://t", transport=transport)

    assert platforms._tiktok_post(client(200, "ok"), "/p", {}) == {}
    with pytest.raises(AccountError):
        platforms._tiktok_post(client(403, "spam_risk_too_many_posts"), "/p", {})
    with pytest.raises(AccountError) as e:
        platforms._tiktok_post(client(401, "access_token_invalid"), "/p", {})
    assert e.value.reconnect
    with pytest.raises(PermanentError):
        platforms._tiktok_post(client(400, "invalid_params"), "/p", {})


def test_tiktok_chunks():
    assert platforms.tiktok_chunks(30 * 2**20) == (30 * 2**20, 1)
    size = 95 * 2**20
    chunk, n = platforms.tiktok_chunks(size)
    assert chunk == 10 * 2**20 and n == 9 and size - chunk * (n - 1) < 64 * 2**20


def test_check_account_tiktok_and_instagram(tmp_path, monkeypatch):
    store = Store(tmp_path / "p.db")
    tt = AccountConfig(name="tt", platform="tiktok")
    monkeypatch.setattr(platforms, "_tiktok_access_token", lambda a, s: "tok")
    monkeypatch.setattr(platforms, "_tiktok_post", lambda c, p, d: {
        "creator_username": "moi", "privacy_level_options": ["SELF_ONLY"], "max_video_post_duration_sec": 600})
    res = platforms.check_account(tt, store)
    assert res["ok"] and "@moi" in res["detail"]
    res = platforms.check_account(tt.model_copy(update={"privacy_level": "PUBLIC_TO_EVERYONE"}), store)
    assert not res["ok"] and "non autorisé" in res["detail"]

    ig = AccountConfig(name="ig", platform="instagram")
    assert not platforms.check_account(ig, store)["ok"]          # pas de jeton -> non connecté
    store.save_token("ig", {"access_token": "a", "user_id": "42", "expires_at": 4e9})

    def fake_get(url, **kw):
        if url.endswith("/me"):
            return _resp(200, {"username": "moi_ig", "account_type": "BUSINESS"})
        return _resp(200, {"data": [{"quota_usage": 3, "config": {"quota_total": 100}}]})
    monkeypatch.setattr(platforms.httpx, "get", fake_get)
    res = platforms.check_account(ig, store)
    assert res["ok"] and "@moi_ig" in res["detail"] and "3/100" in res["detail"]


def test_publisher_check_reports_missing_app_and_connection(tmp_path, monkeypatch):
    from videocam.config import PublisherConfig
    from videocam.publisher.server import Publisher

    pub = Publisher(PublisherConfig.model_validate({
        "data_dir": str(tmp_path), "public_base_url": "https://vps.example",
        "accounts": [{"name": "yt", "platform": "youtube"}]}))
    for k in ("YOUTUBE_CLIENT_ID", "YOUTUBE_CLIENT_SECRET", "YOUTUBE_REFRESH_TOKEN"):
        monkeypatch.delenv(k, raising=False)
    assert "absents" in pub.check(pub.cfg.accounts[0])["detail"]
    monkeypatch.setenv("YOUTUBE_CLIENT_ID", "id")
    monkeypatch.setenv("YOUTUBE_CLIENT_SECRET", "secret")
    res = pub.check(pub.cfg.accounts[0])
    assert not res["ok"] and res["connect"] == "https://vps.example/oauth/yt/start"


def test_setup_wizard_writes_configs(tmp_path):
    import shutil
    from pathlib import Path

    from typer.testing import CliRunner

    from videocam.cli import app
    from videocam.config import load_publisher_config, load_worker_config

    shutil.copy(Path(__file__).parent.parent / "config.example.yaml", tmp_path / "config.example.yaml")
    answers = "\n".join([
        "https://clips.test",                       # URL du VPS
        "youtube,tiktok",                           # plateformes
        "sk-test",                                  # clé Anthropic
        "yt-id", "yt-secret", "", "",               # app YouTube, TikTok plus tard
        "https://www.youtube.com/@a, https://www.youtube.com/@b",
        "fr", "", "humour",                         # langue, dossier local, ligne éditoriale
        "Europe/Paris",
        "2", "yt-fr", "3", "fr", "yt-en", "2", "en",  # deux comptes YouTube
        "1", "tt-main", "5",                        # un compte TikTok
    ]) + "\n"
    res = CliRunner().invoke(app, ["setup", "--root", str(tmp_path)], input=answers)
    assert res.exit_code == 0, res.output
    env = (tmp_path / ".env").read_text()
    assert "ANTHROPIC_API_KEY=sk-test" in env and "YOUTUBE_CLIENT_ID=yt-id" in env and "TIKTOK" not in env
    assert oct((tmp_path / ".env").stat().st_mode & 0o777) == "0o600"
    w = load_worker_config(tmp_path / "config.yaml")
    assert [c.url for c in w.sources.channels] == ["https://www.youtube.com/@a", "https://www.youtube.com/@b"]
    assert w.shipper.vps_url == "https://clips.test" and w.highlights.extra_instructions == "humour"
    p = load_publisher_config(tmp_path / "publisher.yaml")
    assert [(a.name, a.languages) for a in p.accounts] == [("yt-fr", ["fr"]), ("yt-en", ["en"]), ("tt-main", None)]
    assert "https://clips.test/oauth/yt-en/start" in res.output
    assert "?key=" not in res.output
    assert "https://clips.test/oauth/tiktok/callback" in res.output


def test_cli_loads_dotenv_without_overriding(tmp_path, monkeypatch):
    import os

    from typer.testing import CliRunner

    from videocam.cli import app

    (tmp_path / ".env").write_text('export FOO_TEST_A="from-file"\nFOO_TEST_B=file # commentaire\n')
    monkeypatch.setenv("FOO_TEST_B", "from-env")
    monkeypatch.delenv("FOO_TEST_A", raising=False)
    res = CliRunner().invoke(app, ["--env-file", str(tmp_path / ".env"), "doctor", "--config", str(tmp_path / "none.yaml")])
    assert res.exit_code == 0, res.output
    assert os.environ["FOO_TEST_A"] == "from-file" and os.environ["FOO_TEST_B"] == "from-env"
    monkeypatch.delenv("FOO_TEST_A")


def test_notifier_discord_telegram_webhook_and_cooldown(monkeypatch):
    from videocam.config import NotificationConfig
    from videocam.publisher import notify

    sent: list[tuple[str, dict]] = []

    def fake_post(url, json=None, timeout=10):
        sent.append((url, json))
        return _resp(200, {"ok": True})

    monkeypatch.setattr(notify.httpx, "post", fake_post)
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "tg-tok")

    now = [1000.0]
    n = notify.Notifier(NotificationConfig(
        webhook_url="https://hook.test/ev",
        discord_webhook_url="https://discord.test/wh",
        telegram_chat_id="12345",
        cooldown_minutes=60,
    ), clock=lambda: now[0])
    assert n.enabled
    assert n.send("account_paused", "Pause", "Quota atteint", key="pause:yt")
    assert len(sent) == 3
    urls = {u for u, _ in sent}
    assert "https://hook.test/ev" in urls
    assert "https://discord.test/wh" in urls
    assert "https://api.telegram.org/bottg-tok/sendMessage" in urls

    # Anti-spam : dans la fenêtre cooldown, pas de nouvel envoi
    assert n.send("account_paused", "Pause", "Quota atteint", key="pause:yt") is False
    assert len(sent) == 3
    # Après cooldown -> nouvel envoi autorisé
    now[0] += 3601.0
    assert n.send("account_paused", "Pause", "Quota atteint", key="pause:yt") is True
    assert len(sent) == 6


def test_publisher_triggers_notifications_and_daily_summary(tmp_path, monkeypatch):
    from datetime import datetime
    from zoneinfo import ZoneInfo

    from videocam.config import PublisherConfig
    from videocam.publisher.server import Publisher

    events: list[tuple[str, str]] = []
    pub = Publisher(PublisherConfig.model_validate({
        "data_dir": str(tmp_path / "pub"),
        "timezone": "Europe/Paris",
        "notifications": {"webhook_url": "https://hook.test", "daily_summary_hour": 20},
        "accounts": [{"name": "yt-a", "platform": "youtube", "slots": ["12:00"], "max_per_day": 2}],
    }))
    pub.store.save_token("yt-a", {"refresh_token": "r"})
    monkeypatch.setattr(pub.notifier, "send",
                        lambda ev, title, msg, **kw: events.append((ev, title)) or True)
    # 1. File vide au créneau de 12h
    noon = datetime(2026, 12, 2, 12, 5, tzinfo=ZoneInfo("Europe/Paris")).timestamp()
    pub.clock = lambda: noon
    pub.tick(noon)
    assert any(ev == "empty_queue" for ev, _ in events)

    # 2. Compte mis en pause sur AccountError
    pub.enqueue("a.mp4", {"title": "Clip", "score": 90})
    monkeypatch.setattr(pub, "publish", lambda acc, job: (_ for _ in ()).throw(AccountError("quota", pause_s=3600)))
    pub.tick(noon)
    pub._inflight["yt-a"].result()
    assert any(ev == "account_paused" for ev, _ in events)

    # 3. Résumé quotidien à 21h (une seule fois par jour)
    eve = datetime(2026, 12, 2, 21, 0, tzinfo=ZoneInfo("Europe/Paris")).timestamp()
    assert pub.maybe_send_daily_summary(eve) is True
    assert pub.maybe_send_daily_summary(eve + 60) is False
    assert any(ev == "daily_summary" for ev, _ in events)


def test_cli_preview_renders_locally_without_shipping(tmp_path, monkeypatch):
    import shutil
    import subprocess

    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg absent")
    from typer.testing import CliRunner

    from videocam import highlights, render, transcribe
    from videocam.cli import app
    from videocam.models import Clip, Segment, Transcript, Word

    src = tmp_path / "local.mp4"
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                    "-f", "lavfi", "-i", "testsrc2=s=1280x720:r=30:d=5",
                    "-f", "lavfi", "-i", "sine=frequency=440:d=5",
                    "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", "-shortest", str(src)], check=True)
    words = [Word(0.5 + i * 0.4, 0.8 + i * 0.4, w) for i, w in enumerate("test preview local rapide".split())]
    monkeypatch.setattr(transcribe, "transcribe", lambda *a, **k: Transcript("fr", 5.0, [Segment(0.5, 2.5, "x", words)]))
    monkeypatch.setattr(highlights, "select_highlights",
                        lambda *a, **k: [Clip(0.5, 3.5, "Preview Clip", "Hook", "", [], 90, "")])
    monkeypatch.setattr(render, "ensure_face_model", lambda d: None)

    out_dir = tmp_path / "previews"
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(f"workdir: {tmp_path / 'data'}\nrender:\n  encoder: x264\n  layout: blur\n", encoding="utf-8")

    res = CliRunner().invoke(app, [
        "preview", str(src), "--config", str(cfg_file), "--out-dir", str(out_dir), "--preset", "hormozi",
    ])
    assert res.exit_code == 0, res.output
    assert "Aucun envoi effectué au VPS" in res.output
    mp4s = list(out_dir.glob("*.mp4"))
    assert len(mp4s) == 1
    assert not (tmp_path / "data" / "state.db").exists()


def test_fetch_metrics_tiktok_and_instagram(tmp_path, monkeypatch):
    store = Store(tmp_path / "p.db")
    tt = AccountConfig(name="tt", platform="tiktok")
    store.save_token("tt", {"access_token": "tok", "refresh_token": "r", "expires_at": 4e9})
    monkeypatch.setattr(platforms, "_tiktok_post", lambda c, p, d: {
        "videos": [{"id": "v1", "view_count": 4200, "like_count": 310, "comment_count": 12}]
    })
    res_tt = platforms.fetch_metrics(tt, ["v1"], store)
    assert res_tt == {"v1": {"views": 4200, "likes": 310, "comments": 12}}

    ig = AccountConfig(name="ig", platform="instagram")
    store.save_token("ig", {"access_token": "tok", "user_id": "99", "expires_at": 4e9})

    def fake_client_get(self, url, **kw):
        if url.endswith("/insights"):
            return _resp(200, {"data": [{"values": [{"value": 9500}]}]})
        return _resp(200, {"like_count": 640, "comments_count": 25})

    monkeypatch.setattr(platforms.httpx.Client, "get", fake_client_get)
    res_ig = platforms.fetch_metrics(ig, ["ig1"], store)
    assert res_ig == {"ig1": {"views": 9500, "likes": 640, "comments": 25}}

