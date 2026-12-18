"""Créneaux appris à partir des vues, validation en un geste depuis Telegram."""

import re
import time
from datetime import date, datetime
from zoneinfo import ZoneInfo

import pytest

pytest.importorskip("fastapi")

from videocam.publisher.learning import learned_slots  # noqa: E402

PARIS = ZoneInfo("Europe/Paris")


def _samples(spec: dict[int, list[int]]) -> list[tuple[float, int]]:
    out = []
    for hour, views in spec.items():
        for d, v in enumerate(views):
            out.append((datetime(2026, 11, 1 + d, hour, 10, tzinfo=PARIS).timestamp(), v))
    return out


SPEC = {9: [100] * 6, 12: [300] * 6, 18: [900] * 6, 19: [950] * 2, 21: [700] * 6, 23: [5000]}


def test_learned_slots_pick_the_best_hours_with_spacing_and_window():
    s = _samples(SPEC)
    assert learned_slots(s, PARIS, 2, ("09:00", "22:00"), explore=0) == ["19:00", "21:00"]
    assert learned_slots(s, PARIS, 3, ("09:00", "22:00"), explore=0) == ["12:00", "19:00", "21:00"]
    assert learned_slots(s, PARIS, 2, ("09:00", "22:00"), min_gap_hours=3, explore=0) == ["12:00", "19:00"]
    assert learned_slots(s[:10], PARIS, 2, ("09:00", "22:00")) is None              # pas assez de mesures
    explored = learned_slots(s, PARIS, 2, ("09:00", "22:00"), explore=1, day=date(2026, 12, 2), seed="tt")
    assert "19:00" in explored and len(explored) == 2                               # le meilleur reste
    other = int(next(x for x in explored if x != "19:00")[:2])
    assert 9 <= other <= 22 and abs(other - 19) >= 2                                # exploration dans la plage


def _pub(tmp_path, accounts, **extra):
    from videocam.config import PublisherConfig
    from videocam.publisher.server import Publisher

    return Publisher(PublisherConfig.model_validate({"data_dir": str(tmp_path / "pub"), "accounts": accounts,
                                                     "analytics": {"enabled": False}} | extra))


def test_publisher_uses_learned_slots_once_enough_posts_are_measured(tmp_path):
    pub = _pub(tmp_path, [{"name": "tt", "platform": "tiktok", "max_per_day": 2, "learn_slots": True,
                           "slots": ["10:00", "15:00"], "window": ["09:00", "22:00"], "min_gap_minutes": 120}])
    acc = pub.cfg.account("tt")
    now = datetime(2026, 12, 1, 8, 0, tzinfo=PARIS).timestamp()
    assert pub.schedule_for(acc, now).slots == ["10:00", "15:00"]                  # rien d'appris encore
    for i, (ts, views) in enumerate(_samples(SPEC)):
        pub.enqueue(f"c{i}.mp4", {"title": f"c{i}", "score": 50, "clip_key": f"k{i}"})
        job = pub.store.list_jobs(limit=1)[0]
        pub.store.conn.execute("UPDATE jobs SET status='done', published_at=? WHERE id=?", (ts, job["id"]))
        pub.store.save_metrics(job["id"], views=views, likes=0, comments=0)
    pub.store.conn.commit()
    pub._learned.clear()
    slots = pub.schedule_for(acc, now).slots
    assert len(slots) == 2 and "19:00" in slots
    assert pub.status()["accounts"][0]["learned_slots"] == slots
    assert pub.account_defaults("youtube")["learn_slots"] is True


@pytest.fixture
def tg_server(tmp_path, monkeypatch):
    cfg = tmp_path / "publisher.yaml"
    cfg.write_text(f"data_dir: {tmp_path / 'pub'}\npoll_seconds: 3600\npublic_base_url: https://vps.test\n"
                   "require_approval: true\nnotifications:\n  telegram_chat_id: '4242'\n"
                   "accounts:\n  - name: tt\n    platform: tiktok\n  - name: yt\n    platform: youtube\n",
                   encoding="utf-8")
    monkeypatch.setenv("VIDEOCAM_PUBLISHER_CONFIG", str(cfg))
    monkeypatch.setenv("VIDEOCAM_TOKEN", "secret")
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "bot-token")
    from videocam.publisher import notify, server

    calls = []

    def fake_telegram(self, method, payload):
        calls.append((method, payload))
        return {"ok": True, "result": True}

    monkeypatch.setattr(notify.Notifier, "telegram", fake_telegram)
    monkeypatch.setattr(notify.Notifier, "_post", lambda self, channel, url, payload: True)
    return server, calls


def test_pending_clip_gets_buttons_and_one_tap_approval(tg_server):
    from fastapi.testclient import TestClient

    server, calls = tg_server
    with TestClient(server.app) as client:
        pub = server.publisher
        assert pub.register_telegram_webhook()
        hook = next(p for m, p in calls if m == "setWebhook")
        assert hook["url"] == "https://vps.test/telegram/webhook" and hook["allowed_updates"] == ["callback_query"]
        assert re.fullmatch(r"[A-Za-z0-9_-]{1,256}", hook["secret_token"])

        r = pub.enqueue("c.mp4", {"title": "Mon clip", "score": 88, "clip_key": "v:1"})
        assert {j["status"] for j in r["jobs"]} == {"pending_review"}
        msg = next(p for m, p in calls if m == "sendMessage")
        approve, reject = (b["callback_data"] for b in msg["reply_markup"]["inline_keyboard"][0])
        assert len(approve.encode()) <= 64 and approve.startswith("ok:")
        assert msg["reply_markup"]["inline_keyboard"][1][0]["url"].startswith("https://vps.test/media/")

        def press(data, chat="4242", secret=None):
            return client.post("/telegram/webhook", headers={"X-Telegram-Bot-Api-Secret-Token": secret or hook["secret_token"]},
                               json={"update_id": 1, "callback_query": {
                                   "id": "cb1", "data": data,
                                   "message": {"message_id": 7, "chat": {"id": int(chat)}, "text": "À valider"}}})

        assert press(approve, secret="faux").status_code == 401
        press(approve, chat="9999")                                       # autre discussion : ignoré
        press(approve.rsplit(":", 1)[0] + ":0000000000000000")             # signature falsifiée : ignorée
        assert {j["status"] for j in pub.store.list_jobs()} == {"pending_review"}
        assert press(approve).status_code == 200
        assert {j["status"] for j in pub.store.list_jobs()} == {"queued"}
        answers = [p["text"] for m, p in calls if m == "answerCallbackQuery"]
        assert answers == ["Validé (2 compte(s))"]
        assert any(m == "editMessageText" and "Validé" in p["text"] for m, p in calls)
        press(reject)
        assert [p["text"] for m, p in calls if m == "answerCallbackQuery"][-1] == "Déjà traité"


def test_reject_from_telegram(tg_server):
    from fastapi.testclient import TestClient

    server, calls = tg_server
    with TestClient(server.app) as client:
        pub = server.publisher
        pub.enqueue("c.mp4", {"title": "Bof", "score": 70, "clip_key": "v:2"})
        msg = next(p for m, p in calls if m == "sendMessage")
        reject = msg["reply_markup"]["inline_keyboard"][0][1]["callback_data"]
        client.post("/telegram/webhook", headers={"X-Telegram-Bot-Api-Secret-Token": pub.telegram_secret()},
                    json={"callback_query": {"id": "x", "data": reject, "message": {"chat": {"id": 4242}}}})
        assert {j["status"] for j in pub.store.list_jobs()} == {"rejected"}
        assert time.time() > 0
