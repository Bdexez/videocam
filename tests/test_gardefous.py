"""Garde-fous de publication : SponsorBlock, modération, anti-doublon perceptuel, démarrage en douceur,
période d'essai."""

import hashlib
import json
import shutil
import subprocess
import time
from datetime import datetime
from zoneinfo import ZoneInfo

import httpx
import pytest

from videocam.config import HighlightsConfig
from videocam.highlights import LLMResponse, LLMUsage
from videocam.models import Clip, Segment, Transcript, Word
from videocam.moderation import moderate
from videocam.phash import hamming, is_near_duplicate
from videocam.sponsorblock import fetch_segments, overlaps_sponsor, strip_transcript

needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg absent")
FAKE_MP4 = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom"


def test_sponsorblock_uses_a_hash_prefix_and_keeps_only_this_video():
    seen = {}

    def handler(req: httpx.Request) -> httpx.Response:
        seen["path"], seen["params"] = req.url.path, dict(req.url.params)
        return httpx.Response(200, json=[
            {"videoID": "autre", "segments": [{"segment": [0, 50], "category": "sponsor"}]},
            {"videoID": "abc", "segments": [{"segment": [30.5, 60.0], "category": "sponsor"},
                                            {"segment": [300, 310], "category": "selfpromo"}]}])

    client = httpx.Client(transport=httpx.MockTransport(handler))
    segs = fetch_segments("abc", ["sponsor", "selfpromo"], client=client)
    assert segs == [(30.5, 60.0, "sponsor"), (300.0, 310.0, "selfpromo")]
    assert seen["path"].endswith("/" + hashlib.sha256(b"abc").hexdigest()[:4])  # jamais l'identifiant en clair
    assert json.loads(seen["params"]["categories"]) == ["sponsor", "selfpromo"]
    assert fetch_segments("abc", ["sponsor"], client=httpx.Client(
        transport=httpx.MockTransport(lambda r: httpx.Response(404)))) == []
    assert fetch_segments("abc", ["sponsor"], client=httpx.Client(
        transport=httpx.MockTransport(lambda r: (_ for _ in ()).throw(httpx.ConnectError("x"))))) == []

    tr = Transcript("fr", 100, [Segment(0, 30, "intro"), Segment(31, 59, "pub"), Segment(59, 90, "suite")])
    assert [s.text for s in strip_transcript(tr, segs).segments] == ["intro", "suite"]
    assert overlaps_sponsor(Clip(40, 70, "t", "", "", [], 80, ""), segs)
    assert not overlaps_sponsor(Clip(58, 90, "t", "", "", [], 80, ""), segs)


class FakeLLM:
    def __init__(self, payload=None, error=False):
        self.payload, self.error = payload, error

    def complete(self, *, system, user, schema, cfg):
        if self.error:
            raise RuntimeError("panne")
        self.model, self.user = cfg.model, json.loads(user)
        return LLMResponse(json.dumps(self.payload), usage=LLMUsage(model=cfg.model, calls=1))


def _clips(n):
    return [Clip(i * 30.0, i * 30.0 + 25, f"Titre {i}", "h", "d", [], 80, "") for i in range(n)]


def test_moderation_blocks_flags_and_fails_safe():
    tr = Transcript("fr", 120, [Segment(0, 120, "x", words=[Word(1, 2, "bonjour"), Word(31, 32, "danger")])])
    llm = FakeLLM({"clips": [
        {"index": 0, "verdict": "ok", "flags": [], "reason": ""},
        {"index": 1, "verdict": "block", "flags": ["dangerous", "inventé"], "reason": "défi dangereux"}]})
    v = moderate(_clips(3), tr, HighlightsConfig(), "claude-haiku-5-5", provider=llm)
    assert [x["verdict"] for x in v] == ["ok", "block", "review"]     # clip non relu : validation manuelle
    assert v[1]["flags"] == ["dangerous"] and llm.model == "claude-haiku-5-5"
    assert llm.user["clips"][1]["transcript"] == "danger"
    assert {x["verdict"] for x in moderate(_clips(2), tr, HighlightsConfig(), "m", provider=FakeLLM(error=True))} \
        == {"review"}


def test_pipeline_drops_blocked_clips_and_marks_reviews(tmp_path, monkeypatch):
    from videocam import moderation, pipeline
    from videocam.config import WorkerConfig
    from videocam.models import VideoMeta
    from videocam.timing import Timings

    pipe = pipeline.Pipeline(WorkerConfig.model_validate({"workdir": str(tmp_path / "w")}))
    monkeypatch.setattr(moderation, "get_provider", lambda name: FakeLLM({"clips": [
        {"index": 0, "verdict": "review", "flags": ["defamation"], "reason": "accuse une personne réelle"},
        {"index": 1, "verdict": "block", "flags": ["hate"], "reason": "propos haineux"},
        {"index": 2, "verdict": "ok", "flags": [], "reason": ""}]}))
    tr = Transcript("fr", 120, [Segment(0, 120, "x")])
    kept = pipe._moderate("vid", _clips(3), tr, Timings())
    assert [c.title for c in kept] == ["Titre 0", "Titre 2"]
    assert kept[0].review == {"flags": ["defamation"], "reason": "accuse une personne réelle"} and kept[1].review == {}
    meta = pipeline.clip_meta(VideoMeta("vid", "u", "T", "C", "", 120), kept[0], tr, [], "crop")
    assert meta["review"]["flags"] == ["defamation"]
    assert pipe.db.conn.execute("SELECT model FROM llm_usage").fetchone()[0] == "claude-haiku-5-5"


@needs_ffmpeg
def test_perceptual_hash_survives_reencoding_but_not_another_video(tmp_path):
    from videocam.phash import video_phashes

    def make(name, src, extra=()):
        out = tmp_path / name
        subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i", src, *extra,
                        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "35", str(out)], check=True, timeout=60)
        return out

    a = video_phashes(make("a.mp4", "testsrc2=s=540x960:r=25:d=6"), 6.0)
    b = video_phashes(make("b.mp4", "testsrc2=s=540x960:r=25:d=6", ["-vf", "drawbox=x=40:y=820:w=460:h=60:c=white@0.8:t=fill"]), 6.0)
    c = video_phashes(make("c.mp4", "mandelbrot=s=540x960:r=25", ["-t", "6"]), 6.0)
    assert len(a) == 5 and all(len(h) == 16 for h in a)
    assert is_near_duplicate(a, b)                                       # même moment, sous-titre différent
    assert not is_near_duplicate(a, c)
    assert hamming("ff", "0f") == 4 and not is_near_duplicate([], a)


def _pub(tmp_path, accounts, **extra):
    from videocam.config import PublisherConfig
    from videocam.publisher.server import Publisher

    return Publisher(PublisherConfig.model_validate({"data_dir": str(tmp_path / "pub"), "accounts": accounts,
                                                     "analytics": {"enabled": False}} | extra))


H = ["0f0f0f0f0f0f0f0f", "00ff00ff00ff00ff", "ffff0000ffff0000", "0123456789abcdef", "fedcba9876543210"]


def test_publisher_refuses_near_duplicates_and_routes_reviews(tmp_path):
    pub = _pub(tmp_path, [{"name": "tt", "platform": "tiktok"}])
    sent = []
    pub.notifier.send = lambda event, title, msg, **kw: sent.append(event) or True
    (pub.media_dir / "a.mp4").write_bytes(FAKE_MP4)
    pub.enqueue("a.mp4", {"title": "A", "score": 80, "clip_key": "v:1", "phash": H})
    near = [h[:-1] + ("0" if h[-1] != "0" else "1") for h in H]           # 1 à 4 bits d'écart par image
    (pub.media_dir / "b.mp4").write_bytes(FAKE_MP4)
    r = pub.enqueue("b.mp4", {"title": "B", "score": 90, "clip_key": "w:7", "phash": near})
    assert r["duplicate"] and r["duplicate_of"] == pub.store.clip_by_key("v:1")["id"] and r["jobs"] == []
    assert not (pub.media_dir / "b.mp4").exists() and pub.store.clip_by_key("w:7") is None
    far = ["f" * 16, "0" * 16, "f0" * 8, "0f" * 8, "aa" * 8]
    assert not pub.enqueue("c.mp4", {"title": "C", "score": 70, "clip_key": "x:1", "phash": far})["duplicate"]
    pub.cfg.dedupe_distance = 0
    assert not pub.enqueue("d.mp4", {"title": "D", "score": 70, "clip_key": "z:1", "phash": near})["duplicate"]

    r = pub.enqueue("e.mp4", {"title": "Sensible", "score": 85, "clip_key": "r:1",
                              "review": {"flags": ["defamation"], "reason": "personne réelle"}})
    assert [j["status"] for j in r["jobs"]] == ["pending_review"] and "review_needed" in sent


def test_ramp_up_raises_the_daily_cap_progressively(tmp_path, monkeypatch):
    pub = _pub(tmp_path, [{"name": "tt", "platform": "tiktok", "max_per_day": 5, "ramp_up_days": 14,
                           "slots": ["10:00", "12:00", "14:00", "16:00", "18:00"], "min_gap_minutes": 0}])
    acc = pub.cfg.account("tt")
    now = time.time()
    assert pub.effective_schedule(acc, now).max_per_day == 1                       # aucune publication : 1/jour
    pub.enqueue("old.mp4", {"title": "Ancien", "score": 50, "clip_key": "o"})
    job = pub.store.list_jobs()[0]
    pub.store.conn.execute("UPDATE jobs SET status='done', published_at=? WHERE id=?", (now - 7 * 86400, job["id"]))
    pub.store.conn.commit()
    assert pub.effective_schedule(acc, now).max_per_day == 3                       # ceil(5 × 8 / 14)
    assert pub.effective_schedule(acc.model_copy(update={"ramp_up_days": 0}), now).max_per_day == 5
    assert next(a for a in pub.status()["accounts"])["effective_max_per_day"] == 3

    fresh = _pub(tmp_path / "f", [{"name": "tt", "platform": "tiktok", "max_per_day": 5, "ramp_up_days": 14,
                                   "slots": ["10:00", "14:00"], "min_gap_minutes": 0}])
    for i in range(3):
        fresh.enqueue(f"c{i}.mp4", {"title": f"c{i}", "score": 60 + i, "clip_key": f"k{i}"})
    monkeypatch.setattr(fresh, "publish", lambda acc, job: {"id": "x"})
    day = datetime(2026, 12, 2, 10, 5, tzinfo=ZoneInfo("Europe/Paris")).timestamp()
    fresh.clock = lambda: day
    assert len(fresh.tick(day)) == 1
    fresh._inflight["tt"].result(5)
    later = day + 4 * 3600
    fresh.clock = lambda: later
    assert fresh.tick(later) == []                                                  # plafond du premier jour : 1


def test_trial_posts_are_private_then_public(tmp_path, monkeypatch):
    from videocam.publisher import platforms

    pub = _pub(tmp_path, [{"name": "yt", "platform": "youtube", "privacy": "public", "trial_posts": 2}])
    seen = []
    monkeypatch.setattr(platforms, "publish_youtube", lambda path, texts, acc, store: (
        seen.append((acc.privacy, texts.get("trial"))) or {"id": "v", "url": "u"}))
    sent = []
    pub.notifier.send = lambda event, title, msg, **kw: sent.append(title) or True
    for i in range(3):
        pub.enqueue(f"c{i}.mp4", {"title": f"c{i}", "score": 50, "clip_key": f"k{i}"})
    for job in sorted(pub.store.list_jobs(), key=lambda j: j["id"]):
        pub.run_job(pub.cfg.account("yt"), pub.store.job(job["id"]))
    assert seen == [("private", True), ("private", True), ("public", None)]
    assert sent == ["Publication d'essai 1/2 sur yt", "Publication d'essai 2/2 sur yt"]
    assert next(a for a in pub.status()["accounts"])["trial_left"] == 0
    assert pub.account_defaults("tiktok")["trial_posts"] == 3 and pub.account_defaults("tiktok")["ramp_up_days"] == 14


def test_instagram_trial_reel_parameter(tmp_path, monkeypatch):
    from videocam.config import AccountConfig
    from videocam.publisher import platforms
    from videocam.publisher.store import Store

    store = Store(tmp_path / "p.db")
    store.save_token("ig", {"access_token": "a", "user_id": "42", "expires_at": 4e9})
    bodies = []

    def handler(req):
        if req.url.path.endswith("/content_publishing_limit"):
            return httpx.Response(200, json={"data": [{"quota_usage": 0, "config": {"quota_total": 50}}]})
        if req.url.path.endswith("/media"):
            bodies.append(dict(httpx.QueryParams(req.content.decode())))
            return httpx.Response(200, json={"id": "cont1"})
        return httpx.Response(200, json={"status_code": "FINISHED"})

    real = httpx.Client
    monkeypatch.setattr(platforms.httpx, "Client", lambda **kw: real(transport=httpx.MockTransport(handler), **kw))
    platforms.publish_instagram("https://vps/m.mp4", {"caption": "c", "trial": True},
                                AccountConfig(name="ig", platform="instagram"), store, publish=False)
    assert json.loads(bodies[0]["trial_params"]) == {"graduation_strategy": "MANUAL"}
