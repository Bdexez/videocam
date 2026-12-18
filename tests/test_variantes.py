"""Passe de montage par compte : variantes du master (même clip_key), banque de musique, couverture."""

import json
import shutil
import subprocess
import time
from pathlib import Path

import httpx
import pytest
from pydantic import ValidationError

from videocam.config import RenderConfig, WorkerConfig
from videocam.models import Clip, Word
from videocam.music import MusicBank

needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg absent")
FAKE_MP4 = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom"


def _bank(tmp_path, tracks: list[dict], files=("calme.mp3", "rythme.mp3", "doux.mp3")) -> Path:
    root = tmp_path / "bank"
    root.mkdir(exist_ok=True)
    for f in files:
        (root / f).write_bytes(b"x")
    (root / "bank.yaml").write_text(json.dumps({"tracks": tracks}), encoding="utf-8")  # JSON est du YAML
    return root


def test_music_bank_requires_declared_licenses_and_picks_by_mood(tmp_path):
    root = _bank(tmp_path, [
        {"file": "calme.mp3", "moods": ["inspiring", "emotional"], "license": "cc0"},
        {"file": "rythme.mp3", "moods": ["funny"], "license": "cc_by", "attribution": "Artiste — Titre (CC BY)"},
        {"file": "doux.mp3", "moods": ["funny"], "license": "royalty_free"},
        {"file": "absent.mp3", "moods": ["funny"], "license": "own"}])
    bank = MusicBank.load(root)
    assert [t.file for t in bank.tracks] == ["calme.mp3", "rythme.mp3", "doux.mp3"]   # fichier absent ignoré
    picks = {bank.pick("funny", f"k:{i}").file for i in range(40)}
    assert picks == {"rythme.mp3", "doux.mp3"}                                       # humeur respectée, variée
    assert bank.pick("funny", "k:1") == bank.pick("funny", "k:1")                    # stable
    assert bank.pick("tense", "x").file in {"calme.mp3", "rythme.mp3", "doux.mp3"}   # sinon toute la banque
    assert MusicBank.credit(bank.tracks[1]) == "Artiste — Titre (CC BY)" and MusicBank.credit(bank.tracks[0]) == ""
    with pytest.raises(ValidationError, match="license"):
        MusicBank.load(_bank(tmp_path, [{"file": "calme.mp3", "moods": []}]))
    with pytest.raises(ValidationError, match="attribution"):
        MusicBank.load(_bank(tmp_path, [{"file": "calme.mp3", "license": "cc_by"}]))


@needs_ffmpeg
def test_variant_reuses_the_master_analysis_and_cover_is_chosen(tmp_path, monkeypatch):
    from videocam import reframe, render
    from videocam.cover import choose_cover_ms

    src = tmp_path / "src.mp4"
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                    "testsrc2=s=1280x720:r=30:d=10", "-f", "lavfi", "-i", "sine=frequency=440:d=10",
                    "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", "-shortest", str(src)], check=True)
    music = tmp_path / "music.wav"
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                    "sine=frequency=220:d=4", str(music)], check=True)
    tracked = []
    monkeypatch.setattr(render, "ensure_face_model", lambda d: None)
    monkeypatch.setattr(render, "track_faces", lambda v, s, e, m, f, src_size=None: tracked.append(s) or [
        reframe.Sample(i / f, 640.0, []) for i in range(int((e - s) * f))])
    words = [Word(2.2 + i * 0.4, 2.5 + i * 0.4, w) for i, w in enumerate("une variante par compte".split())]
    clip = Clip(2.0, 8.0, "t", "Accroche", "", [], 90, "")
    cfg = RenderConfig(encoder="x264", layout="crop")
    analysis: dict = {}
    render.render_clip(src, clip, words, tmp_path / "m.mp4", cfg, tmp_path / "w", tmp_path / "models",
                       analysis=analysis)
    variant_cfg = cfg.model_copy(update={"watermark_text": "@moncompte", "bg_music": str(music)})
    render.render_clip(src, clip, words, tmp_path / "v.mp4", variant_cfg, tmp_path / "w", tmp_path / "models",
                       analysis=analysis)
    assert len(tracked) == 1 and "plan" in analysis                     # suivi de visage fait une seule fois

    def duration(p):
        out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(p)],
                             capture_output=True, text=True, check=True).stdout
        return float(out)

    assert abs(duration(tmp_path / "m.mp4") - duration(tmp_path / "v.mp4")) < 0.05
    ms = choose_cover_ms(tmp_path / "m.mp4", 6.0, None)
    assert 250 <= ms <= 6000
    assert choose_cover_ms(tmp_path / "absent.mp4", 6.0, None) == 1000


def _pipe(tmp_path, monkeypatch, **render):
    from videocam.pipeline import Pipeline

    monkeypatch.setenv("VIDEOCAM_WORKER_TOKEN", "vcw_x")
    return Pipeline(WorkerConfig.model_validate({"workdir": str(tmp_path / "w"), "render": render,
                                                 "shipper": {"vps_url": "https://vps.test"}}))


def test_variant_profiles_group_accounts_by_edit_settings(tmp_path, monkeypatch):
    root = _bank(tmp_path, [{"file": "rythme.mp3", "moods": ["funny"], "license": "cc_by", "attribution": "A — T"}])
    pipe = _pipe(tmp_path, monkeypatch, music_bank=str(root))
    acc = {"enabled": True, "connected": True, "languages": None, "niche": ""}
    pipe._status = {"accounts": [
        acc | {"name": "a1", "platform": "tiktok", "edit": {"watermark": "@a1", "music": False}},
        acc | {"name": "a3", "platform": "youtube", "edit": {"watermark": "@a1", "music": False}},
        acc | {"name": "a2", "platform": "instagram", "edit": {"watermark": "", "music": True}},
        acc | {"name": "off", "platform": "tiktok", "enabled": False, "edit": {"watermark": "@x"}},
        acc | {"name": "cuisine", "platform": "tiktok", "niche": "cuisine", "edit": {"watermark": "@c"}},
        acc | {"name": "nu", "platform": "tiktok", "edit": {"watermark": "", "music": False}}]}
    pipe._backlog_checked = time.time()
    profiles = pipe.variant_profiles({"clip_key": "v:1", "mood": "funny", "language": "fr", "accounts": []})
    assert [(p["watermark"], p["music"], names) for p, names in profiles] == [
        ("@a1", None, ["a1", "a3"]), (None, "rythme.mp3", ["a2"])]
    assert profiles[1][0]["music_credit"] == "A — T"
    pipe._status = None
    pipe._backlog_checked = time.time()
    assert pipe.variant_profiles({"clip_key": "v:1"}) == []             # VPS muet : le master sert partout


class FakeShipper:
    def __init__(self):
        self.sent, self.variants = [], []

    def send(self, path, meta_json):
        self.sent.append(path.name)
        return {}

    def send_variant(self, path, clip_key, accounts, meta):
        self.variants.append((path.name, clip_key, accounts, meta))
        return {}

    def platforms_for(self, targets):
        return {"youtube", "tiktok", "instagram"}


def test_variants_are_shipped_after_their_master(tmp_path, monkeypatch):
    pipe = _pipe(tmp_path, monkeypatch)
    pipe.cfg.shipper.validate_output = False
    pipe.shipper = FakeShipper()
    pipe.db.set_video("v", "u", "done")
    master, variant = tmp_path / "m.mp4", tmp_path / "m.v1.mp4"
    master.write_bytes(FAKE_MP4)
    variant.write_bytes(FAKE_MP4)
    clip_id = pipe.db.add_clip("v", 0, 10, master, {"clip_key": "v:0.00", "title": "t"})
    pipe.db.add_variant(clip_id, ["a1", "a3"], variant, {"watermark": "@a1"})
    assert pipe.ship_pending() == 1
    assert pipe.shipper.sent == ["m.mp4"]
    assert pipe.shipper.variants == [("m.v1.mp4", "v:0.00", ["a1", "a3"], {"watermark": "@a1"})]
    assert not master.exists() and not variant.exists()                 # keep_media désactivé
    assert pipe.db.unshipped_variants() == []


def test_publisher_stores_variants_and_publishes_them_per_account(tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from videocam.publisher import platforms

    cfg = tmp_path / "publisher.yaml"
    cfg.write_text(f"data_dir: {tmp_path / 'pub'}\npoll_seconds: 3600\npublic_base_url: https://vps.test\n"
                   "one_account_per_platform: false\naccounts:\n  - name: tt\n    platform: tiktok\n"
                   "  - name: tt2\n    platform: tiktok\n", encoding="utf-8")
    monkeypatch.setenv("VIDEOCAM_PUBLISHER_CONFIG", str(cfg))
    monkeypatch.setenv("VIDEOCAM_TOKEN", "secret")
    from videocam.publisher import server

    auth = {"Authorization": "Bearer secret"}
    sent = []
    monkeypatch.setattr(platforms, "publish_tiktok", lambda path, texts, acc, store, duration=0: (
        sent.append((acc.name, path.name, texts)) or {"id": "x", "url": "u"}))
    with TestClient(server.app) as client:
        pub = server.publisher
        meta = {"title": "Clip", "score": 80, "clip_key": "v:1", "cover_ms": 2300, "description": "d"}
        r = client.post("/api/clips", headers=auth, data={"meta": json.dumps(meta)},
                        files={"file": ("c.mp4", FAKE_MP4, "video/mp4")})
        master = r.json()["file"]
        bad = client.post("/api/clips/variant", headers=auth, data={"meta": json.dumps({"clip_key": "x", "accounts": ["tt"]})},
                          files={"file": ("v.mp4", FAKE_MP4, "video/mp4")})
        assert bad.status_code == 404
        vmeta = {"clip_key": "v:1", "accounts": ["tt"], "watermark": "@tt", "music": "r.mp3",
                 "music_credit": "Artiste — Titre (CC BY)"}
        first = client.post("/api/clips/variant", headers=auth, data={"meta": json.dumps(vmeta)},
                            files={"file": ("v.mp4", FAKE_MP4, "video/mp4")}).json()["file"]
        second = client.post("/api/clips/variant", headers=auth, data={"meta": json.dumps(vmeta)},
                             files={"file": ("v.mp4", FAKE_MP4 + b"x", "video/mp4")}).json()["file"]
        assert not (pub.media_dir / first).exists()                     # variante remplacée : ancien fichier supprimé
        assert pub.status()["library"]["bytes"] == 2 * len(FAKE_MP4) + 1

        jobs = {j["account"]: j for j in pub.store.list_jobs()}
        for name in ("tt", "tt2"):
            pub.run_job(pub.cfg.account(name), pub.store.job(jobs[name]["id"]))
        by_acc = {a: (f, t) for a, f, t in sent}
        assert by_acc["tt"][0] == second and by_acc["tt2"][0] == master
        assert "Musique : Artiste — Titre (CC BY)" in by_acc["tt"][1]["caption"]
        assert "Musique" not in by_acc["tt2"][1]["caption"]
        assert by_acc["tt"][1]["cover_ms"] == 2300

        clip_id = pub.store.clip_by_key("v:1")["id"]
        pub.store.conn.execute("UPDATE clips SET created_at=0 WHERE id=?", (clip_id,))
        pub.store.conn.commit()
        assert pub.purge_media() == [clip_id]
        assert not (pub.media_dir / second).exists() and not (pub.media_dir / master).exists()


def test_tiktok_and_instagram_receive_the_chosen_cover(tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    from videocam.config import AccountConfig
    from videocam.publisher import platforms
    from videocam.publisher.store import Store

    store = Store(tmp_path / "p.db")
    store.save_token("tt", {"access_token": "tok", "refresh_token": "r", "expires_at": 4e9})
    store.save_token("ig", {"access_token": "a", "user_id": "42", "expires_at": 4e9})
    bodies = []

    def handler(req: httpx.Request) -> httpx.Response:
        path = req.url.path
        if path.endswith("/creator_info/query/"):
            return httpx.Response(200, json={"data": {"privacy_level_options": ["SELF_ONLY"]}, "error": {"code": "ok"}})
        if path.endswith("/video/init/"):
            bodies.append(json.loads(req.content))
            return httpx.Response(200, json={"data": {"publish_id": "p", "upload_url": "https://up/x"},
                                             "error": {"code": "ok"}})
        if path.endswith("/status/fetch/"):
            return httpx.Response(200, json={"data": {"status": "PUBLISH_COMPLETE",
                                                      "publicaly_available_post_id": [1]}, "error": {"code": "ok"}})
        if path.endswith("/content_publishing_limit"):
            return httpx.Response(200, json={"data": [{"quota_usage": 0, "config": {"quota_total": 50}}]})
        if path.endswith("/media"):
            bodies.append(dict(httpx.QueryParams(req.content.decode())))
            return httpx.Response(200, json={"id": "cont1"})
        if path.endswith("/cont1"):
            return httpx.Response(200, json={"status_code": "FINISHED"})
        return httpx.Response(404, json={})

    real_client = httpx.Client
    monkeypatch.setattr(platforms.httpx, "Client", lambda **kw: real_client(transport=httpx.MockTransport(handler), **kw))
    monkeypatch.setattr(platforms.httpx, "put", lambda url, **kw: httpx.Response(201))
    clip = tmp_path / "c.mp4"
    clip.write_bytes(b"\x00" * 1000)
    platforms.publish_tiktok(clip, {"caption": "c", "cover_ms": 2300}, AccountConfig(name="tt", platform="tiktok"),
                             store, duration=10)
    assert bodies[0]["post_info"]["video_cover_timestamp_ms"] == 2300
    platforms.publish_instagram("https://vps/m.mp4", {"caption": "c", "cover_ms": 2300},
                                AccountConfig(name="ig", platform="instagram"), store, publish=False)
    assert bodies[1]["thumb_offset"] == "2300" and bodies[1]["media_type"] == "REELS"
