"""Lot 7 : titre YouTube, légendes TikTok/Instagram et variantes d'accroche générés dans le même appel."""

import json

import pytest

from videocam.config import AccountConfig, HighlightsConfig
from videocam.highlights import CLIP_SCHEMA, LLMResponse, LLMUsage, build_system_prompt, parse_clips, select_highlights
from videocam.models import Clip, Segment, Transcript, VideoMeta, Word
from videocam.pipeline import clip_meta
from videocam.publisher.scheduling import account_texts

NEW_META = {"title": "Le café de 16 h", "description": "La caféine reste 6 h dans le sang.",
            "hashtags": ["sommeil", "cafe"], "source_url": "https://youtube.com/watch?v=x", "source_channel": "Labo",
            "texts": {"youtube_title": "Café après 16 h : pourquoi tu dors mal",
                      "tiktok_caption": "Tu bois encore un café à 17 h ?",
                      "instagram_caption": "Une demi-dose de caféine au coucher. Essaie la règle des 14 h."},
            "hook_variants": ["Ton café te suit au lit", "6 heures de demi-vie"]}
OLD_META = {k: v for k, v in NEW_META.items() if k not in ("texts", "hook_variants")}


def _transcript() -> Transcript:
    words = [Word(i * 0.5, i * 0.5 + 0.4, "mot" + ("." if i % 8 == 7 else "")) for i in range(120)]
    return Transcript("fr", 60.0, [Segment(0, 60, "x", words)])


def test_schema_and_prompt_ask_for_platform_texts():
    props = CLIP_SCHEMA["properties"]["clips"]["items"]
    for key in ("youtube_title", "tiktok_caption", "instagram_caption", "hook_variants"):
        assert key in props["properties"] and key in props["required"]
    system = build_system_prompt(HighlightsConfig(), "fr")
    assert "youtube_title" in system and "exactly 2 alternative" in system


def test_parse_clips_reads_new_fields_and_tolerates_old_payloads():
    new = parse_clips(json.dumps({"clips": [{"start": 1, "end": 30, "title": "t", "hook": "h", "description": "d",
                                             "hashtags": [], "score": 80, "reason": "r", "youtube_title": "YT",
                                             "tiktok_caption": "TT", "instagram_caption": "IG",
                                             "hook_variants": ["a", "b"]}]}))[0]
    assert (new.youtube_title, new.tiktok_caption, new.instagram_caption, new.hook_variants) == ("YT", "TT", "IG", ["a", "b"])
    old = parse_clips('{"clips": [{"start": 1, "end": 30, "title": "t", "score": 80}]}')[0]
    assert old.youtube_title == "" and old.hook_variants == []


def test_same_call_produces_texts_that_reach_clip_meta():
    class Prov:
        calls = 0

        def complete(self, *, system, user, schema, cfg):
            Prov.calls += 1
            clip = {"start": 4.0, "end": 30.0, "title": "Titre", "hook": "Accroche", "description": "Desc",
                    "hashtags": ["a"], "score": 88, "reason": "r", "youtube_title": "  Titre YouTube  ",
                    "tiktok_caption": "Légende TikTok ?", "instagram_caption": "Légende Insta.",
                    "hook_variants": ["Variante 1", "Variante 2", "en trop"]}
            return LLMResponse(json.dumps({"clips": [clip]}), "end_turn", usage=LLMUsage(model=cfg.model, calls=1))

    meta = VideoMeta("v", "https://youtu.be/v?x=1", "T", "C", "", 60.0)
    clips = select_highlights(meta, _transcript(), HighlightsConfig(min_duration=10, max_duration=40), provider=Prov())
    assert Prov.calls == 1 and len(clips) == 1
    c = clips[0]
    assert c.youtube_title == "Titre YouTube" and c.hook_variants == ["Variante 1", "Variante 2"]
    m = clip_meta(meta, c, _transcript(), [], "crop")
    assert m["texts"] == {"youtube_title": "Titre YouTube", "tiktok_caption": "Légende TikTok ?",
                          "instagram_caption": "Légende Insta."}
    assert m["hook_variants"] == ["Variante 1", "Variante 2"]
    assert m["niche"] is None and clip_meta(meta, c, _transcript(), [], "crop", niche="science")["niche"] == "science"
    legacy = clip_meta(meta, Clip(1, 20, "t", "h", "d", [], 80, "r"), _transcript(), [], "crop")
    assert legacy["texts"] == {} and legacy["hook_variants"] == []


@pytest.mark.parametrize("meta,yt_title,tt_head,ig_head", [
    (NEW_META, "Café après 16 h : pourquoi tu dors mal #Shorts", "Tu bois encore un café à 17 h ?",
     "Une demi-dose de caféine au coucher."),
    (OLD_META, "Le café de 16 h #Shorts", "Le café de 16 h", "Le café de 16 h"),       # clips déjà en file
])
def test_account_texts_use_platform_texts_when_present(meta, yt_title, tt_head, ig_head):
    yt = account_texts(AccountConfig(name="yt", platform="youtube"), meta, True)
    assert yt["title"] == yt_title and "Source : Labo" in yt["description"] and yt["tags"] == ["sommeil", "cafe"]
    tt = account_texts(AccountConfig(name="tt", platform="tiktok", caption_suffix="Abonne-toi"), meta, False)
    assert tt["caption"].startswith(tt_head) and "#sommeil #cafe" in tt["caption"] and tt["caption"].endswith("Abonne-toi")
    ig = account_texts(AccountConfig(name="ig", platform="instagram"), meta, False)
    assert ig["caption"].startswith(ig_head) and "#sommeil" in ig["caption"]
    if meta is NEW_META:
        assert "La caféine reste 6 h" not in tt["caption"]     # le texte TikTok remplace titre + description


def test_publish_sends_platform_texts(tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    from videocam.config import PublisherConfig
    from videocam.publisher import platforms
    from videocam.publisher.server import Publisher

    pub = Publisher(PublisherConfig.model_validate({"data_dir": str(tmp_path / "pub"), "accounts": [
        {"name": "yt", "platform": "youtube"}, {"name": "tt", "platform": "tiktok"}]}))
    sent = {}
    monkeypatch.setattr(platforms, "publish_youtube", lambda p, texts, a, s: sent.update(yt=texts) or {"id": "y"})
    monkeypatch.setattr(platforms, "publish_tiktok", lambda p, texts, a, s, d=0: sent.update(tt=texts) or {"id": "t"})
    pub.enqueue("a.mp4", NEW_META | {"score": 90})
    for job in pub.store.list_jobs():
        pub.publish(pub.cfg.account(job["account"]), pub.store.job(job["id"]))
    assert sent["yt"]["title"].startswith("Café après 16 h") and sent["tt"]["caption"].startswith("Tu bois encore")


def test_dashboard_edits_platform_texts(tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    cfg = tmp_path / "publisher.yaml"
    cfg.write_text(f"data_dir: {tmp_path / 'pub'}\npoll_seconds: 3600\npublic_base_url: http://testserver\n"
                   "accounts:\n  - name: tt\n    platform: tiktok\n", encoding="utf-8")
    monkeypatch.setenv("VIDEOCAM_PUBLISHER_CONFIG", str(cfg))
    monkeypatch.setenv("VIDEOCAM_TOKEN", "secret")
    from videocam.publisher import server

    with TestClient(server.app) as client:
        cid = server.publisher.store.add_clip("a.mp4", NEW_META | {"score": 80})
        server.publisher.store.add_job(cid, "tt")
        client.post("/login", data={"token": "secret"})
        dash = client.get("/dashboard").text
        assert "Tu bois encore un café à 17 h ?" in dash and "Ton café te suit au lit" in dash
        r = client.patch(f"/api/clips/{cid}", json={"tiktok_caption": "Nouvelle légende", "instagram_caption": ""})
        texts = r.json()["meta"]["texts"]
        assert texts["tiktok_caption"] == "Nouvelle légende" and "instagram_caption" not in texts
        assert texts["youtube_title"].startswith("Café après 16 h")
