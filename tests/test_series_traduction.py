"""Séries « Partie 1/2 » et sous-titres traduits (variantes par langue)."""

import json
import shutil
import subprocess
import time

import pytest

from videocam.config import HighlightsConfig, RenderConfig, WorkerConfig
from videocam.highlights import LLMResponse, LLMUsage, build_system_prompt, refine_clips, split_series
from videocam.models import Clip, Segment, Transcript, VideoMeta, Word
from videocam.subtitles import build_ass, series_label
from videocam.translate import phrases, spread, translate_clip

needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg absent")
FAKE_MP4 = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom"


def _words(seconds: float) -> list[Word]:
    """Un mot toutes les 0,4 s, une phrase tous les 12 mots (point final)."""
    out, t, i = [], 0.0, 0
    while t < seconds:
        i += 1
        out.append(Word(round(t, 2), round(t + 0.3, 2), f"mot{i}" + ("." if i % 12 == 0 else "")))
        t += 0.4
    return out


CFG = HighlightsConfig(min_duration=20, max_duration=60, series=True, min_score=50)


def test_split_series_cuts_long_moments_at_sentence_ends():
    words = _words(150)
    parts = split_series(words, 0.0, 100.0, CFG)
    assert len(parts) == 2 and parts[0][0] == 0.0 and parts[1][1] == 100.0
    assert all(15 <= b - a <= 69 for a, b in parts) and parts[1][0] >= parts[0][1]
    cut = next(w for w in words if abs(w.end - parts[0][1]) < 0.3)
    assert cut.text.endswith(".")                                         # coupe en fin de phrase
    assert split_series(words, 0.0, 50.0, CFG) == []                       # tient en un clip
    assert len(split_series(words, 0.0, 128.0, CFG)) == 2                   # 2 parties de 64 s
    assert split_series(words, 0.0, 140.0, CFG) == []                      # trop long même en 2 parties
    assert len(split_series(words, 0.0, 140.0, CFG.model_copy(update={"series_max_parts": 3}))) == 3


def test_refine_turns_a_long_moment_into_a_numbered_series():
    tr = Transcript("fr", 130, [Segment(0, 130, "x", words=_words(130))])
    raw = [Clip(0.0, 100.0, "Le titre", "L'accroche", "d", ["a"], 90, "r", hook_variants=["v1", "v2"])]
    clips = refine_clips(raw, tr, CFG)
    assert [(c.part, c.parts) for c in clips] == [(1, 2), (2, 2)] and clips[0].series == clips[1].series
    assert clips[0].hook == "L'accroche" and clips[1].hook == "Le titre" and clips[1].hook_variants == []
    single = refine_clips(raw, tr, CFG.model_copy(update={"series": False}))
    assert len(single) == 1 and single[0].parts == 0 and single[0].end - single[0].start <= 69
    assert "numbered series" in build_system_prompt(CFG, "fr")
    assert "numbered series" not in build_system_prompt(CFG.model_copy(update={"series": False}), "fr")


def test_series_label_on_screen():
    assert series_label(1, 2, "fr") == "Partie 1/2" and series_label(2, 3, "de-DE") == "Teil 2/3"
    assert series_label(1, 2, "en") == "Part 1/2" and series_label(0, 0, "fr") is None
    ass = build_ass([Word(0.1, 0.4, "salut")], 10.0, RenderConfig(), "Accroche", label="Partie 1/2")
    assert "Label,,0,0,0,,Partie 1/2" in ass and "Style: Label," in ass


def test_clip_meta_carries_the_series():
    from videocam.pipeline import clip_meta

    meta = VideoMeta("vid", "https://www.youtube.com/watch?v=vid", "T", "C", "", 600)
    m = clip_meta(meta, Clip(1, 50, "t", "h", "", [], 80, "", series="1.00", part=2, parts=2),
                  Transcript("fr", 600, []), [], "crop")
    assert m["series"] == {"id": "vid:1.00", "part": 2, "parts": 2}
    assert clip_meta(meta, Clip(1, 50, "t", "h", "", [], 80, ""), Transcript("fr", 600, []), [], "crop")["series"] is None


def _pub(tmp_path, accounts, **extra):
    from videocam.config import PublisherConfig
    from videocam.publisher.server import Publisher

    return Publisher(PublisherConfig.model_validate({"data_dir": str(tmp_path / "pub"), "accounts": accounts,
                                                     "analytics": {"enabled": False}} | extra))


def _series_meta(part, score=70, **kw):
    return {"title": "Histoire", "score": score, "language": "fr", "clip_key": f"vid:{part}",
            "series": {"id": "vid:0.00", "part": part, "parts": 2}} | kw


def test_series_parts_follow_part_one_and_publish_in_order(tmp_path, monkeypatch):
    from videocam.publisher.scheduling import account_texts

    pub = _pub(tmp_path, [{"name": "yt-a", "platform": "youtube", "max_per_day": 5},
                          {"name": "yt-b", "platform": "youtube", "max_per_day": 5}])
    pub.enqueue("other.mp4", {"title": "Autre", "score": 50, "clip_key": "o", "accounts": ["yt-a"]})
    r1 = pub.enqueue("p1.mp4", _series_meta(1))
    target = r1["jobs"][0]["account"]
    assert target == "yt-b"                                              # le moins chargé
    pub.enqueue("best.mp4", {"title": "Top", "score": 99, "clip_key": "best", "accounts": ["yt-b"]})
    r2 = pub.enqueue("p2.mp4", _series_meta(2))
    assert [j["account"] for j in r2["jobs"]] == ["yt-b"]                # la suite va au même compte

    now = time.time()
    assert pub.pick(pub.cfg.account("yt-b"), now)["file"] == "best.mp4"  # partie 2 bloquée tant que 1 non publiée
    p1 = next(j for j in pub.store.list_jobs(account="yt-b") if j["title"] == "Histoire" and j["file"] == "p1.mp4")
    pub.store.conn.execute("UPDATE jobs SET status='done' WHERE id=?", (p1["id"],))
    pub.store.conn.commit()
    assert pub.pick(pub.cfg.account("yt-b"), now)["file"] == "p2.mp4"    # puis elle passe devant

    yt = account_texts(pub.cfg.account("yt-b"), _series_meta(2), True)
    assert yt["title"].startswith("Histoire (Partie 2/2)")
    from videocam.config import AccountConfig
    tt = account_texts(AccountConfig(name="tt", platform="tiktok"), _series_meta(1), True)
    assert tt["caption"].startswith("Partie 1/2 — Histoire")


def test_redistribution_brings_whole_series(tmp_path):
    pub = _pub(tmp_path, [{"name": "tt", "platform": "tiktok"}])
    for part in (1, 2):
        (pub.media_dir / f"p{part}.mp4").write_bytes(FAKE_MP4)
        pub.enqueue(f"p{part}.mp4", _series_meta(part))
    pub.create_account("ig", "instagram")
    pub.update_account("ig", {"enabled": True, "max_per_day": 1})
    assert sorted(j["file"] for j in pub.store.list_jobs(account="ig")) == ["p1.mp4", "p2.mp4"]


class FakeLLM:
    def __init__(self, lines):
        self.lines = lines

    def complete(self, *, system, user, schema, cfg):
        self.user, self.system, self.model = json.loads(user), system, cfg.model
        return LLMResponse(json.dumps({"lines": self.lines, "hook": "The hook", "title": "English title",
                                       "description": "", "youtube_title": "YT title", "tiktok_caption": "TT cap",
                                       "instagram_caption": ""}), usage=LLMUsage(model=cfg.model, calls=1))


def test_translate_clip_keeps_line_timing():
    words = [Word(0.0, 0.3, "Bonjour"), Word(0.4, 0.8, "à"), Word(0.9, 1.2, "tous."),
             Word(2.5, 2.9, "On"), Word(3.0, 3.5, "commence")]
    assert [len(g) for g in phrases(words)] == [3, 2]
    llm = FakeLLM(["Hello everyone.", "Let's start"])
    cfg = HighlightsConfig(translation_model="claude-haiku-5-5")
    tw, over = translate_clip(words, {"hook": "Accroche", "title": "Titre", "texts": {"tiktok_caption": "Lég"}},
                              "en", cfg, provider=llm)
    assert [w.text for w in tw] == ["Hello", "everyone.", "Let's", "start"]
    assert tw[0].start == 0.0 and tw[1].end == pytest.approx(1.2) and tw[2].start == 2.5
    assert over == {"hook": "The hook", "title": "English title", "language": "en",
                    "texts": {"youtube_title": "YT title", "tiktok_caption": "TT cap"}}
    assert llm.model == "claude-haiku-5-5" and llm.user["lines"] == ["Bonjour à tous.", "On commence"]
    assert "en" in llm.system
    with pytest.raises(ValueError, match="incomplète"):
        translate_clip(words, {}, "en", cfg, provider=FakeLLM(["une seule"]))
    assert spread("", 0, 1) == []


def test_worker_plans_a_translated_variant(tmp_path, monkeypatch):
    from videocam.pipeline import Pipeline

    monkeypatch.setenv("VIDEOCAM_WORKER_TOKEN", "vcw_x")
    pipe = Pipeline(WorkerConfig.model_validate({"workdir": str(tmp_path / "w"),
                                                 "shipper": {"vps_url": "https://vps.test"}}))
    base = {"enabled": True, "connected": True, "niche": "", "platform": "tiktok"}
    pipe._status = {"accounts": [
        base | {"name": "tt-en", "languages": ["en"], "edit": {"subtitles_lang": "en"}},
        base | {"name": "tt-fr", "languages": ["fr"], "edit": {"subtitles_lang": "fr"}},
        base | {"name": "tt-en-brut", "languages": ["en"], "edit": {}}]}
    pipe._backlog_checked = time.time()
    profiles = pipe.variant_profiles({"clip_key": "v:1", "language": "fr", "accounts": []})
    assert [(p["subtitles_lang"], names) for p, names in profiles] == [("en", ["tt-en"])]


def test_translated_accounts_wait_for_their_variant(tmp_path):
    pub = _pub(tmp_path, [{"name": "tt-en", "platform": "tiktok", "languages": ["en"], "subtitles_lang": "en"}])
    r = pub.enqueue("fr.mp4", {"title": "Titre", "score": 80, "language": "fr", "clip_key": "v:1"})
    assert [j["account"] for j in r["jobs"]] == ["tt-en"]               # accepté malgré la langue
    acc = pub.cfg.account("tt-en")
    assert pub.pick(acc, time.time()) is None                            # pas de variante traduite : on attend
    job = pub.store.job(r["jobs"][0]["id"])
    with pytest.raises(RuntimeError, match="variante traduite"):
        pub.media_for(acc, job)
    (pub.media_dir / "en.mp4").write_bytes(FAKE_MP4)
    pub.add_variant("en.mp4", {"clip_key": "v:1", "accounts": ["tt-en"], "subtitles_lang": "en",
                               "override": {"title": "English title", "language": "en",
                                            "texts": {"tiktok_caption": "English caption"}}})
    picked = pub.pick(acc, time.time())
    assert picked is not None
    file_name, meta = pub.media_for(acc, picked)
    assert file_name == "en.mp4" and meta["title"] == "English title" and meta["language"] == "en"
    from videocam.publisher.scheduling import account_texts
    assert account_texts(acc, meta, False)["caption"].startswith("English caption")


@needs_ffmpeg
def test_variant_reuses_master_jump_cuts(tmp_path, monkeypatch):
    from videocam import reframe, render

    src = tmp_path / "src.mp4"
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                    "testsrc2=s=1280x720:r=30:d=10", "-f", "lavfi", "-i",
                    "sine=frequency=440:d=10,volume='if(between(t,4,5.5),0,1)':eval=frame",
                    "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", "-shortest", str(src)], check=True)
    monkeypatch.setattr(render, "ensure_face_model", lambda d: None)
    monkeypatch.setattr(render, "track_faces", lambda v, s, e, m, f, src_size=None: [
        reframe.Sample(i / f, 640.0, []) for i in range(int((e - s) * f))])
    calls = []
    real = render.detect_silences
    monkeypatch.setattr(render, "detect_silences", lambda *a, **k: calls.append(1) or real(*a, **k))
    cfg = RenderConfig(encoder="x264", layout="crop", trim_silences=True, jump_cut_source="silence",
                       cut_refine=False)
    clip = Clip(2.0, 8.0, "t", "Accroche", "", [], 90, "")
    analysis: dict = {}
    render.render_clip(src, clip, [Word(2.2, 2.6, "salut")], tmp_path / "m.mp4", cfg, tmp_path / "w",
                       tmp_path / "models", analysis=analysis)
    render.render_clip(src, clip, [Word(2.2, 2.6, "hello")], tmp_path / "v.mp4", cfg, tmp_path / "w",
                       tmp_path / "models", analysis=analysis)
    assert calls == [1] and "kept" in analysis
