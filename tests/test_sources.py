"""Sources automatiques : droits déclarés, recherches Creative Commons, contrôle de niche, rendement,
fonds de catalogue, production à la demande, thème et humeur des clips."""

import json
import time
from pathlib import Path

import httpx
import pytest
from pydantic import ValidationError

from videocam import ingest
from videocam.config import AccountConfig, Channel, LocalSource, SearchSource, WorkerConfig
from videocam.highlights import CLIP_SCHEMA, LLMResponse, LLMUsage, parse_clips
from videocam.models import VideoMeta
from videocam.publisher.scheduling import account_texts
from videocam.sources import needy_accounts, source_key, source_needed, source_yield

CC = "Creative Commons Attribution license (reuse allowed)"


def test_rights_are_required_and_searches_only_accept_creative_commons():
    for rights in ("own", "whitelist", "creative_commons", "clipping_program", "permission"):
        assert Channel(url="https://y/@a", rights=rights).rights == rights
    with pytest.raises(ValidationError, match="rights"):
        Channel.model_validate({"url": "https://y/@a"})
    with pytest.raises(ValidationError, match="creative_commons"):
        SearchSource.model_validate({"query": "astronomie", "niche": "science"})
    with pytest.raises(ValidationError, match="creative_commons"):
        SearchSource.model_validate({"query": "astronomie", "niche": "science", "rights": "own"})
    with pytest.raises(ValidationError, match="niche"):
        SearchSource.model_validate({"query": "astronomie", "rights": "creative_commons"})
    cfg = WorkerConfig.model_validate({"sources": {"searches": [
        {"query": "astronomie", "niche": "science", "rights": "creative_commons", "lang": "fr"}]}})
    assert cfg.sources.searches[0].duration == "long" and cfg.sources.searches[0].every_hours == 24


def test_creative_commons_search_uses_the_official_api_filters():
    seen = {}

    def handler(req: httpx.Request) -> httpx.Response:
        seen.update(dict(req.url.params))
        return httpx.Response(200, json={"nextPageToken": "P2", "items": [
            {"id": {"videoId": "a1"}, "snippet": {"liveBroadcastContent": "none"}},
            {"id": {"videoId": "live"}, "snippet": {"liveBroadcastContent": "live"}},
            {"id": {"channelId": "x"}, "snippet": {}}]})

    src = SearchSource(query="trous noirs", niche="science", rights="creative_commons", lang="fr", max_results=5)
    entries, token = ingest.search_creative_commons(src, "KEY", client=httpx.Client(transport=httpx.MockTransport(handler)))
    assert [e.id for e in entries] == ["a1"] and token == "P2"
    assert seen | {"key": "KEY"} == {"part": "snippet", "type": "video", "videoLicense": "creativeCommon",
                                     "q": "trous noirs", "maxResults": "5", "safeSearch": "strict", "key": "KEY",
                                     "videoDuration": "long", "relevanceLanguage": "fr"}
    assert ingest.is_creative_commons(VideoMeta("v", "u", "t", "c", "", 600, license=CC))
    assert not ingest.is_creative_commons(VideoMeta("v", "u", "t", "c", "", 600, license=None))


class FakeLLM:
    def __init__(self, fits: bool):
        self.fits, self.calls = fits, []

    def complete(self, *, system, user, schema, cfg):
        self.calls.append((cfg.model, cfg.effort, user))
        return LLMResponse(json.dumps({"fits": self.fits, "reason": "parle de football"}),
                           usage=LLMUsage(model=cfg.model, calls=1, input_tokens=250, output_tokens=20))


def _pipe(tmp_path, sources: dict | None = None, **shipper):
    from videocam.pipeline import Pipeline

    return Pipeline(WorkerConfig.model_validate({"workdir": str(tmp_path / "w"), "sources": sources or {},
                                                 "shipper": shipper}))


def _meta(vid, license=CC, upload_date="20200101"):
    return VideoMeta(vid, f"https://www.youtube.com/watch?v={vid}", f"Vidéo {vid}", "Chaîne", "https://y/@c",
                     900, upload_date=upload_date, license=license, description="desc")


def test_search_source_checks_license_and_niche_before_any_download(tmp_path, monkeypatch):
    from videocam import sources as sources_mod

    pipe = _pipe(tmp_path, {"max_videos_per_poll": 2, "searches": [
        {"query": "astronomie", "niche": "science", "rights": "creative_commons", "every_hours": 12}]})
    src = pipe.cfg.sources.searches[0]
    monkeypatch.setenv("YOUTUBE_API_KEY", "KEY")
    api_calls = []

    def fake_search(s, key, page=None):
        api_calls.append(page)
        return [ingest.Entry(v, f"https://www.youtube.com/watch?v={v}") for v in ("a", "b", "nc", "c")], "P2"

    metas = {"a": _meta("a"), "b": _meta("b"), "nc": _meta("nc", license=None), "c": _meta("c")}
    monkeypatch.setattr(ingest, "search_creative_commons", fake_search)
    monkeypatch.setattr(ingest, "fetch_meta", lambda url, cfg: metas[url.rsplit("=", 1)[1]])
    llm = FakeLLM(fits=True)
    monkeypatch.setattr(sources_mod, "get_provider", lambda name: llm)
    processed = []

    def fake_process(meta, source=None, **kw):
        processed.append(meta.id)
        pipe.db.set_video(meta.id, meta.url, "done", source=source_key(source))
        return []

    monkeypatch.setattr(pipe, "process_meta", fake_process)
    pipe.poll_search(src)
    assert api_calls == [None] and processed == ["a", "b"]             # 2 vidéos par tour
    assert llm.calls[0][0] == "claude-haiku-5-5" and llm.calls[0][1] == "low" and "Niche: science" in llm.calls[0][2]
    pipe.poll_search(src)                                               # suite des résultats, sans rappeler l'API
    assert api_calls == [None] and processed == ["a", "b", "c"]
    skipped = pipe.db.conn.execute("SELECT error FROM videos WHERE id='nc'").fetchone()["error"]
    assert skipped.startswith("licence non Creative Commons")
    assert len(llm.calls) == 3                                          # pas de contrôle de niche sur « nc »
    pipe.poll_search(src)                                               # pas encore l'heure de relancer la recherche
    assert api_calls == [None]
    assert pipe.db.get_state("search_quota")["n"] == 1

    llm.fits = False
    state = pipe.db.get_state(source_key(src))
    pipe.db.set_state(source_key(src), state | {"last": 0})
    metas["d"] = _meta("d")
    monkeypatch.setattr(ingest, "search_creative_commons", lambda s, k, page=None: (
        api_calls.append(page) or ([ingest.Entry("d", "https://www.youtube.com/watch?v=d")], None)))
    pipe.poll_search(src)
    assert api_calls == [None, None] and processed == ["a", "b", "c"]
    assert "hors niche « science »" in pipe.db.conn.execute("SELECT error FROM videos WHERE id='d'").fetchone()[0]
    cost = pipe.db.conn.execute("SELECT SUM(calls), model FROM llm_usage").fetchone()
    assert cost[0] == 4 and cost[1] == "claude-haiku-5-5"


def test_search_without_api_key_is_skipped(tmp_path, monkeypatch, caplog):
    pipe = _pipe(tmp_path, {"searches": [{"query": "q1", "niche": "n", "rights": "creative_commons"}]})
    monkeypatch.delenv("YOUTUBE_API_KEY", raising=False)
    monkeypatch.setattr(ingest, "search_creative_commons", lambda *a, **k: pytest.fail("API appelée"))
    pipe.poll_search(pipe.cfg.sources.searches[0])
    assert "YOUTUBE_API_KEY" in caplog.text


def test_channel_backfill_digs_older_videos_when_nothing_is_new(tmp_path, monkeypatch):
    pipe = _pipe(tmp_path, {"channels": [{"url": "https://y/@moi", "rights": "own", "backfill": True,
                                          "backfill_depth": 50}]})
    channel = pipe.cfg.sources.channels[0]
    pipe.db.set_video("recent", "u", "done")
    calls = []

    def fake_list(ch, sources, cfg, depth=None, keep=None):
        calls.append(depth)
        if depth is None:
            return [ingest.Entry("recent", "https://www.youtube.com/watch?v=recent")]
        ids = [v for v in ("recent", "vieille1", "vieille2") if keep(v)]
        return [ingest.Entry(v, f"https://www.youtube.com/watch?v={v}") for v in ids]

    monkeypatch.setattr(ingest, "list_new_videos", fake_list)
    monkeypatch.setattr(ingest, "fetch_meta", lambda url, cfg: _meta(url.rsplit("=", 1)[1], upload_date="20150101"))
    processed = []
    monkeypatch.setattr(pipe, "process_meta", lambda meta, source=None, **kw: processed.append(meta.id) or [])
    pipe.poll_channel(channel)
    assert calls == [None, 50] and processed == ["vieille1", "vieille2"]  # vieilles vidéos acceptées en fonds


def test_need_driven_plan_and_yield_order(tmp_path, monkeypatch):
    monkeypatch.setenv("VIDEOCAM_WORKER_TOKEN", "vcw_x")
    pipe = _pipe(tmp_path, {"channels": [
        {"url": "https://y/@sci", "rights": "own", "niche": "science", "lang": "fr"},
        {"url": "https://y/@cuisine", "rights": "whitelist", "niche": "cuisine"}],
        "searches": [{"query": "espace", "niche": "science", "rights": "creative_commons"}]},
        vps_url="https://vps.test")
    sci, cuisine = pipe.cfg.sources.channels
    search = pipe.cfg.sources.searches[0]
    for i in range(3):  # la recherche a déjà donné peu de clips : la chaîne science passe devant
        pipe.db.set_video(f"s{i}", "u", "done", source=source_key(search))
    pipe._status = {"backlog_days": 0.5, "accounts": [
        {"name": "yt-sci", "platform": "youtube", "enabled": True, "connected": True, "backlog_days": 0.5,
         "niche": "Science", "languages": ["fr"]},
        {"name": "tt-cuisine", "platform": "tiktok", "enabled": True, "connected": True, "backlog_days": 9,
         "niche": "cuisine", "languages": None}]}
    pipe._backlog_checked = time.time()
    assert pipe.plan_sources() == [sci, search]                       # cuisine : son compte a assez de stock
    pipe._status = None
    assert pipe.plan_sources() == [sci, cuisine, search]              # VPS muet : tout est traité
    report = {r["source"]: r for r in pipe.source_report()}
    assert report["espace"]["done"] == 3 and report["espace"]["yield"] < report["https://y/@sci"]["yield"]


def test_source_yield_and_need_rules():
    assert source_yield(None) == 1.5                                  # a priori : 2 clips par vidéo × 0,75
    assert source_yield({"done": 4, "clips": 10, "avg_score": 80}) == round(12 / 5 * 0.8, 3)
    assert source_yield({"done": 0, "skipped": 9, "clips": 0}) == 0.15  # écartées : rendement qui s'effondre
    status = {"accounts": [{"name": "a", "platform": "youtube", "enabled": True, "connected": True,
                            "backlog_days": 1, "niche": "", "languages": ["en"]},
                           {"name": "b", "platform": "tiktok", "enabled": True, "connected": False, "backlog_days": 0}]}
    needy = needy_accounts(status, 4)
    assert [a["name"] for a in needy] == ["a"]
    src = LocalSource(path=Path("/v"), rights="own", lang="fr")
    assert not source_needed(src, needy, [])                         # langue
    assert source_needed(LocalSource(path=Path("/v"), rights="own"), needy, [])
    assert not source_needed(LocalSource(path=Path("/v"), rights="own"), needy, ["tiktok"])  # cible


def test_clips_carry_theme_and_mood_and_cc_credit_is_forced():
    from videocam.models import Segment, Transcript
    from videocam.pipeline import clip_meta

    item = CLIP_SCHEMA["properties"]["clips"]["items"]
    assert {"theme", "mood"} <= set(item["required"]) and "funny" in item["properties"]["mood"]["enum"]
    clips = parse_clips(json.dumps({"clips": [
        {"start": 1, "end": 30, "title": "t", "score": 80, "theme": " trous noirs ", "mood": "surprising"},
        {"start": 40, "end": 70, "title": "u", "score": 80, "mood": "bizarre"}]}))
    assert (clips[0].theme, clips[0].mood) == ("trous noirs", "surprising") and clips[1].mood == ""
    meta = VideoMeta("v", "https://www.youtube.com/watch?v=v", "T", "Chaîne CC", "", 600, license=CC)
    m = clip_meta(meta, clips[0], Transcript("fr", 600, [Segment(0, 1, "a")]), [], "crop", rights="creative_commons")
    assert m["theme"] == "trous noirs" and m["mood"] == "surprising" and m["rights"] == "creative_commons"
    acc = AccountConfig(name="tt", platform="tiktok", credit_source=False)
    assert "licence CC BY" in account_texts(acc, m, False)["caption"]  # crédit obligatoire même désactivé
    assert "Source" not in account_texts(acc, m | {"rights": "own"}, False)["caption"]


def test_sources_command_prints_the_yield(tmp_path):
    from typer.testing import CliRunner

    from videocam.cli import app

    cfg = tmp_path / "config.yaml"
    cfg.write_text(f"workdir: {tmp_path / 'w'}\nsources:\n  channels:\n    - url: https://y/@moi\n"
                   "      rights: own\n      niche: science\n", encoding="utf-8")
    res = CliRunner().invoke(app, ["sources", "--config", str(cfg)])
    assert res.exit_code == 0, res.output
    assert "https://y/@moi [channel, own, science]" in res.output and "rendement 1.5" in res.output
