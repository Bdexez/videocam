"""Lot 3 : coût, prompt caching, grille de notation, fenêtres, re-classement et providers."""

import json
import logging
import re

import httpx
import pytest

from videocam.config import HighlightsConfig, ModelPricing, pricing_for
from videocam.highlights import (
    CLIP_SCHEMA,
    RERANK_SCHEMA,
    AnthropicProvider,
    LLMResponse,
    LLMUsage,
    OpenAIProvider,
    build_system_prompt,
    dedupe_candidates,
    estimate_cost_usd,
    estimate_tokens,
    get_provider,
    rerank_candidates,
    select_highlights,
    sentence_lines,
    user_text,
    window_budget,
)
from videocam.models import Clip, Segment, Transcript, VideoMeta, Word


def long_transcript(minutes: int = 90) -> tuple[VideoMeta, Transcript]:
    words = []
    for i in range(minutes * 6):
        t0 = i * 10.0
        words.append(Word(t0, t0 + 4.0, f"Phrase{i}"))
        words.append(Word(t0 + 4.5, t0 + 9.0, "fin."))
    dur = minutes * 60.0
    meta = VideoMeta("vid", "https://youtu.be/vid", "Podcast", "Pod", "", dur, description="Un long podcast.")
    return meta, Transcript("fr", dur, [Segment(0.0, dur, "x", words)])


def short_transcript() -> tuple[VideoMeta, Transcript]:
    meta, tr = long_transcript(10)
    return meta, tr


class Recorder:
    """Provider factice : enregistre les appels ; les fenêtres renvoient un clip, le re-classement l'ordre reçu."""

    def __init__(self, cache_read: int = 0):
        self.calls: list[dict] = []
        self.cache_read = cache_read

    def complete(self, *, system, user, schema, cfg):
        self.calls.append({"system": system, "user": user, "schema": schema, "effort": cfg.effort})
        if schema is RERANK_SCHEMA:
            ids = re.findall(r"\[(\d+)\] .*? window score (\d+)", user_text(user))
            return LLMResponse(json.dumps({"ranking": [{"id": int(i), "score": int(s)} for i, s in ids]}),
                               "end_turn", usage=LLMUsage(model=cfg.model, input_tokens=500, calls=1))
        win = re.search(r"Transcript window: (\d+)s", user_text(user))
        start = float(win.group(1)) + 100 if win else 100.0
        payload = {"clips": [{"start": start, "end": start + 30, "title": f"Clip {start:.0f}", "hook": "h",
                              "description": "d", "hashtags": [], "score": 80, "reason": "r"}]}
        return LLMResponse(json.dumps(payload), "end_turn", usage=LLMUsage(
            model=cfg.model, input_tokens=4000, output_tokens=200, calls=1,
            cache_read_tokens=self.cache_read if len(self.calls) > 1 else 0,
            cache_creation_tokens=0 if len(self.calls) > 1 else 900))


# ------------------------------------------------------------------ tarifs


def test_pricing_comes_from_config_table():
    sonnet = pricing_for("claude-sonnet-5-5")
    assert sonnet is not None and sonnet.input == 2 and sonnet.read_rate == 0.10 and sonnet.min_cache_tokens == 512
    assert pricing_for("claude-sonnet-5-5-20261201") is sonnet                   # version datée
    assert estimate_cost_usd("claude-sonnet-5-5", 1_000_000, 0) == 2.0
    assert estimate_cost_usd("claude-sonnet-5-5", 0, 0, cache_read_tokens=1_000_000) == pytest.approx(0.10)
    assert estimate_cost_usd("claude-sonnet-5-5", 0, 1_000_000, cache_creation_tokens=1_000_000) == 12.5
    custom = {"mon-modele": ModelPricing(input=1, output=2)}
    assert estimate_cost_usd("mon-modele", 1_000_000, 0, cache_read_tokens=1_000_000, pricing=custom) == 1.1
    cfg = HighlightsConfig.model_validate({"pricing": {"claude-sonnet-5-5": {"input": 9, "output": 9}}})
    assert pricing_for("claude-sonnet-5-5", cfg.pricing).input == 9               # surcharge par config


def test_unknown_model_warns_once_and_costs_zero(caplog):
    with caplog.at_level(logging.WARNING, logger="videocam.highlights"):
        assert estimate_cost_usd("modele-inconnu-xyz", 1000, 1000) == 0.0
        assert estimate_cost_usd("modele-inconnu-xyz", 1000, 1000) == 0.0
    assert sum("tarif inconnu" in r.message for r in caplog.records) == 1
    assert not LLMUsage(model="modele-inconnu-xyz").cost_known and LLMUsage(model="claude-opus-5-5").cost_known


# ------------------------------------------------------------------ prompt caching


def test_long_video_caches_shared_prefix_above_model_minimum(caplog):
    meta, tr = long_transcript(90)
    rec = Recorder(cache_read=3000)
    usage = LLMUsage()
    with caplog.at_level(logging.INFO, logger="videocam.highlights"):
        select_highlights(meta, tr, HighlightsConfig(), provider=rec, usage_out=usage)
    windows = [c for c in rec.calls if c["schema"] is CLIP_SCHEMA]
    assert len(windows) >= 3
    first_blocks = [c["user"][0] for c in windows]
    assert all(b.get("cache_control") == {"type": "ephemeral"} for b in first_blocks)
    assert len({b["text"] for b in first_blocks}) == 1 and len({c["system"] for c in windows}) == 1  # préfixe stable
    assert "Transcript window" not in first_blocks[0]["text"]                       # rien de propre à la fenêtre
    assert estimate_tokens(windows[0]["system"] + first_blocks[0]["text"]) >= 512   # au-dessus du seuil Sonnet 5.5
    assert usage.cache_read_tokens == 3000 * (len(windows) - 1)
    assert any("cache lu 3000 (cache_read_input_tokens)" in r.message for r in caplog.records)


def test_caching_disabled_when_useless():
    meta, tr = short_transcript()                                                  # une seule fenêtre
    rec = Recorder()
    select_highlights(meta, tr, HighlightsConfig(), provider=rec)
    assert "cache_control" not in rec.calls[0]["user"][0]
    rec = Recorder()
    select_highlights(meta, tr, HighlightsConfig(prompt_caching=True), provider=rec)
    assert rec.calls[0]["user"][0]["cache_control"] == {"type": "ephemeral"}

    meta, tr = long_transcript(90)
    for cfg in (HighlightsConfig(prompt_caching=False),
                HighlightsConfig(model="claude-haiku-4-5")):                        # préfixe < 4096 tokens
        rec = Recorder()
        select_highlights(meta, tr, cfg, provider=rec)
        assert all("cache_control" not in c["user"][0] for c in rec.calls if c["schema"] is CLIP_SCHEMA)


def test_config_accepts_legacy_boolean_caching():
    assert HighlightsConfig.model_validate({"prompt_caching": True}).prompt_caching is True
    assert HighlightsConfig().prompt_caching == "auto"


# ------------------------------------------------------------------ grille de notation


def test_scoring_grid_matches_min_score():
    cfg = HighlightsConfig()
    system = build_system_prompt(cfg, "fr")
    assert cfg.min_score == 70 and "70-84 good, publishable" in system and "from 70" in system
    assert "below 50" in system and "most moments deserve less than 60" not in system
    assert "from 80" in build_system_prompt(cfg.model_copy(update={"min_score": 80}), "fr")
    assert "Return at most" not in system                                          # budget hors du préfixe


# ------------------------------------------------------------------ fenêtres


def test_window_budget_is_proportional_to_duration():
    assert window_budget(8, 1800, 5400) == 4
    assert window_budget(8, 600, 5400) == 2
    assert window_budget(8, 5400, 5400) == 8
    assert window_budget(2, 60, 5400) == 1


def test_each_window_gets_its_own_budget():
    meta, tr = long_transcript(90)
    rec = Recorder()
    select_highlights(meta, tr, HighlightsConfig(), provider=rec)
    asked = [int(re.search(r"Return at most (\d+)", c["user"][1]["text"]).group(1))
             for c in rec.calls if c["schema"] is CLIP_SCHEMA]
    assert asked[0] == window_budget(8, 1800, 5400) and asked[-1] <= asked[0]


def test_dedupe_keeps_best_of_overlapping_candidates():
    a = Clip(1680, 1720, "bas", "", "", [], 75, "")
    b = Clip(1682, 1718, "haut", "", "", [], 92, "")
    c = Clip(1715, 1760, "voisin", "", "", [], 70, "")      # recouvre peu (< 50 %) : gardé
    assert [x.title for x in dedupe_candidates([a, b, c])] == ["haut", "voisin"]


def test_rerank_replaces_window_scores():
    meta, tr = long_transcript(20)
    lines = sentence_lines(tr)
    cands = [Clip(100, 130, "fort en fenêtre", "", "", [], 95, ""), Clip(700, 730, "vrai meilleur", "", "", [], 72, "")]

    class Ranker:
        def complete(self, *, system, user, schema, cfg):
            assert schema is RERANK_SCHEMA and cfg.effort == "low" and "Phrase10" in user_text(user)
            return LLMResponse('{"ranking": [{"id": 1, "score": 88}, {"id": 0, "score": 60}]}', "end_turn",
                               usage=LLMUsage(model=cfg.model, input_tokens=300, calls=1))

    usage = LLMUsage()
    out = rerank_candidates(cands, lines, HighlightsConfig(), Ranker(), usage)
    assert [(c.title, c.score) for c in out] == [("fort en fenêtre", 60), ("vrai meilleur", 88)]
    assert usage.calls == 1

    class Broken:
        def complete(self, **kw):
            return LLMResponse("pas du json", "end_turn")

    assert rerank_candidates(cands, lines, HighlightsConfig(), Broken(), LLMUsage()) == cands


# ------------------------------------------------------------------ providers


def test_anthropic_provider_uses_schema_argument():
    seen = []

    class Client:
        def __init__(self):
            outer = self

            class Msgs:
                def stream(self, **kw):
                    seen.append(kw)

                    class S:
                        def __enter__(self):
                            return self

                        def __exit__(self, *a):
                            return False

                        def get_final_message(self):
                            block = type("B", (), {"type": "text", "text": '{"ranking": []}'})
                            return type("R", (), {"content": [block], "stop_reason": "end_turn", "usage": None})

                    return S()

            outer.messages = Msgs()
            outer.beta = type("Beta", (), {"messages": Msgs()})()

    AnthropicProvider(Client()).complete(system="s", user=[{"type": "text", "text": "u"}],
                                         schema=RERANK_SCHEMA, cfg=HighlightsConfig(fallbacks=False))
    assert seen[0]["output_config"]["format"]["schema"] is RERANK_SCHEMA
    assert seen[0]["messages"][0]["content"] == [{"type": "text", "text": "u"}]


def test_openai_provider_minimal(monkeypatch):
    bodies = []

    def handler(req):
        body = json.loads(req.content)
        bodies.append(body)
        assert req.headers["authorization"] == "Bearer sk-oa"
        if body["model"] == "refuse-moi":
            return httpx.Response(200, json={"choices": [{"message": {"content": None, "refusal": "non"},
                                                          "finish_reason": "stop"}], "usage": {}})
        return httpx.Response(200, json={
            "choices": [{"message": {"content": '{"clips": []}'}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 2000, "completion_tokens": 100, "prompt_tokens_details": {"cached_tokens": 1500}}})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    prov = OpenAIProvider(client=client, api_key="sk-oa")
    blocks = [{"type": "text", "text": "contexte", "cache_control": {"type": "ephemeral"}}, {"type": "text", "text": "fenêtre"}]
    resp = prov.complete(system="sys", user=blocks, schema=CLIP_SCHEMA,
                         cfg=HighlightsConfig(provider="openai", model="gpt-5.1", effort="xhigh"))
    rf = bodies[0]["response_format"]
    assert rf["type"] == "json_schema" and rf["json_schema"]["strict"] is True and rf["json_schema"]["schema"] is not None
    assert bodies[0]["messages"][1]["content"] == "contexte\n\nfenêtre" and bodies[0]["reasoning_effort"] == "high"
    assert resp.text == '{"clips": []}' and resp.stop_reason == "end_turn"
    assert (resp.usage.input_tokens, resp.usage.cache_read_tokens, resp.usage.output_tokens) == (500, 1500, 100)

    prov.complete(system="s", user="u", schema=CLIP_SCHEMA, cfg=HighlightsConfig(provider="openai", model="gpt-4.1"))
    assert "reasoning_effort" not in bodies[1]
    assert prov.complete(system="s", user="u", schema=CLIP_SCHEMA,
                         cfg=HighlightsConfig(model="refuse-moi")).stop_reason == "refusal"
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        OpenAIProvider(client=client).complete(system="s", user="u", schema=CLIP_SCHEMA, cfg=HighlightsConfig())
    assert isinstance(get_provider("openai"), OpenAIProvider)


def test_smoke_llm_reports_unknown_price(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from videocam import highlights
    from videocam.cli import app

    monkeypatch.setitem(highlights._PROVIDERS, "openai", lambda client=None: Recorder())
    monkeypatch.setenv("OPENAI_API_KEY", "sk")
    cfg = tmp_path / "config.yaml"
    cfg.write_text("highlights:\n  provider: openai\n  model: gpt-inconnu\n  min_score: 50\n", encoding="utf-8")
    res = CliRunner().invoke(app, ["smoke", "llm", "--config", str(cfg)])
    assert res.exit_code == 0, res.output
    assert "coût estimé : inconnu" in res.output and "gpt-inconnu" in res.output
