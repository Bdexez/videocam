"""Lot 4 : banc d'évaluation (métriques IoU, jeu de données, commande `videocam eval`)."""

import json
from pathlib import Path

import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from videocam import highlights
from videocam.cli import app
from videocam.evaluation import EvalVideo, iou, load_dataset, match, score_video, summarize
from videocam.highlights import CLIP_SCHEMA, LLMResponse, LLMUsage

ROOT = Path(__file__).parent.parent


def test_iou_and_matching():
    assert iou((0, 10), (0, 10)) == 1.0 and iou((0, 10), (10, 20)) == 0.0
    assert iou((0, 10), (5, 15)) == pytest.approx(5 / 15)
    # un clip ne peut trouver qu'un moment, et inversement ; meilleure IoU d'abord
    pairs = match([(0, 10), (1, 11), (50, 60)], [(0, 10), (100, 110)])
    assert pairs == [(0, 0, 1.0)]


def test_score_video_and_summary():
    s = score_video("v", [(40, 80), (110, 150), (300, 330)], [(39.9, 81.2), (111.5, 148.9), (173.8, 204.5)])
    assert (s.n_pred, s.tp) == (3, 2) and s.precision == pytest.approx(0.6667, abs=1e-3)
    assert s.recall == pytest.approx(0.6667, abs=1e-3) and s.best_ious[2] == 0.0
    assert 0.6 < s.mean_iou < 0.67
    empty = score_video("w", [], [(0, 10)])
    assert (empty.precision, empty.recall, empty.mean_iou) == (0.0, 0.0, 0.0)
    total = summarize([s, empty])
    assert total["clips"] == 3 and total["expected"] == 4 and total["matched"] == 2
    assert total["precision"] == pytest.approx(0.6667, abs=1e-3) and total["recall"] == 0.5


def test_dataset_validation_and_example():
    with pytest.raises(ValidationError):
        EvalVideo(name="x", url="https://y", transcript=Path("a.json"), expected=[(0, 10)])
    with pytest.raises(ValidationError):
        EvalVideo(name="x", expected=[(0, 10)])
    with pytest.raises(ValidationError):
        EvalVideo(name="x", url="https://y", expected=[(10, 5)])
    data = load_dataset(ROOT / "eval" / "dataset.yaml")
    assert [v.name for v in data.videos] == ["labo-sommeil-fr", "small-shop-en"]
    assert all(v.transcript and v.transcript.is_file() for v in data.videos)


class Oracle:
    """Provider factice qui renvoie exactement les moments attendus (+ un intrus) pour vérifier le banc."""

    EXPECTED = {"Le Labo": [(39.88, 81.15), (111.47, 148.88)], "Small Shop": [(45.69, 78.09), (97.97, 126.23)]}

    def __init__(self):
        self.calls = 0

    def complete(self, *, system, user, schema, cfg):
        assert schema is CLIP_SCHEMA
        self.calls += 1
        text = highlights.user_text(user)
        spans = next(v for k, v in self.EXPECTED.items() if k in text)
        clips = [{"start": a, "end": b, "title": f"t{a}", "hook": "h", "description": "d", "hashtags": [],
                  "score": 90 - i, "reason": "r"} for i, (a, b) in enumerate(spans)]
        return LLMResponse(json.dumps({"clips": clips}), "end_turn",
                           usage=LLMUsage(model=cfg.model, input_tokens=3000, output_tokens=300, calls=1))


def test_eval_cli_compares_variants_and_writes_json(tmp_path, monkeypatch):
    oracle = Oracle()
    monkeypatch.setitem(highlights._PROVIDERS, "anthropic", lambda client=None: oracle)
    out = tmp_path / "rapport.json"
    res = CliRunner().invoke(app, ["eval", "--dataset", str(ROOT / "eval" / "dataset.yaml"),
                                   "--config", str(tmp_path / "absent.yaml"),
                                   "-m", "claude-sonnet-5-5", "-m", "claude-haiku-5-5", "--out", str(out)])
    assert res.exit_code == 0, res.output
    assert oracle.calls == 4                                          # 2 vidéos × 2 variantes
    report = json.loads(out.read_text())
    assert report["prompt_version"] == highlights.PROMPT_VERSION and report["iou_threshold"] == 0.5
    assert [v["model"] for v in report["variants"]] == ["claude-sonnet-5-5", "claude-haiku-5-5"]
    s = report["variants"][0]["summary"]
    # tous les clips proposés tombent sur un moment attendu ; le 3e moment du podcast FR est manqué
    assert s["precision"] == 1.0 and s["matched"] == 4 and s["expected"] == 5 and s["recall"] == 0.8
    assert s["cost_usd"] > report["variants"][1]["summary"]["cost_usd"] > 0     # Haiku moins cher
    video = report["variants"][0]["videos"][0]
    assert video["name"] == "labo-sommeil-fr" and len(video["clips"]) == 2 and video["latency_s"] >= 0
    assert "préc." in res.output and "anthropic/claude-haiku-5-5/high" in res.output


def test_eval_counts_unloadable_video_as_error(tmp_path, monkeypatch):
    monkeypatch.setitem(highlights._PROVIDERS, "anthropic", lambda client=None: Oracle())
    ds = tmp_path / "dataset.yaml"
    ds.write_text("videos:\n  - name: absente\n    transcript: nope.json\n    expected: [[0, 10]]\n"
                  f"  - name: ok\n    transcript: {ROOT / 'eval' / 'transcripts' / 'small_shop_en.json'}\n"
                  "    title: Small Shop\n    expected: [[45.69, 78.09]]\n", encoding="utf-8")
    res = CliRunner().invoke(app, ["eval", "-d", str(ds), "--config", str(tmp_path / "absent.yaml")])
    assert res.exit_code == 0, res.output
    report = json.loads(next((tmp_path / "results").glob("*.json")).read_text())
    s = report["variants"][0]["summary"]
    assert s["errors"] == 1 and s["videos"] == 2 and s["matched"] == 1
