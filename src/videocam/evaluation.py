"""Banc d'évaluation de la sélection IA (`videocam eval`).

Pour chaque vidéo d'un jeu de données (URL YouTube ou transcription JSON + moments attendus), on lance la
sélection et on compare les clips proposés aux moments attendus :

- un clip « trouve » un moment si leur IoU (intersection / union des intervalles) est ≥ au seuil (0,5) ;
  appariement un pour un, les meilleures IoU d'abord ;
- précision = clips appariés / clips proposés ; rappel = moments trouvés / moments attendus ;
- IoU moyen = moyenne, sur les moments attendus, de la meilleure IoU obtenue (0 si aucun clip ne le touche) ;
- plus le nombre de clips, le coût estimé et la latence de la sélection.

Les totaux d'une variante (modèle × effort) sont micro-moyennés sur toutes les vidéos.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import yaml
from pydantic import BaseModel, Field, model_validator

from .config import HighlightsConfig, WorkerConfig
from .models import Transcript, VideoMeta

Span = tuple[float, float]


class EvalVideo(BaseModel):
    name: str
    url: str | None = None                # vidéo YouTube (ou fichier local) : audio + transcription, avec cache
    transcript: Path | None = None        # transcription JSON (format du cache Whisper), chemin relatif au jeu
    title: str | None = None
    channel: str | None = None
    description: str = ""
    lang: str | None = None               # langue forcée pour la transcription d'une URL
    max_clips: int | None = Field(default=None, ge=1)
    expected: list[tuple[float, float]] = Field(min_length=1)

    @model_validator(mode="after")
    def _check(self) -> "EvalVideo":
        if (self.url is None) == (self.transcript is None):
            raise ValueError(f"{self.name} : renseigner soit `url`, soit `transcript`")
        for a, b in self.expected:
            if not 0 <= a < b:
                raise ValueError(f"{self.name} : moment attendu invalide [{a}, {b}]")
        return self


class EvalDataset(BaseModel):
    videos: list[EvalVideo] = Field(min_length=1)


def load_dataset(path: Path) -> EvalDataset:
    data = EvalDataset.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")) or {})
    for v in data.videos:
        if v.transcript is not None and not v.transcript.is_absolute():
            v.transcript = (path.parent / v.transcript).resolve()
    return data


# --------------------------------------------------------------------------- métriques


def iou(a: Span, b: Span) -> float:
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = max(a[1], b[1]) - min(a[0], b[0])
    return inter / union if union > 0 else 0.0


def match(pred: list[Span], expected: list[Span], threshold: float = 0.5) -> list[tuple[int, int, float]]:
    """Appariement glouton un pour un (meilleures IoU d'abord) : [(indice clip, indice moment, IoU)]."""
    pairs = sorted(((iou(p, e), i, j) for i, p in enumerate(pred) for j, e in enumerate(expected)), reverse=True)
    used_p: set[int] = set()
    used_e: set[int] = set()
    out = []
    for score, i, j in pairs:
        if score < threshold:
            break
        if i in used_p or j in used_e:
            continue
        used_p.add(i)
        used_e.add(j)
        out.append((i, j, score))
    return out


@dataclass
class VideoScore:
    name: str
    n_pred: int
    n_expected: int
    tp: int
    precision: float
    recall: float
    mean_iou: float
    best_ious: list[float] = field(default_factory=list)
    cost_usd: float = 0.0
    latency_s: float = 0.0
    clips: list[dict] = field(default_factory=list)
    error: str | None = None


def score_video(name: str, pred: list[Span], expected: list[Span], threshold: float = 0.5) -> VideoScore:
    tp = len(match(pred, expected, threshold))
    best = [max((iou(p, e) for p in pred), default=0.0) for e in expected]
    precision = tp / len(pred) if pred else (1.0 if not expected else 0.0)
    recall = tp / len(expected) if expected else 1.0
    return VideoScore(name, len(pred), len(expected), tp, round(precision, 4), round(recall, 4),
                      round(sum(best) / len(best), 4) if best else 0.0, [round(b, 4) for b in best])


def summarize(scores: list[VideoScore]) -> dict:
    n_pred = sum(s.n_pred for s in scores)
    n_exp = sum(s.n_expected for s in scores)
    tp = sum(s.tp for s in scores)
    ious = [b for s in scores for b in s.best_ious]
    return {
        "videos": len(scores), "errors": sum(1 for s in scores if s.error),
        "clips": n_pred, "expected": n_exp, "matched": tp,
        "precision": round(tp / n_pred, 4) if n_pred else 0.0,
        "recall": round(tp / n_exp, 4) if n_exp else 0.0,
        "mean_iou": round(sum(ious) / len(ious), 4) if ious else 0.0,
        "cost_usd": round(sum(s.cost_usd for s in scores), 6),
        "latency_s": round(sum(s.latency_s for s in scores), 2),
    }


# --------------------------------------------------------------------------- exécution


def load_video(entry: EvalVideo, cfg: WorkerConfig) -> tuple[VideoMeta, Transcript]:
    """Transcription fournie, ou URL / fichier local : audio, transcription Whisper (en cache dans workdir)."""
    if entry.transcript is not None:
        payload = json.loads(entry.transcript.read_text(encoding="utf-8"))
        tr = Transcript.from_dict(payload)
        meta = VideoMeta(id=f"eval-{entry.name}", url="", title=entry.title or payload.get("title") or entry.name,
                         channel=entry.channel or payload.get("channel") or "", channel_url="",
                         duration=tr.duration, description=entry.description or payload.get("description") or "")
        return meta, tr
    from . import ingest
    from .transcribe import transcribe

    assert entry.url is not None
    path = Path(entry.url).expanduser()
    meta = ingest.local_meta(path) if path.is_file() else ingest.fetch_meta(entry.url, cfg.ingest)
    downloaded = None
    try:
        if meta.local_path is not None:
            audio = Path(meta.local_path)
        else:
            audio = downloaded = ingest.download_audio(meta, cfg.workdir / "media", cfg.ingest)
        tr = transcribe(audio, cfg.transcribe, language=entry.lang,
                        cache=cfg.workdir / "transcripts" / f"{meta.id}.json")
    finally:
        if downloaded is not None and not cfg.ingest.keep_media:
            downloaded.unlink(missing_ok=True)
    if entry.title:
        meta.title = entry.title
    return meta, tr


@dataclass
class Variant:
    label: str
    cfg: HighlightsConfig


def run_eval(dataset: EvalDataset, variants: list[Variant], worker_cfg: WorkerConfig, threshold: float = 0.5,
             provider=None, log=print) -> dict:
    from .highlights import PROMPT_VERSION, LLMUsage, select_highlights

    loaded: dict[str, tuple[VideoMeta, Transcript] | Exception] = {}
    for entry in dataset.videos:
        try:
            loaded[entry.name] = load_video(entry, worker_cfg)
        except Exception as exc:  # une vidéo indisponible ne bloque pas le banc
            loaded[entry.name] = exc
    results = []
    for var in variants:
        scores: list[VideoScore] = []
        for entry in dataset.videos:
            item = loaded[entry.name]
            expected = [(float(a), float(b)) for a, b in entry.expected]
            if isinstance(item, Exception):
                sc = score_video(entry.name, [], expected, threshold)
                sc.error = f"chargement : {type(item).__name__}: {item}"
                scores.append(sc)
                continue
            meta, tr = item
            usage = LLMUsage(model=var.cfg.model)
            t0 = time.monotonic()
            try:
                clips = select_highlights(meta, tr, var.cfg, max_clips=entry.max_clips, provider=provider,
                                          usage_out=usage)
                error = None
            except Exception as exc:
                clips, error = [], f"sélection : {type(exc).__name__}: {exc}"
            sc = score_video(entry.name, [(c.start, c.end) for c in clips], expected, threshold)
            sc.error = error
            sc.latency_s = round(time.monotonic() - t0, 2)
            sc.cost_usd = usage.estimated_cost_usd
            sc.clips = [{"start": c.start, "end": c.end, "score": c.score, "title": c.title} for c in clips]
            scores.append(sc)
            log(f"  [{var.label}] {entry.name} : P={sc.precision:.2f} R={sc.recall:.2f} IoU={sc.mean_iou:.2f}"
                f" · {sc.n_pred} clip(s) · ${sc.cost_usd:.4f} · {sc.latency_s:.1f} s"
                + (f" · {error}" if error else ""))
        results.append({"label": var.label, "provider": var.cfg.provider, "model": var.cfg.model,
                        "effort": var.cfg.effort, "summary": summarize(scores),
                        "videos": [asdict(s) for s in scores]})
    return {"created_at": datetime.now().isoformat(timespec="seconds"), "prompt_version": PROMPT_VERSION,
            "iou_threshold": threshold, "variants": results}


def format_table(report: dict) -> str:
    head = f"{'variante':<34} {'préc.':>6} {'rappel':>6} {'IoU':>5} {'clips':>5} {'trouvés':>8} {'coût $':>8} {'latence':>8}"
    lines = [f"prompt {report['prompt_version']} · seuil IoU {report['iou_threshold']}", head, "-" * len(head)]
    for v in report["variants"]:
        s = v["summary"]
        lines.append(f"{v['label'][:34]:<34} {s['precision']:>6.2f} {s['recall']:>6.2f} {s['mean_iou']:>5.2f} "
                     f"{s['clips']:>5} {s['matched']:>3}/{s['expected']:<4} {s['cost_usd']:>8.4f} {s['latency_s']:>7.1f}s"
                     + (f"  ({s['errors']} erreur(s))" if s["errors"] else ""))
    return "\n".join(lines)
