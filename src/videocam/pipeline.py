"""Orchestration côté PC : sources -> audio -> transcription -> IA -> vidéo -> rendu -> envoi au VPS."""

from __future__ import annotations

import logging
import re
import time
import unicodedata
from pathlib import Path

from . import ingest
from .config import Channel, WorkerConfig
from .db import WorkerDB
from .highlights import select_highlights
from .render import render_clip
from .shipper import Shipper
from .transcribe import transcribe

log = logging.getLogger(__name__)


def slugify(text: str, max_len: int = 40) -> str:
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    text = re.sub(r"[^a-zA-Z0-9]+", "-", text).strip("-").lower()
    return text[:max_len].strip("-") or "clip"


class Pipeline:
    def __init__(self, cfg: WorkerConfig):
        self.cfg = cfg
        self.root = cfg.workdir
        self.db = WorkerDB(self.root / "state.db")
        self.shipper = Shipper(cfg.shipper) if cfg.shipper.vps_url else None

    # ------------------------------------------------------------------ une vidéo

    def process(self, url: str, lang: str | None = None, force: bool = False) -> list[Path]:
        cfg = self.cfg
        meta = ingest.fetch_meta(url, cfg.ingest)
        status = self.db.video_status(meta.id)
        if status in {"done", "skipped"} and not force:
            log.info("%s déjà traitée (%s)", meta.id, status)
            return []
        self.db.set_video(meta.id, meta.url, "pending", channel=meta.channel, title=meta.title)
        media = self.root / "media"
        try:
            audio = ingest.download_audio(meta, media, cfg.ingest)
            transcript = transcribe(audio, cfg.transcribe, language=lang,
                                    cache=self.root / "transcripts" / f"{meta.id}.json")
            clips = select_highlights(meta, transcript, cfg.highlights)
            if not clips:
                self.db.set_video(meta.id, meta.url, "skipped", error="aucun moment retenu")
                return []

            video = ingest.download_video(meta, media, cfg.ingest)
            words = transcript.words
            outputs: list[Path] = []
            for i, clip in enumerate(clips, 1):
                out = self.root / "clips" / f"{meta.id}_{i:02d}_{slugify(clip.title)}.mp4"
                render_clip(video, clip, words, out, cfg.render,
                            work_dir=self.root / "work", models_dir=self.root / "models")
                self.db.add_clip(meta.id, clip.start, clip.end, out, {
                    "title": clip.title, "hook": clip.hook, "description": clip.description,
                    "hashtags": clip.hashtags, "score": clip.score, "reason": clip.reason,
                    "source_url": f"{meta.url}&t={int(clip.start)}s" if "?" in meta.url else meta.url,
                    "source_channel": meta.channel, "source_title": meta.title,
                    "language": transcript.language,
                })
                outputs.append(out)
            self.db.set_video(meta.id, meta.url, "done")
            if not cfg.ingest.keep_media:
                for p in (audio, video):
                    p.unlink(missing_ok=True)
            return outputs
        except Exception as exc:
            self.db.set_video(meta.id, meta.url, "failed", error=str(exc)[:2000])
            raise

    # ------------------------------------------------------------------ boucle

    def poll_channel(self, channel: Channel) -> None:
        cfg = self.cfg
        for url in ingest.list_new_videos(channel, cfg.sources, cfg.ingest):
            video_id = url.rsplit("=", 1)[-1].rsplit("/", 1)[-1]
            if self.db.video_status(video_id) in {"done", "skipped", "failed"}:
                continue
            try:
                meta = ingest.fetch_meta(url, cfg.ingest)
                if ingest.is_too_old(meta, cfg.sources.max_age_days):
                    self.db.set_video(meta.id, meta.url, "skipped", error="trop ancienne")
                    continue
                self.process(url, lang=channel.lang)
            except Exception:
                log.exception("échec sur %s", url)

    def ship_pending(self) -> int:
        if not self.shipper:
            return 0
        sent = 0
        for row in self.db.unshipped_clips():
            path = Path(row["path"])
            if not path.exists():
                self.db.mark_shipped(row["id"])
                continue
            try:
                self.shipper.send(path, row["meta"])
                self.db.mark_shipped(row["id"])
                sent += 1
                if not self.cfg.ingest.keep_media:
                    path.unlink(missing_ok=True)
            except Exception:
                log.exception("envoi au VPS impossible pour %s, nouvel essai au prochain tour", path.name)
                break
        return sent

    def run_forever(self) -> None:
        interval = self.cfg.sources.poll_minutes * 60
        while True:
            started = time.time()
            for channel in self.cfg.sources.channels:
                try:
                    self.poll_channel(channel)
                except Exception:
                    log.exception("échec du scan de %s", channel.url)
                self.ship_pending()
            self.ship_pending()
            time.sleep(max(30.0, interval - (time.time() - started)))
