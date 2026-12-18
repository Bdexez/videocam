"""Orchestration côté PC : sources -> audio -> transcription -> IA -> vidéo -> rendu -> envoi au VPS."""

from __future__ import annotations

import json
import logging
import re
import shutil
import signal
import threading
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

from . import __version__, ingest
from .align import align_spans
from .audiocues import audio_envelope, line_cues
from .config import Channel, LocalSource, SourceOptions, WorkerConfig, merge_central_config, strip_local_keys
from .db import WorkerDB
from .hallucinations import clean_transcript
from .highlights import LLMUsage, select_highlights, sentence_lines
from .ingest import MediaPart
from .models import Clip, Transcript, VideoMeta
from .render import render_clip, validate_output
from .shipper import Shipper
from .timing import Timings
from .transcribe import transcribe

log = logging.getLogger(__name__)


def slugify(text: str, max_len: int = 40) -> str:
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    text = re.sub(r"[^a-zA-Z0-9]+", "-", text).strip("-").lower()
    return text[:max_len].strip("-") or "clip"


def clip_meta(meta: VideoMeta, clip: Clip, transcript: Transcript, accounts: list[str], layout: str,
              rights: str | None = None, niche: str | None = None) -> dict:
    source_url = None
    if not meta.is_local:
        source_url = f"{meta.url}&t={int(clip.start)}s" if "?" in meta.url else meta.url
    return {
        "clip_key": f"{meta.id}:{clip.start:.2f}",   # identifiant stable : le VPS ignore les renvois
        "title": clip.title, "hook": clip.hook, "description": clip.description,
        "hashtags": clip.hashtags, "score": clip.score, "reason": clip.reason,
        "duration": round(clip.duration, 2), "layout": layout,
        "source_url": source_url, "source_channel": meta.channel or None, "source_title": meta.title,
        "language": transcript.language, "accounts": accounts, "rights": rights, "niche": niche or None,
        "texts": {k: v for k, v in (("youtube_title", clip.youtube_title), ("tiktok_caption", clip.tiktok_caption),
                                    ("instagram_caption", clip.instagram_caption)) if v},
        "hook_variants": clip.hook_variants,
    }


class Pipeline:
    def __init__(self, cfg: WorkerConfig):
        self.cfg = cfg
        self.root = cfg.workdir
        self.db = WorkerDB(self.root / "state.db")
        self.shipper = Shipper(cfg.shipper) if cfg.shipper.vps_url else None
        self._stop = threading.Event()
        self._backlog_checked = 0.0
        self._backlogged = False
        # config telle qu'écrite dans le config.yaml local : base de la fusion avec la config centrale
        self._local = cfg.model_dump(mode="json", exclude_unset=True)
        self.config_version: str | None = None    # version de la config centrale appliquée
        self.config_error: str | None = None
        self._config_dirty = True
        self.activity: dict = {"state": "idle", "since": time.time()}
        self.last_error: str | None = None
        self.started_at = time.time()

    def _set_activity(self, state: str, **extra) -> None:
        self.activity = {"state": state, "since": time.time(), **extra}

    # ------------------------------------------------------------------ PC appairé

    def heartbeat_state(self) -> dict:
        import platform
        import socket

        return {"name": socket.gethostname(), "version": __version__, "python": platform.python_version(),
                **self.activity, "last_error": self.last_error, "config_version": self.config_version,
                "config_error": self.config_error, "encoder": self.cfg.render.encoder,
                "unshipped": len(self.db.unshipped_clips()), "started_at": self.started_at}

    def send_heartbeat(self) -> dict | None:
        if not self.shipper:
            return None
        try:
            answer = self.shipper.heartbeat(self.heartbeat_state())
        except Exception as exc:
            log.debug("battement de cœur non envoyé (%s)", exc)
            return None
        if self.cfg.shipper.remote_config and answer.get("config_version") != self.config_version:
            self._config_dirty = True
        return answer

    def apply_central_config(self) -> bool:
        """Applique la config centrale du VPS (si elle a changé). La première fois que le VPS n'en a pas,
        lui propose la config locale, sans les réglages propres à la machine. Renvoie True si elle a changé."""
        if not (self.shipper and self.cfg.shipper.remote_config and self._config_dirty):
            return False
        import yaml

        try:
            central = self.shipper.central_config()
            if not central.get("yaml"):
                self._config_dirty = False
                if self.shipper.seed_config(yaml.safe_dump(strip_local_keys(self._local), allow_unicode=True,
                                                           sort_keys=False)):
                    log.info("config locale proposée comme config centrale sur le tableau de bord")
                return False
            if central.get("version") == self.config_version:
                self._config_dirty = False
                return False
            data = yaml.safe_load(central["yaml"]) or {}
            cfg = WorkerConfig.model_validate(merge_central_config(self._local, data))
        except Exception as exc:
            self.config_error = f"config centrale ignorée : {exc}"
            log.error("%s", self.config_error)
            self._config_dirty = False
            return False
        self.cfg, self.config_version, self.config_error = cfg, central["version"], None
        if self.shipper:
            self.shipper.cfg = cfg.shipper
        self._config_dirty = False
        log.info("config centrale appliquée (version %s)", self.config_version)
        return True

    def _heartbeat_loop(self) -> None:
        while not self._stop.is_set():
            self.send_heartbeat()
            self._stop.wait(max(60.0, self.cfg.shipper.heartbeat_minutes * 60))

    def stop(self) -> None:
        """Demande un arrêt propre de la boucle automatique."""
        self._stop.set()

    # ------------------------------------------------------------------ une vidéo

    def process(self, url: str, lang: str | None = None, force: bool = False,
                source: SourceOptions | None = None) -> list[Path]:
        """Traite une URL YouTube ou un fichier vidéo local."""
        path = Path(url).expanduser()
        meta = ingest.local_meta(path) if path.is_file() else ingest.fetch_meta(url, self.cfg.ingest)
        return self.process_meta(meta, source=source, lang=lang, force=force)

    def process_meta(self, meta: VideoMeta, source: SourceOptions | None = None, lang: str | None = None,
                     force: bool = False) -> list[Path]:
        cfg = self.cfg
        opts = source or SourceOptions()
        lang = lang or opts.lang
        if self.db.video_status(meta.id) in {"done", "skipped"} and not force:
            log.info("%s déjà traitée", meta.id)
            return []
        self.db.set_video(meta.id, meta.url, "pending", channel=meta.channel, title=meta.title)
        self.db.count_attempt(meta.id)
        self._set_activity("processing", video=meta.title, url=meta.url)
        media = self.root / "media"
        downloaded: list[Path] = []
        timings = Timings()
        try:
            if meta.local_path is not None:
                audio = Path(meta.local_path)
            else:
                with timings.stage("download_audio"):
                    audio = ingest.download_audio(meta, media, cfg.ingest)
                downloaded.append(audio)
            with timings.stage("transcribe"):
                transcript = transcribe(audio, cfg.transcribe, language=lang,
                                        cache=self.root / "transcripts" / f"{meta.id}.json")
            if cfg.transcribe.hallucination_filter or cfg.transcribe.min_word_probability > 0:
                transcript, removed = clean_transcript(transcript, cfg.transcribe)
                if removed:
                    log.info("%s : %d hallucination(s) ou mot(s) peu sûr(s) retiré(s)", meta.id, removed)
            cues = None
            if cfg.highlights.audio_cues:
                with timings.stage("audio_cues"):
                    cues = line_cues(sentence_lines(transcript), audio_envelope(audio))
            usage = LLMUsage(model=cfg.highlights.model)
            with timings.stage("llm"):
                clips = select_highlights(meta, transcript, cfg.highlights, max_clips=opts.max_clips,
                                          extra_instructions=opts.extra_instructions, usage_out=usage,
                                          audio_cues=cues)
            if usage.calls > 0:
                self.db.record_llm_usage(
                    meta.id, usage.model, calls=usage.calls,
                    input_tokens=usage.input_tokens, output_tokens=usage.output_tokens,
                    cache_read_tokens=usage.cache_read_tokens, cache_creation_tokens=usage.cache_creation_tokens,
                    estimated_cost_usd=usage.estimated_cost_usd,
                )
            if not clips:
                self.db.set_video(meta.id, meta.url, "skipped", error="aucun moment retenu")
                return []
            if cfg.transcribe.forced_alignment:
                with timings.stage("align"):
                    transcript, n_aligned = align_spans(audio, transcript, [(c.start, c.end) for c in clips],
                                                        cfg.transcribe)
                log.info("%s : %d mot(s) réaligné(s) sur les passages retenus", meta.id, n_aligned)

            with timings.stage("download_sections"):
                parts = self._fetch_video(meta, clips)
            if not meta.is_local:
                downloaded += [p.path for p in parts]
            outputs = self._render_all(meta, clips, parts, transcript, cfg.shipper.targets(opts.accounts),
                                       rights=getattr(opts, "rights", None), niche=getattr(opts, "niche", None))
            self.db.set_video(meta.id, meta.url, "done")
            return outputs
        except Exception as exc:
            self.db.set_video(meta.id, meta.url, "failed", error=str(exc)[:2000])
            self.last_error = f"{meta.title or meta.id} : {exc}"[:500]
            raise
        finally:
            self.db.record_timings(meta.id, timings.stages)
            if not cfg.ingest.keep_media:
                for p in downloaded:
                    p.unlink(missing_ok=True)

    def _fetch_video(self, meta: VideoMeta, clips: list[Clip]) -> list[MediaPart]:
        if meta.local_path is not None:
            return [MediaPart(Path(meta.local_path))]
        media = self.root / "media"
        ing = self.cfg.ingest
        tall = ing.reframe_max_height if self.cfg.render.layout != "blur" and ing.reframe_max_height > ing.max_height \
            else None
        ranges = ingest.plan_sections([(c.start, c.end) for c in clips], meta.duration, ing)
        t0 = time.perf_counter()
        parts: list[MediaPart] | None = None
        for height in ([tall, None] if tall else [None]):  # repli : définition habituelle si la 4K échoue
            try:
                if ranges:
                    try:
                        parts = ingest.download_sections(meta, ranges, media, ing, max_height=height)
                    except Exception as exc:
                        log.warning("%s : téléchargement par sections impossible (%s), vidéo entière", meta.id, exc)
                if parts is None:
                    parts = [MediaPart(ingest.download_video(meta, media, ing, max_height=height))]
                break
            except Exception as exc:
                if height is None:
                    raise
                log.warning("%s : passages en %dp indisponibles (%s), repli sur %dp", meta.id, height, exc,
                            ing.max_height)
        assert parts is not None
        elapsed = max(1e-3, time.perf_counter() - t0)
        size_mb = sum(p.path.stat().st_size for p in parts if p.path.exists()) / 1e6
        log.info("%s : passages téléchargés, %.1f Mo en %.1f s (%.1f Mo/s)", meta.id, size_mb, elapsed,
                 size_mb / elapsed)
        return parts

    def output_problems(self, path: Path, accounts: list[str]) -> list[str]:
        """Contrôle ffprobe d'un MP4 avant envoi (vide si conforme ou contrôle désactivé)."""
        sh = self.cfg.shipper
        if not sh.validate_output:
            return []
        targets = sh.targets(accounts or None)
        platforms = self.shipper.platforms_for(targets) if self.shipper else \
            ({t for t in targets if t in {"youtube", "tiktok", "instagram"}} or {"youtube", "tiktok", "instagram"})
        return validate_output(path, self.cfg.render.width, self.cfg.render.height, sh.platform_limits, platforms)

    def _render_all(self, meta: VideoMeta, clips: list[Clip], parts: list[MediaPart], transcript: Transcript,
                    accounts: list[str], rights: str | None = None,
                    niche: str | None = None) -> list[Path]:
        cfg = self.cfg
        words = transcript.words

        def render_one(i: int, clip: Clip) -> Path:
            part = next((p for p in parts if p.covers(clip.start, clip.end)), parts[0])
            out = self.root / "clips" / f"{meta.id}_{i:02d}_{slugify(clip.title)}.mp4"
            clip_timings = Timings()
            plan = render_clip(part.path, clip, words, out, cfg.render, work_dir=self.root / "work",
                               models_dir=self.root / "models", offset=part.offset, language=transcript.language,
                               timings=clip_timings)
            problems = self.output_problems(out, accounts)
            if problems:
                rejected = self.root / "clips" / "rejected" / out.name
                rejected.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(out, rejected)
                raise RuntimeError(f"MP4 non conforme ({rejected}) : {' ; '.join(problems)}")
            clip_id = self.db.add_clip(meta.id, clip.start, clip.end, out,
                                       clip_meta(meta, clip, transcript, accounts, plan.layout, rights,
                                                 niche))
            self.db.record_timings(meta.id, clip_timings.stages, clip_id=clip_id)
            return out

        outputs: list[Path] = []
        errors: list[Exception] = []
        with ThreadPoolExecutor(max(1, cfg.render.workers), thread_name_prefix="render") as pool:
            futures = [pool.submit(render_one, i, c) for i, c in enumerate(clips, 1)]
            for fut in futures:
                try:
                    outputs.append(fut.result())
                except Exception as exc:  # un clip raté ne doit pas faire perdre les autres
                    log.exception("rendu impossible pour un clip de %s", meta.id)
                    errors.append(exc)
        if errors and not outputs:
            raise errors[0]
        return outputs

    # ------------------------------------------------------------------ sources

    def poll_channel(self, channel: Channel) -> None:
        cfg = self.cfg
        for entry in ingest.list_new_videos(channel, cfg.sources, cfg.ingest):
            if self._stop.is_set():
                return
            if not self.db.should_process(entry.id, cfg.sources.max_attempts):
                continue
            if self.backlogged():
                return
            try:
                meta = ingest.fetch_meta(entry.url, cfg.ingest)
            except Exception as exc:
                log.warning("métadonnées indisponibles pour %s : %s", entry.url, exc)
                self.db.set_video(entry.id, entry.url, "failed", error=str(exc)[:2000])
                self.db.count_attempt(entry.id)
                continue
            if ingest.is_too_old(meta, cfg.sources.max_age_days):
                self.db.set_video(meta.id, meta.url, "skipped", error="trop ancienne")
                continue
            try:
                self.process_meta(meta, source=channel)
            except Exception:
                log.exception("échec sur %s", entry.url)
            self.ship_pending()

    def poll_local(self, src: LocalSource) -> None:
        cfg = self.cfg
        for path in ingest.list_local_videos(src, cfg.sources):
            if self._stop.is_set():
                return
            try:
                if not self.db.should_process(ingest.local_id(path), cfg.sources.max_attempts):
                    continue
                if self.backlogged():
                    return
                meta = ingest.local_meta(path)
                if meta.duration < cfg.highlights.min_duration:
                    self.db.set_video(meta.id, meta.url, "skipped", title=meta.title, error="trop courte")
                    continue
                self.process_meta(meta, source=src)
            except Exception:
                log.exception("échec sur %s", path)
            self.ship_pending()

    # ------------------------------------------------------------------ envoi

    def backlogged(self) -> bool:
        """Contre-pression : inutile de produire si le VPS a déjà plusieurs jours de publications en file."""
        limit = self.cfg.shipper.max_backlog_days
        if not self.shipper or limit <= 0:
            return False
        if time.time() - self._backlog_checked > 300:
            self._backlog_checked = time.time()
            try:
                days = float(self.shipper.status().get("backlog_days") or 0.0)
            except Exception as exc:
                log.debug("état du VPS indisponible (%s)", exc)
                days = 0.0
            was, self._backlogged = self._backlogged, days > limit
            if self._backlogged and not was:
                log.info("file du VPS pleine (%.1f j > %.1f j) : production en pause", days, limit)
        return self._backlogged

    def ship_pending(self) -> int:
        if not self.shipper:
            return 0
        sent = 0
        for row in self.db.unshipped_clips():
            path = Path(row["path"])
            if not path.exists():
                self.db.mark_shipped(row["id"], error="fichier introuvable")
                continue
            problems = self.output_problems(path, json.loads(row["meta"]).get("accounts") or [])
            if problems:  # rendu avant la mise à jour, ou fichier modifié depuis
                log.error("clip %s non envoyé, MP4 non conforme : %s", path.name, " ; ".join(problems))
                self.db.mark_shipped(row["id"], error="MP4 non conforme : " + " ; ".join(problems))
                continue
            try:
                self.shipper.send(path, row["meta"])
            except httpx.HTTPStatusError as exc:
                code = exc.response.status_code
                if 400 <= code < 500 and code not in (401, 403, 408, 409, 429):
                    log.error("clip %s refusé par le VPS (%s) : %s", path.name, code, exc.response.text[:300])
                    self.db.mark_shipped(row["id"], error=f"refusé par le VPS ({code}) : {exc.response.text[:300]}")
                    continue
                log.warning("envoi au VPS impossible (%s), nouvel essai au prochain tour", code)
                break
            except Exception:
                log.exception("envoi au VPS impossible pour %s, nouvel essai au prochain tour", path.name)
                break
            self.db.mark_shipped(row["id"])
            sent += 1
            if not self.cfg.ingest.keep_media:
                path.unlink(missing_ok=True)
        return sent

    # ------------------------------------------------------------------ boucle

    def run_once(self) -> None:
        self.apply_central_config()
        self.ship_pending()
        for channel in self.cfg.sources.channels:
            if self._stop.is_set():
                return
            try:
                self._set_activity("scan", source=channel.name or channel.url)
                self.poll_channel(channel)
            except Exception as exc:
                self.last_error = f"scan de {channel.url} : {exc}"
                log.exception("échec du scan de %s", channel.url)
        for src in self.cfg.sources.local_dirs:
            if self._stop.is_set():
                return
            try:
                self._set_activity("scan", source=str(src.path))
                self.poll_local(src)
            except Exception as exc:
                self.last_error = f"scan de {src.path} : {exc}"
                log.exception("échec du scan de %s", src.path)
        self.ship_pending()
        self._set_activity("paused_backlog" if self._backlogged else "idle")

    def run_forever(self) -> None:
        interval = self.cfg.sources.poll_minutes * 60
        prev_handlers = {}
        if threading.current_thread() is threading.main_thread():
            def _handle_signal(signum, _frame):
                log.info("signal %s reçu : arrêt propre en cours...", signum)
                self.stop()

            for sig in (signal.SIGTERM, signal.SIGINT):
                prev_handlers[sig] = signal.signal(sig, _handle_signal)
        if self.shipper and self.cfg.shipper.heartbeat_minutes > 0:
            threading.Thread(target=self._heartbeat_loop, name="heartbeat", daemon=True).start()
        try:
            while not self._stop.is_set():
                started = time.time()
                self.run_once()
                if self._stop.is_set():
                    break
                self._stop.wait(max(30.0, interval - (time.time() - started)))
        finally:
            for sig, handler in prev_handlers.items():
                signal.signal(sig, handler)
