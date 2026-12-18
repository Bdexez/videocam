"""Orchestration côté PC : sources -> audio -> transcription -> IA -> vidéo -> rendu -> envoi au VPS."""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import signal
import threading
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import httpx

from . import __version__, ingest
from .align import align_spans
from .audiocues import audio_envelope, line_cues
from .config import (
    Channel,
    LocalSource,
    SearchSource,
    SourceOptions,
    WorkerConfig,
    merge_central_config,
    strip_local_keys,
)
from .cover import choose_cover_ms
from .db import WorkerDB
from .hallucinations import clean_transcript
from .highlights import LLMUsage, select_highlights, sentence_lines
from .ingest import MediaPart
from .maintenance import backoff_hours, disk_cleanup, free_gb, is_bot_block, update_ytdlp
from .models import Clip, Transcript, VideoMeta
from .moderation import moderate
from .music import MusicBank
from .phash import video_phashes
from .render import render_clip, validate_output
from .shipper import Shipper
from .sources import (
    account_accepts,
    needy_accounts,
    niche_check_enabled,
    niche_fits,
    source_key,
    source_label,
    source_needed,
    source_yield,
)
from .sponsorblock import fetch_segments, overlaps_sponsor, strip_transcript
from .timing import Timings
from .transcribe import transcribe
from .translate import translate_clip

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
        "theme": clip.theme or None, "mood": clip.mood or None,
        "series": {"id": f"{meta.id}:{clip.series}", "part": clip.part, "parts": clip.parts} if clip.parts > 1 else None,
        "review": clip.review or None,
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
        self._status: dict | None = None          # dernier /api/status du VPS (rafraîchi toutes les 5 min)
        self._warned: set[str] = set()
        self._bank: MusicBank | None = None
        self._bank_path: str | None = None
        self.alerts: dict[str, dict] = {}         # alertes envoyées au VPS avec le battement de cœur
        self._bot_strikes = 0
        self._youtube_paused_until = 0.0
        self._update_now = False
        self.restart_requested = False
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
                "unshipped": len(self.db.unshipped_clips()), "started_at": self.started_at,
                "sources": self.source_report()[:20], "alerts": [{"kind": k, **v} for k, v in self.alerts.items()],
                "llm_cost": self.llm_spend(), "disk_free_gb": free_gb(self.root), "ytdlp": self.db.get_state("ytdlp")}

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
        self.db.set_video(meta.id, meta.url, "pending", channel=meta.channel, title=meta.title,
                          source=source_key(source) if source is not None else None)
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
            sponsor: list = []
            if cfg.ingest.sponsorblock and not meta.is_local and ("youtube.com" in meta.url or "youtu.be" in meta.url):
                with timings.stage("sponsorblock"):
                    sponsor = fetch_segments(meta.id, cfg.ingest.sponsorblock_categories)
                if sponsor:
                    log.info("%s : %d passage(s) sponsorisé(s) retiré(s) (SponsorBlock)", meta.id, len(sponsor))
            usage = LLMUsage(model=cfg.highlights.model)
            with timings.stage("llm"):
                clips = select_highlights(meta, strip_transcript(transcript, sponsor), cfg.highlights,
                                          max_clips=opts.max_clips, extra_instructions=opts.extra_instructions,
                                          usage_out=usage, audio_cues=cues)
            clips = [c for c in clips if not overlaps_sponsor(c, sponsor)]
            if clips and cfg.highlights.moderation:
                clips = self._moderate(meta.id, clips, transcript, timings)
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

    def _moderate(self, video_id: str, clips: list[Clip], transcript: Transcript, timings: Timings) -> list[Clip]:
        """Écarte les clips bloqués par la modération, marque ceux à valider à la main."""
        hl = self.cfg.highlights
        usage = LLMUsage(model=hl.moderation_model)
        with timings.stage("moderation"):
            verdicts = moderate(clips, transcript, hl, hl.moderation_model, usage_out=usage)
        if usage.calls:
            self.db.record_llm_usage(video_id, usage.model, calls=usage.calls, input_tokens=usage.input_tokens,
                                     output_tokens=usage.output_tokens, estimated_cost_usd=usage.estimated_cost_usd)
        kept = []
        for clip, v in zip(clips, verdicts):
            if v["verdict"] == "block":
                log.warning("clip « %s » écarté par la modération : %s (%s)", clip.title, v["reason"],
                            ", ".join(v["flags"]))
                continue
            if v["verdict"] == "review":
                clip = replace(clip, review={"flags": v["flags"], "reason": v["reason"]})
            kept.append(clip)
        return kept

    # ------------------------------------------------------------------ passe de montage par compte

    def music_bank(self) -> MusicBank | None:
        path = self.cfg.render.music_bank
        if not path:
            return None
        if self._bank_path != path:
            try:
                self._bank = MusicBank.load(path)
            except Exception as exc:
                log.error("banque de musique inutilisable (%s) : variantes sans musique", exc)
                self._bank = None
            self._bank_path = path
        return self._bank

    def variant_profiles(self, meta: dict) -> list[tuple[dict, list[str]]]:
        """Variantes à rendre pour ce clip : une par combinaison (filigrane, musique) demandée par les comptes
        du VPS qui peuvent le recevoir. Rien si le VPS ne répond pas : le master sert alors partout."""
        status = self._refresh_status() if self.shipper else None
        if not status:
            return []
        bank = self.music_bank()
        groups: dict[tuple[str, str, str], tuple[dict, list[str]]] = {}
        clip_lang = (meta.get("language") or "").split("-")[0].lower()
        for a in status.get("accounts", []):
            edit = a.get("edit") or {}
            watermark, music = str(edit.get("watermark") or "").strip(), bool(edit.get("music")) and bank is not None
            target = str(edit.get("subtitles_lang") or "").split("-")[0].lower()
            translate = target if target and target != clip_lang else ""
            if not a.get("enabled") or not (watermark or music or translate) or not account_accepts(a, meta):
                continue
            track = bank.pick(meta.get("mood"), f"{meta.get('clip_key')}:{a['name']}") if music and bank else None
            key = (watermark, track.file if track else "", translate)
            if key not in groups:
                groups[key] = ({"watermark": watermark or None, "music": track.file if track else None,
                                "music_path": str(bank.path(track)) if track and bank else None,
                                "music_credit": MusicBank.credit(track) if track else "",
                                "subtitles_lang": translate or None}, [])
            groups[key][1].append(a["name"])
        return list(groups.values())

    def _render_variants(self, meta: dict, clip: Clip, part: MediaPart, words: list, language: str | None,
                         master: Path, clip_id: int, analysis: dict) -> int:
        rendered = 0
        translations: dict[str, tuple[list, dict]] = {}
        for j, (profile, names) in enumerate(self.variant_profiles(meta)):
            updates: dict = {}
            if profile["watermark"]:
                updates["watermark_text"] = profile["watermark"]
            if profile["music_path"]:
                updates["bg_music"] = profile["music_path"]
            out = master.with_name(f"{master.stem}.v{j + 1}.mp4")
            v_clip, v_words, v_lang, override = clip, words, language, None
            try:
                target = profile.get("subtitles_lang")
                if target:
                    if target not in translations:
                        translations[target] = self._translate(meta, clip, words, analysis, target)
                    v_words, override = translations[target]
                    v_clip, v_lang = replace(clip, hook=str(override.get("hook") or clip.hook)), target
                render_clip(part.path, v_clip, v_words, out, self.cfg.render.model_copy(update=updates),
                            work_dir=self.root / "work", models_dir=self.root / "models", offset=part.offset,
                            language=v_lang, analysis=analysis)
                problems = self.output_problems(out, names)
                if problems:
                    raise RuntimeError("MP4 non conforme : " + " ; ".join(problems))
            except Exception as exc:
                log.error("variante %s de %s impossible (%s) : ces comptes recevront le master", names, master.name,
                          exc)
                out.unlink(missing_ok=True)
                continue
            vmeta = {k: v for k, v in profile.items() if k != "music_path"}
            if override:
                vmeta["override"] = override
            self.db.add_variant(clip_id, names, out, vmeta)
            rendered += 1
            log.info("variante %s rendue pour %s", out.name, ", ".join(names))
        return rendered

    def _translate(self, meta: dict, clip: Clip, words: list, analysis: dict, target: str) -> tuple[list, dict]:
        ref = analysis.get("clip") or clip
        clip_words_ = [w for w in words if w.end > ref.start - 0.5 and w.start < ref.end + 0.5]
        usage = LLMUsage(model=self.cfg.highlights.translation_model or self.cfg.highlights.model)
        try:
            return translate_clip(clip_words_, meta, target, self.cfg.highlights, usage_out=usage)
        finally:
            if usage.calls:
                video_id = str(meta.get("clip_key") or "").rsplit(":", 1)[0]
                self.db.record_llm_usage(video_id, usage.model, calls=usage.calls, input_tokens=usage.input_tokens,
                                         output_tokens=usage.output_tokens,
                                         estimated_cost_usd=usage.estimated_cost_usd)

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
            analysis: dict = {}
            plan = render_clip(part.path, clip, words, out, cfg.render, work_dir=self.root / "work",
                               models_dir=self.root / "models", offset=part.offset, language=transcript.language,
                               timings=clip_timings, analysis=analysis)
            problems = self.output_problems(out, accounts)
            if problems:
                rejected = self.root / "clips" / "rejected" / out.name
                rejected.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(out, rejected)
                raise RuntimeError(f"MP4 non conforme ({rejected}) : {' ; '.join(problems)}")
            cmeta = clip_meta(meta, clip, transcript, accounts, plan.layout, rights, niche)
            out_duration = float(analysis.get("duration") or clip.duration)
            with clip_timings.stage("cover"):
                cmeta["cover_ms"] = choose_cover_ms(out, out_duration, self.root / "models")
                cmeta["phash"] = video_phashes(out, out_duration)
            clip_id = self.db.add_clip(meta.id, clip.start, clip.end, out, cmeta)
            with clip_timings.stage("variants"):
                self._render_variants(cmeta, clip, part, words, transcript.language, out, clip_id, analysis)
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

    # ------------------------------------------------------------------ maintenance

    def _alert(self, kind: str, message: str | None) -> None:
        if message is None:
            if self.alerts.pop(kind, None):
                log.info("alerte levée : %s", kind)
        elif self.alerts.get(kind, {}).get("message") != message:
            self.alerts[kind] = {"message": message, "since": time.time()}
            log.warning("alerte %s : %s", kind, message)

    def note_ytdlp_error(self, exc: BaseException) -> None:
        """Blocage anti-robot ou limite de débit de YouTube : pause des sources YouTube de plus en plus longue,
        alerte au VPS, et vérification immédiate d'une mise à jour de yt-dlp. Aucun contournement."""
        if not is_bot_block(exc):
            return
        self._bot_strikes += 1
        hours = backoff_hours(self._bot_strikes)
        self._youtube_paused_until = time.time() + hours * 3600
        self._update_now = True
        self._alert("youtube_bot_check", f"YouTube bloque les téléchargements (contrôle anti-robot ou trop de "
                                         f"requêtes) : sources YouTube en pause {hours:g} h. Si cela dure, ajoute un "
                                         f"cookies.txt de ton navigateur (ingest.cookies_file) ou espace les relevés.")

    def note_ytdlp_success(self) -> None:
        if self._bot_strikes:
            self._bot_strikes = 0
            self._alert("youtube_bot_check", None)

    def youtube_paused(self) -> bool:
        return time.time() < self._youtube_paused_until

    def llm_spend(self) -> dict:
        now = time.localtime()
        day = time.mktime((now.tm_year, now.tm_mon, now.tm_mday, 0, 0, 0, 0, 0, -1))
        month = time.mktime((now.tm_year, now.tm_mon, 1, 0, 0, 0, 0, 0, -1))
        hl = self.cfg.highlights
        return {"today": round(self.db.llm_cost_since(day), 4), "month": round(self.db.llm_cost_since(month), 4),
                "budget_daily": hl.budget_daily_usd, "budget_monthly": hl.budget_monthly_usd}

    def budget_exceeded(self) -> str | None:
        spend = self.llm_spend()
        if spend["budget_daily"] and spend["today"] >= spend["budget_daily"]:
            reason = f"budget LLM du jour atteint ({spend['today']:.2f} $ / {spend['budget_daily']:.2f} $)"
        elif spend["budget_monthly"] and spend["month"] >= spend["budget_monthly"]:
            reason = f"budget LLM du mois atteint ({spend['month']:.2f} $ / {spend['budget_monthly']:.2f} $)"
        else:
            reason = None
        self._alert("llm_budget", f"{reason} : production en pause jusqu'à la remise à zéro" if reason else None)
        return reason

    def disk_full(self) -> bool:
        free = free_gb(self.root)
        low = free < self.cfg.ingest.min_free_gb
        self._alert("disk", f"plus que {free:g} Go libres sur le PC : production en pause" if low else None)
        return low

    def maintenance(self, now: float | None = None) -> None:
        """Une fois par jour (ou après un blocage) : mise à jour de yt-dlp avec canari, ménage du disque."""
        now = now or time.time()
        ing = self.cfg.ingest
        state = self.db.get_state("ytdlp", {}) or {}
        due = now - float(state.get("checked") or 0) >= ing.ytdlp_update_hours * 3600
        forced = self._update_now and now - float(state.get("checked") or 0) >= 6 * 3600
        if ing.ytdlp_auto_update and (due or forced):
            self._update_now = False
            res = update_ytdlp(ing.ytdlp_canary_url, cookies_file=ing.cookies_file)
            self.db.set_state("ytdlp", {"checked": now, **res})
            if res["action"] == "updated":
                self.restart_requested = True  # le nouveau yt-dlp ne sera chargé qu'au redémarrage
                self._alert("ytdlp", None)
            elif res["action"] in ("rolled_back", "failed"):
                self._alert("ytdlp", f"mise à jour de yt-dlp {res.get('rejected') or res.get('latest')} refusée "
                                     f"({res.get('error') or 'échec'}) : version {res.get('current')} conservée")
        cleanup = self.db.get_state("cleanup", {}) or {}
        if now - float(cleanup.get("at") or 0) >= 86400:
            keep = {r["path"] for r in self.db.unshipped_clips()} | \
                {r["path"] for r in self.db.conn.execute("SELECT path FROM clip_variants WHERE shipped=0")}
            res = disk_cleanup(self.root, max_gb=ing.workdir_max_gb, keep_paths=keep, keep_media=ing.keep_media,
                               now=now)
            self.db.set_state("cleanup", {"at": now, **res})

    # ------------------------------------------------------------------ sources

    def plan_sources(self) -> list[SourceOptions]:
        """Sources à traiter ce tour-ci : à la demande (seulement celles qui alimentent un compte en manque,
        si le VPS répond), les meilleurs rendements d'abord. Rien si le budget LLM est atteint ou le disque
        plein ; seulement les dossiers locaux pendant une pause YouTube."""
        if self.budget_exceeded() or self.disk_full():
            return []
        srcs: list[SourceOptions] = [*self.cfg.sources.channels, *self.cfg.sources.local_dirs,
                                     *self.cfg.sources.searches]
        if self.youtube_paused():
            srcs = [s for s in srcs if isinstance(s, LocalSource)]
        stats = self.db.source_stats()
        status = self._refresh_status() if self.cfg.sources.need_driven else None
        if status is not None and status.get("accounts") is not None:
            needy = needy_accounts(status, self.cfg.shipper.max_backlog_days)
            kept = [s for s in srcs if source_needed(s, needy, self.cfg.shipper.targets(s.accounts))]
            if len(kept) < len(srcs):
                log.info("production à la demande : %d source(s) sur %d alimentent un compte en manque",
                         len(kept), len(srcs))
            srcs = kept
        return sorted(srcs, key=lambda s: source_yield(stats.get(source_key(s))), reverse=True)

    def source_report(self) -> list[dict]:
        stats = self.db.source_stats()
        rows = []
        for src in [*self.cfg.sources.channels, *self.cfg.sources.local_dirs, *self.cfg.sources.searches]:
            st = stats.get(source_key(src)) or {}
            rows.append({"source": source_label(src), "kind": source_key(src).split(":", 1)[0],
                         "rights": getattr(src, "rights", None), "niche": src.niche, "done": int(st.get("done") or 0),
                         "skipped": int(st.get("skipped") or 0), "failed": int(st.get("failed") or 0),
                         "clips": int(st.get("clips") or 0),
                         "avg_score": round(st["avg_score"], 1) if st.get("avg_score") else None,
                         "yield": source_yield(st)})
        return sorted(rows, key=lambda r: r["yield"], reverse=True)

    def admission_problem(self, meta: VideoMeta, src: SourceOptions) -> str | None:
        """Raison d'écarter une vidéo avant tout téléchargement (licence, niche), ou None."""
        if getattr(src, "rights", None) == "creative_commons" and not ingest.is_creative_commons(meta):
            return f"licence non Creative Commons ({meta.license or 'licence YouTube standard'})"
        if niche_check_enabled(src) and src.niche:
            usage = LLMUsage(model=self.cfg.sources.niche_check_model)
            fits, reason = niche_fits(meta, src.niche, self.cfg.highlights, self.cfg.sources.niche_check_model,
                                      usage_out=usage)
            if usage.calls > 0:
                self.db.set_video(meta.id, meta.url, "pending", channel=meta.channel, title=meta.title,
                                  source=source_key(src))
                self.db.record_llm_usage(meta.id, usage.model, calls=usage.calls, input_tokens=usage.input_tokens,
                                         output_tokens=usage.output_tokens,
                                         estimated_cost_usd=usage.estimated_cost_usd)
            if not fits:
                return f"hors niche « {src.niche} » : {reason}"
        return None

    def _poll_entries(self, src: SourceOptions, entries: list[ingest.Entry], *, check_age: bool) -> int:
        """Traite les vidéos nouvelles d'une liste ; renvoie le nombre de vidéos lancées."""
        cfg = self.cfg
        key = source_key(src)
        started = 0
        for entry in entries:
            if self._stop.is_set() or started >= cfg.sources.max_videos_per_poll:
                break
            if self.youtube_paused() or self.budget_exceeded():
                break
            if not self.db.should_process(entry.id, cfg.sources.max_attempts):
                continue
            if self.backlogged():
                break
            try:
                meta = ingest.fetch_meta(entry.url, cfg.ingest)
            except Exception as exc:
                log.warning("métadonnées indisponibles pour %s : %s", entry.url, exc)
                self.note_ytdlp_error(exc)
                if is_bot_block(exc):
                    break  # bloqué : on n'use pas les tentatives des vidéos suivantes
                self.db.set_video(entry.id, entry.url, "failed", error=str(exc)[:2000], source=key)
                self.db.count_attempt(entry.id)
                continue
            self.note_ytdlp_success()
            if check_age and ingest.is_too_old(meta, cfg.sources.max_age_days):
                self.db.set_video(meta.id, meta.url, "skipped", error="trop ancienne", source=key)
                continue
            problem = self.admission_problem(meta, src)
            if problem:
                log.info("%s écartée : %s", meta.title or meta.id, problem)
                self.db.set_video(meta.id, meta.url, "skipped", channel=meta.channel, title=meta.title,
                                  error=problem[:2000], source=key)
                continue
            started += 1
            try:
                self.process_meta(meta, source=src)
            except Exception as exc:
                log.exception("échec sur %s", entry.url)
                self.note_ytdlp_error(exc)
            self.ship_pending()
        return started

    def poll_channel(self, channel: Channel) -> None:
        cfg = self.cfg
        started = self._poll_entries(channel, ingest.list_new_videos(channel, cfg.sources, cfg.ingest), check_age=True)
        if channel.backfill and started == 0 and not self._stop.is_set() and not self.backlogged():
            older = ingest.list_new_videos(
                channel, cfg.sources, cfg.ingest, depth=channel.backfill_depth,
                keep=lambda vid: self.db.should_process(vid, cfg.sources.max_attempts))
            if older:
                log.info("%s : rien de neuf, fonds de catalogue (%d vidéo(s) plus anciennes)",
                         channel.name or channel.url, len(older))
                self._poll_entries(channel, older, check_age=False)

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
                    self.db.set_video(meta.id, meta.url, "skipped", title=meta.title, error="trop courte",
                                      source=source_key(src))
                    continue
                self.process_meta(meta, source=src)
            except Exception:
                log.exception("échec sur %s", path)
            self.ship_pending()

    def poll_search(self, src: SearchSource) -> None:
        """Recherche Creative Commons : l'API n'est appelée qu'une fois toutes les `every_hours` heures (et
        `max_searches_per_day` fois par jour en tout) ; les résultats sont traités au fil des tours."""
        cfg = self.cfg.sources
        api_key = os.environ.get(cfg.youtube_api_key_env)
        if not api_key:
            if "search_key" not in self._warned:
                self._warned.add("search_key")
                log.warning("recherches Creative Commons ignorées : %s absente du .env", cfg.youtube_api_key_env)
            return
        key = source_key(src)
        state = self.db.get_state(key, {})
        pending = [ingest.Entry(**e) for e in state.get("pending", [])]
        now = time.time()
        if not pending and now - float(state.get("last") or 0) >= src.every_hours * 3600:
            day = time.strftime("%Y-%m-%d")
            quota = self.db.get_state("search_quota", {})
            used = int(quota.get("n") or 0) if quota.get("day") == day else 0
            if used >= cfg.max_searches_per_day:
                log.info("quota de recherches du jour atteint (%d) : %s attendra demain", used, src.query)
                return
            entries, next_page = ingest.search_creative_commons(src, api_key, state.get("page"))
            self.db.set_state("search_quota", {"day": day, "n": used + 1})
            fresh = [e for e in entries if self.db.should_process(e.id, cfg.max_attempts)]
            # page déjà vue : la prochaine recherche descend d'une page ; sinon on reste sur celle-ci
            state = {"last": now, "page": next_page if not fresh else state.get("page"),
                     "pending": [e.__dict__ for e in fresh]}
            pending = fresh
            log.info("recherche « %s » : %d vidéo(s) Creative Commons nouvelle(s)", src.query, len(fresh))
        if pending:
            self._poll_entries(src, pending, check_age=False)
            state["pending"] = [e.__dict__ for e in pending if self.db.should_process(e.id, cfg.max_attempts)]
        self.db.set_state(key, state)

    # ------------------------------------------------------------------ envoi

    def _refresh_status(self) -> dict | None:
        """État du VPS (files, comptes, prévisions), relu au plus toutes les 5 minutes."""
        if self.shipper and time.time() - self._backlog_checked > 300:
            self._backlog_checked = time.time()
            try:
                self._status = self.shipper.status()
            except Exception as exc:
                log.debug("état du VPS indisponible (%s)", exc)
                self._status = None
            limit = self.cfg.shipper.max_backlog_days
            days = float((self._status or {}).get("backlog_days") or 0.0)
            was, self._backlogged = self._backlogged, limit > 0 and days > limit
            if self._backlogged and not was:
                log.info("file du VPS pleine (%.1f j > %.1f j) : production en pause", days, limit)
        return self._status

    def backlogged(self) -> bool:
        """Contre-pression : inutile de produire si le VPS a déjà plusieurs jours de publications en file."""
        if not self.shipper or self.cfg.shipper.max_backlog_days <= 0:
            return False
        self._refresh_status()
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
                answer = self.shipper.send(path, row["meta"]) or {}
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
            if answer.get("duplicate_of"):  # (un simple renvoi du même clip_key n'est pas un doublon)
                log.info("clip %s refusé par le VPS : quasi-doublon du clip %s", path.name, answer.get("duplicate_of"))
                self.db.mark_shipped(row["id"], error=f"quasi-doublon du clip {answer.get('duplicate_of')} du VPS")
            else:
                self.db.mark_shipped(row["id"])
                sent += 1
            if not self.cfg.ingest.keep_media:
                path.unlink(missing_ok=True)
        for row in self.db.unshipped_variants():
            path = Path(row["path"])
            if not path.exists():
                self.db.mark_variant_shipped(row["id"], error="fichier introuvable")
                continue
            try:
                self.shipper.send_variant(path, json.loads(row["clip_meta"]).get("clip_key"),
                                          json.loads(row["accounts"]), json.loads(row["meta"]))
            except httpx.HTTPStatusError as exc:
                code = exc.response.status_code
                if 400 <= code < 500 and code not in (401, 403, 408, 409, 429):
                    self.db.mark_variant_shipped(row["id"], error=f"refusée par le VPS ({code})")
                    continue
                break
            except Exception:
                log.exception("envoi de la variante %s impossible, nouvel essai au prochain tour", path.name)
                break
            self.db.mark_variant_shipped(row["id"])
            if not self.cfg.ingest.keep_media:
                path.unlink(missing_ok=True)
        return sent

    # ------------------------------------------------------------------ boucle

    def run_once(self) -> None:
        self.apply_central_config()
        try:
            self.maintenance()
        except Exception:
            log.exception("maintenance impossible ce tour-ci")
        self.ship_pending()
        for src in self.plan_sources():
            if self._stop.is_set():
                return
            label = source_label(src)
            try:
                self._set_activity("scan", source=label)
                if isinstance(src, Channel):
                    self.poll_channel(src)
                elif isinstance(src, LocalSource):
                    self.poll_local(src)
                elif isinstance(src, SearchSource):
                    self.poll_search(src)
            except Exception as exc:
                self.last_error = f"scan de {label} : {exc}"
                log.exception("échec du scan de %s", label)
                self.note_ytdlp_error(exc)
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
                if self.restart_requested:
                    log.info("yt-dlp mis à jour : arrêt pour redémarrer sur la nouvelle version (systemd relance "
                             "le service ; à la main, relance `videocam run`)")
                    self.send_heartbeat()
                    break
                if self._stop.is_set():
                    break
                self._stop.wait(max(30.0, interval - (time.time() - started)))
        finally:
            for sig, handler in prev_handlers.items():
                signal.signal(sig, handler)
