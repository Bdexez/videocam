"""Service publisher à faire tourner sur le VPS (derrière un reverse proxy HTTPS).

- POST /api/clips            réception d'un clip depuis le PC (jeton Bearer)
- GET  /api/jobs             état de la file (jeton Bearer)
- GET  /media/<fichier>      fichiers servis publiquement (Instagram les télécharge depuis là)
- GET  /oauth/<plateforme>/start?key=<jeton> puis /callback : connexion TikTok / Instagram
- Un thread publie les jobs arrivés à échéance, avec nouvelles tentatives exponentielles.

Lancement : VIDEOCAM_PUBLISHER_CONFIG=publisher.yaml uvicorn videocam.publisher.server:app --port 8080
"""

from __future__ import annotations

import hmac
import json
import logging
import os
import secrets
import threading
import time
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from ..config import PublisherConfig, load_publisher_config, require_env
from . import platforms
from .platforms import PermanentError
from .scheduling import next_slot, social_caption, youtube_texts
from .store import Store

log = logging.getLogger("videocam.publisher")
PLATFORMS = ("youtube", "tiktok", "instagram")


class Publisher:
    def __init__(self, cfg: PublisherConfig):
        self.cfg = cfg
        self.media_dir = cfg.data_dir / "media"
        self.media_dir.mkdir(parents=True, exist_ok=True)
        self.store = Store(cfg.data_dir / "publisher.db")
        self.store.reset_running()
        self._stop = threading.Event()
        self._schedule_lock = threading.Lock()

    def platform_cfg(self, platform: str):
        return getattr(self.cfg, platform)

    # ------------------------------------------------------------------ réception
    def enqueue(self, file_name: str, meta: dict) -> list[dict]:
        clip_id = self.store.add_clip(file_name, meta)
        jobs = []
        with self._schedule_lock:
            for platform in meta.get("platforms") or PLATFORMS:
                pcfg = self.platform_cfg(platform)
                if not pcfg.enabled:
                    continue
                when = next_slot(pcfg, self.store.scheduled_times(platform), self.cfg.timezone)
                job_id = self.store.add_job(clip_id, platform, when)
                jobs.append({"job_id": job_id, "platform": platform, "scheduled_at": when})
        log.info("clip %d reçu (%s), %d publications planifiées", clip_id, meta.get("title"), len(jobs))
        return jobs

    # ------------------------------------------------------------------ publication
    def publish(self, job) -> dict:
        meta = json.loads(job["meta"])
        path = self.media_dir / job["file"]
        credit = self.cfg.credit_source
        platform = job["platform"]
        if platform == "youtube":
            title, description, tags = youtube_texts(meta, self.cfg.youtube.add_shorts_tag, credit)
            return platforms.publish_youtube(path, title, description, tags, self.cfg.youtube)
        if platform == "tiktok":
            return platforms.publish_tiktok(path, social_caption(meta, credit), self.cfg.tiktok, self.store)
        if platform == "instagram":
            url = f"{self.cfg.public_base_url.rstrip('/')}/media/{job['file']}"
            return platforms.publish_instagram(url, social_caption(meta, credit), self.cfg.instagram, self.store)
        raise PermanentError(f"plateforme inconnue : {platform}")

    def run_due(self) -> None:
        for job in self.store.due_jobs(time.time()):
            self.store.set_job(job["id"], "running")
            attempts = job["attempts"] + 1
            try:
                result = self.publish(job)
                self.store.set_job(job["id"], "done", result=result, attempts=attempts)
                log.info("publié sur %s : %s", job["platform"], result.get("url") or result.get("id"))
            except PermanentError as exc:
                self.store.set_job(job["id"], "failed", error=str(exc), attempts=attempts)
                log.error("job %d abandonné : %s", job["id"], exc)
            except Exception as exc:
                if attempts >= self.cfg.max_attempts:
                    self.store.set_job(job["id"], "failed", error=str(exc), attempts=attempts)
                    log.error("job %d abandonné après %d essais : %s", job["id"], attempts, exc)
                else:
                    retry = time.time() + 300 * 2 ** (attempts - 1)
                    self.store.set_job(job["id"], "queued", error=str(exc), attempts=attempts, next_try_at=retry)
                    log.warning("job %d en échec (%s), nouvel essai à %s", job["id"], exc, time.ctime(retry))

    def purge_media(self) -> None:
        for clip in self.store.purgeable_clips(time.time() - 86400):
            (self.media_dir / clip["file"]).unlink(missing_ok=True)
            self.store.mark_purged(clip["id"])

    def loop(self) -> None:
        while not self._stop.is_set():
            try:
                self.run_due()
                self.purge_media()
            except Exception:
                log.exception("erreur dans la boucle de publication")
            self._stop.wait(self.cfg.poll_seconds)

    def stop(self) -> None:
        self._stop.set()


# ======================================================================== application FastAPI

publisher: Publisher | None = None


def get_publisher() -> Publisher:
    assert publisher is not None
    return publisher


def check_token(authorization: str = Header(default="")) -> None:
    expected = require_env("VIDEOCAM_TOKEN")
    if not hmac.compare_digest(authorization.removeprefix("Bearer ").strip(), expected):
        raise HTTPException(status_code=401, detail="jeton invalide")


@asynccontextmanager
async def lifespan(_: FastAPI):
    global publisher
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = load_publisher_config(os.environ.get("VIDEOCAM_PUBLISHER_CONFIG", "publisher.yaml"))
    publisher = Publisher(cfg)
    app.mount("/media", StaticFiles(directory=publisher.media_dir), name="media")
    worker = threading.Thread(target=publisher.loop, name="publisher", daemon=True)
    worker.start()
    yield
    publisher.stop()


app = FastAPI(title="videocam publisher", lifespan=lifespan)


@app.get("/health")
def health() -> dict:
    return {"ok": True}


@app.post("/api/clips", dependencies=[Depends(check_token)])
async def receive_clip(file: UploadFile = File(...), meta: str = Form(...),
                       pub: Publisher = Depends(get_publisher)) -> dict:
    data = json.loads(meta)
    if not data.get("title"):
        raise HTTPException(400, "meta.title manquant")
    name = f"{secrets.token_urlsafe(16)}.mp4"  # nom non devinable : le dossier est public
    dest = pub.media_dir / name
    with dest.open("wb") as f:
        while chunk := await file.read(1 << 20):
            f.write(chunk)
    return {"file": name, "jobs": pub.enqueue(name, data)}


@app.get("/api/jobs", dependencies=[Depends(check_token)])
def jobs(pub: Publisher = Depends(get_publisher)) -> list[dict]:
    return pub.store.list_jobs()


def _redirect_uri(pub: Publisher, platform: str) -> str:
    return f"{pub.cfg.public_base_url.rstrip('/')}/oauth/{platform}/callback"


@app.get("/oauth/{platform}/start")
def oauth_start(platform: str, key: str, pub: Publisher = Depends(get_publisher)):
    if not hmac.compare_digest(key, require_env("VIDEOCAM_TOKEN")):
        raise HTTPException(401, "clé invalide")
    state = secrets.token_urlsafe(24)
    pub.store.save_state(state, platform)
    if platform == "tiktok":
        return RedirectResponse(platforms.tiktok_authorize_url(_redirect_uri(pub, platform), state))
    if platform == "instagram":
        return RedirectResponse(platforms.instagram_authorize_url(_redirect_uri(pub, platform), state))
    raise HTTPException(404, "plateforme inconnue (YouTube se connecte avec `videocam auth youtube`)")


@app.get("/oauth/{platform}/callback", response_class=HTMLResponse)
def oauth_callback(platform: str, code: str = "", state: str = "", error: str = "",
                   pub: Publisher = Depends(get_publisher)):
    if error or not code:
        raise HTTPException(400, f"autorisation refusée : {error or 'pas de code'}")
    if pub.store.pop_state(state) != platform:
        raise HTTPException(400, "state OAuth invalide ou expiré")
    if platform == "tiktok":
        token = platforms.tiktok_exchange_code(code, _redirect_uri(pub, platform))
    elif platform == "instagram":
        token = platforms.instagram_exchange_code(code, _redirect_uri(pub, platform), pub.cfg.instagram.api_version)
    else:
        raise HTTPException(404, "plateforme inconnue")
    pub.store.save_token(platform, token)
    return f"<h1>{platform} connecté ✅</h1><p>Tu peux fermer cet onglet.</p>"
