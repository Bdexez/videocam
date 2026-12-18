"""Service publisher à faire tourner sur le VPS (derrière un reverse proxy HTTPS).

- POST /api/clips                    réception d'un clip depuis le PC (jeton Bearer, idempotent)
- GET  /api/status                   état des comptes, files, prochains créneaux, retard de la file
- GET  /api/jobs                     historique et file (filtres ?status= &account=)
- POST /api/jobs/{id}/retry|cancel   gestion manuelle d'un job
- POST /api/accounts/{nom}/resume    lève la pause d'un compte
- POST /api/accounts/{nom}/smoke-upload  upload de test en privé (videocam smoke upload)
- GET|POST /api/accounts · PATCH|DELETE /api/accounts/{nom}   comptes gérés en base (ajout depuis le dashboard)
- GET  /api/check                    vérifie chaque compte auprès de sa plateforme, sans rien publier
- GET  /login · POST /login|logout   cookie de session (HttpOnly, Secure, SameSite=Lax), 5 échecs/min par IP
- GET  /dashboard                    tableau de bord HTML (protégé par cookie de session ou Bearer)
- GET  /media/<fichier>?exp=&sig=    fichiers servis via URL signée temporaire (Instagram) ou session
- GET  /oauth/<compte>/start puis /oauth/<plateforme>/callback : connexion d'un compte

Un thread planificateur regarde chaque compte toutes les `poll_seconds` : quand un créneau est dû, il
publie le meilleur clip en attente dans le thread propre au compte (les comptes ne se bloquent pas).

Lancement : VIDEOCAM_PUBLISHER_CONFIG=publisher.yaml uvicorn videocam.publisher.server:app --port 8080
"""

from __future__ import annotations

import hashlib
import hmac
import html
import json
import logging
import math
import os
import re
import secrets
import threading
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import wait as wait_futures
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from urllib.parse import quote
from zoneinfo import ZoneInfo

from fastapi import Body, Depends, FastAPI, File, Form, Header, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from ..config import AccountConfig, PublisherConfig, WorkerConfig, load_publisher_config, merge_central_config
from ..phash import is_near_duplicate
from ..smoke import SMOKE_DESCRIPTION, SMOKE_TITLE
from . import platforms
from .learning import learned_slots
from .notify import Notifier
from .platforms import AccountError, PermanentError
from .scheduling import (
    account_texts,
    due_slot,
    next_slot_time,
    niche_matches,
    priority,
    publications_per_day,
    stock_forecast,
)
from .store import Store

log = logging.getLogger("videocam.publisher")

SESSION_COOKIE = "videocam_session"
ACCOUNT_NAME = re.compile(r"[a-z0-9][a-z0-9_-]{1,39}")
# Trois secrets distincts ; chacun retombe sur VIDEOCAM_TOKEN s'il n'est pas défini (anciennes installations).
API_TOKEN_ENV = "VIDEOCAM_API_TOKEN"                    # jeton Bearer du PC (POST /api/clips, /api/status...)
DASHBOARD_PASSWORD_ENV = "VIDEOCAM_DASHBOARD_PASSWORD"  # mot de passe du formulaire /login
SIGNING_KEY_ENV = "VIDEOCAM_SIGNING_KEY"                # clé HMAC des cookies de session et des URLs /media
LEGACY_TOKEN_ENV = "VIDEOCAM_TOKEN"
WORKER_TOKEN_PREFIX = "vcw_"                            # jetons des PC appairés (`videocam pair`)
PAIRING_ALPHABET = "ABCDEFGHJKMNPQRSTUVWXYZ23456789"   # sans 0/O, 1/I/L : se recopie sans erreur
PAIRING_TTL_S = 15 * 60
WORKER_CONFIG_KEY = "worker_config"


def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _pairing_key(code: str) -> str:
    return _token_hash("pair:" + re.sub(r"[^A-Z0-9]", "", code.upper()))


def _secret(name: str) -> str:
    value = os.environ.get(name) or os.environ.get(LEGACY_TOKEN_ENV)
    if not value:
        raise RuntimeError(f"Variable d'environnement manquante : {name} (ou {LEGACY_TOKEN_ENV})")
    return value


def _hmac_hex(message: str) -> str:
    secret = _secret(SIGNING_KEY_ENV).encode("utf-8")
    return hmac.new(secret, message.encode("utf-8"), hashlib.sha256).hexdigest()


class LoginLimiter:
    """Échecs de connexion par adresse IP sur une fenêtre glissante (en mémoire)."""

    def __init__(self, limit: int = 5, window_s: float = 60.0, clock=time.monotonic):
        self.limit, self.window_s, self.clock = limit, window_s, clock
        self._failures: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def retry_after(self, ip: str) -> float:
        """0 si l'IP peut essayer, sinon le nombre de secondes à attendre."""
        now = self.clock()
        with self._lock:
            q = self._failures.get(ip)
            if not q:
                return 0.0
            while q and now - q[0] >= self.window_s:
                q.popleft()
            if not q:
                self._failures.pop(ip, None)
                return 0.0
            return self.window_s - (now - q[0]) if len(q) >= self.limit else 0.0

    def record_failure(self, ip: str) -> None:
        with self._lock:
            self._failures.setdefault(ip, deque()).append(self.clock())


def _sign_session(exp: int) -> str:
    return f"{exp}.{_hmac_hex(f'session:{exp}')}"


def _valid_session(cookie: str | None, now: float | None = None) -> bool:
    if not cookie or "." not in cookie:
        return False
    exp_s, sig = cookie.split(".", 1)
    try:
        exp = int(exp_s)
    except ValueError:
        return False
    if exp <= int(now if now is not None else time.time()):
        return False
    return hmac.compare_digest(sig, _hmac_hex(f"session:{exp}"))


def _media_signature(file_name: str, exp: int) -> str:
    return _hmac_hex(f"media:{file_name}:{exp}")


def _valid_media_sig(file_name: str, exp: int | None, sig: str | None, now: float | None = None) -> bool:
    if exp is None or not sig:
        return False
    if exp < int(now if now is not None else time.time()):
        return False
    return hmac.compare_digest(sig, _media_signature(file_name, exp))


def is_valid_mp4_header(header: bytes) -> bool:
    """Vérification basique d'un fichier MP4/MOV (boîte ISO BMFF 'ftyp' à l'offset 4)."""
    return len(header) >= 12 and header[4:8] == b"ftyp"


def _safe_next(target: str) -> str:
    if target and target.startswith("/") and not target.startswith("//"):
        return target
    return "/dashboard"


class Publisher:
    def __init__(self, cfg: PublisherConfig):
        self.cfg = cfg
        self.media_dir = cfg.data_dir / "media"
        self.media_dir.mkdir(parents=True, exist_ok=True)
        enc_key = os.environ.get(cfg.tokens_key_env) or None
        self.store = Store(cfg.data_dir / "publisher.db", encryption_key=enc_key)
        self.store.reset_running()
        self._stop = threading.Event()
        self._enqueue_lock = threading.Lock()
        self._accounts_lock = threading.RLock()
        self._executors: dict[str, ThreadPoolExecutor] = {}
        self._inflight: dict[str, Future] = {}
        self._learned: dict[tuple, list[str] | None] = {}
        self.import_yaml_accounts(cfg.accounts)
        self.reload_accounts()
        self.clock = time.time  # remplaçable dans les tests
        self.notifier = Notifier(cfg.notifications, clock=lambda: self.clock())
        self.login_limiter = LoginLimiter(cfg.login_attempts_per_minute)
        self._last_summary_day: str | None = None

    # ------------------------------------------------------------------ comptes (base SQLite)
    def import_yaml_accounts(self, accounts: list[AccountConfig]) -> int:
        """Importe les comptes de publisher.yaml dans la base (premier démarrage, ou compte ajouté au YAML).
        Tant qu'un compte n'a pas été modifié depuis le dashboard, le YAML reste sa source et ses changements
        sont repris au démarrage ; après une modification au dashboard, la base l'emporte. Un compte
        supprimé depuis le dashboard n'est pas réimporté."""
        n = 0
        for a in accounts:
            row = self.store.account_row(a.name)
            settings = a.model_dump(mode="json")
            if row is None or (row["source"] == "yaml" and not row["deleted"] and row["settings"] != settings):
                self.store.save_account(a.name, a.platform, settings, source="yaml")
                n += 1
        if n:
            log.info("%d compte(s) repris de publisher.yaml dans la base", n)
        in_yaml = {a.name for a in accounts}
        for row in self.store.account_rows():
            if row["source"] == "yaml" and row["name"] not in in_yaml:
                log.warning("%s n'est plus dans publisher.yaml mais reste en base : supprime-le depuis le "
                            "tableau de bord si c'est voulu", row["name"])
        return n

    def reload_accounts(self) -> None:
        """Recharge les comptes depuis la base, à chaud : la boucle voit la nouvelle liste au tour suivant,
        les executors des comptes retirés s'arrêtent une fois leur publication en cours terminée."""
        accounts = [AccountConfig.model_validate(r["settings"]) for r in self.store.account_rows()]
        with self._accounts_lock:
            self.cfg.accounts = accounts
            active = {a.name for a in accounts if a.enabled}
            for name in list(self._executors):
                if name not in active:
                    self._retire(name)

    def _executor(self, name: str) -> ThreadPoolExecutor:
        with self._accounts_lock:
            ex = self._executors.get(name)
            if ex is None:
                ex = self._executors[name] = ThreadPoolExecutor(1, thread_name_prefix=f"pub-{name}")
            return ex

    def _retire(self, name: str) -> None:
        """Arrête l'executor d'un compte désactivé ou supprimé, sans interrompre l'upload en cours."""
        ex = self._executors.pop(name, None)
        if ex is None:
            return
        fut = self._inflight.get(name)
        if fut is not None and not fut.done():
            log.info("%s désactivé : la publication en cours se termine d'abord", name)
            def _shutdown(_f: Future, ex: ThreadPoolExecutor = ex) -> None:
                ex.shutdown(wait=False)

            fut.add_done_callback(_shutdown)
        else:
            ex.shutdown(wait=False)

    def account_defaults(self, platform: str) -> dict:
        """Réglages préremplis d'un nouveau compte (étape 3 de l'ajout depuis le dashboard)."""
        per_day = {"youtube": 4, "tiktok": 5, "instagram": 4}.get(platform, 3)
        return {"timezone": self.cfg.timezone, "max_per_day": per_day, "slots": [], "window": ["09:00", "23:00"],
                "languages": None, "niche": "", "ramp_up_days": 14, "trial_posts": 3, "learn_slots": True}

    def create_account(self, name: str, platform: str) -> AccountConfig:
        if not ACCOUNT_NAME.fullmatch(name):
            raise HTTPException(400, "nom de compte : 2 à 40 caractères, lettres minuscules, chiffres, - ou _")
        row = self.store.account_row(name)
        if row is not None and not row["deleted"]:
            raise HTTPException(409, f"le compte {name} existe déjà")
        try:
            account = AccountConfig.model_validate({"name": name, "platform": platform, "enabled": False,
                                                    **self.account_defaults(platform)})
        except ValueError as exc:
            raise HTTPException(400, f"compte invalide : {exc}") from exc
        self.store.save_account(name, platform, account.model_dump(mode="json"), configured=False)
        self.reload_accounts()
        log.info("compte %s (%s) ajouté depuis le dashboard, en attente de connexion", name, platform)
        return account

    def update_account(self, name: str, changes: dict) -> AccountConfig:
        row = self.store.account_row(name)
        if row is None or row["deleted"]:
            raise HTTPException(404, "compte inconnu")
        changes = {k: v for k, v in changes.items() if k not in ("name", "platform")}
        try:
            account = AccountConfig.model_validate(row["settings"] | changes)
        except ValueError as exc:
            raise HTTPException(400, f"réglages invalides : {exc}") from exc
        self.store.save_account(name, row["platform"], account.model_dump(mode="json"), source="dashboard",
                                configured=True)
        self.reload_accounts()
        if account.enabled:
            self.redistribute(only=name)  # stock prêt avant le premier créneau
        return account

    def delete_account(self, name: str) -> int:
        row = self.store.account_row(name)
        if row is None or row["deleted"]:
            raise HTTPException(404, "compte inconnu")
        cancelled = self.store.mark_account_deleted(name)
        self.reload_accounts()
        log.info("compte %s supprimé (%d job(s) annulé(s))", name, cancelled)
        return cancelled

    def refresh_profile(self, account: AccountConfig) -> dict | None:
        try:
            profile = platforms.fetch_profile(account, self.store)
        except platforms.NotProfessionalError:
            raise
        except Exception as exc:
            log.info("profil de %s illisible : %s", account.name, exc)
            return None
        self.store.set_account_profile(account.name, profile)
        return profile

    # ------------------------------------------------------------------ PC de rendu (worker)
    def pairing_code(self) -> dict:
        raw = "".join(secrets.choice(PAIRING_ALPHABET) for _ in range(8))
        code = f"{raw[:4]}-{raw[4:]}"
        expires = self.clock() + PAIRING_TTL_S
        self.store.add_pairing_code(_pairing_key(code), expires)
        return {"code": code, "expires_at": expires,
                "command": f"videocam pair {self.cfg.public_base_url.rstrip('/')} {code}"}

    def pair(self, code: str, name: str) -> dict:
        if not self.store.consume_pairing_code(_pairing_key(code), self.clock()):
            raise HTTPException(401, "code d'appairage invalide, déjà utilisé ou expiré : génère-en un nouveau "
                                     "sur le tableau de bord")
        token = WORKER_TOKEN_PREFIX + secrets.token_urlsafe(32)
        worker_id = secrets.token_hex(4)
        clean = re.sub(r"[^\w.\- ]", "", name)[:60].strip() or "pc"
        self.store.add_worker(worker_id, clean, _token_hash(token))
        log.info("PC %s appairé (id %s)", clean, worker_id)
        return {"worker_id": worker_id, "name": clean, "token": token}

    def legacy_worker(self, name: str) -> dict:
        """PC qui s'authentifie encore avec le jeton d'API partagé : suivi sous un identifiant dérivé du nom."""
        clean = re.sub(r"[^\w.\- ]", "", name)[:60].strip() or "pc"
        worker_id = "legacy-" + re.sub(r"[^a-z0-9]+", "-", clean.lower()).strip("-")[:40]
        found = self.store.worker(worker_id)
        if found is None:
            self.store.add_worker(worker_id, clean, "legacy:" + worker_id)
            found = self.store.worker(worker_id)
        assert found is not None
        return found

    def worker_config(self) -> dict:
        row = self.store.get_setting(WORKER_CONFIG_KEY)
        text = row["value"] if row else ""
        return {"yaml": text, "version": hashlib.sha256(text.encode()).hexdigest()[:12] if text else None,
                "updated_at": row["updated_at"] if row else None}

    def set_worker_config(self, text: str, *, seed: bool = False) -> dict:
        """Enregistre la config centrale du PC après l'avoir validée (mêmes règles que config.yaml)."""
        import yaml

        if seed and self.store.get_setting(WORKER_CONFIG_KEY):
            return {"seeded": False, **self.worker_config()}
        try:
            data = yaml.safe_load(text) or {}
            if not isinstance(data, dict):
                raise ValueError("un dictionnaire YAML est attendu")
            WorkerConfig.model_validate(merge_central_config({}, data))
        except Exception as exc:
            raise HTTPException(400, f"config refusée : {exc}") from exc
        self.store.set_setting(WORKER_CONFIG_KEY, text.strip() + "\n")
        return {"seeded": seed, **self.worker_config()}

    def workers_status(self, now: float | None = None) -> list[dict]:
        now = now or self.clock()
        limit = self.cfg.notifications.worker_offline_minutes * 60
        return [w | {"online": bool(w["last_seen"]) and now - w["last_seen"] <= limit} for w in self.store.workers()]

    def check_workers(self, now: float | None = None) -> list[str]:
        """Alerte une fois par absence quand un PC appairé ne donne plus signe de vie."""
        now = now or self.clock()
        offline = [w for w in self.workers_status(now) if w["last_seen"] and not w["online"]]
        if self.cfg.notifications.notify_on_worker_offline:
            for w in offline:
                hours = (now - w["last_seen"]) / 3600
                self.notifier.send(
                    "worker_offline", f"PC {w['name']} silencieux",
                    f"Aucun signe de vie depuis {hours:.1f} h : plus de nouveaux clips tant qu'il est arrêté "
                    "(veille, coupure, plantage ?).",
                    key=f"offline:{w['id']}:{int(w['last_seen'])}",
                    details={"worker": w["name"], "last_seen": w["last_seen"]})
        return [w["id"] for w in offline]

    def check_token_expiry(self, now: float | None = None) -> list[str]:
        """Jetons qui expirent bientôt : Instagram est renouvelé d'abord (jeton longue durée) ; TikTok ne se
        renouvelle plus au-delà de son refresh token. Alerte une fois par jour sous `token_expiry_alert_days`."""
        now = now or self.clock()
        limit = now + self.cfg.token_expiry_alert_days * 86400
        expiring = []
        for account in self.cfg.accounts:
            tok = self.store.get_token(account.name)
            if not account.enabled or not tok:
                continue
            if account.platform == "instagram" and float(tok.get("expires_at") or 0) < now + 10 * 86400:
                try:
                    platforms._instagram_token(account, self.store)  # renouvelle le jeton longue durée
                    tok = self.store.get_token(account.name) or tok
                except Exception as exc:
                    log.warning("renouvellement du jeton Instagram de %s impossible : %s", account.name, exc)
            field = {"instagram": "expires_at", "tiktok": "refresh_expires_at"}.get(account.platform)
            expires = float(tok.get(field) or 0) if field else 0.0
            if not expires or expires > limit:
                continue
            expiring.append(account.name)
            days = max(0.0, (expires - now) / 86400)
            day = datetime.fromtimestamp(now, ZoneInfo(self.cfg.timezone)).strftime("%Y-%m-%d")
            self.notifier.send("token_expiring", f"Connexion de {account.name} à renouveler",
                               f"L'autorisation {account.platform} expire dans {days:.0f} jour(s) : clique sur "
                               f"« Reconnecter » dans les réglages du compte sur le tableau de bord.",
                               key=f"expiry:{account.name}:{day}", details={"account": account.name, "expires_at": expires})
        return expiring

    def backup(self, now: float | None = None) -> Path | None:
        """Sauvegarde chiffrée de la base, une fois par jour."""
        from .backup import backup_database

        cfg = self.cfg.backup
        now = now or time.time()
        last = self.store.get_setting("last_backup")
        if not cfg.enabled or (last and now - float(last["value"]) < 86400):
            return None
        secret = os.environ.get(cfg.key_env) or os.environ.get(SIGNING_KEY_ENV) or os.environ.get(LEGACY_TOKEN_ENV)
        if not secret:
            log.warning("sauvegarde ignorée : ni %s ni %s dans l'environnement", cfg.key_env, SIGNING_KEY_ENV)
            return None
        path = backup_database(self.store.conn, cfg.dir or self.cfg.data_dir / "backups", secret, cfg.keep, now)
        self.store.set_setting("last_backup", str(now))
        return path

    def check_disk(self) -> float:
        import shutil

        free = shutil.disk_usage(self.cfg.data_dir).free / 1024 ** 3
        if free < self.cfg.min_free_gb:
            self.notifier.send("vps_disk", "Disque du VPS presque plein",
                               f"Plus que {free:.1f} Go libres : baisse library.max_gb ou agrandis le disque.",
                               key="vps_disk")
        return free

    def relay_worker_alerts(self, worker: dict, state: dict) -> int:
        """Alertes remontées par le PC (blocage YouTube, budget LLM, disque, mise à jour de yt-dlp)."""
        n = 0
        for alert in state.get("alerts") or []:
            kind, message = str(alert.get("kind") or "alerte"), str(alert.get("message") or "")
            since = int(float(alert.get("since") or 0))
            if self.notifier.send("worker_alert", f"PC {worker['name']} : {kind}", message,
                                  key=f"walert:{worker['id']}:{kind}:{since}", details={"worker": worker["name"], **alert}):
                n += 1
        return n

    def check_low_stock(self, now: float | None = None) -> list[str]:
        """Alerte (une fois par jour et par compte) quand un compte sera à sec sous `low_stock_days`."""
        now = now or self.clock()
        st = self.status()
        online = any(w["online"] for w in st["workers"])
        low = []
        for a in st["accounts"]:
            fc = a["forecast"]
            if not (a["enabled"] and a["connected"]) or fc["days_left"] is None or fc["dry_at"] is None:
                continue
            if fc["days_left"] >= self.cfg.notifications.low_stock_days:
                continue
            low.append(a["name"])
            if self.cfg.notifications.notify_on_low_stock:
                day = datetime.fromtimestamp(now, ZoneInfo(self.cfg.timezone)).strftime("%Y-%m-%d")
                when = datetime.fromtimestamp(fc["dry_at"], ZoneInfo(self.cfg.timezone))
                self.notifier.send(
                    "low_stock", f"Stock bas sur {a['name']}",
                    f"{fc['stock']} clip(s) en file, à sec vers le {when:%d/%m %H:%M} ({fc['per_day']}/jour publiés, "
                    f"{fc['inflow_per_day']}/jour reçus). PC de rendu : {'en ligne' if online else 'hors ligne'}.",
                    key=f"lowstock:{a['name']}:{day}",
                    details={"account": a["name"], "forecast": fc, "worker_online": online})
        return low

    def zone(self, account: AccountConfig) -> ZoneInfo:
        return ZoneInfo(account.timezone or self.cfg.timezone)

    # ------------------------------------------------------------------ réception
    def resolve_targets(self, meta: dict) -> list[AccountConfig]:
        """Comptes qui recevront le clip : noms de comptes ou de plateformes demandés par le PC
        (vide = tous), filtrés par langue, puis un seul compte par plateforme si demandé."""
        accounts = [a for a in self.cfg.accounts if a.enabled and self.accepts(a, meta)]
        if not self.cfg.one_account_per_platform:
            return accounts
        sizes = self.store.queue_sizes()
        chosen: dict[str, AccountConfig] = {}
        for a in accounts:
            best = chosen.get(a.platform)
            load = sizes.get(a.name, 0) / max(a.max_per_day, 1)
            if best is None or load < sizes.get(best.name, 0) / max(best.max_per_day, 1):
                chosen[a.platform] = a
        return list(chosen.values())

    @staticmethod
    def accepts(account: AccountConfig, meta: dict) -> bool:
        """Le clip peut-il aller sur ce compte : cible demandée par le PC (comptes ou plateformes, vide = tous),
        langue, niche."""
        wanted = meta.get("accounts") or meta.get("platforms") or []
        if wanted and account.name not in wanted and account.platform not in wanted:
            return False
        lang = (meta.get("language") or "").lower()
        if (account.languages and lang and lang not in {x.lower() for x in account.languages}
                and not account.subtitles_lang):  # sous-titres traduits : toutes les langues sont acceptées
            return False
        return niche_matches(account.niche, meta.get("niche"))

    def needs_translation(self, account: AccountConfig, meta: dict) -> bool:
        target = (account.subtitles_lang or "").split("-")[0].lower()
        return bool(target) and (meta.get("language") or "").split("-")[0].lower() != target

    def publishable(self, account: AccountConfig, row, meta: dict) -> bool:
        """Un clip en file peut-il partir maintenant : variante traduite reçue si le compte en demande une,
        et, pour une partie 2 ou 3, la partie précédente déjà publiée sur ce compte."""
        if self.needs_translation(account, meta) and self.store.variant_for(row["clip_id"], account.name) is None:
            return False
        sr = meta.get("series") or {}
        part = int(sr.get("part") or 0)
        if part > 1:
            return self.store.series_job_status(account.name, str(sr.get("id")), part - 1) == "done"
        return True

    def redistribute(self, now: float | None = None, only: str | None = None) -> dict[str, int]:
        """Crée des jobs pour les clips de la bibliothèque éligibles, jusqu'à `library.stock_days` jours de
        publication d'avance par compte : un nouveau compte a un clip prêt à son premier créneau, une file qui
        se vide se remplit. Respecte langue, niche, âge, cible demandée, un seul compte par plateforme, et
        ne repropose jamais un clip à un compte qui l'a déjà eu."""
        if not self.cfg.library.redistribute:
            return {}
        now = now or self.clock()
        platform_of = {r["name"]: r["platform"] for r in self.store.account_rows(include_deleted=True)}
        platform_of.update({a.name: a.platform for a in self.cfg.accounts})
        half_life = self.cfg.freshness_half_life_hours
        created: dict[str, int] = {}
        with self._enqueue_lock:
            stock = self.store.stock_sizes()
            for account in self.cfg.accounts:
                if not account.enabled or (only and account.name != only):
                    continue
                missing = math.ceil(self.cfg.library.stock_days * account.max_per_day) - stock.get(account.name, 0)
                if missing <= 0:
                    continue
                since = now - min(account.max_age_days, self.cfg.library.retention_days) * 86400
                eligible = []
                for clip in self.store.redistribution_candidates(account.name, since):
                    if not self.accepts(account, clip["meta"]):
                        continue
                    if int((clip["meta"].get("series") or {}).get("part") or 0) > 1:
                        continue  # une suite de série vient avec sa partie 1
                    if self.needs_translation(account, clip["meta"]) and \
                            self.store.variant_for(clip["id"], account.name) is None:
                        continue  # pas de version traduite pour ce compte
                    if self.cfg.one_account_per_platform and any(
                            platform_of.get(other) == account.platform for other in clip["claimed"]):
                        continue
                    if not (self.media_dir / clip["file"]).exists():
                        continue
                    eligible.append(clip)
                eligible.sort(key=lambda c: (priority(c["score"], (now - c["created_at"]) / 3600, half_life),
                                             c["id"]), reverse=True)
                initial = "pending_review" if self.requires_approval(account) else "queued"
                n = 0
                for clip in eligible[:missing]:
                    self.store.add_job(clip["id"], account.name, status=initial)
                    n += 1
                    sr = clip["meta"].get("series") or {}
                    for nxt in self.store.series_clips(str(sr.get("id"))) if sr else []:
                        if nxt["part"] > 1 and (self.media_dir / nxt["file"]).exists():
                            self.store.add_job(nxt["id"], account.name, status=initial)
                            n += 1
                if n:
                    created[account.name] = n
                    log.info("bibliothèque : %d clip(s) proposé(s) à %s", created[account.name], account.name)
        return created

    def library_usage(self) -> dict:
        clips = self.store.library_clips()
        size = sum(self._clip_size(c) for c in clips)
        return {"clips": len(clips), "bytes": size, "max_bytes": int(self.cfg.library.max_gb * 1024 ** 3),
                "retention_days": self.cfg.library.retention_days}

    def _clip_size(self, clip: dict) -> int:
        return sum(self._file_size(n) for n in [clip["file"], *self.store.variant_files(clip["id"])])

    def _file_size(self, name: str) -> int:
        try:
            return (self.media_dir / name).stat().st_size
        except OSError:
            return 0

    def requires_approval(self, account: AccountConfig) -> bool:
        return self.cfg.require_approval if account.require_approval is None else account.require_approval

    def enqueue(self, file_name: str, meta: dict) -> dict:
        with self._enqueue_lock:
            if meta.get("clip_key"):
                existing = self.store.clip_by_key(meta["clip_key"])
                if existing:
                    (self.media_dir / file_name).unlink(missing_ok=True)
                    return {"file": existing["file"], "duplicate": True,
                            "jobs": self.store.jobs_for_clip(existing["id"])}
            dup = self.find_duplicate(meta)
            if dup is not None:
                (self.media_dir / file_name).unlink(missing_ok=True)
                log.info("clip « %s » refusé : quasi-doublon du clip %d (empreinte perceptuelle)", meta.get("title"), dup)
                return {"file": None, "duplicate": True, "duplicate_of": dup, "jobs": []}
            clip_id = self.store.add_clip(file_name, meta)
            targets = self.resolve_targets(meta)
            sr = meta.get("series") or {}
            if int(sr.get("part") or 0) > 1:  # suite d'une série : mêmes comptes que la partie 1
                first = set(self.store.series_accounts(str(sr.get("id")), 1))
                if first:
                    targets = [a for a in self.cfg.accounts if a.name in first and a.enabled]
            review = meta.get("review") or None
            for account in targets:
                initial = "pending_review" if review or self.requires_approval(account) else "queued"
                self.store.add_job(clip_id, account.name, status=initial)
            jobs = self.store.jobs_for_clip(clip_id)
        if any(j["status"] == "pending_review" for j in jobs):
            self.ask_approval(clip_id, meta)
        if review and jobs:
            self.notifier.send("review_needed", f"Clip à valider : {meta.get('title')}",
                               f"La modération demande une relecture ({', '.join(review.get('flags') or []) or '—'}) : "
                               f"{review.get('reason') or 'sujet sensible'}. À valider ou refuser sur le tableau de bord.",
                               key=f"review:{clip_id}", details={"clip_id": clip_id, **review})
        log.info("clip %d reçu (%s, score %s) -> %s", clip_id, meta.get("title"), meta.get("score"),
                 ", ".join(f"{j['account']}({j['status']})" for j in jobs) or "aucun compte")
        return {"file": file_name, "duplicate": False, "jobs": jobs}

    def find_duplicate(self, meta: dict) -> int | None:
        """Clip de la bibliothèque dont l'empreinte perceptuelle est trop proche (autre clip_key), ou None."""
        hashes = meta.get("phash") or []
        if not hashes or self.cfg.dedupe_distance <= 0:
            return None
        since = self.clock() - self.cfg.library.retention_days * 86400
        for clip_id, key, other in self.store.fingerprints(since):
            if key != meta.get("clip_key") and is_near_duplicate(hashes, other, self.cfg.dedupe_distance):
                return clip_id
        return None

    def effective_schedule(self, account: AccountConfig, now: float) -> AccountConfig:
        """Démarrage en douceur : plafond quotidien porté de 1 à max_per_day sur `ramp_up_days` jours."""
        if account.ramp_up_days <= 0 or account.max_per_day <= 1:
            return account
        first = self.store.first_published(account.name)
        days = (now - first) / 86400 if first else 0.0
        cap = max(1, min(account.max_per_day, math.ceil(account.max_per_day * (days + 1) / account.ramp_up_days)))
        return account if cap == account.max_per_day else account.model_copy(update={"max_per_day": cap})

    # ------------------------------------------------------------------ quota YouTube du projet
    def youtube_quota(self, now: float | None = None) -> dict:
        day = platforms.pacific_day(now or self.clock())
        q = self.cfg.youtube_quota
        return {"day": day, "uploads": self.store.usage(day, "youtube.uploads"), "uploads_limit": q.uploads_per_day,
                "units": self.store.usage(day, "youtube.units"), "units_limit": q.units_per_day}

    def youtube_quota_left(self, now: float | None = None) -> int:
        q = self.youtube_quota(now)
        return max(0, q["uploads_limit"] - q["uploads"])

    def note_youtube_quota_exhausted(self, now: float | None = None) -> None:
        """Quota épuisé côté Google : il vaut pour tout le projet, donc pour tous les comptes YouTube."""
        day = platforms.pacific_day(now or self.clock())
        self.store.set_usage(day, "youtube.uploads", self.cfg.youtube_quota.uploads_per_day)

    # ------------------------------------------------------------------ audits à demander (détectés)
    AUDIT_LINKS = {
        "tiktok": "https://developers.tiktok.com/doc/content-sharing-guidelines",
        "youtube": "https://support.google.com/youtube/contact/yt_api_form",
        "youtube_quota": "https://support.google.com/youtube/contact/yt_api_form",
        "instagram": "https://developers.facebook.com/docs/app-review",
    }
    AUDIT_TEXTS = {
        "tiktok": "Audit TikTok de la Content Posting API : sans lui, les publications restent privées (SELF_ONLY).",
        "youtube": "Audit YouTube API Services : les vidéos envoyées par l'API restent privées tant que le projet "
                   "n'est pas vérifié.",
        "youtube_quota": "Extension de quota YouTube : le plafond quotidien d'envois du projet est presque atteint.",
        "instagram": "Examen de l'app par Meta (accès avancé) : Instagram refuse la publication à l'app.",
    }

    def note_audit(self, key: str, required: bool, evidence: str) -> None:
        """Mémorise un audit détecté (ou levé) ; notifie la première fois qu'il est requis."""
        current = self.store.get_setting(f"audit:{key}")
        state = json.loads(current["value"]) if current else {}
        status = "required" if required else "ok"
        if state.get("status") == status:
            return
        self.store.set_setting(f"audit:{key}", json.dumps({"status": status, "evidence": evidence[:300],
                                                            "at": self.clock()}))
        if required:
            self.notifier.send("audit_required", "Démarche à faire : " + self.AUDIT_TEXTS[key].split(" :")[0],
                               f"{self.AUDIT_TEXTS[key]} Constaté : {evidence[:200]}. Lien : {self.AUDIT_LINKS[key]}",
                               key=f"audit:{key}")
            log.warning("audit requis (%s) : %s", key, evidence)

    def audits(self) -> list[dict]:
        out = []
        for key, text in self.AUDIT_TEXTS.items():
            row = self.store.get_setting(f"audit:{key}")
            if row:
                state = json.loads(row["value"])
                out.append({"key": key, "text": text, "link": self.AUDIT_LINKS[key], **state})
        return out

    def detect_audits(self, account: AccountConfig, result: dict | None = None, error: str | None = None) -> None:
        """Déduit les démarches nécessaires de ce que répondent les plateformes."""
        if account.platform == "tiktok":
            options = (result or {}).get("privacy_options")
            if error and "unaudited_client" in error:
                self.note_audit("tiktok", True, error)
            elif options:
                public = any(o != "SELF_ONLY" for o in options)
                self.note_audit("tiktok", not public, f"visibilités proposées par TikTok : {', '.join(options)}")
        elif account.platform == "youtube" and result:
            asked, got = result.get("requested_privacy"), result.get("privacy")
            if asked and got:
                self.note_audit("youtube", asked != "private" and got == "private",
                                f"demandé « {asked} », YouTube a mis « {got} »")
        elif account.platform == "instagram" and error:
            if "(#10)" in error or "(#200)" in error or "does not have permission" in error.lower():
                self.note_audit("instagram", True, error)
        if account.platform == "youtube":
            q = self.youtube_quota()
            if q["uploads"] >= 0.8 * q["uploads_limit"]:
                self.note_audit("youtube_quota", True, f"{q['uploads']}/{q['uploads_limit']} envois aujourd'hui")

    def learned_slots(self, account: AccountConfig, now: float | None = None) -> list[str] | None:
        """Créneaux appris du compte (recalculés une fois par jour), ou None tant que les données manquent."""
        if not account.learn_slots:
            return None
        now = now or self.clock()
        zone = self.zone(account)
        day = datetime.fromtimestamp(now, zone).date()
        key = (account.name, day.isoformat(), account.max_per_day)
        if key not in self._learned:
            samples = self.store.views_by_publication(account.name, now - 60 * 86400)
            self._learned[key] = learned_slots(samples, zone, account.max_per_day, account.window,
                                               max(2, account.min_gap_minutes // 60), day, account.name)
        return self._learned[key]

    def schedule_for(self, account: AccountConfig, now: float) -> AccountConfig:
        schedule = self.effective_schedule(account, now)
        slots = self.learned_slots(account, now)
        return schedule.model_copy(update={"slots": slots}) if slots else schedule

    # ------------------------------------------------------------------ Telegram
    def _tg_sig(self, action: str, clip_id: int) -> str:
        return _hmac_hex(f"tg:{action}:{clip_id}")[:16]

    def telegram_secret(self) -> str:
        return _hmac_hex("telegram-webhook")[:48]       # caractères permis : [A-Za-z0-9_-]

    def ask_approval(self, clip_id: int, meta: dict) -> bool:
        """Boutons « Publier » / « Refuser » sur Telegram pour un clip en attente de validation."""
        if not self.notifier.telegram_ready():
            return False
        clip = self.store.clip_by_id(clip_id)
        preview = self.sign_media_url(clip["file"], ttl_seconds=86400) if clip else None
        review = meta.get("review") or {}
        text = (f"À valider : {meta.get('title')}\nScore {meta.get('score')}"
                + (f" · modération : {review.get('reason')}" if review else ""))
        return self.notifier.send_approval(text, f"ok:{clip_id}:{self._tg_sig('ok', clip_id)}",
                                           f"no:{clip_id}:{self._tg_sig('no', clip_id)}", preview)

    def handle_telegram(self, update: dict) -> str | None:
        """Réponse à un bouton : vérifie la discussion et la signature, puis valide ou refuse le clip."""
        cq = update.get("callback_query") or {}
        chat = ((cq.get("message") or {}).get("chat") or {}).get("id")
        if not cq or str(chat) != str(self.notifier.cfg.telegram_chat_id):
            return None
        try:
            action, raw_id, sig = str(cq.get("data") or "").split(":")
            clip_id = int(raw_id)
        except ValueError:
            return None
        if action not in ("ok", "no") or not hmac.compare_digest(sig, self._tg_sig(action, clip_id)):
            return None
        jobs = self.store.pending_jobs_for_clip(clip_id)
        done = sum(1 for j in jobs if (self.store.approve(j) if action == "ok" else self.store.reject(j)))
        answer = (f"{'Validé' if action == 'ok' else 'Refusé'} ({done} compte(s))" if done
                  else "Déjà traité")
        self.notifier.telegram("answerCallbackQuery", {"callback_query_id": cq.get("id"), "text": answer})
        msg = cq.get("message") or {}
        if msg.get("message_id"):
            self.notifier.telegram("editMessageText", {"chat_id": chat, "message_id": msg["message_id"],
                                                       "text": f"{msg.get('text') or ''}\n→ {answer}"[:4000]})
        log.info("clip %d %s depuis Telegram (%d job(s))", clip_id, "validé" if action == "ok" else "refusé", done)
        return answer

    def register_telegram_webhook(self) -> bool:
        if not (self.notifier.telegram_ready() and self.cfg.public_base_url.startswith("https://")):
            return False
        res = self.notifier.telegram("setWebhook", {
            "url": f"{self.cfg.public_base_url.rstrip('/')}/telegram/webhook", "secret_token": self.telegram_secret(),
            "allowed_updates": ["callback_query"]})
        return bool(res and res.get("ok"))

    def in_trial(self, account: AccountConfig) -> bool:
        return account.trial_posts > 0 and self.store.published_count(account.name) < account.trial_posts

    def publish_now(self, job_id: int) -> dict:
        """Publie immédiatement un job (en file ou en attente de validation)."""
        job = self.store.job(job_id)
        if job is None:
            raise HTTPException(404, "job introuvable")
        account = self.cfg.account(job["account"])
        if account is None:
            raise HTTPException(404, "compte inconnu")
        fut = self._inflight.get(account.name)
        if fut is not None and not fut.done():
            raise HTTPException(409, f"une publication est déjà en cours sur {account.name}")
        if not self.store.claim_now(job_id, self.clock()):
            raise HTTPException(409, f"job {job_id} non publiable (statut actuel : {job['status']})")
        self._inflight[account.name] = self._executor(account.name).submit(self.run_job, account, job)
        return {"ok": True, "job_id": job_id, "account": account.name}

    # ------------------------------------------------------------------ publication
    def sign_media_url(self, file_name: str, ttl_seconds: int | None = None) -> str:
        ttl = self.cfg.media_url_ttl_seconds if ttl_seconds is None else ttl_seconds
        exp = int(self.clock()) + max(1, ttl)
        sig = _media_signature(file_name, exp)
        return f"{self.cfg.public_base_url.rstrip('/')}/media/{file_name}?exp={exp}&sig={sig}"

    def media_for(self, account: AccountConfig, job) -> tuple[str, dict]:
        """Fichier à publier sur ce compte (sa variante si le PC en a rendu une, sinon le master) et méta
        complétée par les réglages de la variante (crédit musical)."""
        meta = json.loads(job["meta"])
        variant = self.store.variant_for(job["clip_id"], account.name) if "clip_id" in job.keys() else None
        if variant and (self.media_dir / variant["file"]).exists():
            return variant["file"], meta | (variant["meta"].get("override") or {}) | {"variant": variant["meta"]}
        if self.needs_translation(account, meta):
            raise RuntimeError(f"variante traduite en {account.subtitles_lang} pas encore reçue du PC")
        return job["file"], meta

    def publish(self, account: AccountConfig, job) -> dict:
        file_name, meta = self.media_for(account, job)
        texts = account_texts(account, meta, self.cfg.credit_source)
        texts["cover_ms"] = meta.get("cover_ms")
        trial = self.in_trial(account)
        if trial:  # période d'essai : publication privée
            account = account.model_copy(update={"privacy": "private", "privacy_level": "SELF_ONLY"})
            texts["trial"] = True
        path = self.media_dir / file_name
        if account.platform == "youtube":
            result = platforms.publish_youtube(path, texts, account, self.store)
        elif account.platform == "tiktok":
            result = platforms.publish_tiktok(path, texts, account, self.store, float(meta.get("duration") or 0))
        elif account.platform == "instagram":
            result = platforms.publish_instagram(self.sign_media_url(file_name), texts, account, self.store)
        else:
            raise PermanentError(f"plateforme inconnue : {account.platform}")
        if trial:
            n = self.store.published_count(account.name) + 1
            result = result | {"trial": True}
            self.notifier.send("trial_post", f"Publication d'essai {n}/{account.trial_posts} sur {account.name}",
                               "Publiée en privé (Instagram : trial reel, montré aux non-abonnés seulement). "
                               "Vérifie le rendu ; les publications suivantes seront publiques après l'essai.",
                               key=f"trial:{account.name}:{n}", details={"account": account.name, "post": n})
        return result

    def add_variant(self, file_name: str, data: dict) -> dict:
        clip = self.store.clip_by_key(str(data.get("clip_key") or ""))
        if clip is None:
            raise HTTPException(404, "clip inconnu : le master doit être envoyé avant ses variantes")
        accounts = [a for a in data.get("accounts") or [] if isinstance(a, str)]
        if not accounts:
            raise HTTPException(400, "meta.accounts manquant")
        meta = {k: data.get(k) for k in ("watermark", "music", "music_credit", "subtitles_lang", "override")
                if data.get(k)}
        for account in accounts:
            replaced = self.store.save_variant(clip["id"], account, file_name, meta)
            if replaced:
                (self.media_dir / replaced).unlink(missing_ok=True)
        log.info("variante reçue pour le clip %d (%s)", clip["id"], ", ".join(accounts))
        return {"ok": True, "clip_id": clip["id"], "accounts": accounts, "file": file_name}

    def smoke_upload(self, account: AccountConfig, file_name: str, privacy: str = "private",
                     publish_instagram: bool = False) -> dict:
        """Upload de test hors file d'attente, en privé : YouTube `private`/`unlisted`, TikTok `SELF_ONLY`,
        Instagram conteneur traité mais non publié (sauf `publish_instagram`, qui publie en public)."""
        path = self.media_dir / file_name
        base = {"account": account.name, "platform": account.platform}
        tags = ["videocam", "test"]
        try:
            if account.platform == "youtube":
                texts = {"title": SMOKE_TITLE, "description": SMOKE_DESCRIPTION, "tags": tags}
                res = platforms.publish_youtube(path, texts, account.model_copy(update={"privacy": privacy}),
                                                self.store)
                detail = f"vidéo envoyée en {privacy} (id {res['id']})"
            elif account.platform == "tiktok":
                texts = {"caption": f"{SMOKE_TITLE}\n\n{SMOKE_DESCRIPTION}"}
                res = platforms.publish_tiktok(path, texts, account.model_copy(update={"privacy_level": "SELF_ONLY"}),
                                               self.store, duration=6.0)
                if account.tiktok_mode == "inbox":
                    detail = (f"brouillon déposé dans l'appli TikTok (publish_id {res['publish_id']}) : "
                              "ne le publie pas, supprime-le")
                else:
                    detail = f"vidéo envoyée en SELF_ONLY (visible par toi seul), publish_id {res['publish_id']}"
            elif account.platform == "instagram":
                texts = {"caption": f"{SMOKE_TITLE}\n\n{SMOKE_DESCRIPTION}"}
                res = platforms.publish_instagram(self.sign_media_url(file_name), texts, account, self.store,
                                                  publish=publish_instagram)
                detail = ("Reel PUBLIÉ (public) : supprime-le depuis l'appli" if publish_instagram else
                          f"conteneur Reels {res['id']} traité par Instagram, non publié (expire seul sous 24 h)")
            else:
                raise PermanentError(f"plateforme inconnue : {account.platform}")
        except AccountError as exc:
            return {**base, "ok": False, "reconnect": exc.reconnect, "detail": f"compte bloqué : {exc}"}
        except Exception as exc:
            return {**base, "ok": False, "reconnect": False, "detail": f"{type(exc).__name__}: {exc}"}
        log.info("upload de test réussi sur %s : %s", account.name, res)
        return {**base, "ok": True, "reconnect": False, "detail": detail, "result": res}

    def pick(self, account: AccountConfig, now: float):
        """Meilleur job en attente pour ce compte : score de l'IA pondéré par la fraîcheur."""
        rows = [(r, json.loads(r["meta"])) for r in self.store.candidates(account.name, now)]
        rows = [(r, m) for r, m in rows if self.publishable(account, r, m)]
        if not rows:
            return None
        follow_ups = [r for r, m in rows if int((m.get("series") or {}).get("part") or 0) > 1]
        if follow_ups:  # la suite d'une série part au créneau qui suit la partie précédente
            return min(follow_ups, key=lambda r: r["id"])
        half_life = self.cfg.freshness_half_life_hours
        return max((r for r, _ in rows),
                   key=lambda r: (priority(r["score"], (now - r["clip_created_at"]) / 3600, half_life), -r["id"]))

    def run_job(self, account: AccountConfig, job) -> None:
        attempts = job["attempts"] + 1
        try:
            result = self.publish(account, job)
        except AccountError as exc:
            self.detect_audits(account, error=str(exc))
            if account.platform == "youtube" and "quota YouTube" in str(exc):
                self.note_youtube_quota_exhausted()
            until = self.clock() + exc.pause_s
            self.store.release(job["id"], error=str(exc), attempts=job["attempts"], next_try_at=None)
            self.store.pause_account(account.name, until, str(exc))
            log.error("compte %s en pause jusqu'à %s : %s", account.name, time.ctime(until), exc)
            if self.cfg.notifications.notify_on_pause:
                self.notifier.send(
                    "account_paused",
                    f"Compte {account.name} mis en pause",
                    f"{account.platform} — {exc}",
                    key=f"pause:{account.name}",
                    details={"account": account.name, "platform": account.platform, "paused_until": until},
                )
        except PermanentError as exc:
            self.detect_audits(account, error=str(exc))
            self.store.fail(job["id"], error=str(exc), attempts=attempts)
            log.error("job %d abandonné sur %s : %s", job["id"], account.name, exc)
            if self.cfg.notifications.notify_on_failure:
                self.notifier.send(
                    "job_failed",
                    f"Publication abandonnée sur {account.name}",
                    f"Job #{job['id']} : {exc}",
                    key=f"fail:{account.name}:{job['id']}",
                    details={"account": account.name, "job_id": job["id"]},
                )
        except Exception as exc:
            if attempts >= self.cfg.max_attempts:
                self.store.fail(job["id"], error=str(exc), attempts=attempts)
                log.error("job %d abandonné après %d essais : %s", job["id"], attempts, exc)
                if self.cfg.notifications.notify_on_failure:
                    self.notifier.send(
                        "job_failed",
                        f"Échecs répétés sur {account.name} ({attempts} essais)",
                        f"Job #{job['id']} : {exc}",
                        key=f"fail:{account.name}:{job['id']}",
                        details={"account": account.name, "job_id": job["id"], "attempts": attempts},
                    )
            else:
                retry = self.clock() + 300 * 2 ** (attempts - 1)
                self.store.release(job["id"], error=str(exc), attempts=attempts, next_try_at=retry)
                log.warning("job %d en échec sur %s (%s), nouvel essai à %s", job["id"], account.name, exc,
                            time.ctime(retry))
                if (self.cfg.notifications.notify_on_failure
                        and attempts >= self.cfg.notifications.failure_threshold):
                    self.notifier.send(
                        "repeated_failures",
                        f"{attempts} échecs consécutifs sur {account.name}",
                        f"Job #{job['id']} : {exc}",
                        key=f"retry_fail:{account.name}:{job['id']}",
                        details={"account": account.name, "job_id": job["id"], "attempts": attempts},
                    )
        else:
            if account.platform == "youtube":
                self.store.add_usage(platforms.pacific_day(self.clock()), "youtube.uploads")
            self.detect_audits(account, result=result)
            self.store.finish(job["id"], result, attempts, published_at=self.clock())
            self.store.pause_account(account.name, 0, None)
            if result.get("draft"):
                log.info("brouillon TikTok envoyé sur %s (publish_id %s) : à finaliser dans l'appli",
                         account.name, result.get("publish_id"))
                if self.cfg.notifications.notify_on_tiktok_draft:
                    self.notifier.send(
                        "tiktok_draft", f"Brouillon TikTok prêt sur {account.name}",
                        "Ouvre la notification dans l'appli TikTok pour publier. Légende à coller :\n\n"
                        + str(result.get("caption") or ""),
                        key=f"draft:{job['id']}", details={"account": account.name, "job_id": job["id"]},
                        bypass_cooldown=True)
            else:
                log.info("publié sur %s : %s", account.name, result.get("url") or result.get("id"))

    def tick(self, now: float | None = None) -> list[int]:
        """Un tour du planificateur. Renvoie les ids des jobs lancés."""
        now = now or self.clock()
        started: list[int] = []
        try:
            self.redistribute(now)
        except Exception:
            log.exception("redistribution des clips impossible ce tour-ci")
        yt_left = self.youtube_quota_left(now)
        day_start = now - 86400
        # Comptes YouTube les moins servis d'abord : le quota du projet est partagé entre eux
        accounts = sorted(self.cfg.accounts, key=lambda a: self.store.published_on(a.name, day_start)
                          if a.platform == "youtube" else -1)
        for account in accounts:
            if not account.enabled:
                continue
            if account.platform == "youtube" and yt_left <= 0:
                continue  # quota d'envois du projet atteint : on attend minuit (Pacifique)
            fut = self._inflight.get(account.name)
            if fut is not None and not fut.done():
                continue
            if fut is not None and fut.exception() is not None:
                # run_job capture déjà les erreurs de publication : ici c'est un bug ou la base qui a lâché.
                log.error("thread de publication de %s planté : %r", account.name, fut.exception())
                self.store.reset_running(account.name)
                self._inflight.pop(account.name, None)
            if (self.store.account_state(account.name)["paused_until"] or 0) > now:
                continue
            expired = self.store.expire_old(account.name, now - account.max_age_days * 86400)
            if expired:
                log.info("%d clip(s) trop ancien(s) retiré(s) de la file de %s", expired, account.name)
            zone = self.zone(account)
            local_now = datetime.fromtimestamp(now, zone)
            used = [(r["slot_at"], r["published_at"]) for r in self.store.used_slots(account.name, now - 2 * 86400)]
            slot = due_slot(self.schedule_for(account, now), local_now, used,
                            self.store.last_published(account.name))
            if slot is None:
                continue
            job = self.pick(account, now)
            if job is None:
                if (self.cfg.notifications.notify_on_empty_queue
                        and platforms.is_connected(account, self.store)):
                    self.notifier.send(
                        "empty_queue",
                        f"File vide sur {account.name}",
                        f"Aucun clip prêt à publier pour le créneau de {account.name} ({account.platform}).",
                        key=f"empty:{account.name}",
                        details={"account": account.name, "platform": account.platform},
                    )
                continue
            if not self.store.claim(job["id"], slot):
                continue
            started.append(job["id"])
            if account.platform == "youtube":
                yt_left -= 1
            self._inflight[account.name] = self._executor(account.name).submit(self.run_job, account, job)
        return started

    def maybe_send_daily_summary(self, now: float | None = None) -> bool:
        """Envoie un résumé quotidien si `notifications.daily_summary_hour` est configuré."""
        hour = self.cfg.notifications.daily_summary_hour
        if hour is None or not self.notifier.enabled:
            return False
        now = now or self.clock()
        local_now = datetime.fromtimestamp(now, ZoneInfo(self.cfg.timezone))
        day_key = local_now.strftime("%Y-%m-%d")
        if local_now.hour < hour or self._last_summary_day == day_key:
            return False
        self._last_summary_day = day_key
        st = self.status()
        lines = [f"Stock minimal : {st['backlog_days']} j"]
        for a in st["accounts"]:
            if not a["enabled"]:
                continue
            state = "pause" if a["paused_until"] else ("ok" if a["connected"] else "non connecté")
            lines.append(
                f"• {a['name']} ({a['platform']}, {state}) : file={a['queued']}, "
                f"à valider={a.get('pending_review', 0)}, publiés={a['counts'].get('done', 0)}, "
                f"échecs={a['counts'].get('failed', 0)}"
            )
        return self.notifier.send(
            "daily_summary",
            f"Résumé quotidien videocam ({day_key})",
            "\n".join(lines),
            key=f"daily:{day_key}",
            details={"date": day_key, "backlog_days": st["backlog_days"]},
            bypass_cooldown=True,
        )

    def youtube_api_key(self) -> str | None:
        return os.environ.get(self.cfg.analytics.youtube_api_key_env) or None

    def analytics_problem(self, account: AccountConfig) -> str | None:
        """Problème de statistiques à afficher pour ce compte (droit manquant, dernière erreur), ou None."""
        stored = self.store.account_state(account.name).get("analytics_error")
        if not self.cfg.analytics.enabled:
            return stored
        ready = platforms.analytics_readiness(account, self.store, self.youtube_api_key())
        return stored or (None if ready["ok"] else ready["detail"])

    def _refresh_tiktok_draft(self, account: AccountConfig, job_id: int, res: dict) -> dict:
        """Brouillon TikTok (inbox) : le créateur l'a-t-il publié depuis l'appli ? Si oui, on récupère
        l'identifiant public pour les statistiques ; s'il l'a abandonné, on le note."""
        try:
            st = platforms.tiktok_publish_status(account, self.store, str(res.get("publish_id")))
        except Exception as exc:
            log.info("état du brouillon TikTok %s illisible : %s", res.get("publish_id"), exc)
            return res
        post_ids = st.get("publicaly_available_post_id") or []
        if post_ids:
            self.store.update_result(job_id, {"id": str(post_ids[0]), "draft": False}, drop=("caption",))
            return {**res, "id": str(post_ids[0]), "draft": False}
        if st.get("status") == "FAILED":
            reason = f"brouillon TikTok abandonné ou refusé ({st.get('fail_reason')})"
            self.store.mark_metrics_unavailable(job_id, reason)
            return {**res, "metrics_unavailable": reason}
        return res

    def sync_analytics(self, now: float | None = None) -> int:
        """Récupère et stocke les métriques des clips publiés récemment pour chaque compte actif.
        Une erreur (droit manquant, clé absente...) est enregistrée par compte et visible dans /api/status."""
        now = now or self.clock()
        since = now - self.cfg.analytics.lookback_days * 86400
        by_account: dict[str, list[tuple[int, str]]] = {}
        for j in self.store.published_jobs_since(since):
            account = self.cfg.account(j["account"])
            if account is None or not account.enabled:
                continue
            try:
                res = json.loads(j["result"] or "{}")
            except ValueError:
                continue
            if res.get("metrics_unavailable"):
                continue
            if res.get("draft") and account.platform == "tiktok":
                res = self._refresh_tiktok_draft(account, j["id"], res)
                if res.get("draft") or res.get("metrics_unavailable"):
                    continue
            if account.platform == "tiktok" and res.get("publish_id") and res.get("id") == res.get("publish_id"):
                # ancien résultat : publish_id gardé faute d'identifiant public, TikTok n'a pas de stats dessus
                self.store.mark_metrics_unavailable(j["id"], platforms.TIKTOK_NO_POST_ID)
                continue
            rid = str(res.get("id") or "")
            if rid:
                by_account.setdefault(account.name, []).append((j["id"], rid))
        updated = 0
        for acc_name, pairs in by_account.items():
            account = self.cfg.account(acc_name)
            assert account is not None
            error: str | None = None
            if account.platform == "youtube":  # videos.list : 1 unité par lot de 50, sur le quota du projet
                self.store.add_usage(platforms.pacific_day(now), "youtube.units", math.ceil(len(pairs) / 50))
            try:
                metrics = platforms.fetch_metrics(account, [rid for _, rid in pairs], self.store,
                                                  youtube_api_key=self.youtube_api_key())
            except platforms.MetricsError as exc:
                metrics, error = exc.partial, exc.user_message
                log.warning("statistiques de %s indisponibles : %s", acc_name, error)
                if self.cfg.notifications.notify_on_failure:
                    self.notifier.send("analytics_error", f"Statistiques indisponibles sur {acc_name}", error,
                                       key=f"analytics:{acc_name}",
                                       details={"account": acc_name, "reconnect": exc.reconnect})
            self.store.set_analytics_state(acc_name, error, checked_at=now)
            for job_id, rid in pairs:
                m = metrics.get(rid)
                if m is not None:
                    self.store.save_metrics(job_id, views=m["views"], likes=m["likes"],
                                            comments=m["comments"], fetched_at=now)
                    updated += 1
        return updated

    def purge_media(self, now: float | None = None) -> list[int]:
        """Conservation de la bibliothèque : supprime les clips plus vieux que `library.retention_days` sans
        publication en attente, puis, au-delà de `library.max_gb`, les plus anciens et les moins bien notés
        d'abord (score × fraîcheur, demi-vie 7 jours). Un clip en cours d'envoi ou en attente de validation
        n'est jamais supprimé ; un clip seulement en file l'est en dernier, ses jobs sont alors annulés."""
        now = now or time.time()
        lib = self.cfg.library
        clips = self.store.library_clips()
        purged: list[int] = []

        def drop(clip: dict, reason: str) -> None:
            if clip["queued"]:
                self.store.cancel_clip_jobs(clip["id"], reason)
            for name in [clip["file"], *self.store.variant_files(clip["id"])]:
                (self.media_dir / name).unlink(missing_ok=True)
            self.store.mark_purged(clip["id"])
            purged.append(clip["id"])

        keep = []
        for clip in clips:
            idle = not (clip["running"] or clip["reviewing"] or clip["queued"])
            if idle and clip["created_at"] < now - lib.retention_days * 86400:
                drop(clip, "conservation dépassée")
            else:
                keep.append(clip)
        sizes = {c["id"]: self._clip_size(c) for c in keep}
        total, cap = sum(sizes.values()), lib.max_gb * 1024 ** 3
        if total > cap:
            order = sorted((c for c in keep if not (c["running"] or c["reviewing"])),
                           key=lambda c: (bool(c["queued"]), priority(c["score"], (now - c["created_at"]) / 3600,
                                                                     7 * 24), c["created_at"]))
            for clip in order:
                if total <= cap:
                    break
                drop(clip, "bibliothèque pleine")
                total -= sizes[clip["id"]]
            if total > cap:
                log.warning("bibliothèque au-dessus de %.1f Go : il ne reste que des clips en cours ou à valider",
                            lib.max_gb)
        if purged:
            log.info("bibliothèque : %d clip(s) supprimé(s) du disque", len(purged))
        return purged

    def loop(self) -> None:
        last_purge = 0.0
        last_analytics = 0.0
        while not self._stop.is_set():
            try:
                self.tick()
                self.maybe_send_daily_summary()
                now = time.time()
                if self.cfg.analytics.enabled and now - last_analytics > self.cfg.analytics.interval_hours * 3600:
                    self.sync_analytics()
                    last_analytics = now
                if now - last_purge > 3600:
                    self.purge_media()
                    self.check_low_stock()
                    self.check_token_expiry()
                    self.check_disk()
                    self.backup()
                    last_purge = now
                self.check_workers()
            except Exception:
                log.exception("erreur dans la boucle de publication")
            self._stop.wait(self.cfg.poll_seconds)

    def stop(self, timeout: float = 30.0) -> None:
        """Arrêt propre : laisse terminer les uploads en cours jusqu'à `timeout` secondes."""
        self._stop.set()
        active = [f for f in self._inflight.values() if not f.done()]
        if active and timeout > 0:
            log.info("arrêt propre : attente de %d publication(s) en cours (max %.0fs)...", len(active), timeout)
            _, pending = wait_futures(active, timeout=timeout)
            if pending:
                log.warning("%d publication(s) encore en cours après %.0fs", len(pending), timeout)
        for ex in list(self._executors.values()):
            ex.shutdown(wait=False, cancel_futures=True)

    # ------------------------------------------------------------------ état
    def check(self, account: AccountConfig) -> dict:
        res: dict
        if not platforms.env_ready(account.platform):
            res = {"ok": False, "detail": f"identifiants de l'app {account.platform} absents du .env du VPS"}
        elif not platforms.is_connected(account, self.store):
            res = {"ok": False, "detail": "compte non connecté",
                   "connect": f"{self.cfg.public_base_url.rstrip('/')}/oauth/{account.name}/start"}
        else:
            res = platforms.check_account(account, self.store)
            if res["ok"]:
                self.store.resume_account(account.name)  # reconnecté : on lève une éventuelle pause
            elif "reconnexion" in str(res["detail"]):
                res["connect"] = f"{self.cfg.public_base_url.rstrip('/')}/oauth/{account.name}/start"
            if self.cfg.analytics.enabled:
                ready = platforms.analytics_readiness(account, self.store, self.youtube_api_key())
                stored = self.store.account_state(account.name).get("analytics_error")
                if ready["ok"] and stored:
                    ready = {"ok": False, "detail": f"dernière récupération : {stored}",
                             "reconnect": "reconnexion" in stored}
                res["analytics"] = ready
                if ready["reconnect"]:
                    res.setdefault("connect", f"{self.cfg.public_base_url.rstrip('/')}/oauth/{account.name}/start")
        return {"account": account.name, "platform": account.platform, **res}

    def status(self) -> dict:
        rows = {r["name"]: r for r in self.store.account_rows()}
        now = self.clock()
        week = self.store.jobs_created_since(now - 7 * 86400)
        sizes = self.store.queue_sizes()
        counts = self.store.counts()
        accounts, backlogs = [], []
        for a in self.cfg.accounts:
            state = self.store.account_state(a.name)
            connected = platforms.is_connected(a, self.store)
            paused = (state["paused_until"] or 0) > now
            queued = sizes.get(a.name, 0)
            days = queued / max(a.max_per_day, 1)
            if a.enabled and connected and not paused:
                backlogs.append(days)
            accounts.append({
                "name": a.name, "platform": a.platform, "enabled": a.enabled, "connected": connected,
                "tiktok_mode": a.tiktok_mode if a.platform == "tiktok" else None,
                "profile": rows.get(a.name, {}).get("profile"),
                "forecast": stock_forecast(
                    queued, publications_per_day(a),
                    week.get(a.name, 0) / max(1.0, min(7.0, (now - rows.get(a.name, {}).get("created_at", 0)) / 86400)),
                    now),
                "configured": bool(rows.get(a.name, {}).get("configured", 1)),
                "niche": a.niche, "languages": a.languages,
                "edit": {"watermark": a.watermark, "music": a.music, "subtitles_lang": a.subtitles_lang},
                "effective_max_per_day": self.effective_schedule(a, now).max_per_day,
                "learned_slots": self.learned_slots(a, now),
                "trial_left": max(0, a.trial_posts - self.store.published_count(a.name)) if a.trial_posts else 0,
                "app_configured": platforms.env_ready(a.platform), "queued": queued,
                "pending_review": counts.get(a.name, {}).get("pending_review", 0),
                "require_approval": self.requires_approval(a),
                "backlog_days": round(days, 2),
                "max_per_day": a.max_per_day, "counts": counts.get(a.name, {}),
                "paused_until": state["paused_until"] if paused else None, "last_error": state["last_error"],
                "next_slot": next_slot_time(a, datetime.fromtimestamp(now, self.zone(a))),
                "last_published": self.store.last_published(a.name),
                "analytics_error": self.analytics_problem(a) if connected or a.platform == "youtube" else None,
            })
        # Le PC ralentit seulement quand TOUS les comptes actifs ont assez de stock.
        return {"now": now, "backlog_days": round(min(backlogs), 2) if backlogs else 0.0, "accounts": accounts,
                "library": self.library_usage(), "workers": self.workers_status(now),
                "youtube_quota": self.youtube_quota(now), "audits": self.audits()}


# ======================================================================== application FastAPI

publisher: Publisher | None = None


def get_publisher() -> Publisher:
    assert publisher is not None
    return publisher


def _valid(token: str) -> bool:
    return bool(token) and hmac.compare_digest(token, _secret(API_TOKEN_ENV))


def _valid_password(password: str) -> bool:
    return bool(password) and hmac.compare_digest(password, _secret(DASHBOARD_PASSWORD_ENV))


def _is_authenticated(request: Request, authorization: str = "") -> bool:
    auth = authorization or request.headers.get("authorization", "")
    if _valid(auth.removeprefix("Bearer ").strip()):
        return True
    return _valid_session(request.cookies.get(SESSION_COOKIE))


def check_token(request: Request, authorization: str = Header(default="")) -> None:
    if not _is_authenticated(request, authorization):
        raise HTTPException(status_code=401, detail="jeton invalide")


def _worker_from_token(request: Request, authorization: str, pub: Publisher) -> dict | None:
    token = (authorization or request.headers.get("authorization", "")).removeprefix("Bearer ").strip()
    if not token.startswith(WORKER_TOKEN_PREFIX):
        return None
    return pub.store.worker_by_token(_token_hash(token))


def check_worker(request: Request, authorization: str = Header(default=""),
                 pub: Publisher = Depends(get_publisher)) -> None:
    """Routes utiles au PC : jeton du PC appairé (droits limités), ou jeton d'API / session (compatibilité)."""
    if not (_worker_from_token(request, authorization, pub) or _is_authenticated(request, authorization)):
        raise HTTPException(status_code=401, detail="jeton invalide")


@asynccontextmanager
async def lifespan(_: FastAPI):
    global publisher
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = load_publisher_config(os.environ.get("VIDEOCAM_PUBLISHER_CONFIG", "publisher.yaml"))
    fake = os.environ.get("VIDEOCAM_FAKE_PLATFORMS")
    if fake:  # démonstration ou test : toutes les plateformes pointent vers les faux serveurs
        platforms.use_base_url(fake)
        log.warning("MODE DÉMONSTRATION : YouTube, TikTok et Instagram sont simulés par %s", fake)
    publisher = Publisher(cfg)
    worker = threading.Thread(target=publisher.loop, name="publisher", daemon=True)
    worker.start()
    threading.Thread(target=publisher.register_telegram_webhook, name="telegram", daemon=True).start()
    yield
    publisher.stop()


app = FastAPI(title="videocam publisher", lifespan=lifespan)


@app.get("/health")
def health() -> dict:
    return {"ok": True}


@app.get("/media/{filename}")
def serve_media(filename: str, request: Request, exp: int | None = None, sig: str | None = None,
                pub: Publisher = Depends(get_publisher)):
    if "/" in filename or "\\" in filename or ".." in filename or not filename:
        raise HTTPException(400, "nom de fichier invalide")
    if not (_valid_media_sig(filename, exp, sig, now=pub.clock()) or _is_authenticated(request)):
        raise HTTPException(403, "lien média invalide ou expiré")
    root = pub.media_dir.resolve()
    target = (root / filename).resolve()
    if target.parent != root or not target.is_file():
        raise HTTPException(404, "fichier introuvable")
    return FileResponse(target, media_type="video/mp4")


async def _save_upload(file: UploadFile, pub: Publisher) -> str:
    """Enregistre un MP4 reçu dans media_dir (en-tête vérifié, taille plafonnée) ; renvoie son nom."""
    name = f"{secrets.token_urlsafe(16)}.mp4"
    dest = pub.media_dir / name
    max_bytes = pub.cfg.max_upload_mb * 1024 * 1024
    total = 0
    header = bytearray()
    try:
        with dest.open("wb") as f:
            while chunk := await file.read(1 << 20):
                if len(header) < 12:
                    header.extend(chunk[: 12 - len(header)])
                    if len(header) >= 12 and not is_valid_mp4_header(bytes(header)):
                        raise HTTPException(400, "fichier MP4 invalide (en-tête ftyp absent)")
                total += len(chunk)
                if total > max_bytes:
                    raise HTTPException(413, f"fichier trop volumineux (max {pub.cfg.max_upload_mb} Mo)")
                f.write(chunk)
        if not is_valid_mp4_header(bytes(header)):
            raise HTTPException(400, "fichier MP4 invalide ou vide")
    except BaseException:
        dest.unlink(missing_ok=True)
        raise
    return name


@app.post("/api/clips", dependencies=[Depends(check_worker)])
async def receive_clip(file: UploadFile = File(...), meta: str = Form(...),
                       pub: Publisher = Depends(get_publisher)) -> dict:
    try:
        data = json.loads(meta)
    except json.JSONDecodeError as exc:
        raise HTTPException(400, f"meta n'est pas du JSON : {exc}") from exc
    if not data.get("title"):
        raise HTTPException(400, "meta.title manquant")
    name = await _save_upload(file, pub)
    try:
        return pub.enqueue(name, data)
    except BaseException:
        (pub.media_dir / name).unlink(missing_ok=True)
        raise


@app.post("/api/clips/variant", dependencies=[Depends(check_worker)])
async def receive_variant(file: UploadFile = File(...), meta: str = Form(...),
                          pub: Publisher = Depends(get_publisher)) -> dict:
    try:
        data = json.loads(meta)
    except json.JSONDecodeError as exc:
        raise HTTPException(400, f"meta n'est pas du JSON : {exc}") from exc
    name = await _save_upload(file, pub)
    try:
        return pub.add_variant(name, data)
    except BaseException:
        (pub.media_dir / name).unlink(missing_ok=True)
        raise


@app.post("/api/accounts/{name}/smoke-upload", dependencies=[Depends(check_worker)])
async def smoke_upload(name: str, file: UploadFile = File(...), privacy: str = Form("private"),
                       publish_instagram: bool = Form(False), pub: Publisher = Depends(get_publisher)) -> dict:
    """Upload de test (privé / non répertorié) sur un compte, hors file d'attente. Répond une fois fini."""
    account = pub.cfg.account(name)
    if account is None:
        raise HTTPException(404, "compte inconnu (voir `accounts` dans publisher.yaml)")
    if privacy not in ("private", "unlisted"):
        raise HTTPException(400, "privacy : private ou unlisted")
    file_name = await _save_upload(file, pub)
    try:
        return await run_in_threadpool(pub.smoke_upload, account, file_name, privacy, publish_instagram)
    finally:
        (pub.media_dir / file_name).unlink(missing_ok=True)


@app.get("/api/status", dependencies=[Depends(check_worker)])
def status(pub: Publisher = Depends(get_publisher)) -> dict:
    return pub.status()


@app.get("/api/jobs", dependencies=[Depends(check_token)])
def jobs(status: str | None = None, account: str | None = None, limit: int = Query(100, le=1000),
         pub: Publisher = Depends(get_publisher)) -> list[dict]:
    return pub.store.list_jobs(limit=limit, status=status, account=account)


class ClipUpdate(BaseModel):
    title: str | None = None
    hook: str | None = None
    description: str | None = None
    hashtags: list[str] | None = None
    youtube_title: str | None = None       # textes par plateforme ; "" = revenir à titre + description
    tiktok_caption: str | None = None
    instagram_caption: str | None = None


@app.patch("/api/clips/{clip_id}", dependencies=[Depends(check_token)])
def update_clip(clip_id: int, payload: ClipUpdate = Body(...),
                pub: Publisher = Depends(get_publisher)) -> dict:
    updates = payload.model_dump(exclude_none=True)
    if "hashtags" in updates:
        updates["hashtags"] = [h.lstrip("#").strip() for h in updates["hashtags"] if h.strip()][:10]
    meta = pub.store.update_clip_meta(clip_id, updates)
    if meta is None:
        raise HTTPException(404, "clip introuvable")
    return {"ok": True, "clip_id": clip_id, "meta": meta}


@app.post("/api/jobs/{job_id}/approve", dependencies=[Depends(check_token)])
def approve_job(job_id: int, pub: Publisher = Depends(get_publisher)) -> dict:
    if not pub.store.approve(job_id):
        raise HTTPException(409, "job introuvable ou pas en attente de validation")
    return {"ok": True}


@app.post("/api/jobs/{job_id}/reject", dependencies=[Depends(check_token)])
def reject_job(job_id: int, pub: Publisher = Depends(get_publisher)) -> dict:
    if not pub.store.reject(job_id):
        raise HTTPException(409, "job introuvable ou non rejetable")
    return {"ok": True}


@app.post("/api/jobs/{job_id}/publish-now", dependencies=[Depends(check_token)])
def publish_job_now(job_id: int, pub: Publisher = Depends(get_publisher)) -> dict:
    return pub.publish_now(job_id)


@app.post("/api/jobs/{job_id}/retry", dependencies=[Depends(check_token)])
def retry_job(job_id: int, pub: Publisher = Depends(get_publisher)) -> dict:
    if not pub.store.requeue(job_id):
        raise HTTPException(409, "job introuvable ou pas en échec")
    return {"ok": True}


@app.post("/api/jobs/{job_id}/cancel", dependencies=[Depends(check_token)])
def cancel_job(job_id: int, pub: Publisher = Depends(get_publisher)) -> dict:
    if not pub.store.cancel(job_id):
        raise HTTPException(409, "job introuvable ou pas en file")
    return {"ok": True}


@app.get("/api/check", dependencies=[Depends(check_worker)])
def check_accounts(pub: Publisher = Depends(get_publisher)) -> list[dict]:
    """Vérifie chaque compte actif auprès de sa plateforme, sans rien publier."""
    return [pub.check(a) for a in pub.cfg.accounts if a.enabled]


@app.post("/api/accounts/{name}/check", dependencies=[Depends(check_token)])
def check_one(name: str, pub: Publisher = Depends(get_publisher)) -> dict:
    account = pub.cfg.account(name)
    if account is None:
        raise HTTPException(404, "compte inconnu")
    return pub.check(account)


@app.post("/api/accounts/{name}/resume", dependencies=[Depends(check_token)])
def resume_account(name: str, pub: Publisher = Depends(get_publisher)) -> dict:
    if not pub.cfg.account(name):
        raise HTTPException(404, "compte inconnu")
    pub.store.resume_account(name)
    return {"ok": True}


@app.get("/api/analytics", dependencies=[Depends(check_token)])
def analytics(limit: int = Query(20, ge=1, le=200), account: str | None = None,
              pub: Publisher = Depends(get_publisher)) -> dict:
    return {
        "summary": pub.store.analytics_summary(),
        "top": pub.store.top_performers(limit=limit, account=account),
    }


@app.post("/api/analytics/refresh", dependencies=[Depends(check_token)])
def refresh_analytics(pub: Publisher = Depends(get_publisher)) -> dict:
    return {"ok": True, "updated": pub.sync_analytics()}


def _fmt_ts(ts: float | None, zone: ZoneInfo) -> str:
    return datetime.fromtimestamp(ts, zone).strftime("%d/%m %H:%M") if ts else "—"


def _login_page(next_url: str = "/dashboard", error: str = "") -> str:
    esc = html.escape
    err_html = f'<p style="color:#b00020;font-weight:600">{esc(error)}</p>' if error else ""
    style = ("body{font:14px system-ui,sans-serif;margin:48px auto;max-width:420px;color:#222}"
             "input[type=password]{width:100%;padding:8px;margin:8px 0 12px;box-sizing:border-box}"
             "button{padding:8px 16px;cursor:pointer}")
    return (f"<!doctype html><meta charset=utf-8><title>videocam — connexion</title><style>{style}</style>"
            f"<h1>videocam — connexion</h1>{err_html}"
            f'<form method="post" action="/login">'
            f'<input type="hidden" name="next" value="{esc(_safe_next(next_url))}">'
            f'<label for="token">Mot de passe (<code>VIDEOCAM_DASHBOARD_PASSWORD</code>, '
            f'à défaut <code>VIDEOCAM_TOKEN</code>) :</label>'
            f'<input id="token" name="token" type="password" autocomplete="current-password" required autofocus>'
            f'<button type="submit">Se connecter</button></form>')


@app.get("/login", response_class=HTMLResponse)
def login_form(next: str = "/dashboard") -> str:
    return _login_page(next)


@app.post("/login")
def login_submit(request: Request, token: str = Form(...), next: str = Form("/dashboard"),
                 pub: Publisher = Depends(get_publisher)):
    target = _safe_next(next)
    ip = request.client.host if request.client else "inconnue"  # vraie IP derrière Caddy (proxy_headers)
    wait = pub.login_limiter.retry_after(ip)
    if wait > 0:
        log.warning("connexion refusée pour %s : trop d'échecs", ip)
        return HTMLResponse(_login_page(target, f"Trop d'essais, réessaie dans {math.ceil(wait)} s."),
                            status_code=429, headers={"Retry-After": str(math.ceil(wait))})
    if not _valid_password(token.strip()):
        pub.login_limiter.record_failure(ip)
        return HTMLResponse(_login_page(target, "Mot de passe invalide."), status_code=401)
    exp = int(time.time()) + pub.cfg.session_ttl_seconds
    resp = RedirectResponse(target, status_code=303)
    secure = request.url.scheme == "https" or pub.cfg.public_base_url.startswith("https://")
    resp.set_cookie(
        SESSION_COOKIE,
        _sign_session(exp),
        max_age=pub.cfg.session_ttl_seconds,
        httponly=True,
        secure=secure,
        samesite="lax",
        path="/",
    )
    return resp


@app.post("/logout")
def logout():
    resp = RedirectResponse("/login", status_code=303)
    resp.delete_cookie(SESSION_COOKIE, path="/")
    return resp


@app.get("/dashboard", response_class=HTMLResponse)
def dashboard(request: Request, account: str | None = None, status: str | None = None,
              pub: Publisher = Depends(get_publisher)):
    if not _is_authenticated(request):
        return RedirectResponse(f"/login?next={quote(request.url.path, safe='/')}", status_code=303)
    zone = ZoneInfo(pub.cfg.timezone)
    st = pub.status()
    esc = html.escape
    rows = []
    for a in st["accounts"]:
        acc_name = esc(a["name"])
        actions = [f'<button class="btn" onclick="act(\'/api/accounts/{acc_name}/check\')">Check</button>',
                   f'<a class="btn" href="/dashboard/accounts/{acc_name}">Réglages</a>']
        if not a.get("configured", True):
            state = (f'à terminer : <a href="/oauth/{acc_name}/start">connecter</a>' if not a["connected"] else
                     f'<a href="/dashboard/accounts/{acc_name}?setup=1">valider les réglages</a>')
        elif not a["enabled"]:
            state = "désactivé"
        elif not a["connected"]:
            state = f'<a href="/oauth/{acc_name}/start">connecter</a>'
        elif a["paused_until"]:
            state = f"en pause jusqu'au {_fmt_ts(a['paused_until'], zone)}"
            actions.append(f'<button class="btn btn-ok" onclick="act(\'/api/accounts/{acc_name}/resume\')">Reprendre</button>')
        else:
            state = "actif"
        mode_tag = " <small>(validation)</small>" if a.get("require_approval") else ""
        if a.get("trial_left"):
            mode_tag += f" <small>(essai : {a['trial_left']} publication(s) privée(s))</small>"
        if a.get("learned_slots"):
            mode_tag += f" <small>(créneaux appris : {', '.join(a['learned_slots'])})</small>"
        if a.get("effective_max_per_day") and a["effective_max_per_day"] < a["max_per_day"]:
            mode_tag += f" <small>(démarrage : {a['effective_max_per_day']}/{a['max_per_day']} par jour)</small>"
        if a.get("tiktok_mode") == "inbox":
            mode_tag += ' <small title="brouillons à finaliser dans l\'appli TikTok">(brouillons)</small>'
        an_err = a.get("analytics_error")
        if an_err and "reconnexion" in an_err:
            stats = f'<span class="warn">{esc(an_err)}</span> <a href="/oauth/{acc_name}/start">reconnecter</a>'
        elif an_err:
            stats = f'<span class="warn">{esc(an_err)}</span>'
        else:
            stats = "ok" if pub.cfg.analytics.enabled and a["connected"] else "—"
        fc = a.get("forecast") or {}
        dry = (f"<br><small>à sec vers le {_fmt_ts(fc['dry_at'], zone)}</small>" if a["enabled"] and fc.get("dry_at")
               else "")
        prof = a.get("profile") or {}
        who = prof.get("username") or prof.get("display_name")
        if who:
            mode_tag += f" <small>@{esc(str(who).lstrip('@'))}</small>"
        rows.append(
            f"<tr><td>{acc_name}{mode_tag}</td><td>{a['platform']}</td><td>{state}</td>"
            f"<td>{a['queued']} ({a['backlog_days']} j){dry}</td><td>{a.get('pending_review', 0)}</td>"
            f"<td>{a['counts'].get('done', 0)}</td><td>{a['counts'].get('failed', 0)}</td>"
            f"<td>{_fmt_ts(a['next_slot'], zone)}</td><td>{esc(a['last_error'] or '')}</td>"
            f"<td>{stats}</td><td class=\"acts\">{' '.join(actions)}</td></tr>"
        )

    jobs_list = pub.store.list_jobs(limit=60, status=status or None, account=account or None)
    recent = []
    for j in jobs_list:
        jid = j["id"]
        cid = j["clip_id"]
        url = (j["result"] or {}).get("url")
        link = f'<a href="{esc(url)}" target="_blank">voir</a>' if url else ""
        no_stats = (j["result"] or {}).get("metrics_unavailable")
        if no_stats:
            link += f' <span class="st" title="{esc(no_stats)}">métriques indisponibles</span>'
        if (j["result"] or {}).get("draft"):
            link += (' <span class="st st-pending_review">brouillon TikTok : à publier depuis l\'appli</span>'
                     '<details class="edit"><summary>Légende à coller</summary>'
                     f'<textarea rows="4" readonly onclick="this.select()">{esc(j["result"].get("caption") or "")}'
                     '</textarea></details>')

        preview = (
            f'<video controls preload="metadata" width="135" src="/media/{esc(j["file"])}"></video>'
            if not j.get("purged") and (pub.media_dir / j["file"]).is_file() else "—"
        )
        btns = []
        if j["status"] == "pending_review":
            btns.append(f'<button class="btn btn-ok" onclick="act(\'/api/jobs/{jid}/approve\')">Approuver</button>')
            btns.append(f'<button class="btn btn-pri" onclick="act(\'/api/jobs/{jid}/publish-now\')">Publier</button>')
            btns.append(f'<button class="btn btn-err" onclick="act(\'/api/jobs/{jid}/reject\')">Rejeter</button>')
        elif j["status"] == "queued":
            btns.append(f'<button class="btn btn-pri" onclick="act(\'/api/jobs/{jid}/publish-now\')">Publier</button>')
            btns.append(f'<button class="btn btn-err" onclick="act(\'/api/jobs/{jid}/cancel\')">Annuler</button>')
        elif j["status"] in ("failed", "expired", "cancelled", "rejected"):
            btns.append(f'<button class="btn" onclick="act(\'/api/jobs/{jid}/retry\')">Réessayer</button>')

        tags_str = ", ".join(j.get("hashtags") or [])
        texts = j.get("texts") or {}
        edit_form = (
            f'<details class="edit"><summary>Éditer</summary>'
            f'<form onsubmit="return saveClip(event, {cid})">'
            f'<input name="title" value="{esc(j["title"] or "")}" placeholder="Titre" required>'
            f'<input name="hook" value="{esc(j.get("hook") or "")}" placeholder="Accroche (hook)">'
            f'<textarea name="description" rows="2" placeholder="Légende / description">{esc(j.get("description") or "")}</textarea>'
            f'<input name="hashtags" value="{esc(tags_str)}" placeholder="hashtags séparés par virgules">'
            f'<input name="youtube_title" value="{esc(texts.get("youtube_title", ""))}" placeholder="Titre YouTube">'
            f'<textarea name="tiktok_caption" rows="2" placeholder="Légende TikTok">{esc(texts.get("tiktok_caption", ""))}</textarea>'
            f'<textarea name="instagram_caption" rows="2" placeholder="Légende Instagram">'
            f'{esc(texts.get("instagram_caption", ""))}</textarea>'
            + (f'<small>Autres accroches : {esc(" · ".join(j.get("hook_variants") or []))}</small>'
               if j.get("hook_variants") else "")
            + '<button class="btn btn-ok" type="submit">Enregistrer</button></form></details>'
        )
        recent.append(
            f"<tr><td>{preview}</td><td>{_fmt_ts(j['published_at'] or j['created_at'], zone)}</td>"
            f"<td>{esc(j['account'])}</td><td><span class=\"st st-{esc(j['status'])}\">{esc(j['status'])}</span></td>"
            f"<td>{j['score']:.0f}</td>"
            f"<td><strong>{esc(j['title'] or '')}</strong>"
            f"{('<br><small>Hook: ' + esc(j['hook']) + '</small>') if j.get('hook') else ''}"
            f"{('<br><small>' + esc((j.get('description') or '')[:140]) + '</small>') if j.get('description') else ''}"
            f"{edit_form}</td>"
            f"<td class=\"acts\">{' '.join(btns)} {link} <small>{esc((j['error'] or '')[:120])}</small></td></tr>"
        )

    acc_opts = ['<option value="">Tous les comptes</option>'] + [
        f'<option value="{esc(a["name"])}"{" selected" if account == a["name"] else ""}>{esc(a["name"])}</option>'
        for a in st["accounts"]
    ]
    st_values = ["", "pending_review", "queued", "running", "done", "failed", "rejected", "cancelled", "expired"]
    st_opts = [
        f'<option value="{v}"{" selected" if (status or "") == v else ""}>{v or "Tous les statuts"}</option>'
        for v in st_values
    ]

    style = (
        "body{font:14px system-ui,sans-serif;margin:24px;color:#222;background:#fafafa}"
        "table{border-collapse:collapse;margin-bottom:24px;width:100%;background:#fff}"
        "td,th{border-bottom:1px solid #e5e5e5;padding:8px;text-align:left;vertical-align:top}"
        "th{background:#f2f2f2}.top{display:flex;justify-content:space-between;align-items:center}"
        ".filters{display:flex;gap:8px;margin-bottom:12px;align-items:center}"
        ".btn{padding:4px 8px;border:1px solid #ccc;border-radius:4px;background:#fff;cursor:pointer;font-size:12px}"
        ".btn-ok{background:#e8f5e9;border-color:#66bb6a}.btn-pri{background:#e3f2fd;border-color:#42a5f5}"
        ".btn-err{background:#ffebee;border-color:#ef5350}.acts{white-space:nowrap}"
        ".st{padding:2px 6px;border-radius:4px;font-size:12px;background:#eee}"
        ".st-pending_review{background:#fff3cd;color:#856404}.st-done{background:#d4edda;color:#155724}"
        ".st-failed,.st-rejected{background:#f8d7da;color:#721c24}.st-queued{background:#d1ecf1;color:#0c5460}"
        "details.edit{margin-top:6px}details.edit input,details.edit textarea{display:block;width:100%;margin:4px 0;padding:4px;box-sizing:border-box}"
        "video{border-radius:6px;background:#000}.warn{color:#b26a00;font-weight:600}"
    )
    script = """<script>
async function act(url){
  const r = await fetch(url, {method:'POST'});
  const data = await r.json().catch(()=>({}));
  if(!r.ok){ alert(data.detail || ('Erreur ' + r.status)); return; }
  if(data.detail){ alert((data.ok ? '✔ ' : '✘ ') + data.detail); }
  location.reload();
}
async function saveClip(ev, clipId){
  ev.preventDefault();
  const f = ev.target;
  const tags = f.hashtags.value.split(',').map(s=>s.trim()).filter(Boolean);
  const r = await fetch('/api/clips/' + clipId, {
    method:'PATCH', headers:{'Content-Type':'application/json'},
    body: JSON.stringify({title:f.title.value, hook:f.hook.value, description:f.description.value, hashtags:tags,
                          youtube_title:f.youtube_title.value, tiktok_caption:f.tiktok_caption.value,
                          instagram_caption:f.instagram_caption.value})
  });
  if(!r.ok){ alert('Erreur ' + r.status); return false; }
  location.reload();
  return false;
}
</script>"""
    analytics_summary = pub.store.analytics_summary()
    top_rows = []
    for t in pub.store.top_performers(limit=10, account=account or None):
        link = f'<a href="{esc(t["url"])}" target="_blank">voir</a>' if t.get("url") else ""
        top_rows.append(
            f"<tr><td>{esc(t['account'])}</td><td>{t['score']:.0f}</td><td>{esc(t['title'] or '')}</td>"
            f"<td>{t['views']}</td><td>{t['likes']}</td><td>{t['comments']}</td><td>{link}</td></tr>"
        )
    buckets_html = " · ".join(
        f"Score {esc(b['bucket'])} : {b['avg_views']} vues moy. ({b['clips']} clips)"
        for b in analytics_summary.get("by_score", [])
    )
    analytics_html = (
        '<div class="top"><h2>Performances (Analytics)</h2>'
        '<button class="btn" onclick="act(\'/api/analytics/refresh\')">Rafraîchir analytics</button></div>'
        f"<p>Suivis : {analytics_summary['tracked']} · Vues : {analytics_summary['views']} · "
        f"Likes : {analytics_summary['likes']} · Commentaires : {analytics_summary['comments']}"
        + (f" · Métriques indisponibles : {analytics_summary['unavailable']}" if analytics_summary.get("unavailable")
           else "")
        + (f"<br><small>{buckets_html}</small>" if buckets_html else "")
        + "</p>"
        + (
            "<table><tr><th>Compte</th><th>Score IA</th><th>Titre</th><th>Vues</th>"
            "<th>Likes</th><th>Com.</th><th></th></tr>" + "".join(top_rows) + "</table>"
            if top_rows else ""
        )
    )

    return (
        f"<!doctype html><meta charset=utf-8><title>videocam</title><style>{style}</style>"
        f'<div class="top"><h1>videocam — publication</h1>'
        f'<form method="post" action="/logout"><button class="btn" type="submit">Déconnexion</button></form></div>'
        + "<p><strong>PC de rendu</strong> : "
        + (" · ".join(_worker_line(w, st["now"]) for w in st["workers"]) or "aucun PC appairé")
        + ' · <a href="/dashboard/worker">gérer, appairer, config centrale</a></p>'
        + (f"<p>Quota YouTube du projet : {st['youtube_quota']['uploads']}/{st['youtube_quota']['uploads_limit']} "
           "envois aujourd'hui (remis à zéro à minuit, heure du Pacifique)</p>"
           if any(a["platform"] == "youtube" for a in st["accounts"]) else "")
        + ("<h2>À faire de ton côté (détecté)</h2><ul>" + "".join(
            f'<li>{"⚠" if x["status"] == "required" else "✔"} {html.escape(x["text"])} '
            f'<a href="{x["link"]}" target="_blank" rel="noopener">démarche</a>'
            f'<br><small>{html.escape(x.get("evidence") or "")}</small></li>' for x in st["audits"]) + "</ul>"
           if st["audits"] else "")
        + f"<p>Stock minimal : {st['backlog_days']} jour(s) · Bibliothèque : {st['library']['clips']} clip(s), "
        f"{st['library']['bytes'] / 1024 ** 3:.2f} / {st['library']['max_bytes'] / 1024 ** 3:.0f} Go, "
        f"conservés {st['library']['retention_days']:g} jours</p>"
        "<table><tr><th>Compte</th><th>Plateforme</th><th>État</th><th>En file</th><th>À valider</th>"
        "<th>Publiés</th><th>Échecs</th><th>Prochain créneau</th><th>Dernière erreur</th><th>Statistiques</th>"
        "<th>Actions</th></tr>"
        + "".join(rows) + "</table>"
        + '<form class="filters" onsubmit="return addAccount(this)"><strong>Ajouter un compte :</strong>'
          '<select name="platform"><option value="youtube">YouTube</option><option value="tiktok">TikTok</option>'
          '<option value="instagram">Instagram</option></select>'
          '<input name="name" placeholder="nom (ex. tiktok-fr)" required pattern="[a-z0-9][a-z0-9_-]{1,39}">'
          '<button class="btn btn-ok" type="submit">Ajouter et connecter</button></form>'
          "<script>async function addAccount(f){const r=await fetch('/api/accounts',{method:'POST',"
          "headers:{'Content-Type':'application/json'},body:JSON.stringify({name:f.name.value,platform:f.platform.value})});"
          "const d=await r.json();if(!r.ok){alert(d.detail||'erreur');return false;}location.href=d.connect;return false;}"
          "</script>"
        + analytics_html
        + "<h2>Clips &amp; jobs</h2>"
        f'<form class="filters" method="get" action="/dashboard">'
        f'<select name="account">{"".join(acc_opts)}</select>'
        f'<select name="status">{"".join(st_opts)}</select>'
        f'<button class="btn" type="submit">Filtrer</button>'
        f'<a class="btn" href="/dashboard?status=pending_review">À valider</a>'
        f'<a class="btn" href="/dashboard">Réinitialiser</a></form>'
        "<table><tr><th>Aperçu</th><th>Date</th><th>Compte</th><th>État</th><th>Score</th>"
        "<th>Clip &amp; métadonnées</th><th>Actions</th></tr>" + "".join(recent) + "</table>"
        + script
    )


class PairRequest(BaseModel):
    code: str
    name: str = "pc"


class ConfigBody(BaseModel):
    yaml: str


@app.post("/telegram/webhook")
def telegram_webhook(update: dict = Body(...), x_telegram_bot_api_secret_token: str = Header(default=""),
                     pub: Publisher = Depends(get_publisher)) -> dict:
    if not hmac.compare_digest(x_telegram_bot_api_secret_token, pub.telegram_secret()):
        raise HTTPException(401, "secret Telegram invalide")
    pub.handle_telegram(update)
    return {"ok": True}


@app.post("/api/worker/pairing-code", dependencies=[Depends(check_token)])
def worker_pairing_code(pub: Publisher = Depends(get_publisher)) -> dict:
    return pub.pairing_code()


@app.post("/api/worker/pair")
def worker_pair(body: PairRequest, request: Request, pub: Publisher = Depends(get_publisher)) -> dict:
    ip = request.client.host if request.client else "inconnue"
    wait = pub.login_limiter.retry_after(ip)
    if wait > 0:
        raise HTTPException(429, f"trop d'essais, réessaie dans {math.ceil(wait)} s")
    try:
        return pub.pair(body.code, body.name)
    except HTTPException:
        pub.login_limiter.record_failure(ip)
        raise


@app.post("/api/worker/heartbeat")
def worker_heartbeat(request: Request, state: dict = Body(...), authorization: str = Header(default=""),
                     pub: Publisher = Depends(get_publisher)) -> dict:
    worker = _worker_from_token(request, authorization, pub)
    if worker is None:
        if not _is_authenticated(request, authorization):
            raise HTTPException(401, "jeton invalide")
        worker = pub.legacy_worker(str(state.get("name") or "pc"))
    pub.store.worker_heartbeat(worker["id"], state, pub.clock())
    pub.relay_worker_alerts(worker, state)
    return {"ok": True, "worker_id": worker["id"], "config_version": pub.worker_config()["version"]}


@app.get("/api/worker/config", dependencies=[Depends(check_worker)])
def get_worker_config(pub: Publisher = Depends(get_publisher)) -> dict:
    return pub.worker_config()


@app.put("/api/worker/config", dependencies=[Depends(check_token)])
def put_worker_config(body: ConfigBody, pub: Publisher = Depends(get_publisher)) -> dict:
    return pub.set_worker_config(body.yaml)


@app.post("/api/worker/config/seed", dependencies=[Depends(check_worker)])
def seed_worker_config(body: ConfigBody, pub: Publisher = Depends(get_publisher)) -> dict:
    return pub.set_worker_config(body.yaml, seed=True)


@app.post("/api/workers/{worker_id}/revoke", dependencies=[Depends(check_token)])
def revoke_worker(worker_id: str, pub: Publisher = Depends(get_publisher)) -> dict:
    if not pub.store.revoke_worker(worker_id):
        raise HTTPException(404, "PC inconnu")
    return {"ok": True}


def _ago(ts: float | None, now: float) -> str:
    if not ts:
        return "jamais"
    s = max(0, int(now - ts))
    return f"il y a {s // 60} min" if s < 3600 else (f"il y a {s // 3600} h" if s < 86400 else f"il y a {s // 86400} j")


def _worker_line(w: dict, now: float) -> str:
    esc = html.escape
    hb = w.get("heartbeat") or {}
    if not w["online"]:
        state = f"<strong>hors ligne</strong> (vu {_ago(w['last_seen'], now)})" if w["last_seen"] else "jamais connecté"
    elif hb.get("state") == "processing":
        state = f"en ligne · traite « {esc(str(hb.get('video') or '?'))} »"
    elif hb.get("state") == "paused_backlog":
        state = "en ligne · en pause (stock suffisant)"
    else:
        state = "en ligne · en attente de vidéos"
    return f"{esc(w['name'])} : {state}"


@app.get("/dashboard/worker", response_class=HTMLResponse)
def worker_page(request: Request, pub: Publisher = Depends(get_publisher)):
    if not _is_authenticated(request):
        return RedirectResponse(f"/login?next={quote(request.url.path, safe='/')}", status_code=303)
    esc = html.escape
    now = pub.clock()
    rows = []
    for w in pub.workers_status(now):
        hb = w.get("heartbeat") or {}
        extra = " · ".join(x for x in (
            f"version {esc(str(hb['version']))}" if hb.get("version") else "",
            f"config {esc(str(hb.get('config_version') or 'locale'))}",
            f"{hb['unshipped']} clip(s) à envoyer" if hb.get("unshipped") else "",
        ) if x)
        problems = "".join(f"<br><small>⚠ {esc(str(hb[k]))}</small>" for k in ("config_error", "last_error") if hb.get(k))
        srcs = hb.get("sources") or []
        if srcs:
            problems += "<br><small>Sources (rendement = clips par vidéo × score) : " + " · ".join(
                f"{esc(str(x.get('source')))} {x.get('yield')} ({x.get('done', 0)} vid., {x.get('clips', 0)} clips"
                + (f", {x['skipped']} écartées" if x.get("skipped") else "") + ")" for x in srcs[:8]) + "</small>"
        rows.append(f"<tr><td>{_worker_line(w, now)}<br><small>{extra}</small>{problems}</td>"
                    f'<td><button class="btn" onclick="revoke(\'{esc(w["id"])}\')">Révoquer</button></td></tr>')
    cfg = pub.worker_config()
    return (
        "<!doctype html><meta charset=utf-8><title>videocam — PC de rendu</title>"
        "<style>body{font:15px system-ui;margin:2rem;max-width:860px}table{border-collapse:collapse;width:100%}"
        "td{border-bottom:1px solid #ddd;padding:.5rem}.btn{padding:.4rem .8rem}textarea{width:100%;height:28rem;"
        "font:13px ui-monospace,monospace}code{background:#f3f3f3;padding:.2rem .4rem}</style>"
        "<p><a href='/dashboard'>← tableau de bord</a></p><h1>PC de rendu</h1>"
        + ("<table>" + "".join(rows) + "</table>" if rows else "<p>Aucun PC appairé.</p>")
        + '<p><button class="btn" onclick="pairCode()">Appairer un PC</button> <span id="pair"></span></p>'
        "<h2>Config centrale</h2><p>Appliquée par chaque PC à son prochain tour (sources, découpage, rendu…). "
        "Les réglages propres à une machine restent dans son <code>config.yaml</code> : dossiers locaux, GPU "
        "(<code>transcribe.device</code>, <code>render.encoder</code>), cookies, musique de fond, adresse du VPS.</p>"
        f'<p><small>Version : {esc(str(cfg["version"] or "aucune (le premier PC proposera la sienne)"))}</small></p>'
        f'<textarea id="cfg">{esc(cfg["yaml"])}</textarea>'
        '<p><button class="btn" onclick="saveCfg()">Enregistrer la config</button> <span id="msg"></span></p>'
        "<script>"
        "async function pairCode(){const r=await fetch('/api/worker/pairing-code',{method:'POST'});const d=await r.json();"
        "document.getElementById('pair').innerHTML='Sur le PC (valable 15 min) : <code>'+d.command+'</code>';}"
        "async function saveCfg(){const r=await fetch('/api/worker/config',{method:'PUT',headers:{'Content-Type':"
        "'application/json'},body:JSON.stringify({yaml:document.getElementById('cfg').value})});const d=await r.json();"
        "document.getElementById('msg').textContent=r.ok?'Enregistrée (version '+d.version+')':(d.detail||'erreur');}"
        "async function revoke(id){if(!confirm('Révoquer ce PC ? Il devra être réappairé.'))return;"
        "await fetch('/api/workers/'+id+'/revoke',{method:'POST'});location.reload();}"
        "</script>"
    )


class AccountCreate(BaseModel):
    name: str
    platform: str


@app.get("/api/accounts", dependencies=[Depends(check_token)])
def list_accounts(pub: Publisher = Depends(get_publisher)) -> list[dict]:
    return [{"name": r["name"], "platform": r["platform"], "settings": r["settings"], "profile": r["profile"],
             "source": r["source"], "configured": bool(r["configured"]),
             "connected": platforms.is_connected(AccountConfig.model_validate(r["settings"]), pub.store)}
            for r in pub.store.account_rows()]


@app.post("/api/accounts", dependencies=[Depends(check_token)])
def create_account(body: AccountCreate, pub: Publisher = Depends(get_publisher)) -> dict:
    account = pub.create_account(body.name.strip(), body.platform)
    return {"ok": True, "account": account.name, "connect": f"/oauth/{account.name}/start"}


@app.patch("/api/accounts/{name}", dependencies=[Depends(check_token)])
def patch_account(name: str, changes: dict, pub: Publisher = Depends(get_publisher)) -> dict:
    return {"ok": True, "settings": pub.update_account(name, changes).model_dump(mode="json")}


@app.delete("/api/accounts/{name}", dependencies=[Depends(check_token)])
def remove_account(name: str, pub: Publisher = Depends(get_publisher)) -> dict:
    return {"ok": True, "cancelled_jobs": pub.delete_account(name)}


SETTINGS_FIELDS = [  # (clé, libellé, type) affichés dans la page de réglages
    ("enabled", "Actif", "bool"), ("niche", "Niche (vide = tous les clips ; sinon seulement ceux de cette niche, séparées par des virgules)",
                 "str"),
    ("languages", "Langues des clips (vide = toutes)", "list"), ("timezone", "Fuseau horaire", "str"),
    ("slots", "Créneaux HH:MM (vide = répartis dans la plage)", "list"), ("window", "Plage horaire", "list"),
    ("max_per_day", "Publications max par jour", "int"), ("require_approval", "Validation avant publication", "bool"),
    ("caption_suffix", "Ajout aux légendes", "str"),
    ("watermark", "Filigrane propre au compte (ex. @moncompte ; le PC rend une variante)", "str"),
    ("music", "Musique de fond (banque du PC, selon l'humeur du clip)", "bool"),
    ("subtitles_lang", "Sous-titres et légendes traduits dans cette langue (ex. en ; vide = langue du clip)", "str"),
    ("ramp_up_days", "Démarrage en douceur : jours pour atteindre le maximum par jour (0 = tout de suite)", "int"),
    ("trial_posts", "Période d'essai : premières publications en privé", "int"),
    ("learn_slots", "Créneaux appris (heures qui font le plus de vues, dès 20 publications mesurées)", "bool"),
]
PLATFORM_FIELDS = {
    "youtube": [("privacy", "Confidentialité (public, unlisted, private)", "str")],
    "tiktok": [("tiktok_mode", "Mode (direct, inbox)", "str"), ("privacy_level", "Visibilité TikTok", "str")],
    "instagram": [("share_to_feed", "Aussi dans le fil", "bool")],
}


@app.get("/dashboard/accounts/{name}", response_class=HTMLResponse)
def account_page(name: str, request: Request, setup: int = 0, pub: Publisher = Depends(get_publisher)):
    if not _is_authenticated(request):
        return RedirectResponse(f"/login?next={quote(request.url.path, safe='/')}", status_code=303)
    row = pub.store.account_row(name)
    if row is None or row["deleted"]:
        raise HTTPException(404, "compte inconnu")
    esc = html.escape
    st = row["settings"]
    prof = row["profile"] or {}
    inputs = []
    for key, label, kind in SETTINGS_FIELDS + PLATFORM_FIELDS.get(row["platform"], []):
        val = st.get(key)
        if setup and key == "enabled":
            val = True
        if kind == "bool":
            field = (f'<select name="{key}" data-kind="bool"><option value="true"{" selected" if val else ""}>oui</option>'
                     f'<option value="false"{"" if val else " selected"}>non</option>'
                     + ('<option value=""' + (" selected" if val is None else "") + ">réglage global</option>"
                        if key == "require_approval" else "") + "</select>")
        else:
            shown = ", ".join(val) if isinstance(val, (list, tuple)) else ("" if val is None else str(val))
            field = f'<input name="{key}" data-kind="{kind}" value="{esc(shown)}">'
        inputs.append(f"<label>{esc(label)}<br>{field}</label>")
    who = esc(str(prof.get("username") or prof.get("display_name") or "profil non lu").lstrip("@"))
    head = ("<p><strong>Étape 3/3</strong> : vérifie les réglages préremplis puis enregistre pour activer le "
            "compte.</p>" if setup else "")
    return (
        f"<!doctype html><meta charset=utf-8><title>videocam — {esc(name)}</title>"
        "<style>body{font:15px system-ui;margin:2rem;max-width:720px}label{display:block;margin:.6rem 0}"
        "input,select{width:100%;padding:.35rem}.btn{padding:.4rem .8rem;margin-right:.5rem}</style>"
        f"<p><a href='/dashboard'>← tableau de bord</a></p><h1>{esc(name)} <small>({row['platform']} · @{who})</small></h1>"
        + head + '<form onsubmit="return save(this)">' + "".join(inputs)
        + '<button class="btn" type="submit">Enregistrer</button>'
        f'<a class="btn" href="/oauth/{esc(name)}/start">Reconnecter</a>'
        '<button class="btn" type="button" onclick="del()">Supprimer le compte</button></form>'
        "<script>"
        "function conv(i){const k=i.dataset.kind,v=i.value.trim();if(k==='bool')return v===''?null:v==='true';"
        "if(k==='int')return parseInt(v,10);if(k==='list')return v?v.split(',').map(x=>x.trim()).filter(Boolean):(i.name==='languages'?null:[]);return v;}"
        f"async function save(f){{const b={{}};for(const i of f.querySelectorAll('[name]'))b[i.name]=conv(i);"
        f"const r=await fetch('/api/accounts/{esc(name)}',{{method:'PATCH',headers:{{'Content-Type':'application/json'}},body:JSON.stringify(b)}});"
        "const d=await r.json();if(!r.ok){alert(d.detail||'erreur');return false;}location.href='/dashboard';return false;}"
        f"async function del(){{if(!confirm('Supprimer {esc(name)} ? Ses clips en attente seront annulés.'))return;"
        f"const r=await fetch('/api/accounts/{esc(name)}',{{method:'DELETE'}});if(r.ok)location.href='/dashboard';}}"
        "</script>"
    )


def _redirect_uri(pub: Publisher, platform: str) -> str:
    return f"{pub.cfg.public_base_url.rstrip('/')}/oauth/{platform}/callback"


@app.get("/oauth/{name}/start")
def oauth_start(name: str, request: Request, pub: Publisher = Depends(get_publisher)):
    if not _is_authenticated(request):
        return RedirectResponse(f"/login?next={quote(request.url.path, safe='/')}", status_code=303)
    account = pub.cfg.account(name)
    if account is None:
        raise HTTPException(404, "compte inconnu (ajoute-le depuis le tableau de bord)")
    if not platforms.env_ready(account.platform):
        raise HTTPException(400, f"identifiants de l'app {account.platform} absents de l'environnement du VPS")
    state = secrets.token_urlsafe(24)
    pub.store.save_state(state, account.name)
    return RedirectResponse(platforms.authorize_url(account, _redirect_uri(pub, account.platform), state))


@app.get("/oauth/{platform}/callback", response_class=HTMLResponse)
def oauth_callback(platform: str, code: str = "", state: str = "", error: str = "",
                   pub: Publisher = Depends(get_publisher)):
    if error or not code:
        raise HTTPException(400, f"autorisation refusée : {error or 'pas de code'}")
    account = pub.cfg.account(pub.store.pop_state(state) or "")
    if account is None or account.platform != platform:
        raise HTTPException(400, "state OAuth invalide ou expiré")
    token = platforms.exchange_code(account, code, _redirect_uri(pub, platform))
    pub.store.save_token(account.name, token)
    try:
        profile = pub.refresh_profile(account)
    except platforms.NotProfessionalError as exc:
        pub.store.delete_token(account.name)  # inutilisable pour publier : on ne garde rien
        return HTMLResponse(f"<h1>{html.escape(account.name)} non connecté</h1><p>{html.escape(str(exc))}</p>"
                            '<p><a href="/dashboard">Retour au tableau de bord</a></p>', status_code=400)
    pub.store.resume_account(account.name)
    pub.store.set_analytics_state(account.name, None)  # nouveaux droits : l'ancienne erreur ne vaut plus
    row = pub.store.account_row(account.name)
    if row is not None and not row["configured"]:  # ajouté depuis le dashboard : étape 3, les réglages
        return RedirectResponse(f"/dashboard/accounts/{account.name}?setup=1", status_code=303)
    check = pub.check(account)
    who = html.escape(str((profile or {}).get("username") or (profile or {}).get("display_name")
                          or token.get("username") or account.name))
    verdict = "✅ prêt à publier" if check["ok"] else "⚠️ connecté mais pas encore utilisable"
    return (f"<h1>{html.escape(account.name)} connecté</h1><p>Compte : {who}</p>"
            f"<p>{verdict} — {html.escape(check['detail'])}</p><p>Tu peux fermer cet onglet.</p>")
