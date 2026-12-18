"""Clients des API officielles de publication : YouTube Data API v3, TikTok Content Posting API,
Instagram API (connexion Instagram). Chaque `publish_*` renvoie {"id": ..., "url": ...} ou lève :

- PermanentError : ce clip ne passera jamais sur ce compte (contenu refusé...) -> abandon du job ;
- AccountError   : le compte est bloqué (quota, jeton expiré, anti-spam...) -> pause du compte,
                   le clip reste en file ;
- toute autre exception : erreur passagère -> nouvel essai plus tard.

Les statistiques (`fetch_metrics`) lèvent `MetricsError` : droit manquant, jeton refusé, clé absente...

Les jetons sont stockés par compte dans la base du publisher, ce qui permet plusieurs comptes par plateforme.
"""

from __future__ import annotations

import json
import logging
import os
import time
from datetime import datetime, timedelta
from pathlib import Path
from urllib.parse import urlencode
from zoneinfo import ZoneInfo

import httpx

from ..config import AccountConfig, require_env
from .store import Store

log = logging.getLogger(__name__)


class PermanentError(RuntimeError):
    """Erreur qui ne sert à rien de retenter pour ce clip (contenu refusé...)."""


class AccountError(RuntimeError):
    """Le compte ne peut plus publier pour l'instant : on le met en pause sans pénaliser le clip."""

    def __init__(self, message: str, pause_s: float = 3600, reconnect: bool = False):
        super().__init__(message)
        self.pause_s = pause_s
        self.reconnect = reconnect


class MetricsError(RuntimeError):
    """Statistiques indisponibles pour ce compte ; `reconnect` : il faut refaire la connexion OAuth
    (droit manquant ou jeton refusé). `partial` : métriques déjà récupérées avant l'erreur."""

    def __init__(self, message: str, reconnect: bool = False, partial: dict | None = None):
        super().__init__(message)
        self.reconnect = reconnect
        self.partial: dict[str, dict[str, int]] = partial or {}

    @property
    def user_message(self) -> str:
        return f"reconnexion nécessaire : {self}" if self.reconnect else str(self)


def _until_pacific_midnight() -> float:
    """Les quotas de l'API YouTube se réinitialisent à minuit, heure du Pacifique."""
    now = datetime.now(ZoneInfo("America/Los_Angeles"))
    reset = (now + timedelta(days=1)).replace(hour=0, minute=5, second=0, microsecond=0)
    return (reset - now).total_seconds()


# =============================================================================== YouTube

YOUTUBE_SCOPES = ["https://www.googleapis.com/auth/youtube.upload"]
# Demandés à la connexion : youtube.readonly en plus pour lire la chaîne connectée (channels.list mine=true).
# Les rafraîchissements gardent YOUTUBE_SCOPES : un jeton accordé avant n'a que le droit d'upload.
YOUTUBE_AUTH_SCOPES = [*YOUTUBE_SCOPES, "https://www.googleapis.com/auth/youtube.readonly"]
GOOGLE_AUTH = "https://accounts.google.com/o/oauth2/v2/auth"
GOOGLE_TOKEN = "https://oauth2.googleapis.com/token"
YOUTUBE_UPLOAD_API = "https://www.googleapis.com/upload/youtube/v3/videos"
YOUTUBE_CHANNELS_API = "https://www.googleapis.com/youtube/v3/channels"
YOUTUBE_CHUNK = 8 * 1024 * 1024          # envoi par morceaux : multiple de 256 Ko (protocole « resumable »)


def youtube_authorize_url(redirect_uri: str, state: str) -> str:
    params = {"client_id": require_env("YOUTUBE_CLIENT_ID"), "redirect_uri": redirect_uri,
              "response_type": "code", "scope": " ".join(YOUTUBE_AUTH_SCOPES), "access_type": "offline",
              "prompt": "consent", "include_granted_scopes": "true", "state": state}
    return f"{GOOGLE_AUTH}?{urlencode(params)}"


def youtube_exchange_code(code: str, redirect_uri: str) -> dict:
    r = httpx.post(GOOGLE_TOKEN, timeout=30, data={
        "code": code, "client_id": require_env("YOUTUBE_CLIENT_ID"),
        "client_secret": require_env("YOUTUBE_CLIENT_SECRET"), "redirect_uri": redirect_uri,
        "grant_type": "authorization_code"})
    r.raise_for_status()
    tok = r.json()
    if not tok.get("refresh_token"):
        raise RuntimeError("Google n'a pas renvoyé de refresh token (révoque l'accès de l'app puis recommence)")
    return {"refresh_token": tok["refresh_token"], "connected_at": time.time()}


def _youtube_refresh_token(account: AccountConfig, store: Store) -> str:
    tok = store.get_token(account.name)
    if tok and tok.get("refresh_token"):
        return tok["refresh_token"]
    if account.refresh_token_env and os.environ.get(account.refresh_token_env):
        return os.environ[account.refresh_token_env]
    raise AccountError(f"YouTube non connecté : ouvrir /oauth/{account.name}/start", pause_s=6 * 3600, reconnect=True)


def _youtube_error_reason(exc) -> str:
    try:
        body = json.loads(exc.content.decode())
        return (body.get("error", {}).get("errors") or [{}])[0].get("reason", "")
    except Exception:
        return ""


def _youtube_raise(r: httpx.Response, what: str) -> None:
    """Classe une erreur de l'API YouTube : compte en pause (quota, jeton, débit), refus définitif ou passager."""
    if r.status_code < 400:
        return
    try:
        err = r.json().get("error", {})
        reason = (err.get("errors") or [{}])[0].get("reason", "")
        message = err.get("message") or ""
    except ValueError:
        reason, message = "", r.text[:300]
    status = r.status_code
    if reason in {"quotaExceeded", "dailyLimitExceeded"}:
        raise AccountError(f"quota YouTube épuisé ({reason})", _until_pacific_midnight())
    if reason == "uploadLimitExceeded":
        raise AccountError("limite d'uploads YouTube atteinte pour la chaîne", 12 * 3600)
    if reason in {"rateLimitExceeded", "userRateLimitExceeded"} or status == 429:
        raise AccountError(f"YouTube limite le débit ({reason})", 1800)
    if status == 401 or reason in {"authError", "youtubeSignupRequired", "forbidden"}:
        raise AccountError(f"compte YouTube non autorisé ({reason or status})", 6 * 3600, reconnect=True)
    if status >= 500 or status == 404:  # 404 : session d'envoi expirée, on recommencera
        raise RuntimeError(f"{what} : YouTube {status} {reason}".strip())
    raise PermanentError(f"YouTube a refusé l'upload ({reason}) : {message}")


def _next_offset(r: httpx.Response) -> int:
    rng = r.headers.get("Range")
    return int(rng.rsplit("-", 1)[1]) + 1 if rng else 0


def _youtube_send(client: httpx.Client, session: str, path: Path, size: int, headers: dict,
                  retries: int = 5) -> dict:
    """Envoie le fichier par morceaux ; après une coupure, demande où reprendre (Content-Range: bytes */N)."""
    offset, failures = 0, 0
    with path.open("rb") as f:
        while True:
            f.seek(offset)
            chunk = f.read(YOUTUBE_CHUNK)
            try:
                r = client.put(session, content=chunk, headers={
                    **headers, "Content-Type": "video/mp4",
                    "Content-Range": f"bytes {offset}-{offset + len(chunk) - 1}/{size}"})
            except httpx.TransportError:
                r = None
            if r is not None and r.status_code in (200, 201):
                return r.json()
            if r is not None and r.status_code == 308:
                offset, failures = _next_offset(r), 0
                continue
            if r is not None and r.status_code < 500:
                _youtube_raise(r, "envoi YouTube")
            failures += 1
            if failures > retries:
                raise RuntimeError("envoi YouTube interrompu après plusieurs essais")
            time.sleep(min(30, 2 ** failures))
            q = client.put(session, content=b"", headers={**headers, "Content-Range": f"bytes */{size}"})
            if q.status_code in (200, 201):
                return q.json()
            if q.status_code != 308:
                _youtube_raise(q, "reprise de l'envoi YouTube")
            offset = _next_offset(q)


def publish_youtube(path: Path, texts: dict, account: AccountConfig, store: Store) -> dict:
    """Envoi par le protocole « resumable » de l'API YouTube Data (videos.insert)."""
    headers = {"Authorization": f"Bearer {_youtube_access_token(account, store)}"}
    body = {
        "snippet": {"title": texts["title"], "description": texts["description"], "tags": texts["tags"],
                    "categoryId": account.category_id},
        "status": {"privacyStatus": account.privacy, "selfDeclaredMadeForKids": False},
    }
    size = path.stat().st_size
    with httpx.Client(timeout=httpx.Timeout(60, write=600)) as client:
        r = client.post(YOUTUBE_UPLOAD_API, params={"uploadType": "resumable", "part": "snippet,status"},
                        json=body, headers={**headers, "X-Upload-Content-Length": str(size),
                                            "X-Upload-Content-Type": "video/mp4"})
        _youtube_raise(r, "ouverture de l'envoi YouTube")
        response = _youtube_send(client, r.headers["Location"], path, size, headers)
    video_id = response["id"]
    return {"id": video_id, "url": f"https://youtube.com/shorts/{video_id}",
            "privacy": (response.get("status") or {}).get("privacyStatus"), "requested_privacy": account.privacy}


def pacific_day(now: float | None = None) -> str:
    """Jour du quota YouTube (remis à zéro à minuit, heure du Pacifique)."""
    when = datetime.fromtimestamp(now, ZoneInfo("America/Los_Angeles")) if now else datetime.now(
        ZoneInfo("America/Los_Angeles"))
    return when.strftime("%Y-%m-%d")


# =============================================================================== TikTok

TIKTOK_API = "https://open.tiktokapis.com"
TIKTOK_AUTH = "https://www.tiktok.com/v2/auth/authorize/"
TIKTOK_SCOPES = "user.info.basic,video.publish,video.list"           # mode direct
TIKTOK_INBOX_SCOPES = "user.info.basic,video.upload,video.list"      # mode brouillon (inbox)
TIKTOK_POST_SCOPE = {"direct": "video.publish", "inbox": "video.upload"}
TIKTOK_METRICS_SCOPE = "video.list"          # Display API : /v2/video/query/ (vues, likes, commentaires)
TIKTOK_INBOX_MAX_PENDING = 5                 # brouillons non publiés au plus par 24 h (sinon 403)
TIKTOK_ACCOUNT_ERRORS = {
    "spam_risk_too_many_posts": 6 * 3600,
    "spam_risk_user_banned_from_posting": 24 * 3600,
    "reached_active_user_cap": 6 * 3600,
    "rate_limit_exceeded": 1800,
    "unaudited_client_can_only_post_to_private_accounts": 24 * 3600,
    "spam_risk_too_many_pending_share": 6 * 3600,   # inbox : 5 brouillons pas encore publiés sur 24 h
}
TIKTOK_AUTH_ERRORS = {"access_token_invalid", "scope_not_authorized", "scope_permission_missed"}
TIKTOK_NO_POST_ID = "pas d'identifiant public TikTok (app non auditée ou post privé)"


def tiktok_scopes(account: AccountConfig) -> str:
    return TIKTOK_INBOX_SCOPES if account.tiktok_mode == "inbox" else TIKTOK_SCOPES


def tiktok_authorize_url(redirect_uri: str, state: str, scopes: str = TIKTOK_SCOPES) -> str:
    params = {"client_key": require_env("TIKTOK_CLIENT_KEY"), "scope": scopes,
              "response_type": "code", "redirect_uri": redirect_uri, "state": state}
    return TIKTOK_AUTH + "?" + urlencode(params)


def _tiktok_token_request(data: dict) -> dict:
    data = {"client_key": require_env("TIKTOK_CLIENT_KEY"),
            "client_secret": require_env("TIKTOK_CLIENT_SECRET"), **data}
    r = httpx.post(f"{TIKTOK_API}/v2/oauth/token/", data=data, timeout=30)
    r.raise_for_status()
    tok = r.json()
    if "access_token" not in tok:
        raise RuntimeError(f"échange de jeton TikTok refusé : {tok}")
    now = time.time()
    return {"access_token": tok["access_token"], "refresh_token": tok["refresh_token"],
            "open_id": tok.get("open_id"), "expires_at": now + tok.get("expires_in", 86400),
            "refresh_expires_at": now + tok.get("refresh_expires_in", 31536000),
            "scopes": _split_scopes(tok.get("scope"))}


def _split_scopes(raw) -> list[str]:
    if isinstance(raw, (list, tuple)):
        return [str(x).strip() for x in raw if str(x).strip()]
    return [x.strip() for x in str(raw or "").replace(" ", ",").split(",") if x.strip()]


def tiktok_exchange_code(code: str, redirect_uri: str) -> dict:
    return _tiktok_token_request({"code": code, "grant_type": "authorization_code", "redirect_uri": redirect_uri})


def _tiktok_access_token(account: AccountConfig, store: Store) -> str:
    tok = store.get_token(account.name)
    if not tok:
        raise AccountError(f"TikTok non connecté : ouvrir /oauth/{account.name}/start", 6 * 3600, reconnect=True)
    if tok["expires_at"] - time.time() < 300:
        try:
            new = _tiktok_token_request({"grant_type": "refresh_token", "refresh_token": tok["refresh_token"]})
        except (httpx.HTTPStatusError, RuntimeError) as exc:
            raise AccountError(f"renouvellement du jeton TikTok impossible : {exc}", 6 * 3600, reconnect=True) from exc
        if not new.get("scopes") and "scopes" in tok:
            new["scopes"] = tok["scopes"]          # le renouvellement garde les droits accordés
        tok = new
        store.save_token(account.name, tok)
    return tok["access_token"]


def _tiktok_post(client: httpx.Client, path: str, payload: dict) -> dict:
    r = client.post(path, json=payload)
    body = r.json() if r.content else {}
    err = (body.get("error") or {})
    code = err.get("code")
    if r.status_code >= 400 or code not in (None, "ok"):
        msg = f"TikTok {path} -> {r.status_code} {code} {err.get('message')}"
        if code in TIKTOK_ACCOUNT_ERRORS:
            raise AccountError(msg, TIKTOK_ACCOUNT_ERRORS[code])
        if code in TIKTOK_AUTH_ERRORS or r.status_code == 401:
            raise AccountError(msg, 6 * 3600, reconnect=True)
        if code == "internal_error" or r.status_code >= 500:
            raise RuntimeError(msg)
        raise PermanentError(msg)
    return body.get("data", {})


def tiktok_chunks(size: int) -> tuple[int, int]:
    """(taille de morceau, nombre de morceaux) selon les règles TikTok : 5-64 Mo, le dernier absorbe le reste."""
    if size <= 64 * 1024 * 1024:
        return size, 1
    chunk = 10 * 1024 * 1024
    return chunk, size // chunk


def _tiktok_upload_chunks(path: Path, upload_url: str, size: int, chunk_size: int, total_chunks: int) -> None:
    with path.open("rb") as f:
        for i in range(total_chunks):
            first = i * chunk_size
            last = size - 1 if i == total_chunks - 1 else first + chunk_size - 1
            f.seek(first)
            data = f.read(last - first + 1)
            r = httpx.put(upload_url, content=data, timeout=300, headers={
                "Content-Type": "video/mp4", "Content-Length": str(len(data)),
                "Content-Range": f"bytes {first}-{last}/{size}"})
            if r.status_code not in (200, 201, 206):
                raise RuntimeError(f"upload TikTok morceau {i + 1}/{total_chunks} : {r.status_code} {r.text[:300]}")


def _tiktok_headers(token: str) -> dict:
    return {"Authorization": f"Bearer {token}", "Content-Type": "application/json; charset=UTF-8"}


def publish_tiktok(path: Path, texts: dict, account: AccountConfig, store: Store, duration: float = 0.0) -> dict:
    if account.tiktok_mode == "inbox":
        return publish_tiktok_inbox(path, texts, account, store)
    token = _tiktok_access_token(account, store)
    size = path.stat().st_size
    chunk_size, total_chunks = tiktok_chunks(size)
    with httpx.Client(base_url=TIKTOK_API, headers=_tiktok_headers(token), timeout=60) as client:
        creator = _tiktok_post(client, "/v2/post/publish/creator_info/query/", {})
        options = creator.get("privacy_level_options") or []
        if options and account.privacy_level not in options:
            raise AccountError(f"niveau {account.privacy_level} refusé par TikTok, options : {options}", 24 * 3600)
        max_dur = creator.get("max_video_post_duration_sec")
        if max_dur and duration and duration > max_dur:
            raise PermanentError(f"clip de {duration:.0f}s > durée max TikTok du compte ({max_dur}s)")
        init = _tiktok_post(client, "/v2/post/publish/video/init/", {
            "post_info": {
                "title": texts["caption"][:2200],
                "privacy_level": account.privacy_level,
                "disable_comment": account.disable_comment or bool(creator.get("comment_disabled")),
                "disable_duet": account.disable_duet or bool(creator.get("duet_disabled")),
                "disable_stitch": account.disable_stitch or bool(creator.get("stitch_disabled")),
                "video_cover_timestamp_ms": int(texts.get("cover_ms") or 1000),  # image choisie par le PC
            },
            "source_info": {"source": "FILE_UPLOAD", "video_size": size,
                            "chunk_size": chunk_size, "total_chunk_count": total_chunks},
        })
        publish_id, upload_url = init["publish_id"], init["upload_url"]
        _tiktok_upload_chunks(path, upload_url, size, chunk_size, total_chunks)

        deadline = time.time() + 600
        while time.time() < deadline:
            status = _tiktok_post(client, "/v2/post/publish/status/fetch/", {"publish_id": publish_id})
            state = status.get("status")
            if state == "PUBLISH_COMPLETE":
                post_ids = status.get("publicaly_available_post_id") or []  # orthographe de l'API TikTok
                if post_ids:
                    return {"id": str(post_ids[0]), "publish_id": publish_id, "privacy": account.privacy_level,
                            "privacy_options": options}
                # App non auditée ou post privé : TikTok ne donne pas d'identifiant public, donc pas de stats.
                return {"id": None, "publish_id": publish_id, "privacy": account.privacy_level,
                        "metrics_unavailable": TIKTOK_NO_POST_ID, "privacy_options": options}
            if state == "FAILED":
                raise PermanentError(f"TikTok a rejeté la vidéo : {status.get('fail_reason')}")
            time.sleep(5)
    raise RuntimeError(f"TikTok : traitement toujours en cours après 10 min (publish_id={publish_id})")


def publish_tiktok_inbox(path: Path, texts: dict, account: AccountConfig, store: Store) -> dict:
    """Mode « inbox » : le clip est déposé dans les brouillons du créateur (notification dans l'appli),
    qui ajoute la légende, choisit la visibilité et publie. L'API n'accepte ni titre ni confidentialité :
    la légende est renvoyée dans le résultat pour être copiée depuis le tableau de bord ou la notification."""
    token = _tiktok_access_token(account, store)
    size = path.stat().st_size
    chunk_size, total_chunks = tiktok_chunks(size)
    with httpx.Client(base_url=TIKTOK_API, headers=_tiktok_headers(token), timeout=60) as client:
        init = _tiktok_post(client, "/v2/post/publish/inbox/video/init/", {
            "source_info": {"source": "FILE_UPLOAD", "video_size": size,
                            "chunk_size": chunk_size, "total_chunk_count": total_chunks},
        })
        publish_id, upload_url = init["publish_id"], init["upload_url"]
        _tiktok_upload_chunks(path, upload_url, size, chunk_size, total_chunks)
        deadline = time.time() + 600
        while time.time() < deadline:
            status = _tiktok_post(client, "/v2/post/publish/status/fetch/", {"publish_id": publish_id})
            state = status.get("status")
            if state in ("SEND_TO_USER_INBOX", "PUBLISH_COMPLETE"):
                post_ids = status.get("publicaly_available_post_id") or []
                if post_ids:  # le créateur a déjà publié depuis l'appli
                    return {"id": str(post_ids[0]), "publish_id": publish_id, "mode": "inbox", "draft": False}
                return {"id": None, "publish_id": publish_id, "mode": "inbox", "draft": True,
                        "caption": texts["caption"][:2200]}
            if state == "FAILED":
                raise PermanentError(f"TikTok a rejeté le brouillon : {status.get('fail_reason')}")
            time.sleep(5)
    raise RuntimeError(f"TikTok : brouillon toujours en traitement après 10 min (publish_id={publish_id})")


def tiktok_publish_status(account: AccountConfig, store: Store, publish_id: str) -> dict:
    """État d'un envoi (droit video.publish ou video.upload) : statut, identifiants publics, raison d'échec."""
    token = _tiktok_access_token(account, store)
    with httpx.Client(base_url=TIKTOK_API, headers=_tiktok_headers(token), timeout=30) as client:
        return _tiktok_post(client, "/v2/post/publish/status/fetch/", {"publish_id": publish_id})


# =============================================================================== Instagram

IG_GRAPH = "https://graph.instagram.com"
IG_AUTH = "https://www.instagram.com/oauth/authorize"
IG_OAUTH_TOKEN = "https://api.instagram.com/oauth/access_token"
IG_SCOPES = "instagram_business_basic,instagram_business_content_publish,instagram_business_manage_insights"
IG_METRICS_SCOPE = "instagram_business_manage_insights"   # GET /<media>/insights?metric=views
IG_PERMISSION_ERRORS = {10, 200}
IG_TOKEN_ERRORS = {190, 102}
IG_RATE_ERRORS = {4, 17, 32, 613, 9}


def instagram_authorize_url(redirect_uri: str, state: str) -> str:
    params = {"client_id": require_env("INSTAGRAM_APP_ID"), "redirect_uri": redirect_uri,
              "response_type": "code", "scope": IG_SCOPES, "state": state}
    return IG_AUTH + "?" + urlencode(params)


def instagram_exchange_code(code: str, redirect_uri: str, api_version: str) -> dict:
    r = httpx.post(IG_OAUTH_TOKEN, timeout=30, data={
        "client_id": require_env("INSTAGRAM_APP_ID"), "client_secret": require_env("INSTAGRAM_APP_SECRET"),
        "grant_type": "authorization_code", "redirect_uri": redirect_uri, "code": code})
    r.raise_for_status()
    body = r.json()
    first = (body.get("data") or [body])[0]
    short = first["access_token"]
    r = httpx.get(f"{IG_GRAPH}/access_token", timeout=30, params={
        "grant_type": "ig_exchange_token", "client_secret": require_env("INSTAGRAM_APP_SECRET"),
        "access_token": short})
    r.raise_for_status()
    long = r.json()
    me = httpx.get(f"{IG_GRAPH}/{api_version}/me", timeout=30,
                   params={"fields": "user_id,username", "access_token": long["access_token"]}).json()
    return {"access_token": long["access_token"], "expires_at": time.time() + long.get("expires_in", 5184000),
            "user_id": str(me.get("user_id") or me.get("id")), "username": me.get("username"),
            "scopes": _split_scopes(first.get("permissions"))}


def _instagram_token(account: AccountConfig, store: Store) -> dict:
    tok = store.get_token(account.name)
    if not tok:
        raise AccountError(f"Instagram non connecté : ouvrir /oauth/{account.name}/start", 6 * 3600, reconnect=True)
    if tok["expires_at"] < time.time():
        raise AccountError("jeton Instagram expiré : reconnecter le compte", 6 * 3600, reconnect=True)
    if tok["expires_at"] - time.time() < 10 * 86400:  # jeton longue durée : 60 jours, on renouvelle avant
        r = httpx.get(f"{IG_GRAPH}/refresh_access_token", timeout=30,
                      params={"grant_type": "ig_refresh_token", "access_token": tok["access_token"]})
        if r.status_code < 400:
            new = r.json()
            tok |= {"access_token": new["access_token"], "expires_at": time.time() + new.get("expires_in", 5184000)}
            store.save_token(account.name, tok)
        else:
            log.warning("renouvellement du jeton Instagram %s refusé : %s", account.name, r.text[:200])
    return tok


def _ig_raise(r: httpx.Response, what: str) -> None:
    if r.status_code < 400:
        return
    try:
        err = r.json().get("error", {})
    except ValueError:
        err = {}
    code = err.get("code")
    msg = f"{what} : {err.get('message') or r.text[:300]}"
    if code in IG_TOKEN_ERRORS:
        raise AccountError(msg, 6 * 3600, reconnect=True)
    if code in IG_RATE_ERRORS or r.status_code == 429:
        raise AccountError(msg, 3600)
    if r.status_code >= 500 or err.get("is_transient"):
        raise RuntimeError(msg)
    raise PermanentError(msg)


def publish_instagram(video_url: str, texts: dict, account: AccountConfig, store: Store,
                      publish: bool = True) -> dict:
    """`publish=False` : crée et fait traiter le conteneur Reels sans le publier (test d'upload ; Instagram
    n'a pas de mode privé, et un conteneur non publié expire seul au bout de 24 h)."""
    tok = _instagram_token(account, store)
    base = f"{IG_GRAPH}/{account.api_version}"
    auth = {"access_token": tok["access_token"]}
    with httpx.Client(timeout=60) as client:
        # Plafond de publications par API sur 24 h glissantes : on vérifie avant d'envoyer.
        r = client.get(f"{base}/{tok['user_id']}/content_publishing_limit",
                       params={**auth, "fields": "quota_usage,config"})
        if r.status_code < 400:
            data = (r.json().get("data") or [{}])[0]
            total = (data.get("config") or {}).get("quota_total")
            if total and data.get("quota_usage", 0) >= total:
                raise AccountError(f"plafond Instagram atteint ({data['quota_usage']}/{total} sur 24 h)", 3 * 3600)

        container_params = {**auth, "media_type": "REELS", "video_url": video_url,
                            "caption": texts["caption"][:2200], "share_to_feed": str(account.share_to_feed).lower()}
        if texts.get("cover_ms"):
            container_params["thumb_offset"] = str(int(texts["cover_ms"]))  # image de couverture choisie par le PC
        if texts.get("trial"):  # période d'essai : trial reel, montré aux non-abonnés ; à partager depuis l'appli
            container_params["trial_params"] = json.dumps({"graduation_strategy": "MANUAL"})
        r = client.post(f"{base}/{tok['user_id']}/media", data=container_params)
        _ig_raise(r, "création du conteneur Instagram")
        container = r.json()["id"]

        deadline = time.time() + 900
        while time.time() < deadline:
            st = client.get(f"{base}/{container}", params={**auth, "fields": "status_code,status"}).json()
            code = st.get("status_code")
            if code == "FINISHED":
                break
            if code in {"ERROR", "EXPIRED"}:
                raise PermanentError(f"Instagram n'a pas pu traiter la vidéo : {st.get('status')}")
            time.sleep(10)
        else:
            raise RuntimeError("Instagram : traitement toujours en cours après 15 min")
        if not publish:
            return {"id": container, "url": None, "container_only": True}

        r = client.post(f"{base}/{tok['user_id']}/media_publish", data={**auth, "creation_id": container})
        _ig_raise(r, "publication Instagram")
        media_id = r.json()["id"]
        link = client.get(f"{base}/{media_id}", params={**auth, "fields": "permalink"}).json().get("permalink")
    return {"id": media_id, "url": link}


# =============================================================================== commun

PLATFORM_ENV = {
    "youtube": ["YOUTUBE_CLIENT_ID", "YOUTUBE_CLIENT_SECRET"],
    "tiktok": ["TIKTOK_CLIENT_KEY", "TIKTOK_CLIENT_SECRET"],
    "instagram": ["INSTAGRAM_APP_ID", "INSTAGRAM_APP_SECRET"],
}


def env_ready(platform: str) -> bool:
    return all(os.environ.get(k) for k in PLATFORM_ENV[platform])


def is_connected(account: AccountConfig, store: Store) -> bool:
    tok = store.get_token(account.name)
    if account.platform == "youtube":
        return bool((tok and tok.get("refresh_token"))
                    or (account.refresh_token_env and os.environ.get(account.refresh_token_env)))
    return bool(tok)


def check_account(account: AccountConfig, store: Store) -> dict:
    """Vérifie, sans rien publier, que le compte est connecté et utilisable. Renvoie {"ok", "detail"}."""
    try:
        if account.platform == "youtube":
            from google.auth.exceptions import RefreshError
            from google.auth.transport.requests import Request
            from google.oauth2.credentials import Credentials

            creds = Credentials(token=None, refresh_token=_youtube_refresh_token(account, store),
                                client_id=require_env("YOUTUBE_CLIENT_ID"),
                                client_secret=require_env("YOUTUBE_CLIENT_SECRET"),
                                token_uri=GOOGLE_TOKEN, scopes=YOUTUBE_SCOPES)
            try:
                creds.refresh(Request())
            except RefreshError as exc:
                raise AccountError(f"jeton YouTube refusé : {exc}", reconnect=True) from exc
            return {"ok": True, "detail": "jeton YouTube valide (droit d'upload)"}
        if account.platform == "tiktok" and account.tiktok_mode == "inbox":
            return _check_tiktok_inbox(account, store)
        if account.platform == "tiktok":
            token = _tiktok_access_token(account, store)
            with httpx.Client(base_url=TIKTOK_API, timeout=30, headers=_tiktok_headers(token)) as c:
                info = _tiktok_post(c, "/v2/post/publish/creator_info/query/", {})
            options = info.get("privacy_level_options") or []
            ok = not options or account.privacy_level in options
            return {"ok": ok, "detail": f"@{info.get('creator_username')} · confidentialités {options}"
                    + ("" if ok else f" · {account.privacy_level} non autorisé"),
                    "max_duration_s": info.get("max_video_post_duration_sec")}
        tok = _instagram_token(account, store)
        base = f"{IG_GRAPH}/{account.api_version}"
        r = httpx.get(f"{base}/me", timeout=30, params={"fields": "user_id,username,account_type",
                                                         "access_token": tok["access_token"]})
        _ig_raise(r, "lecture du compte Instagram")
        me = r.json()
        r = httpx.get(f"{base}/{tok['user_id']}/content_publishing_limit", timeout=30,
                      params={"fields": "quota_usage,config", "access_token": tok["access_token"]})
        quota = (r.json().get("data") or [{}])[0] if r.status_code < 400 else {}
        used, total = quota.get("quota_usage"), (quota.get("config") or {}).get("quota_total")
        return {"ok": True, "detail": f"@{me.get('username')} ({me.get('account_type')}) · "
                                      f"publications API sur 24 h : {used}/{total}"}
    except (AccountError, PermanentError, RuntimeError, httpx.HTTPError) as exc:
        return {"ok": False, "detail": str(exc)}


def _check_tiktok_inbox(account: AccountConfig, store: Store) -> dict:
    """Mode inbox : creator_info demande video.publish, on vérifie le droit video.upload et le profil."""
    scopes = granted_scopes(account, store) or set()
    if "video.upload" not in scopes:
        raise AccountError("reconnexion nécessaire : droit video.upload (brouillons) non accordé", reconnect=True)
    token = _tiktok_access_token(account, store)
    with httpx.Client(base_url=TIKTOK_API, timeout=30, headers=_tiktok_headers(token)) as c:
        r = c.get("/v2/user/info/", params={"fields": "open_id,display_name"})
    body = r.json() if r.content else {}
    err = body.get("error") or {}
    if r.status_code >= 400 or err.get("code") not in (None, "ok"):
        raise AccountError(f"profil TikTok illisible : {r.status_code} {err.get('code')} {err.get('message')}",
                           reconnect=r.status_code == 401 or err.get("code") in TIKTOK_AUTH_ERRORS)
    user = (body.get("data") or {}).get("user") or {}
    detail = (f"{user.get('display_name') or user.get('open_id')} · mode brouillon (inbox) : "
              "les clips arrivent dans l'appli TikTok, à finaliser et publier à la main")
    if account.max_per_day > TIKTOK_INBOX_MAX_PENDING:
        detail += (f" · max_per_day={account.max_per_day} > {TIKTOK_INBOX_MAX_PENDING} brouillons en attente "
                   "permis par TikTok sur 24 h")
    return {"ok": True, "detail": detail}


def _youtube_access_token(account: AccountConfig, store: Store) -> str:
    """Jeton d'accès frais, sans imposer de scopes (ceux accordés à la connexion valent)."""
    r = httpx.post(GOOGLE_TOKEN, timeout=30, data={
        "client_id": require_env("YOUTUBE_CLIENT_ID"), "client_secret": require_env("YOUTUBE_CLIENT_SECRET"),
        "refresh_token": _youtube_refresh_token(account, store), "grant_type": "refresh_token"})
    if r.status_code >= 400:
        raise AccountError(f"jeton YouTube refusé, reconnecter le compte : {r.text[:200]}", 6 * 3600, reconnect=True)
    return str(r.json()["access_token"])


class NotProfessionalError(AccountError):
    """Compte Instagram personnel : l'API de publication n'accepte que les comptes professionnels."""

    def __init__(self, username: str | None, account_type: str | None):
        super().__init__(f"le compte Instagram @{username or '?'} n'est pas professionnel ({account_type or 'type inconnu'}) : "
                         "passe-le en compte Créateur ou Entreprise dans l'appli Instagram, puis reconnecte-le",
                         reconnect=True)
        self.username, self.account_type = username, account_type


IG_PROFESSIONAL = {"BUSINESS", "MEDIA_CREATOR"}


def fetch_profile(account: AccountConfig, store: Store) -> dict:
    """Profil du compte connecté : {"username", "display_name", "account_type"} (champs absents = None).
    Instagram : lève NotProfessionalError pour un compte non professionnel."""
    if account.platform == "youtube":
        r = httpx.get(YOUTUBE_CHANNELS_API, timeout=30,
                      params={"part": "snippet", "mine": "true"},
                      headers={"Authorization": f"Bearer {_youtube_access_token(account, store)}"})
        r.raise_for_status()
        item = (r.json().get("items") or [{}])[0]
        snip = item.get("snippet") or {}
        return {"username": snip.get("customUrl"), "display_name": snip.get("title"), "account_type": "channel",
                "id": item.get("id")}
    if account.platform == "tiktok":
        token = _tiktok_access_token(account, store)
        with httpx.Client(base_url=TIKTOK_API, timeout=30, headers=_tiktok_headers(token)) as c:
            r = c.get("/v2/user/info/", params={"fields": "open_id,display_name"})
        r.raise_for_status()
        user = (r.json().get("data") or {}).get("user") or {}
        return {"username": None, "display_name": user.get("display_name"), "account_type": None,
                "id": user.get("open_id")}
    tok = _instagram_token(account, store)
    r = httpx.get(f"{IG_GRAPH}/{account.api_version}/me", timeout=30,
                  params={"fields": "user_id,username,account_type", "access_token": tok["access_token"]})
    r.raise_for_status()
    me = r.json()
    kind = str(me.get("account_type") or "").upper()
    if kind not in IG_PROFESSIONAL:
        raise NotProfessionalError(me.get("username"), me.get("account_type"))
    return {"username": me.get("username"), "display_name": me.get("username"), "account_type": kind,
            "id": str(me.get("user_id") or "")}


def authorize_url(account: AccountConfig, redirect_uri: str, state: str) -> str:
    if account.platform == "tiktok":
        return tiktok_authorize_url(redirect_uri, state, tiktok_scopes(account))
    return {"youtube": youtube_authorize_url,
            "instagram": instagram_authorize_url}[account.platform](redirect_uri, state)


def exchange_code(account: AccountConfig, code: str, redirect_uri: str) -> dict:
    if account.platform == "youtube":
        return youtube_exchange_code(code, redirect_uri)
    if account.platform == "tiktok":
        return tiktok_exchange_code(code, redirect_uri)
    return instagram_exchange_code(code, redirect_uri, account.api_version)


# =============================================================================== analytics

YOUTUBE_VIDEOS_API = "https://www.googleapis.com/youtube/v3/videos"
METRICS_SCOPES = {"tiktok": TIKTOK_METRICS_SCOPE, "instagram": IG_METRICS_SCOPE}


def granted_scopes(account: AccountConfig, store: Store) -> set[str] | None:
    """Droits accordés lors de la connexion OAuth (None : jeton absent)."""
    tok = store.get_token(account.name)
    if not tok:
        return None
    return set(tok.get("scopes") or [])  # jeton antérieur sans « scopes » : connecté sans les droits analytics


def missing_metrics_scope(account: AccountConfig, store: Store) -> str | None:
    """Droit analytics manquant (TikTok, Instagram), sans appel réseau. YouTube passe par une clé API."""
    needed = METRICS_SCOPES.get(account.platform)
    scopes = granted_scopes(account, store)
    if needed is None or scopes is None:
        return None
    return None if needed in scopes else needed


def analytics_readiness(account: AccountConfig, store: Store, youtube_api_key: str | None) -> dict:
    """État des statistiques d'un compte, sans appel réseau : {"ok", "detail", "reconnect"}."""
    if account.platform == "youtube":
        if youtube_api_key:
            return {"ok": True, "detail": "statistiques publiques via la clé YOUTUBE_API_KEY", "reconnect": False}
        return {"ok": False, "reconnect": False,
                "detail": "clé YOUTUBE_API_KEY absente : statistiques YouTube indisponibles"}
    if not is_connected(account, store):
        return {"ok": False, "detail": "compte non connecté", "reconnect": True}
    missing = missing_metrics_scope(account, store)
    if missing:
        return {"ok": False, "reconnect": True, "detail": f"reconnexion nécessaire : droit {missing} non accordé"}
    return {"ok": True, "detail": f"droit {METRICS_SCOPES[account.platform]} accordé", "reconnect": False}


def _stats(views, likes, comments) -> dict[str, int]:
    return {"views": int(views or 0), "likes": int(likes or 0), "comments": int(comments or 0)}


def _youtube_metrics(ids: list[str], api_key: str | None) -> dict[str, dict[str, int]]:
    """Statistiques publiques (clé API) : le jeton OAuth `youtube.upload` ne permet pas de lire les vidéos.
    Les vidéos privées (projet non audité) n'apparaissent pas dans la réponse."""
    if not api_key:
        raise MetricsError("clé YOUTUBE_API_KEY absente : statistiques YouTube indisponibles")
    out: dict[str, dict[str, int]] = {}
    with httpx.Client(timeout=30) as client:
        for i in range(0, len(ids), 50):
            r = client.get(YOUTUBE_VIDEOS_API, params={"part": "statistics", "id": ",".join(ids[i: i + 50]),
                                                       "key": api_key})
            if r.status_code >= 400:
                try:
                    err = r.json().get("error", {})
                    reason = (err.get("errors") or [{}])[0].get("reason") or err.get("message")
                except ValueError:
                    reason = r.text[:200]
                raise MetricsError(f"API YouTube ({r.status_code} {reason}) : vérifie YOUTUBE_API_KEY", partial=out)
            for item in r.json().get("items") or []:
                st = item.get("statistics") or {}
                out[str(item["id"])] = _stats(st.get("viewCount"), st.get("likeCount"), st.get("commentCount"))
    return out


def _tiktok_metrics(account: AccountConfig, ids: list[str], store: Store) -> dict[str, dict[str, int]]:
    missing = missing_metrics_scope(account, store)
    if missing:
        raise MetricsError(f"droit {missing} non accordé", reconnect=True)
    out: dict[str, dict[str, int]] = {}
    try:
        token = _tiktok_access_token(account, store)
        headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json; charset=UTF-8"}
        with httpx.Client(base_url=TIKTOK_API, headers=headers, timeout=30) as client:
            for i in range(0, len(ids), 20):  # 20 identifiants au plus par requête
                data = _tiktok_post(client, "/v2/video/query/?fields=id,view_count,like_count,comment_count",
                                    {"filters": {"video_ids": ids[i: i + 20]}})
                for item in data.get("videos") or []:
                    out[str(item["id"])] = _stats(item.get("view_count"), item.get("like_count"),
                                                  item.get("comment_count"))
    except AccountError as exc:
        raise MetricsError(f"TikTok refuse la lecture des vidéos ({exc})", reconnect=exc.reconnect,
                           partial=out) from exc
    except (PermanentError, RuntimeError, httpx.HTTPError) as exc:
        raise MetricsError(f"TikTok : {exc}", partial=out) from exc
    return out


def _ig_error(r: httpx.Response) -> dict:
    try:
        return r.json().get("error", {}) or {}
    except ValueError:
        return {"message": r.text[:200]}


def _instagram_metrics(account: AccountConfig, ids: list[str], store: Store) -> dict[str, dict[str, int]]:
    missing = missing_metrics_scope(account, store)
    if missing:
        raise MetricsError(f"droit {missing} non accordé", reconnect=True)
    out: dict[str, dict[str, int]] = {}
    try:
        tok = _instagram_token(account, store)
    except AccountError as exc:
        raise MetricsError(str(exc), reconnect=exc.reconnect) from exc
    base = f"{IG_GRAPH}/{account.api_version}"
    auth = {"access_token": tok["access_token"]}
    with httpx.Client(timeout=30) as client:
        for mid in ids:
            r = client.get(f"{base}/{mid}", params={**auth, "fields": "like_count,comments_count"})
            if r.status_code >= 400:
                err = _ig_error(r)
                if err.get("code") in IG_TOKEN_ERRORS:
                    raise MetricsError(f"jeton Instagram refusé : {err.get('message')}", reconnect=True, partial=out)
                log.info("média Instagram %s illisible (%s), ignoré", mid, err.get("message"))
                continue  # média supprimé
            body = r.json()
            ri = client.get(f"{base}/{mid}/insights", params={**auth, "metric": "views"})
            if ri.status_code >= 400:
                err = _ig_error(ri)
                if err.get("code") in IG_PERMISSION_ERRORS | IG_TOKEN_ERRORS:
                    raise MetricsError(f"droit {IG_METRICS_SCOPE} refusé par Instagram ({err.get('message')})",
                                       reconnect=True, partial=out)
                log.info("insights Instagram indisponibles pour %s (%s), ignoré", mid, err.get("message"))
                continue
            views = 0
            for m in ri.json().get("data") or []:
                vals = m.get("values") or []
                if m.get("name", "views") == "views" and vals:
                    views = max(views, int(vals[0].get("value") or 0))
            out[str(mid)] = _stats(views, body.get("like_count"), body.get("comments_count"))
    return out


def fetch_metrics(account: AccountConfig, remote_ids: list[str], store: Store,
                  youtube_api_key: str | None = None) -> dict[str, dict[str, int]]:
    """Métriques (vues, likes, commentaires) des clips publiés d'un compte :
    `{remote_id: {"views", "likes", "comments"}}`. Lève `MetricsError` au lieu d'avaler les erreurs."""
    ids = [rid for rid in dict.fromkeys(remote_ids) if rid]
    if not ids:
        return {}
    if account.platform == "youtube":
        return _youtube_metrics(ids, youtube_api_key)
    if not is_connected(account, store):
        raise MetricsError("compte non connecté", reconnect=True)
    if account.platform == "tiktok":
        return _tiktok_metrics(account, ids, store)
    return _instagram_metrics(account, ids, store)


# =============================================================================== faux serveurs

URL_SETTINGS = ("GOOGLE_AUTH", "GOOGLE_TOKEN", "YOUTUBE_UPLOAD_API", "YOUTUBE_CHANNELS_API", "YOUTUBE_VIDEOS_API",
                "TIKTOK_API", "TIKTOK_AUTH", "IG_GRAPH", "IG_AUTH", "IG_OAUTH_TOKEN")


def use_base_url(base: str) -> dict[str, str]:
    """Redirige les trois plateformes vers des faux serveurs (videocam.fakes) : tests de bout en bout et
    démonstration locale. Renvoie les adresses d'origine (pour restore_urls)."""
    b = base.rstrip("/")
    saved = {k: globals()[k] for k in URL_SETTINGS}
    globals().update({
        "GOOGLE_AUTH": f"{b}/fake/authorize", "GOOGLE_TOKEN": f"{b}/google/token",
        "YOUTUBE_UPLOAD_API": f"{b}/upload/youtube/v3/videos", "YOUTUBE_CHANNELS_API": f"{b}/youtube/v3/channels",
        "YOUTUBE_VIDEOS_API": f"{b}/youtube/v3/videos", "TIKTOK_API": f"{b}/tiktok",
        "TIKTOK_AUTH": f"{b}/fake/authorize", "IG_GRAPH": f"{b}/ig", "IG_AUTH": f"{b}/fake/authorize",
        "IG_OAUTH_TOKEN": f"{b}/ig-oauth/access_token"})
    return saved


def restore_urls(saved: dict[str, str]) -> None:
    globals().update(saved)
