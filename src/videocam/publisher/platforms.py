"""Clients des API officielles de publication : YouTube Data API v3, TikTok Content Posting API,
Instagram API (connexion Instagram). Chaque `publish_*` renvoie {"id": ..., "url": ...}
ou lève une exception (le worker gère les nouvelles tentatives).
"""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from urllib.parse import urlencode

import httpx

from ..config import InstagramPublish, TikTokPublish, YouTubePublish, require_env
from .store import Store

log = logging.getLogger(__name__)


class PermanentError(RuntimeError):
    """Erreur qui ne sert à rien de retenter (contenu refusé, compte non autorisé...)."""


# =============================================================================== YouTube

YOUTUBE_SCOPES = ["https://www.googleapis.com/auth/youtube.upload"]


def publish_youtube(path: Path, title: str, description: str, tags: list[str], cfg: YouTubePublish) -> dict:
    from google.oauth2.credentials import Credentials
    from googleapiclient.discovery import build
    from googleapiclient.errors import HttpError
    from googleapiclient.http import MediaFileUpload

    creds = Credentials(
        token=None,
        refresh_token=require_env("YOUTUBE_REFRESH_TOKEN"),
        client_id=require_env("YOUTUBE_CLIENT_ID"),
        client_secret=require_env("YOUTUBE_CLIENT_SECRET"),
        token_uri="https://oauth2.googleapis.com/token",
        scopes=YOUTUBE_SCOPES,
    )
    youtube = build("youtube", "v3", credentials=creds, cache_discovery=False)
    body = {
        "snippet": {"title": title, "description": description, "tags": tags, "categoryId": cfg.category_id},
        "status": {"privacyStatus": cfg.privacy, "selfDeclaredMadeForKids": False},
    }
    media = MediaFileUpload(str(path), mimetype="video/mp4", chunksize=8 * 1024 * 1024, resumable=True)
    request = youtube.videos().insert(part="snippet,status", body=body, media_body=media)
    response = None
    try:
        while response is None:
            _, response = request.next_chunk(num_retries=3)
    except HttpError as exc:
        if exc.resp.status in (400, 403):
            raise PermanentError(f"YouTube a refusé l'upload : {exc}") from exc
        raise
    video_id = response["id"]
    return {"id": video_id, "url": f"https://youtube.com/shorts/{video_id}"}


# =============================================================================== TikTok

TIKTOK_API = "https://open.tiktokapis.com"
TIKTOK_SCOPES = "user.info.basic,video.publish"


def tiktok_authorize_url(redirect_uri: str, state: str) -> str:
    params = {"client_key": require_env("TIKTOK_CLIENT_KEY"), "scope": TIKTOK_SCOPES,
              "response_type": "code", "redirect_uri": redirect_uri, "state": state}
    return "https://www.tiktok.com/v2/auth/authorize/?" + urlencode(params)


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
            "refresh_expires_at": now + tok.get("refresh_expires_in", 31536000)}


def tiktok_exchange_code(code: str, redirect_uri: str) -> dict:
    return _tiktok_token_request({"code": code, "grant_type": "authorization_code", "redirect_uri": redirect_uri})


def _tiktok_access_token(store: Store) -> str:
    tok = store.get_token("tiktok")
    if not tok:
        raise PermanentError("TikTok non connecté : ouvrir /oauth/tiktok/start")
    if tok["expires_at"] - time.time() < 300:
        tok = _tiktok_token_request({"grant_type": "refresh_token", "refresh_token": tok["refresh_token"]})
        store.save_token("tiktok", tok)
    return tok["access_token"]


def _tiktok_post(client: httpx.Client, path: str, payload: dict) -> dict:
    r = client.post(path, json=payload)
    body = r.json() if r.content else {}
    err = (body.get("error") or {})
    if r.status_code >= 400 or err.get("code") not in (None, "ok"):
        msg = f"TikTok {path} -> {r.status_code} {err.get('code')} {err.get('message')}"
        if err.get("code") in {"spam_risk_too_many_posts", "rate_limit_exceeded", "reached_active_user_cap",
                               "internal_error"}:
            raise RuntimeError(msg)
        raise PermanentError(msg)
    return body.get("data", {})


def publish_tiktok(path: Path, caption: str, cfg: TikTokPublish, store: Store) -> dict:
    token = _tiktok_access_token(store)
    size = path.stat().st_size
    if size <= 64 * 1024 * 1024:
        chunk_size, total_chunks = size, 1
    else:
        chunk_size = 10 * 1024 * 1024
        total_chunks = size // chunk_size  # le dernier morceau absorbe le reste
    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json; charset=UTF-8"}
    with httpx.Client(base_url=TIKTOK_API, headers=headers, timeout=60) as client:
        creator = _tiktok_post(client, "/v2/post/publish/creator_info/query/", {})
        options = creator.get("privacy_level_options") or []
        if options and cfg.privacy_level not in options:
            raise PermanentError(f"niveau de confidentialité {cfg.privacy_level} refusé, options : {options}")
        init = _tiktok_post(client, "/v2/post/publish/video/init/", {
            "post_info": {
                "title": caption[:2200],
                "privacy_level": cfg.privacy_level,
                "disable_comment": cfg.disable_comment,
                "disable_duet": cfg.disable_duet,
                "disable_stitch": cfg.disable_stitch,
                "video_cover_timestamp_ms": 1000,
            },
            "source_info": {"source": "FILE_UPLOAD", "video_size": size,
                            "chunk_size": chunk_size, "total_chunk_count": total_chunks},
        })
        publish_id, upload_url = init["publish_id"], init["upload_url"]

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

        deadline = time.time() + 600
        while time.time() < deadline:
            status = _tiktok_post(client, "/v2/post/publish/status/fetch/", {"publish_id": publish_id})
            state = status.get("status")
            if state == "PUBLISH_COMPLETE":
                post_ids = status.get("publicaly_available_post_id") or []
                return {"id": str(post_ids[0]) if post_ids else publish_id, "publish_id": publish_id,
                        "privacy": cfg.privacy_level}
            if state == "FAILED":
                raise PermanentError(f"TikTok a rejeté la vidéo : {status.get('fail_reason')}")
            time.sleep(5)
    raise RuntimeError(f"TikTok : traitement toujours en cours après 10 min (publish_id={publish_id})")


# =============================================================================== Instagram

IG_GRAPH = "https://graph.instagram.com"
IG_SCOPES = "instagram_business_basic,instagram_business_content_publish"


def instagram_authorize_url(redirect_uri: str, state: str) -> str:
    params = {"client_id": require_env("INSTAGRAM_APP_ID"), "redirect_uri": redirect_uri,
              "response_type": "code", "scope": IG_SCOPES, "state": state}
    return "https://www.instagram.com/oauth/authorize?" + urlencode(params)


def instagram_exchange_code(code: str, redirect_uri: str, api_version: str) -> dict:
    r = httpx.post("https://api.instagram.com/oauth/access_token", timeout=30, data={
        "client_id": require_env("INSTAGRAM_APP_ID"), "client_secret": require_env("INSTAGRAM_APP_SECRET"),
        "grant_type": "authorization_code", "redirect_uri": redirect_uri, "code": code})
    r.raise_for_status()
    body = r.json()
    short = (body.get("data") or [body])[0]["access_token"]
    r = httpx.get(f"{IG_GRAPH}/access_token", timeout=30, params={
        "grant_type": "ig_exchange_token", "client_secret": require_env("INSTAGRAM_APP_SECRET"),
        "access_token": short})
    r.raise_for_status()
    long = r.json()
    me = httpx.get(f"{IG_GRAPH}/{api_version}/me", timeout=30,
                   params={"fields": "user_id,username", "access_token": long["access_token"]}).json()
    return {"access_token": long["access_token"], "expires_at": time.time() + long.get("expires_in", 5184000),
            "user_id": str(me.get("user_id") or me.get("id")), "username": me.get("username")}


def _instagram_token(store: Store) -> dict:
    tok = store.get_token("instagram")
    if not tok:
        raise PermanentError("Instagram non connecté : ouvrir /oauth/instagram/start")
    if tok["expires_at"] - time.time() < 10 * 86400:  # jeton longue durée : 60 jours, on renouvelle avant
        r = httpx.get(f"{IG_GRAPH}/refresh_access_token", timeout=30,
                      params={"grant_type": "ig_refresh_token", "access_token": tok["access_token"]})
        r.raise_for_status()
        new = r.json()
        tok |= {"access_token": new["access_token"], "expires_at": time.time() + new.get("expires_in", 5184000)}
        store.save_token("instagram", tok)
    return tok


def publish_instagram(video_url: str, caption: str, cfg: InstagramPublish, store: Store) -> dict:
    tok = _instagram_token(store)
    base = f"{IG_GRAPH}/{cfg.api_version}"
    auth = {"access_token": tok["access_token"]}
    with httpx.Client(timeout=60) as client:
        r = client.post(f"{base}/{tok['user_id']}/media", data={
            **auth, "media_type": "REELS", "video_url": video_url, "caption": caption[:2200],
            "share_to_feed": str(cfg.share_to_feed).lower()})
        if r.status_code >= 400:
            raise PermanentError(f"création du conteneur Instagram refusée : {r.text[:500]}")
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

        r = client.post(f"{base}/{tok['user_id']}/media_publish", data={**auth, "creation_id": container})
        if r.status_code >= 400:
            raise RuntimeError(f"publication Instagram : {r.text[:500]}")
        media_id = r.json()["id"]
        link = client.get(f"{base}/{media_id}", params={**auth, "fields": "permalink"}).json().get("permalink")
    return {"id": media_id, "url": link}


def env_ready(platform: str) -> bool:
    needed = {
        "youtube": ["YOUTUBE_CLIENT_ID", "YOUTUBE_CLIENT_SECRET", "YOUTUBE_REFRESH_TOKEN"],
        "tiktok": ["TIKTOK_CLIENT_KEY", "TIKTOK_CLIENT_SECRET"],
        "instagram": ["INSTAGRAM_APP_ID", "INSTAGRAM_APP_SECRET"],
    }[platform]
    return all(os.environ.get(k) for k in needed)
