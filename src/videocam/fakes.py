"""Faux serveurs YouTube, TikTok et Instagram (et leurs écrans d'autorisation OAuth) pour tester tout le
parcours sans compte réel : test de bout en bout en CI, ou démonstration locale avec `videocam fake-platforms`
et `VIDEOCAM_FAKE_PLATFORMS=http://127.0.0.1:9100` sur le publisher.

Ils reproduisent les échanges utilisés par videocam (jetons, envoi par morceaux, conteneurs Instagram,
statut de publication TikTok) et gardent la trace de chaque publication dans `FakePlatforms.published`.
"""

from __future__ import annotations

import json
import secrets
import threading
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlencode, urlparse


@dataclass
class FakePlatforms:
    host: str = "127.0.0.1"
    port: int = 0
    tiktok_audited: bool = False          # False : seule la visibilité SELF_ONLY est proposée (app non auditée)
    youtube_verified: bool = True         # False : YouTube met en privé les vidéos demandées publiques
    published: list[dict] = field(default_factory=list)
    requests: list[str] = field(default_factory=list)
    _server: ThreadingHTTPServer | None = None
    _sessions: dict = field(default_factory=dict)
    _containers: dict = field(default_factory=dict)

    @property
    def url(self) -> str:
        assert self._server is not None, "serveur non démarré"
        return f"http://{self.host}:{self._server.server_address[1]}"

    def start(self) -> "FakePlatforms":
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):  # silencieux
                pass

            def do_GET(self):
                fake._dispatch(self, "GET")

            def do_POST(self):
                fake._dispatch(self, "POST")

            def do_PUT(self):
                fake._dispatch(self, "PUT")

        self._server = ThreadingHTTPServer((self.host, self.port), Handler)
        threading.Thread(target=self._server.serve_forever, name="fake-platforms", daemon=True).start()
        return self

    def stop(self) -> None:
        if self._server:
            self._server.shutdown()
            self._server.server_close()

    # ------------------------------------------------------------------ routage
    def _dispatch(self, h: BaseHTTPRequestHandler, method: str) -> None:
        parsed = urlparse(h.path)
        path, query = parsed.path, {k: v[0] for k, v in parse_qs(parsed.query).items()}
        length = int(h.headers.get("Content-Length") or 0)
        raw = h.rfile.read(length) if length else b""
        self.requests.append(f"{method} {path}")
        form: dict = {}
        ctype = h.headers.get("Content-Type", "")
        if "application/json" in ctype and raw:
            form = json.loads(raw)
        elif "form" in ctype and raw:
            form = {k: v[0] for k, v in parse_qs(raw.decode()).items()}
        try:
            status, body, headers = self._route(method, path, query, form, raw, h.headers)
        except KeyError as exc:
            status, body, headers = 404, {"error": {"message": f"inconnu : {exc}"}}, {}
        h.send_response(status)
        for k, v in headers.items():
            h.send_header(k, v)
        data = json.dumps(body).encode() if body is not None else b""
        h.send_header("Content-Type", "application/json")
        h.send_header("Content-Length", str(len(data)))
        h.end_headers()
        h.wfile.write(data)

    def _route(self, method, path, query, form, raw, headers):
        ok = {"code": "ok", "message": ""}
        # --- écrans d'autorisation OAuth : accord immédiat, retour vers l'application
        if path == "/fake/authorize":
            target = f"{query['redirect_uri']}?{urlencode({'code': 'code-' + secrets.token_hex(4), 'state': query['state']})}"
            return 302, None, {"Location": target}
        # --- Google / YouTube
        if path == "/google/token":
            body = {"access_token": "ya29.faux", "expires_in": 3600, "token_type": "Bearer"}
            if form.get("grant_type") == "authorization_code":
                body["refresh_token"] = "1//faux-refresh"
            return 200, body, {}
        if path == "/upload/youtube/v3/videos" and method == "POST":
            sid = secrets.token_hex(6)
            self._sessions[sid] = {"meta": form, "data": b"", "size": int(headers.get("X-Upload-Content-Length") or 0)}
            return 200, {}, {"Location": f"{self.url}/upload/session/{sid}"}
        if path.startswith("/upload/session/") and method == "PUT":
            sess = self._sessions[path.rsplit("/", 1)[1]]
            if raw:
                sess["data"] += raw
            if len(sess["data"]) < sess["size"]:
                return 308, None, {"Range": f"bytes=0-{len(sess['data']) - 1}"} if sess["data"] else {}
            asked = sess["meta"]["status"]["privacyStatus"]
            privacy = "private" if not self.youtube_verified and asked != "private" else asked
            vid = "yt" + secrets.token_hex(4)
            self.published.append({"platform": "youtube", "id": vid, "title": sess["meta"]["snippet"]["title"],
                                   "privacy": privacy, "bytes": len(sess["data"])})
            return 201, {"id": vid, "snippet": sess["meta"]["snippet"], "status": {"privacyStatus": privacy}}, {}
        if path == "/youtube/v3/channels":
            return 200, {"items": [{"id": "UCfaux", "snippet": {"title": "Chaîne de test", "customUrl": "@chaine_test"}}]}, {}
        if path == "/youtube/v3/videos":
            ids = query.get("id", "").split(",")
            return 200, {"items": [{"id": i, "statistics": {"viewCount": "1234", "likeCount": "56",
                                                             "commentCount": "7"}} for i in ids if i]}, {}
        # --- TikTok
        if path == "/tiktok/v2/oauth/token/":
            return 200, {"access_token": "act.faux", "refresh_token": "rft.faux", "open_id": "open-faux",
                         "expires_in": 86400, "refresh_expires_in": 31536000,
                         "scope": "user.info.basic,video.publish,video.list"}, {}
        if path == "/tiktok/v2/user/info/":
            return 200, {"data": {"user": {"open_id": "open-faux", "display_name": "Compte TikTok de test"}}, "error": ok}, {}
        if path == "/tiktok/v2/post/publish/creator_info/query/":
            options = ["PUBLIC_TO_EVERYONE", "MUTUAL_FOLLOW_FRIENDS", "SELF_ONLY"] if self.tiktok_audited else ["SELF_ONLY"]
            return 200, {"data": {"privacy_level_options": options, "max_video_post_duration_sec": 600}, "error": ok}, {}
        if path in ("/tiktok/v2/post/publish/video/init/", "/tiktok/v2/post/publish/inbox/video/init/"):
            pid = "p_" + secrets.token_hex(4)
            info = form.get("post_info") or {}
            self._sessions[pid] = {"meta": info, "data": b"", "inbox": "inbox" in path}
            return 200, {"data": {"publish_id": pid, "upload_url": f"{self.url}/tiktok/upload/{pid}"}, "error": ok}, {}
        if path.startswith("/tiktok/upload/") and method == "PUT":
            self._sessions[path.rsplit("/", 1)[1]]["data"] += raw
            return 201, {}, {}
        if path == "/tiktok/v2/post/publish/status/fetch/":
            pid = form["publish_id"]
            sess = self._sessions[pid]
            if not sess.get("done"):
                sess["done"] = True
                self.published.append({"platform": "tiktok", "id": pid, "title": sess["meta"].get("title"),
                                       "privacy": sess["meta"].get("privacy_level"), "bytes": len(sess["data"]),
                                       "cover_ms": sess["meta"].get("video_cover_timestamp_ms"),
                                       "inbox": sess["inbox"]})
            status = "SEND_TO_USER_INBOX" if sess["inbox"] else "PUBLISH_COMPLETE"
            public = [] if sess["inbox"] or not self.tiktok_audited else [int(secrets.randbits(40))]
            return 200, {"data": {"status": status, "publicaly_available_post_id": public}, "error": ok}, {}
        # --- Instagram
        if path == "/ig-oauth/access_token":
            return 200, {"data": [{"access_token": "ig-court", "user_id": "17841",
                                   "permissions": "instagram_business_basic,instagram_business_content_publish"}]}, {}
        if path == "/ig/access_token" or path == "/ig/refresh_access_token":
            return 200, {"access_token": "ig-long", "token_type": "bearer", "expires_in": 5184000}, {}
        parts = path.split("/")  # /ig/<version>/<objet>[/<arête>]
        if len(parts) >= 4 and parts[1] == "ig":
            obj, edge = parts[3], (parts[4] if len(parts) > 4 else "")
            if obj == "me":
                return 200, {"user_id": "17841", "id": "17841", "username": "compte_test",
                             "account_type": "MEDIA_CREATOR"}, {}
            if edge == "content_publishing_limit":
                used = sum(1 for p in self.published if p["platform"] == "instagram")
                return 200, {"data": [{"quota_usage": used, "config": {"quota_total": 50}}]}, {}
            if edge == "media" and method == "POST":
                cid = "c_" + secrets.token_hex(4)
                self._containers[cid] = form
                return 200, {"id": cid}, {}
            if edge == "media_publish":
                cont = self._containers[form["creation_id"]]
                mid = "m_" + secrets.token_hex(4)
                self.published.append({"platform": "instagram", "id": mid, "title": cont.get("caption", "")[:80],
                                       "video_url": cont.get("video_url"), "thumb_offset": cont.get("thumb_offset"),
                                       "trial": bool(cont.get("trial_params"))})
                return 200, {"id": mid}, {}
            if obj in self._containers:
                return 200, {"status_code": "FINISHED", "status": "Finished: Media has been uploaded"}, {}
            if obj.startswith("m_"):
                return 200, {"permalink": f"https://www.instagram.com/reel/{obj}/"}, {}
        raise KeyError(f"{method} {path}")
