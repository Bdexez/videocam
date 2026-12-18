"""Envoi des clips rendus du PC vers le publisher (VPS), authentifié par jeton partagé."""

from __future__ import annotations

import json
import os
from pathlib import Path

import httpx

from .config import ShipperConfig


class Shipper:
    def __init__(self, cfg: ShipperConfig):
        if not cfg.vps_url:
            raise ValueError("L’envoi nécessite une URL de VPS")
        token = os.environ.get(cfg.token_env)
        if cfg.token_env == "VIDEOCAM_TOKEN":  # réglage par défaut : jeton d'API dédié s'il existe
            token = os.environ.get("VIDEOCAM_API_TOKEN") or token
        if not token:
            raise RuntimeError(f"{cfg.token_env} (ou VIDEOCAM_API_TOKEN) doit contenir le jeton d'API du VPS")
        self.cfg = cfg
        self._platforms: dict[str, str] | None = None
        self.client = httpx.Client(
            base_url=cfg.vps_url.rstrip("/"),
            headers={"Authorization": f"Bearer {token}"},
            timeout=httpx.Timeout(30, write=600),
        )

    def send(self, path: Path, meta_json: str) -> dict:
        meta = json.loads(meta_json)
        if not meta.get("accounts"):
            meta["accounts"] = self.cfg.targets()
        with path.open("rb") as f:
            r = self.client.post(
                "/api/clips",
                data={"meta": json.dumps(meta, ensure_ascii=False)},
                files={"file": (path.name, f, "video/mp4")},
            )
        r.raise_for_status()
        return r.json()

    def status(self) -> dict:
        r = self.client.get("/api/status", timeout=15)
        r.raise_for_status()
        return r.json()

    def platforms_for(self, targets: list[str]) -> set[str]:
        """Plateformes visées par une liste de comptes ou de plateformes (toutes si inconnu)."""
        names = {"youtube", "tiktok", "instagram"}
        if not targets:
            return names
        if self._platforms is None:
            try:
                self._platforms = {a["name"]: a["platform"] for a in self.status().get("accounts", [])}
            except Exception:
                self._platforms = {}
        out: set[str] = set()
        for t in targets:
            if t in names:
                out.add(t)
            elif t in self._platforms:
                out.add(self._platforms[t])
            else:
                return names  # compte inconnu : on applique les contraintes de toutes les plateformes
        return out

    def check(self) -> list[dict]:
        r = self.client.get("/api/check", timeout=120)
        r.raise_for_status()
        return r.json()

    def smoke_upload(self, path: Path, account: str, privacy: str = "private",
                     publish_instagram: bool = False) -> dict:
        """Upload de test sur un compte (privé / non répertorié) : le VPS répond quand c'est fini."""
        with path.open("rb") as f:
            r = self.client.post(
                f"/api/accounts/{account}/smoke-upload",
                data={"privacy": privacy, "publish_instagram": str(publish_instagram).lower()},
                files={"file": (path.name, f, "video/mp4")},
                timeout=httpx.Timeout(30, read=1500, write=600),
            )
        if r.status_code in (400, 404):
            return {"ok": False, "account": account, "detail": r.json().get("detail", r.text)}
        r.raise_for_status()
        return r.json()
