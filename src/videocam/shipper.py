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
        if not token:
            raise RuntimeError(f"{cfg.token_env} doit contenir le jeton partagé avec le VPS")
        self.cfg = cfg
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

    def check(self) -> list[dict]:
        r = self.client.get("/api/check", timeout=120)
        r.raise_for_status()
        return r.json()
