"""Alerting léger côté publisher : webhooks Discord, Telegram et générique JSON avec anti-spam."""

from __future__ import annotations

import logging
import os
import threading
import time
from typing import Callable

import httpx

from ..config import NotificationConfig

log = logging.getLogger("videocam.notify")


class Notifier:
    def __init__(self, cfg: NotificationConfig, clock: Callable[[], float] = time.time):
        self.cfg = cfg
        self.clock = clock
        self._lock = threading.Lock()
        self._last_sent: dict[str, float] = {}

    def _telegram_token(self) -> str | None:
        return os.environ.get(self.cfg.telegram_bot_token_env) or None

    @property
    def enabled(self) -> bool:
        return bool(
            self.cfg.webhook_url
            or self.cfg.discord_webhook_url
            or (self.cfg.telegram_chat_id and self._telegram_token())
        )

    def send(self, event: str, title: str, message: str, *, key: str | None = None,
             details: dict | None = None, bypass_cooldown: bool = False) -> bool:
        """Envoie une notification vers tous les canaux configurés. Ne lève jamais d'exception."""
        if not self.enabled:
            return False
        now = self.clock()
        dedup_key = key or f"{event}:{title}"
        cooldown_s = self.cfg.cooldown_minutes * 60.0
        with self._lock:
            last = self._last_sent.get(dedup_key)
            if not bypass_cooldown and last is not None and now - last < cooldown_s:
                return False
            self._last_sent[dedup_key] = now

        delivered = False
        if self.cfg.discord_webhook_url:
            delivered |= self._post(
                "discord",
                self.cfg.discord_webhook_url,
                {"content": f"**{title}**\n{message}"[:1950]},
            )
        if self.cfg.telegram_chat_id and (tg_token := self._telegram_token()):
            delivered |= self._post(
                "telegram",
                f"https://api.telegram.org/bot{tg_token}/sendMessage",
                {"chat_id": self.cfg.telegram_chat_id, "text": f"{title}\n{message}"[:4000]},
            )
        if self.cfg.webhook_url:
            delivered |= self._post(
                "webhook",
                self.cfg.webhook_url,
                {
                    "event": event,
                    "title": title,
                    "message": message,
                    "details": details or {},
                    "timestamp": now,
                },
            )
        return delivered

    # ------------------------------------------------------------------ Telegram : validation en un geste
    def telegram_ready(self) -> bool:
        return bool(self.cfg.telegram_approvals and self.cfg.telegram_chat_id and self._telegram_token())

    def telegram(self, method: str, payload: dict) -> dict | None:
        token = self._telegram_token()
        if not token:
            return None
        try:
            r = httpx.post(f"https://api.telegram.org/bot{token}/{method}", json=payload, timeout=10)
            data = r.json()
            if not data.get("ok"):
                log.warning("Telegram %s refusé : %s", method, str(data)[:200])
            return data
        except Exception as exc:
            log.warning("Telegram %s impossible : %s", method, exc)
            return None

    def send_approval(self, text: str, approve: str, reject: str, preview_url: str | None = None) -> bool:
        """Message avec deux boutons (données de rappel signées, 64 octets au plus) et un lien d'aperçu."""
        if not self.telegram_ready():
            return False
        keyboard = [[{"text": "✅ Publier", "callback_data": approve}, {"text": "❌ Refuser", "callback_data": reject}]]
        if preview_url:
            keyboard.append([{"text": "▶ Aperçu", "url": preview_url}])
        res = self.telegram("sendMessage", {"chat_id": self.cfg.telegram_chat_id, "text": text[:4000],
                                            "reply_markup": {"inline_keyboard": keyboard}})
        return bool(res and res.get("ok"))

    def _post(self, channel: str, url: str, payload: dict) -> bool:
        try:
            r = httpx.post(url, json=payload, timeout=10)
            if r.status_code >= 400:
                log.warning("notification %s refusée (%s) : %s", channel, r.status_code, r.text[:200])
                return False
            return True
        except Exception as exc:
            log.warning("notification %s impossible : %s", channel, exc)
            return False
