"""`videocam upgrade` : met à jour une installation clonée avec git (le PC), réinstalle le paquet, vérifie
qu'il se charge et redémarre le service, avec retour à la version précédente si quelque chose échoue.
Le VPS, installé sans git par install-vps.sh, se met à jour par deploy/update-vps.sh (workflow GitHub)."""

from __future__ import annotations

import logging
import re
import subprocess
import sys
from pathlib import Path

log = logging.getLogger(__name__)

SERVICES = {"worker": ["systemctl", "--user", "restart", "videocam-worker"],
            "publisher": ["systemctl", "restart", "videocam-publisher"]}
IMPORT_CHECK = {"worker": "import videocam.pipeline", "publisher": "import videocam.publisher.server"}
SAFE_REF = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/-]{0,99}")


class UpgradeError(RuntimeError):
    pass


def _run(cmd: list[str], timeout: float = 900) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


def upgrade(root: Path, role: str = "worker", ref: str | None = None, restart: bool = True, run=_run) -> dict:
    """Renvoie {"action": none|updated|rolled_back, "previous", "current", "restarted", "detail"}."""
    if role not in SERVICES:
        raise UpgradeError(f"rôle inconnu : {role} (worker ou publisher)")
    if ref is not None and not SAFE_REF.fullmatch(ref):
        raise UpgradeError(f"référence git refusée : {ref!r}")
    git = ["git", "-C", str(root)]
    head = run([*git, "rev-parse", "HEAD"])
    if head.returncode != 0:
        raise UpgradeError(f"{root} n'est pas un clone git : sur le VPS, déploie avec deploy/update-vps.sh "
                           "(workflow « Déploiement du VPS ») ; sur le PC, réinstalle avec deploy/install-worker.sh")
    previous = head.stdout.strip()
    dirty = run([*git, "status", "--porcelain", "--untracked-files=no"])
    if dirty.stdout.strip():
        raise UpgradeError("des fichiers suivis ont été modifiés localement : enregistre-les (git stash) avant")
    for cmd in ([*git, "fetch", "--tags", "--quiet", "origin"],
                [*git, "checkout", "--quiet", ref] if ref else [*git, "pull", "--ff-only", "--quiet"]):
        res = run(cmd)
        if res.returncode != 0:
            raise UpgradeError(f"{' '.join(cmd[3:])} : {(res.stderr or res.stdout).strip()[-300:]}")
    current = run([*git, "rev-parse", "HEAD"]).stdout.strip()
    if current == previous:
        return {"action": "none", "previous": previous, "current": current, "restarted": False}

    def install_and_check() -> str | None:
        res = run([sys.executable, "-m", "pip", "install", "--quiet", "-e", f"{root}[{role}]"])
        if res.returncode != 0:
            return f"installation : {(res.stderr or '').strip()[-300:]}"
        res = run([sys.executable, "-c", IMPORT_CHECK[role]], 120)
        if res.returncode != 0:
            return f"chargement : {(res.stderr or '').strip()[-300:]}"
        return None

    problem = install_and_check()
    if problem:
        log.error("mise à jour %s -> %s ratée (%s) : retour à la version précédente", previous[:8], current[:8], problem)
        run([*git, "checkout", "--quiet", previous])
        install_and_check()
        return {"action": "rolled_back", "previous": previous, "current": previous, "rejected": current,
                "restarted": False, "detail": problem}
    restarted = False
    if restart:
        res = run(SERVICES[role], 120)
        restarted = res.returncode == 0
        if not restarted:
            log.warning("redémarrage automatique impossible (%s) : lance `%s`", (res.stderr or "").strip()[-200:],
                        " ".join(SERVICES[role]))
    return {"action": "updated", "previous": previous, "current": current, "restarted": restarted}
