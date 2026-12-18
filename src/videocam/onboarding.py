"""Assistant de mise en route : `.env`, `config.yaml`, `publisher.yaml` et liens de connexion des comptes."""

from __future__ import annotations

import os
import secrets
from pathlib import Path

import typer
import yaml

ENV_ORDER = ["VIDEOCAM_TOKEN", "ANTHROPIC_API_KEY", "YOUTUBE_CLIENT_ID", "YOUTUBE_CLIENT_SECRET",
             "TIKTOK_CLIENT_KEY", "TIKTOK_CLIENT_SECRET", "INSTAGRAM_APP_ID", "INSTAGRAM_APP_SECRET"]
APP_KEYS = {
    "youtube": ("YOUTUBE_CLIENT_ID", "YOUTUBE_CLIENT_SECRET"),
    "tiktok": ("TIKTOK_CLIENT_KEY", "TIKTOK_CLIENT_SECRET"),
    "instagram": ("INSTAGRAM_APP_ID", "INSTAGRAM_APP_SECRET"),
}
RIGHTS = ("own", "whitelist", "creative_commons", "clipping_program", "permission")
DEFAULT_PER_DAY = {"youtube": 4, "tiktok": 5, "instagram": 4}
APP_CONSOLES = {
    "youtube": "https://console.cloud.google.com/apis/credentials (client OAuth « Application Web », API YouTube Data v3 activée)",
    "tiktok": "https://developers.tiktok.com/apps (produit Content Posting API, Direct Post)",
    "instagram": "https://developers.facebook.com/apps (cas d'usage « Instagram API with Instagram Login »)",
}


def read_env(path: Path) -> dict[str, str]:
    env: dict[str, str] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.removeprefix("export ").split("=", 1)
                env[key.strip()] = value.split(" #", 1)[0].strip().strip('"').strip("'")
    return env


def write_env(path: Path, env: dict[str, str]) -> None:
    keys = [k for k in ENV_ORDER if k in env] + sorted(k for k in env if k not in ENV_ORDER)
    path.write_text("".join(f"{k}={env[k]}\n" for k in keys), encoding="utf-8")
    os.chmod(path, 0o600)


def _ask(env: dict[str, str], key: str, label: str, secret: bool = False) -> None:
    if env.get(key):
        return
    value = typer.prompt(f"{label} (Entrée pour plus tard)", default="", show_default=False, hide_input=secret)
    if value.strip():
        env[key] = value.strip()


def setup_env(root: Path, roles: set[str], platforms: list[str]) -> dict[str, str]:
    path = root / ".env"
    env = read_env(path)
    if not env.get("VIDEOCAM_TOKEN"):
        env["VIDEOCAM_TOKEN"] = secrets.token_urlsafe(32)
        typer.echo("• jeton partagé VIDEOCAM_TOKEN généré (copie le même .env sur le PC et le VPS)")
    if "worker" in roles:
        _ask(env, "ANTHROPIC_API_KEY", "Clé API Anthropic", secret=True)
    if "publisher" in roles:
        for platform in platforms:
            key_id, key_secret = APP_KEYS[platform]
            _ask(env, key_id, f"{platform} : identifiant de l'app ({key_id})")
            _ask(env, key_secret, f"{platform} : secret de l'app ({key_secret})", secret=True)
    write_env(path, env)
    typer.echo(f"✔ {path} écrit (droits 600)")
    return env


def setup_worker(root: Path, vps_url: str) -> None:
    path = root / "config.yaml"
    if path.exists() and not typer.confirm(f"{path} existe déjà, le remplacer ?", default=False):
        return
    cfg = yaml.safe_load((root / "config.example.yaml").read_text(encoding="utf-8"))
    channels = typer.prompt("Chaînes ou playlists YouTube à surveiller (URL séparées par des virgules, vide = aucune)",
                            default="", show_default=False)
    rights = None
    while channels.strip() and rights not in RIGHTS:
        rights = typer.prompt("Droits de publication sur ces chaînes : own (tes vidéos), whitelist (la chaîne "
                              "t'a autorisé : programme de clipping, accord écrit) ou creative_commons (licence "
                              "CC BY vérifiée à chaque vidéo)").strip()
    lang = typer.prompt("Langue des vidéos (fr, en... vide = détection auto)", default="fr")
    cfg["sources"]["channels"] = [{"url": u.strip(), "rights": rights, **({"lang": lang} if lang else {})}
                                  for u in channels.split(",") if u.strip()]
    local = typer.prompt("Dossier de tes propres vidéos à surveiller (vide = aucun)", default="", show_default=False)
    cfg["sources"]["local_dirs"] = ([{"path": local.strip(), "rights": "own", **({"lang": lang} if lang else {})}]
                                    if local.strip() else [])
    line = typer.prompt("Ligne éditoriale (vide = aucune)", default="", show_default=False)
    cfg["highlights"]["extra_instructions"] = line
    cfg["shipper"]["vps_url"] = vps_url or None
    path.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
    typer.echo(f"✔ {path} écrit ({len(cfg['sources']['channels'])} chaîne(s), "
               f"{len(cfg['sources']['local_dirs'])} dossier(s))")


def setup_publisher(root: Path, vps_url: str, platforms: list[str]) -> list[dict]:
    path = root / "publisher.yaml"
    if path.exists() and not typer.confirm(f"{path} existe déjà, le remplacer ?", default=False):
        return yaml.safe_load(path.read_text(encoding="utf-8")).get("accounts") or []
    tz = typer.prompt("Fuseau horaire des publications", default="Europe/Paris")
    accounts: list[dict] = []
    for platform in platforms:
        n = typer.prompt(f"Nombre de comptes {platform} à connecter", default=1, type=int)
        for i in range(1, n + 1):
            name = typer.prompt(f"  nom du compte {platform} n°{i}", default=f"{platform}-{i}")
            per_day = typer.prompt(f"  publications max par jour sur {name}", default=DEFAULT_PER_DAY[platform], type=int)
            acc = {"name": name, "platform": platform, "window": ["09:00", "23:00"], "max_per_day": per_day}
            if n > 1:
                langs = typer.prompt(f"  langues de {name} (ex. fr,en ; vide = toutes)", default="", show_default=False)
                if langs.strip():
                    acc["languages"] = [x.strip() for x in langs.split(",") if x.strip()]
            if platform == "tiktok":
                acc["privacy_level"] = "SELF_ONLY"
            accounts.append(acc)
    cfg = {"data_dir": "./publisher-data", "public_base_url": vps_url or "https://clips.example.com", "timezone": tz,
           "poll_seconds": 30, "max_attempts": 5, "credit_source": True, "freshness_half_life_hours": 48,
           "one_account_per_platform": True, "accounts": accounts}
    path.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
    typer.echo(f"✔ {path} écrit ({len(accounts)} compte(s))")
    return accounts


def print_next_steps(vps_url: str, env: dict[str, str], accounts: list[dict], roles: set[str]) -> None:
    base = (vps_url or "https://<ton-vps>").rstrip("/")
    typer.echo("\nÉtapes suivantes :")
    step = 1
    if "publisher" in roles:
        for platform in sorted({a["platform"] for a in accounts}):
            missing = [k for k in APP_KEYS[platform] if not env.get(k)]
            status = "à créer" if missing else "identifiants présents"
            typer.echo(f"{step}. App {platform} ({status}) : {APP_CONSOLES[platform]}")
            typer.echo(f"   redirect URI à déclarer : {base}/oauth/{platform}/callback")
            step += 1
        typer.echo(f"{step}. Sur le VPS : sudo bash deploy/install-vps.sh {base.removeprefix('https://')}")
        step += 1
        typer.echo(f"{step}. Connecte chaque compte (navigateur connecté au bon compte, saisis VIDEOCAM_TOKEN à l'écran de connexion) :")
        for a in accounts:
            typer.echo(f"   {a['name']:<14} {base}/oauth/{a['name']}/start")
        step += 1
    if "worker" in roles:
        typer.echo(f"{step}. Sur le PC : videocam doctor && videocam check, puis "
                   "systemctl --user enable --now videocam-worker (voir deploy/videocam-worker.service)")
    typer.echo(f"Tableau de bord : {base}/dashboard (authentification par session avec VIDEOCAM_TOKEN)")
