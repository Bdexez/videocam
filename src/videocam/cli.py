"""Ligne de commande : `videocam --help`."""

from __future__ import annotations

import logging
import os
import shutil
from pathlib import Path

import typer

app = typer.Typer(help="videocam : vidéos YouTube -> shorts verticaux -> TikTok / Reels / Shorts",
                  no_args_is_help=True)
ConfigOpt = typer.Option("config.yaml", "--config", "-c", help="Config du worker (PC)")


@app.callback()
def _load_dotenv(env_file: Path = typer.Option(Path(".env"), "--env-file", help="variables à charger")) -> None:
    """Charge le .env du dossier courant (sans écraser les variables déjà définies)."""
    from .onboarding import read_env

    for key, value in read_env(env_file).items():
        if value:
            os.environ.setdefault(key, value)


def _setup_logging(verbose: bool) -> None:
    logging.basicConfig(level=logging.DEBUG if verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "httpcore", "faster_whisper", "googleapiclient.discovery_cache"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def _worker_config(config: Path):
    """Config du PC ; sans config.yaml, un PC appairé démarre sur les défauts et reçoit la config centrale."""
    from .config import WorkerConfig, load_worker_config

    if not config.exists() and os.environ.get("VIDEOCAM_VPS_URL"):
        typer.echo(f"{config} absent : config centrale du VPS utilisée")
        return WorkerConfig()
    return load_worker_config(config)


@app.command()
def run(config: Path = ConfigOpt, verbose: bool = False) -> None:
    """Mode automatique : surveille les chaînes, produit les clips et les envoie au VPS en continu."""
    from .pipeline import Pipeline

    _setup_logging(verbose)
    Pipeline(_worker_config(config)).run_forever()


@app.command()
def upgrade(role: str = typer.Option("worker", help="worker (PC) ou publisher"),
            ref: str = typer.Option(None, help="branche, tag ou commit (défaut : dernière version de la branche)"),
            restart: bool = typer.Option(True, help="redémarre le service après la mise à jour"),
            root: Path = typer.Option(Path("."), help="dossier du clone git")) -> None:
    """Met à jour le code (git), réinstalle, vérifie et redémarre ; revient en arrière si quelque chose échoue."""
    from .upgrade import UpgradeError
    from .upgrade import upgrade as do_upgrade

    try:
        res = do_upgrade(root.resolve(), role, ref, restart)
    except UpgradeError as exc:
        typer.echo(f"Mise à jour impossible : {exc}", err=True)
        raise typer.Exit(1) from exc
    if res["action"] == "none":
        typer.echo(f"Déjà à jour ({res['current'][:8]}).")
    elif res["action"] == "rolled_back":
        typer.echo(f"Mise à jour annulée, retour à {res['previous'][:8]} : {res['detail']}", err=True)
        raise typer.Exit(1)
    else:
        typer.echo(f"Mis à jour : {res['previous'][:8]} -> {res['current'][:8]}"
                   + (", service redémarré." if res["restarted"] else ". Redémarre le service pour en profiter."))


@app.command("fake-platforms")
def fake_platforms(port: int = typer.Option(9100, help="port local des faux serveurs"),
                   tiktok_audited: bool = typer.Option(False, help="simuler une app TikTok auditée"),
                   youtube_verified: bool = typer.Option(True, help="simuler un projet YouTube vérifié")) -> None:
    """Faux YouTube, TikTok et Instagram pour essayer tout le parcours sans compte réel.

    Lance ensuite le publisher avec VIDEOCAM_FAKE_PLATFORMS=http://127.0.0.1:<port> (et des identifiants d'app
    quelconques dans le .env) : connexion des comptes, publication et statistiques passent par ces faux serveurs."""
    import time as _time

    from .fakes import FakePlatforms

    fake = FakePlatforms(port=port, tiktok_audited=tiktok_audited, youtube_verified=youtube_verified).start()
    typer.echo(f"Faux serveurs sur {fake.url} ; publisher : VIDEOCAM_FAKE_PLATFORMS={fake.url} (Ctrl+C pour arrêter)")
    shown = 0
    try:
        while True:
            _time.sleep(5)
            for item in fake.published[shown:]:
                typer.echo(f"• publié sur {item['platform']} : {item.get('title')!r} ({item.get('privacy') or ''})")
            shown = len(fake.published)
    except KeyboardInterrupt:
        fake.stop()


@app.command("restore-backup")
def restore_backup_cmd(backup: Path = typer.Argument(..., help="fichier publisher-AAAAMMJJ-HHMMSS.db.enc"),
                       out: Path = typer.Argument(Path("publisher-restaure.db"), help="base déchiffrée à écrire"),
                       key_env: str = typer.Option("VIDEOCAM_BACKUP_KEY", help="variable de la clé de sauvegarde")) -> None:
    """Déchiffre une sauvegarde de la base du VPS (même clé que celle du VPS qui l'a écrite)."""
    from .publisher.backup import restore_backup

    secret = os.environ.get(key_env) or os.environ.get("VIDEOCAM_SIGNING_KEY") or os.environ.get("VIDEOCAM_TOKEN")
    if not secret:
        typer.echo(f"{key_env} (ou VIDEOCAM_SIGNING_KEY) absente : impossible de déchiffrer", err=True)
        raise typer.Exit(1)
    restore_backup(backup, out, secret)
    typer.echo(f"Base restaurée dans {out}. Arrête le service, remplace publisher-data/publisher.db, puis relance.")


@app.command()
def sources(config: Path = ConfigOpt) -> None:
    """Rendement de chaque source (vidéos traitées, écartées, clips, score) et besoin des comptes."""
    from .pipeline import Pipeline
    from .sources import needy_accounts, source_label, source_needed

    pipe = Pipeline(_worker_config(config))
    status = pipe._refresh_status()
    needy = needy_accounts(status, pipe.cfg.shipper.max_backlog_days) if status else None
    srcs = {source_label(s): s for s in [*pipe.cfg.sources.channels, *pipe.cfg.sources.local_dirs,
                                         *pipe.cfg.sources.searches]}
    for row in pipe.source_report():
        src = srcs.get(row["source"])
        need = "?" if needy is None or src is None else (
            "oui" if source_needed(src, needy, pipe.cfg.shipper.targets(src.accounts)) else "non")
        typer.echo(f"• {row['source']} [{row['kind']}, {row['rights']}{', ' + row['niche'] if row['niche'] else ''}]")
        typer.echo(f"    rendement {row['yield']} · {row['done']} vidéo(s) traitée(s), {row['skipped']} écartée(s), "
                   f"{row['failed']} en échec · {row['clips']} clip(s), score moyen {row['avg_score'] or '—'} · "
                   f"besoin : {need}")


@app.command()
def pair(vps_url: str = typer.Argument(..., help="adresse du VPS, ex. https://clips.mondomaine.fr"),
         code: str = typer.Argument(..., help="code affiché sur le tableau de bord (« Appairer un PC »)"),
         name: str = typer.Option(None, help="nom de ce PC sur le tableau de bord (défaut : nom de la machine)"),
         env_file: Path = typer.Option(Path(".env"), "--env-file", help="fichier où écrire le jeton du PC")) -> None:
    """Appaire ce PC au VPS : échange le code du tableau de bord contre un jeton propre à ce PC."""
    import socket

    from .onboarding import read_env, write_env
    from .shipper import WORKER_TOKEN_ENV
    from .shipper import pair as pair_with_vps

    url = vps_url.rstrip("/")
    if not url.startswith(("https://", "http://localhost", "http://127.0.0.1")):
        typer.echo("L'adresse du VPS doit commencer par https:// (le jeton ne doit pas circuler en clair)", err=True)
        raise typer.Exit(1)
    try:
        res = pair_with_vps(url, code, name or socket.gethostname())
    except Exception as exc:
        typer.echo(f"Appairage refusé : {exc}", err=True)
        raise typer.Exit(1) from exc
    env = read_env(env_file)
    env[WORKER_TOKEN_ENV], env["VIDEOCAM_VPS_URL"] = res["token"], url
    write_env(env_file, env)
    typer.echo(f"PC « {res['name']} » appairé : jeton et adresse du VPS enregistrés dans {env_file}.")
    typer.echo("Lance `videocam run` : ce PC apparaît sur le tableau de bord et applique la config centrale.")


@app.command()
def process(url: str = typer.Argument(..., help="URL YouTube ou fichier vidéo local"), config: Path = ConfigOpt, lang: str = typer.Option(None, help="langue forcée (fr, en...)"),
            force: bool = typer.Option(False, help="retraiter même si déjà fait"),
            ship: bool = typer.Option(True, help="envoyer ensuite au VPS si configuré"),
            verbose: bool = False) -> None:
    """Traite une seule vidéo (URL YouTube ou fichier local)."""
    from .config import load_worker_config
    from .pipeline import Pipeline

    _setup_logging(verbose)
    pipe = Pipeline(load_worker_config(config))
    outputs = pipe.process(url, lang=lang, force=force)
    for out in outputs:
        typer.echo(f"✔ {out}")
    if ship and outputs:
        typer.echo(f"{pipe.ship_pending()} clip(s) envoyé(s) au VPS")


@app.command()
def preview(
    url: str = typer.Argument(..., help="URL YouTube ou fichier vidéo local"),
    config: Path = ConfigOpt,
    out_dir: Path | None = typer.Option(None, "--out-dir", "-o", help="dossier de sortie des aperçus"),
    lang: str | None = typer.Option(None, help="langue forcée (fr, en...)"),
    max_clips: int = typer.Option(2, "--max-clips", "-n", min=1, help="nombre maximal de clips à prévisualiser"),
    layout: str | None = typer.Option(None, help="surcharge render.layout (auto, crop, split, blur)"),
    preset: str | None = typer.Option(None, help="surcharge le preset sous-titres (default, hormozi, clean, box, neon)"),
    verbose: bool = False,
) -> None:
    """Teste rapidement transcription, sélection IA et rendu en local sans envoyer au VPS."""
    from . import ingest
    from .config import WorkerConfig, load_worker_config
    from .highlights import LLMUsage, select_highlights
    from .pipeline import slugify
    from .render import render_clip
    from .transcribe import transcribe

    _setup_logging(verbose)
    cfg = load_worker_config(config) if config.exists() else WorkerConfig()
    if layout:
        cfg.render = cfg.render.model_copy(update={"layout": layout})
    if preset:
        from .config import SubtitleStyle

        cfg.render = cfg.render.model_copy(
            update={"subtitles": SubtitleStyle.model_validate({"preset": preset, "font": cfg.render.subtitles.font})}
        )
    dest_dir = out_dir or (cfg.workdir / "preview")
    dest_dir.mkdir(parents=True, exist_ok=True)
    media_dir = cfg.workdir / "media"
    downloaded: list[Path] = []

    path = Path(url).expanduser()
    meta = ingest.local_meta(path) if path.is_file() else ingest.fetch_meta(url, cfg.ingest)
    try:
        if meta.local_path is not None:
            audio = Path(meta.local_path)
        else:
            audio = ingest.download_audio(meta, media_dir, cfg.ingest)
            downloaded.append(audio)
        transcript = transcribe(audio, cfg.transcribe, language=lang,
                                cache=cfg.workdir / "transcripts" / f"{meta.id}.json")
        usage = LLMUsage(model=cfg.highlights.model)
        clips = select_highlights(meta, transcript, cfg.highlights, max_clips=max_clips, usage_out=usage)
        if not clips:
            typer.echo("Aucun moment retenu.")
            return
        if meta.local_path is not None:
            parts = [ingest.MediaPart(Path(meta.local_path))]
        else:
            ranges = ingest.plan_sections([(c.start, c.end) for c in clips], meta.duration, cfg.ingest)
            if ranges:
                try:
                    parts = ingest.download_sections(meta, ranges, media_dir, cfg.ingest)
                except Exception:
                    parts = [ingest.MediaPart(ingest.download_video(meta, media_dir, cfg.ingest))]
            else:
                parts = [ingest.MediaPart(ingest.download_video(meta, media_dir, cfg.ingest))]
            downloaded += [p.path for p in parts]

        words = transcript.words
        for i, clip in enumerate(clips, 1):
            part = next((p for p in parts if p.covers(clip.start, clip.end)), parts[0])
            out = dest_dir / f"{meta.id}_preview_{i:02d}_{slugify(clip.title)}.mp4"
            plan = render_clip(part.path, clip, words, out, cfg.render,
                               work_dir=cfg.workdir / "work", models_dir=cfg.workdir / "models",
                               offset=part.offset, language=transcript.language)
            typer.echo(f"✔ {out}  [{plan.layout}, {clip.duration:.1f}s, score {clip.score}] — {clip.title}")
        if usage.calls:
            typer.echo(f"• IA ({usage.model}) : {usage.input_tokens} in / {usage.output_tokens} out "
                       f"(coût estimé ${usage.estimated_cost_usd:.4f})")
        typer.echo("Aucun envoi effectué au VPS (mode preview).")
    finally:
        if not cfg.ingest.keep_media:
            for p in downloaded:
                p.unlink(missing_ok=True)


@app.command()
def ship(config: Path = ConfigOpt, verbose: bool = False) -> None:
    """Renvoie au VPS les clips pas encore transmis."""
    from .pipeline import Pipeline

    _setup_logging(verbose)
    typer.echo(f"{Pipeline(_worker_config(config)).ship_pending()} clip(s) envoyé(s)")


@app.command()
def setup(role: str = typer.Option("both", help="worker (PC), publisher (VPS) ou both"),
          root: Path = typer.Option(Path("."), help="dossier du projet")) -> None:
    """Assistant de mise en route : .env, config.yaml, publisher.yaml et liens de connexion des comptes."""
    from . import onboarding

    roles = {"worker", "publisher"} if role == "both" else {role}
    if not roles <= {"worker", "publisher"}:
        raise typer.BadParameter("role : worker, publisher ou both")
    vps_url = typer.prompt("URL HTTPS publique du VPS (ex. https://clips.mondomaine.fr, vide = plus tard)",
                           default="", show_default=False).strip().rstrip("/")
    wanted = typer.prompt("Plateformes (youtube,tiktok,instagram)", default="youtube,tiktok,instagram")
    plats = [p.strip() for p in wanted.split(",") if p.strip() in onboarding.APP_KEYS]
    env = onboarding.setup_env(root, roles, plats)
    if "worker" in roles:
        onboarding.setup_worker(root, vps_url)
    accounts = onboarding.setup_publisher(root, vps_url, plats) if "publisher" in roles else []
    onboarding.print_next_steps(vps_url, env, accounts, roles)


@app.command()
def status(config: Path = ConfigOpt) -> None:
    """État du VPS : comptes connectés, files d'attente, prochains créneaux, erreurs."""
    from datetime import datetime

    from .shipper import Shipper

    cfg = _worker_config(config)
    _print_timings(cfg)
    if not cfg.shipper.vps_url:
        typer.echo("VPS non configuré (shipper.vps_url) : état des comptes indisponible")
        return
    st = Shipper(cfg.shipper).status()

    def fmt(ts):
        return datetime.fromtimestamp(ts).strftime("%d/%m %H:%M") if ts else "—"

    typer.echo(f"Stock minimal des comptes actifs : {st['backlog_days']} jour(s)")
    for w in st.get("workers", []):
        seen = fmt(w["last_seen"]) if w.get("last_seen") else "jamais"
        typer.echo(f"PC {w['name']} : {'en ligne' if w['online'] else 'hors ligne'} (vu {seen})")
    for a in st["accounts"]:
        if not a["enabled"]:
            state = "désactivé"
        elif not a["connected"]:
            state = f"NON CONNECTÉ -> {cfg.shipper.vps_url.rstrip('/')}/oauth/{a['name']}/start"
        elif a["paused_until"]:
            state = f"en pause jusqu'au {fmt(a['paused_until'])}"
        else:
            state = "actif"
        typer.echo(f"• {a['name']:<14} {a['platform']:<9} {state}")
        typer.echo(f"    en file {a['queued']} ({a['backlog_days']} j) · publiés {a['counts'].get('done', 0)}"
                   f" · échecs {a['counts'].get('failed', 0)} · prochain créneau {fmt(a['next_slot'])}")
        fc = a.get("forecast") or {}
        if a["enabled"] and fc.get("dry_at"):
            typer.echo(f"    à sec vers le {fmt(fc['dry_at'])} ({fc['per_day']}/j publiés, {fc['inflow_per_day']}/j reçus)")
        if a["last_error"]:
            typer.echo(f"    dernière erreur : {a['last_error']}")
        if a.get("analytics_error"):
            typer.echo(f"    statistiques : {a['analytics_error']}")


def _print_timings(cfg) -> None:
    """Temps par étape de la chaîne vidéo, lus dans state.db (PC)."""
    from .db import WorkerDB
    from .timing import CLIP_STAGES, STAGE_LABELS, VIDEO_STAGES

    db_path = cfg.workdir / "state.db"
    if not db_path.exists():
        return
    summary = WorkerDB(db_path).timing_summary()
    if not summary["videos"]:
        return
    typer.echo(f"Temps par étape (moyenne sur {summary['videos']} vidéo(s), {summary['clips']} clip(s)) :")
    for key, label in VIDEO_STAGES.items():
        if key in summary["per_video"]:
            typer.echo(f"    {label:<30} {summary['per_video'][key]:8.1f} s / vidéo")
    for key, label in CLIP_STAGES.items():
        if key in summary["per_clip"]:
            typer.echo(f"    {label:<30} {summary['per_clip'][key]:8.1f} s / clip")
    last = summary["last"]
    parts = " · ".join(f"{STAGE_LABELS.get(k, k)} {v:.1f} s" for k, v in last["video"].items())
    typer.echo(f"  dernière vidéo {last['video_id']} : {parts or '—'}")
    for clip_id, stages in last["clips"].items():
        typer.echo(f"    clip {clip_id} : " + " · ".join(f"{STAGE_LABELS.get(k, k)} {v:.1f} s"
                                                       for k, v in stages.items()))


@app.command()
def bench(config: Path = ConfigOpt,
          case: list[str] | None = typer.Option(None, "--case", "-k", help="cas à lancer (répétable, défaut : tous)"),
          file: Path | None = typer.Option(None, help="ajoute un fichier réel au bench"),
          start: float = typer.Option(0.0, help="fichier réel : début du clip (s)"),
          end: float = typer.Option(30.0, help="fichier réel : fin du clip (s)"),
          encoder: str | None = typer.Option(None, help="surcharge render.encoder (auto | nvenc | x264)"),
          out: Path | None = typer.Option(None, "--out", "-o", help="rapport JSON (défaut : data/bench/<date>.json)"),
          compare: Path | None = typer.Option(None, help="rapport JSON précédent : tableau avant → après"),
          markdown: bool = typer.Option(False, help="tableau en Markdown (description de PR)"),
          keep: bool = typer.Option(False, help="garde les clips rendus dans data/bench/out"),
          verbose: bool = False) -> None:
    """Rend des vidéos de test générées par ffmpeg : secondes par étape, temps réel, taille, qualité."""
    import json
    from datetime import datetime

    from . import bench as b
    from .config import WorkerConfig, load_worker_config

    _setup_logging(verbose)
    cfg = load_worker_config(config) if config.exists() else WorkerConfig()
    render_cfg = cfg.render.model_copy(update={"encoder": encoder} if encoder else {})
    cases = [c for c in b.default_cases() if not case or c.name in case]
    if file is not None:
        cases.append(b.file_case(file, start, end))
    if not cases:
        raise typer.BadParameter(f"aucun cas ne correspond (disponibles : {', '.join(c.name for c in b.default_cases())})")
    root = cfg.workdir / "bench"
    report = b.run_bench(cases, render_cfg, root, keep=keep, log=typer.echo)
    dest = b.save(report, out or root / f"{datetime.now():%Y%m%d-%H%M%S}.json")
    typer.echo("")
    typer.echo(b.format_table(report, markdown=markdown))
    if compare is not None:
        typer.echo("")
        typer.echo(b.format_compare(json.loads(compare.read_text(encoding="utf-8")), report, markdown=markdown))
    typer.echo(f"\nrapport : {dest}")


@app.command()
def check(config: Path = ConfigOpt) -> None:
    """Vérifie chaque compte du VPS auprès de sa plateforme, sans rien publier."""
    from .config import load_worker_config
    from .shipper import Shipper

    cfg = load_worker_config(config)
    if not cfg.shipper.vps_url:
        raise typer.BadParameter("shipper.vps_url n'est pas renseigné dans la config")
    results = Shipper(cfg.shipper).check()
    for r in results:
        typer.echo(f"{'✔' if r['ok'] else '✘'} {r['account']:<14} {r['platform']:<9} {r['detail']}")
        stats = r.get("analytics")
        if stats and not stats.get("ok"):
            typer.echo(f"    ⚠ statistiques : {stats.get('detail')}")
        if r.get("connect"):
            typer.echo(f"    connecter : {r['connect']}")
    if not all(r["ok"] for r in results):
        raise typer.Exit(1)


smoke_app = typer.Typer(help="Tests réels minimaux : un vrai appel au LLM, un vrai upload de test.",
                        no_args_is_help=True)
app.add_typer(smoke_app, name="smoke")


@smoke_app.command("llm")
def smoke_llm(config: Path = ConfigOpt,
              transcript: Path | None = typer.Option(None, help="transcription JSON (défaut : fixture fournie)"),
              model: str | None = typer.Option(None, help="surcharge highlights.model"),
              effort: str | None = typer.Option(None, help="surcharge highlights.effort"),
              max_clips: int | None = typer.Option(None, "--max-clips", "-n", min=1),
              verbose: bool = False) -> None:
    """Un vrai appel au LLM sur une transcription fixture : clips, tokens (dont cache) et coût."""
    from . import smoke
    from .config import HighlightsConfig, WorkerConfig, load_worker_config
    from .highlights import PROMPT_VERSION, PROVIDER_KEYS

    _setup_logging(verbose)
    cfg = load_worker_config(config) if config.exists() else WorkerConfig()
    updates = {k: v for k, v in {"model": model, "effort": effort}.items() if v}
    hl = HighlightsConfig.model_validate(cfg.highlights.model_dump() | updates)
    key_env = PROVIDER_KEYS.get(hl.provider)
    if key_env and not os.environ.get(key_env):
        typer.echo(f"✘ {key_env} absente (.env ou environnement)")
        raise typer.Exit(1)
    src = transcript or smoke.FIXTURE_TRANSCRIPT
    typer.echo(f"• {hl.provider} / {hl.model} (effort {hl.effort}, prompt {PROMPT_VERSION}) sur {src.name}")
    try:
        res = smoke.run_llm(hl, transcript, max_clips=max_clips)
    except Exception as exc:
        typer.echo(f"✘ appel au LLM impossible : {type(exc).__name__}: {exc}")
        raise typer.Exit(1) from exc
    u = res.usage
    typer.echo(f"• transcription {res.transcript.duration:.0f} s ({res.transcript.language}), "
               f"{u.calls} appel(s) en {res.elapsed_s:.1f} s")
    if res.clips:
        typer.echo(f"✔ {len(res.clips)} clip(s) retenu(s) (score ≥ {hl.min_score})")
    else:
        typer.echo(f"⚠ aucun clip retenu au-dessus de min_score ({hl.min_score}) : l'appel a pourtant abouti")
    for i, c in enumerate(res.clips, 1):
        typer.echo(f"  {i}. [{c.start:.1f}–{c.end:.1f} s, {c.duration:.0f} s] score {c.score} — {c.title}")
        typer.echo(f"     accroche : {c.hook}" + (f"  (variantes : {' · '.join(c.hook_variants)})"
                                                     if c.hook_variants else ""))
        if c.reason:
            typer.echo(f"     raison : {c.reason}")
        for label, text in (("YouTube", c.youtube_title), ("TikTok", c.tiktok_caption),
                            ("Instagram", c.instagram_caption)):
            if text:
                typer.echo(f"     {label} : {text}")
    typer.echo(f"• tokens : entrée {u.input_tokens} · sortie {u.output_tokens} · "
               f"cache lu {u.cache_read_tokens} · cache écrit {u.cache_creation_tokens}")
    if u.cost_known:
        typer.echo(f"• coût estimé : ${u.estimated_cost_usd:.4f}")
    else:
        typer.echo(f"• coût estimé : inconnu (pas de tarif pour {u.model}, ajoute-le dans highlights.pricing)")


@smoke_app.command("upload")
def smoke_upload(account: str = typer.Argument(..., help="nom du compte dans publisher.yaml"),
                 config: Path = ConfigOpt,
                 file: Path | None = typer.Option(None, help="clip à envoyer (défaut : clip de test généré)"),
                 privacy: str = typer.Option("private", help="YouTube : private ou unlisted"),
                 publish_instagram: bool = typer.Option(
                     False, help="Instagram : publier réellement (PUBLIC, aucun mode privé n'existe)")) -> None:
    """Envoie un clip de test en privé / non répertorié sur un compte, via le VPS."""
    import tempfile

    from . import smoke
    from .config import load_worker_config
    from .shipper import Shipper

    if privacy not in ("private", "unlisted"):
        raise typer.BadParameter("privacy : private ou unlisted")
    cfg = load_worker_config(config)
    if not cfg.shipper.vps_url:
        raise typer.BadParameter("shipper.vps_url n'est pas renseigné dans la config")
    shipper = Shipper(cfg.shipper)
    with tempfile.TemporaryDirectory(prefix="videocam-smoke-") as tmp:
        clip = file or smoke.make_test_clip(Path(tmp) / "videocam-smoke.mp4")
        typer.echo(f"• envoi de {clip.name} vers {account} (peut prendre plusieurs minutes)...")
        res = shipper.smoke_upload(clip, account, privacy=privacy, publish_instagram=publish_instagram)
    mark = "✔" if res.get("ok") else "✘"
    typer.echo(f"{mark} {res.get('account', account)} ({res.get('platform', '?')}) : {res.get('detail', '')}")
    result = res.get("result") or {}
    if result.get("url"):
        typer.echo(f"    {result['url']}")
    if res.get("reconnect"):
        typer.echo(f"    reconnexion nécessaire : {cfg.shipper.vps_url.rstrip('/')}/oauth/{account}/start")
    if not res.get("ok"):
        raise typer.Exit(1)


@app.command("eval")
def eval_cmd(dataset: Path = typer.Option(Path("eval/dataset.yaml"), "--dataset", "-d", help="jeu de données YAML"),
             config: Path = ConfigOpt,
             model: list[str] | None = typer.Option(None, "--model", "-m", help="modèle(s) à comparer (répétable)"),
             effort: list[str] | None = typer.Option(None, "--effort", "-e", help="effort(s) à comparer (répétable)"),
             provider: str | None = typer.Option(None, help="surcharge highlights.provider"),
             iou: float = typer.Option(0.5, "--iou", min=0.05, max=1.0, help="seuil d'IoU pour compter un moment trouvé"),
             out: Path | None = typer.Option(None, "--out", "-o", help="rapport JSON (défaut : <jeu>/results/<date>.json)"),
             verbose: bool = False) -> None:
    """Banc d'évaluation : précision/rappel (IoU), IoU moyen, nb de clips, coût et latence par variante."""
    import json
    from datetime import datetime
    from itertools import product

    from .config import HighlightsConfig, WorkerConfig, load_worker_config
    from .evaluation import Variant, format_table, load_dataset, run_eval

    logging.basicConfig(level=logging.DEBUG if verbose else logging.WARNING,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = load_worker_config(config) if config.exists() else WorkerConfig()
    data = load_dataset(dataset)
    base = cfg.highlights.model_dump() | ({"provider": provider} if provider else {})
    variants = []
    for m, e in product(model or [base["model"]], effort or [base["effort"]]):
        hl = HighlightsConfig.model_validate(base | {"model": m, "effort": e})
        variants.append(Variant(f"{hl.provider}/{m}/{e}", hl))
    typer.echo(f"• {len(data.videos)} vidéo(s) × {len(variants)} variante(s)")
    report = run_eval(data, variants, cfg, threshold=iou, log=typer.echo)
    report["dataset"] = str(dataset)
    typer.echo("")
    typer.echo(format_table(report))
    dest = out or dataset.parent / "results" / f"{datetime.now():%Y%m%d-%H%M%S}.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    typer.echo(f"\nrapport : {dest}")


@app.command("auth-youtube")
def auth_youtube(client_secrets: Path = typer.Argument(..., help="client_secret_xxx.json (OAuth « Application de bureau »)")) -> None:
    """Ancien mode : connexion YouTube en local, affiche le refresh token à mettre sur le VPS.
    Préfère `https://<vps>/oauth/<compte>/start` (plusieurs chaînes possibles)."""
    from google_auth_oauthlib.flow import InstalledAppFlow

    from .publisher.platforms import YOUTUBE_SCOPES

    flow = InstalledAppFlow.from_client_secrets_file(str(client_secrets), YOUTUBE_SCOPES)
    creds = flow.run_local_server(port=0, access_type="offline", prompt="consent")
    typer.echo("\nÀ mettre dans l'environnement du VPS :")
    typer.echo(f"YOUTUBE_CLIENT_ID={creds.client_id}")
    typer.echo(f"YOUTUBE_CLIENT_SECRET={creds.client_secret}")
    typer.echo(f"YOUTUBE_REFRESH_TOKEN={creds.refresh_token}")


@app.command()
def publisher(config: Path = typer.Option("publisher.yaml", "--config", "-c"),
              host: str = "127.0.0.1", port: int = 8080) -> None:
    """Lance le service de publication (VPS)."""
    import uvicorn

    os.environ["VIDEOCAM_PUBLISHER_CONFIG"] = str(config)
    uvicorn.run("videocam.publisher.server:app", host=host, port=port, proxy_headers=True)


def _check_font(font_name: str) -> bool | None:
    """Vérifie la présence d'une police via fc-list (None si fc-list absent)."""
    import subprocess

    if not shutil.which("fc-list"):
        return None
    proc = subprocess.run(["fc-list", ":", "family"], capture_output=True, text=True)
    if proc.returncode != 0:
        return None
    wanted = font_name.strip().lower()
    families = {fam.strip().lower() for line in proc.stdout.splitlines() for fam in line.split(",")}
    return wanted in families


def _disk_free_gb(path: Path) -> float:
    target = path
    while not target.exists() and target.parent != target:
        target = target.parent
    usage = shutil.disk_usage(target)
    return usage.free / (1024 ** 3)


@app.command()
def doctor(config: Path = ConfigOpt) -> None:
    """Vérifie l'environnement du worker : ffmpeg, GPU, runtime JS, police, espace disque, clés API."""
    from .config import load_worker_config
    from .render import detect_encoder
    from .transcribe import _resolve_device

    cfg = load_worker_config(config) if config.exists() else None
    font_name = cfg.render.subtitles.font if cfg else "Montserrat"
    font_ok = _check_font(font_name)
    checks = {
        "ffmpeg": bool(shutil.which("ffmpeg")),
        "ffprobe": bool(shutil.which("ffprobe")),
        "runtime JS pour yt-dlp (deno ou node)": bool(shutil.which("deno") or shutil.which("node")),
        "ANTHROPIC_API_KEY": bool(os.environ.get("ANTHROPIC_API_KEY")),
    }
    if font_ok is not None:
        checks[f"police sous-titres ({font_name})"] = font_ok
    if cfg and cfg.shipper.vps_url:
        checks[cfg.shipper.token_env] = bool(os.environ.get(cfg.shipper.token_env))
    for name, ok in checks.items():
        typer.echo(f"{'✔' if ok else '✘'} {name}")
    workdir = cfg.workdir if cfg else Path(".")
    free_gb = _disk_free_gb(workdir)
    disk_ok = free_gb >= 5.0
    typer.echo(f"{'✔' if disk_ok else '✘'} espace disque libre ({workdir}) : {free_gb:.1f} Go"
               + ("" if disk_ok else " (< 5 Go recommandés)"))
    typer.echo(f"• encodeur vidéo : {detect_encoder(cfg.render.encoder if cfg else 'auto')}")
    if cfg:
        device, compute = _resolve_device(cfg.transcribe)
        typer.echo(f"• transcription : {cfg.transcribe.model} sur {device} ({compute})")
        typer.echo(f"• chaînes surveillées : {len(cfg.sources.channels)}, dossiers locaux : {len(cfg.sources.local_dirs)}")
        typer.echo(f"• téléchargement : {cfg.ingest.download_mode}, rendus parallèles : {cfg.render.workers}")
        if cfg.shipper.vps_url and os.environ.get(cfg.shipper.token_env):
            try:
                from .shipper import Shipper

                st = Shipper(cfg.shipper).status()
                connected = sum(1 for a in st["accounts"] if a["enabled"] and a["connected"])
                typer.echo(f"✔ VPS joignable, {connected} compte(s) connecté(s)")
            except Exception as exc:
                typer.echo(f"✘ VPS injoignable : {exc}")


if __name__ == "__main__":
    app()
