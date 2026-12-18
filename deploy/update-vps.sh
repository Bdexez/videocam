#!/usr/bin/env bash
# Mise à jour du publisher déjà installé par install-vps.sh, depuis une copie du dépôt (envoyée par le workflow
# GitHub « Déploiement du VPS », ou copiée à la main) :
#   sudo bash <copie>/deploy/update-vps.sh
# Sauvegarde le code en place, installe la nouvelle version, redémarre et vérifie /health ; en cas d'échec,
# remet l'ancienne version. La base (publisher-data), le .env et publisher.yaml ne sont jamais touchés ; les
# migrations de la base se font seules au démarrage.
set -euo pipefail

SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST=/opt/videocam
PREV=/opt/videocam.prev
[[ $EUID -eq 0 ]] || { echo "à lancer en root (sudo)"; exit 1; }
[[ -x "$DEST/.venv/bin/pip" ]] || { echo "publisher absent : lance d'abord deploy/install-vps.sh"; exit 1; }
[[ "$SRC" != "$DEST" ]] || { echo "lance ce script depuis une copie du dépôt, pas depuis $DEST"; exit 1; }

EXCLUDES=(--exclude .venv --exclude data --exclude publisher-data --exclude .git --exclude .env
          --exclude publisher.yaml --exclude config.yaml)

healthy() {
  for _ in $(seq 1 20); do
    curl -fsS http://127.0.0.1:8080/health >/dev/null 2>&1 && return 0
    sleep 2
  done
  return 1
}

install_from() {
  rsync -a --delete "${EXCLUDES[@]}" "$1/" "$DEST/"
  mkdir -p "$DEST/publisher-data"   # seul dossier inscriptible du service durci (ReadWritePaths)
  "$DEST/.venv/bin/pip" install -q "$DEST[publisher]"
  chown -R videocam:videocam "$DEST"
  install -m 644 "$DEST/deploy/videocam-publisher.service" /etc/systemd/system/videocam-publisher.service
  systemctl daemon-reload
  systemctl restart videocam-publisher
}

echo "==> sauvegarde du code en place dans $PREV"
rsync -a --delete "${EXCLUDES[@]}" "$DEST/" "$PREV/"
echo "==> installation de la nouvelle version"
install_from "$SRC"
if healthy; then
  echo "✔ publisher à jour ($("$DEST/.venv/bin/python" -c 'import videocam; print(videocam.__version__)'))"
else
  echo "✘ le publisher ne répond plus : retour à la version précédente"
  install_from "$PREV"
  healthy && echo "ancienne version rétablie" || echo "toujours en panne : journalctl -u videocam-publisher -n 50"
  exit 1
fi
