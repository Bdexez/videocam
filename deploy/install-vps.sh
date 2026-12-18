#!/usr/bin/env bash
# Installation du publisher sur un VPS Debian/Ubuntu, depuis une copie du dépôt.
#   scp -r videocam/ root@vps:/root/ ; ssh root@vps
#   cd /root/videocam && sudo bash deploy/install-vps.sh clips.mondomaine.fr
# Prérequis : le domaine pointe déjà vers l'IP du VPS (enregistrement A/AAAA), ports 80 et 443 ouverts.
# Le .env et le publisher.yaml produits par `videocam setup` sont copiés s'ils sont présents.
set -euo pipefail

DOMAIN="${1:?usage : install-vps.sh <domaine>  (ex. clips.mondomaine.fr)}"
SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST=/opt/videocam
[[ $EUID -eq 0 ]] || { echo "à lancer en root (sudo)"; exit 1; }

echo "==> paquets système"
apt-get update -qq
apt-get install -y -qq python3 python3-venv rsync curl debian-keyring debian-archive-keyring apt-transport-https gnupg

if ! command -v caddy >/dev/null; then
  echo "==> Caddy (HTTPS automatique)"
  curl -1sLf https://dl.cloudsmith.io/public/caddy/stable/gpg.key | gpg --dearmor --yes -o /usr/share/keyrings/caddy-stable-archive-keyring.gpg
  curl -1sLf https://dl.cloudsmith.io/public/caddy/stable/debian.deb.txt > /etc/apt/sources.list.d/caddy-stable.list
  apt-get update -qq && apt-get install -y -qq caddy
fi

echo "==> utilisateur et fichiers"
id videocam >/dev/null 2>&1 || useradd --system --home "$DEST" --shell /usr/sbin/nologin videocam
mkdir -p "$DEST"
rsync -a --delete --exclude .venv --exclude data --exclude publisher-data --exclude .git \
  --exclude .env --exclude publisher.yaml --exclude config.yaml "$SRC/" "$DEST/"
[[ -f "$SRC/.env" && ! -f "$DEST/.env" ]] && cp "$SRC/.env" "$DEST/.env"
[[ -f "$SRC/publisher.yaml" && ! -f "$DEST/publisher.yaml" ]] && cp "$SRC/publisher.yaml" "$DEST/publisher.yaml"
[[ -f "$DEST/publisher.yaml" ]] || cp "$DEST/publisher.example.yaml" "$DEST/publisher.yaml"
[[ -f "$DEST/.env" ]] || cp "$DEST/.env.example" "$DEST/.env"
sed -i "s#^public_base_url:.*#public_base_url: https://$DOMAIN#" "$DEST/publisher.yaml"
if ! grep -q '^VIDEOCAM_TOKEN=.\+' "$DEST/.env"; then
  TOKEN="$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')"
  sed -i "s#^VIDEOCAM_TOKEN=.*#VIDEOCAM_TOKEN=$TOKEN#" "$DEST/.env"
  echo "    jeton généré : recopie VIDEOCAM_TOKEN du fichier $DEST/.env dans le .env du PC"
fi
if ! grep -q '^VIDEOCAM_SIGNING_KEY=.\+' "$DEST/.env"; then
  # clé HMAC des sessions et des URLs /media : propre au VPS, jamais à copier sur le PC
  echo "VIDEOCAM_SIGNING_KEY=$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')" >> "$DEST/.env"
fi
chmod 600 "$DEST/.env"
mkdir -p "$DEST/publisher-data"     # seul dossier inscriptible par le service (ReadWritePaths)

echo "==> environnement Python"
python3 -m venv "$DEST/.venv"
"$DEST/.venv/bin/pip" install -q --upgrade pip
"$DEST/.venv/bin/pip" install -q "$DEST[publisher]"
chown -R videocam:videocam "$DEST"

echo "==> service et HTTPS"
install -m 644 "$DEST/deploy/videocam-publisher.service" /etc/systemd/system/videocam-publisher.service
sed "s#clips.mondomaine.fr#$DOMAIN#" "$DEST/deploy/Caddyfile" > /etc/caddy/Caddyfile
systemctl daemon-reload
systemctl enable --now videocam-publisher
systemctl restart videocam-publisher
systemctl reload caddy || systemctl restart caddy

sleep 3
if curl -fsS "http://127.0.0.1:8080/health" >/dev/null; then
  echo "✔ publisher en route"
else
  echo "✘ le publisher ne répond pas : journalctl -u videocam-publisher -n 50"; exit 1
fi
echo
echo "Tableau de bord : https://$DOMAIN/dashboard (connecte-toi avec VIDEOCAM_TOKEN dans $DEST/.env)"
echo "Il affiche un lien « connecter » pour chaque compte de $DEST/publisher.yaml."
echo "Identifiants des apps (YouTube/TikTok/Instagram) : $DEST/.env, puis systemctl restart videocam-publisher"
