#!/usr/bin/env bash
# Installation du worker (PC de rendu) sur Ubuntu/Debian, avec ou sans GPU NVIDIA, depuis un clone du dépôt :
#   git clone https://github.com/Bdexez/videocam ~/delivery/videocam && cd ~/delivery/videocam
#   bash deploy/install-worker.sh https://clips.mondomaine.fr K7Q2-M9XD   # code : tableau de bord > PC de rendu
# Sans adresse ni code, l'appairage se fait plus tard avec `videocam pair`. À lancer avec ton utilisateur : le
# service tourne sous ton compte (systemd --user) et ne demande sudo que pour les paquets système.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VPS="${1:-}"
CODE="${2:-}"
[[ $EUID -ne 0 ]] || { echo "à lancer avec ton utilisateur, pas en root"; exit 1; }

echo "==> paquets système (ffmpeg, Python, polices)"
sudo apt-get update -qq
sudo apt-get install -y -qq python3 python3-venv ffmpeg git fontconfig curl
sudo apt-get install -y -qq fonts-montserrat 2>/dev/null || echo "    police Montserrat absente des dépôts : les sous-titres utiliseront une police de repli"

echo "==> environnement Python"
python3 -m venv "$ROOT/.venv"
"$ROOT/.venv/bin/pip" install -q --upgrade pip
"$ROOT/.venv/bin/pip" install -q -e "$ROOT[worker]"

if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
  echo "==> GPU : $(nvidia-smi -L | head -1)"
else
  echo "==> pas de GPU NVIDIA détecté : mode CPU (transcription et encodage plus lents)"
fi

[[ -f "$ROOT/.env" ]] || cp "$ROOT/.env.example" "$ROOT/.env"
chmod 600 "$ROOT/.env"
if ! grep -q '^ANTHROPIC_API_KEY=.\+' "$ROOT/.env"; then
  read -rsp "Clé API Anthropic (Entrée pour plus tard) : " KEY; echo
  if [[ -n "$KEY" ]]; then
    grep -q '^ANTHROPIC_API_KEY=' "$ROOT/.env" && sed -i "s#^ANTHROPIC_API_KEY=.*#ANTHROPIC_API_KEY=$KEY#" "$ROOT/.env" \
      || echo "ANTHROPIC_API_KEY=$KEY" >> "$ROOT/.env"
  fi
fi

if [[ -n "$VPS" && -n "$CODE" ]]; then
  echo "==> appairage avec $VPS"
  (cd "$ROOT" && .venv/bin/videocam pair "$VPS" "$CODE")
fi

echo "==> service utilisateur"
mkdir -p "$HOME/.config/systemd/user"
sed "s#%h/delivery/videocam#$ROOT#g" "$ROOT/deploy/videocam-worker.service" > "$HOME/.config/systemd/user/videocam-worker.service"
systemctl --user daemon-reload
systemctl --user enable --now videocam-worker
loginctl enable-linger "$USER" 2>/dev/null || echo "    (loginctl enable-linger $USER : à lancer pour tourner sans session ouverte)"

(cd "$ROOT" && .venv/bin/videocam doctor) || true
echo
echo "Worker installé. État : systemctl --user status videocam-worker ; mises à jour : .venv/bin/videocam upgrade"
