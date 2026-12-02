# videocam

Pipeline automatique : surveille des chaînes YouTube, repère les meilleurs moments de chaque
nouvelle vidéo, en fait des shorts verticaux sous-titrés et les publie sur **YouTube Shorts**,
**TikTok** et **Instagram Reels** à des créneaux planifiés.

```
PC (GPU)                                                     VPS (HTTPS)
┌───────────────────────────────────────────────────┐        ┌──────────────────────────────┐
│ yt-dlp : métadonnées + heatmap + audio seul       │        │ FastAPI /api/clips           │
│ faster-whisper : transcription mot à mot (GPU)    │        │ file SQLite + créneaux       │
│ API Claude : sélection des moments forts (JSON)   │  HTTP  │ YouTube Data API v3          │
│ yt-dlp : vidéo complète si ≥ 1 clip retenu        │ ─────▶ │ TikTok Content Posting API   │
│ OpenCV YuNet : suivi du visage -> recadrage 9:16  │ Bearer │ Instagram API (Reels)        │
│ ffmpeg : découpe + sous-titres + NVENC, 1 passe   │        │ /media servi pour Instagram  │
└───────────────────────────────────────────────────┘        └──────────────────────────────┘
```

Pourquoi c'est rapide :
- l'audio seul est téléchargé d'abord : une vidéo sans moment intéressant ne coûte jamais le téléchargement vidéo ;
- la heatmap « moments les plus revus » de YouTube est donnée à l'IA comme signal d'intérêt ;
- Whisper `large-v3-turbo` en float16 et par lots sur GPU (CTranslate2) ;
- préférence H.264 au téléchargement (décodage bien plus léger que l'AV1) ;
- un seul passage ffmpeg par clip : découpe précise, recadrage, sous-titres ASS, normalisation -14 LUFS, encodage NVENC ;
- détection de visage sur ~3 images/s seulement, avec un recadrage « par plans » (pas de tremblement).

## Installation du worker (PC)

Prérequis : Python 3.11+, ffmpeg dans le PATH, Deno ou Node (yt-dlp en a besoin pour les
challenges JavaScript de YouTube), pilote NVIDIA + CUDA 12 / cuDNN 9 pour la transcription GPU,
et la police Montserrat installée.

```bash
python -m venv .venv && source .venv/bin/activate      # Windows : .venv\Scripts\activate
pip install -e ".[worker]"
cp config.example.yaml config.yaml                     # puis ajoute tes chaînes
export ANTHROPIC_API_KEY=...  VIDEOCAM_TOKEN=...       # même jeton que sur le VPS
videocam doctor                                        # vérifie ffmpeg, GPU, NVENC, clés
videocam process "https://www.youtube.com/watch?v=..." # test sur une vidéo
videocam run                                           # mode automatique
```

Les clips sortent dans `data/clips/`, l'état est dans `data/state.db`.
Si YouTube répond « Sign in to confirm you're not a bot », exporte tes cookies dans
`cookies.txt` et renseigne `ingest.cookies_file`.

## Installation du publisher (VPS)

```bash
pip install -e ".[publisher]"
cp publisher.example.yaml publisher.yaml
# .env : VIDEOCAM_TOKEN, YOUTUBE_*, TIKTOK_*, INSTAGRAM_*
videocam publisher --host 127.0.0.1 --port 8080
```

Mets-le derrière un reverse proxy HTTPS (`deploy/Caddyfile`) et en service
(`deploy/videocam-publisher.service`). `GET /api/jobs` donne l'état de la file.

### Connexion des comptes

| Plateforme | Ce qu'il faut | Connexion |
|---|---|---|
| YouTube | Projet Google Cloud, API YouTube Data v3, client OAuth « bureau » | `pip install -e ".[auth]"` puis `videocam auth-youtube client_secret.json` sur le PC, et copie des 3 valeurs dans le `.env` du VPS |
| TikTok | App TikTok for Developers, produit Content Posting API (Direct Post), redirect URI `https://<vps>/oauth/tiktok/callback` | ouvrir `https://<vps>/oauth/tiktok/start?key=<VIDEOCAM_TOKEN>` |
| Instagram | Compte professionnel (Créateur ou Entreprise), app Meta avec « Instagram API with Instagram Login », redirect URI `https://<vps>/oauth/instagram/callback` | ouvrir `https://<vps>/oauth/instagram/start?key=<VIDEOCAM_TOKEN>` |

## Limites des plateformes à connaître

- **TikTok** : tant que l'app n'a pas passé l'audit TikTok, toutes les publications sont privées
  (`SELF_ONLY`), au maximum 5 comptes par 24 h, et ces comptes doivent être en privé. L'audit vérifie
  l'usage prévu et l'expérience de publication, qui demande notamment le consentement explicite de l'utilisateur avant chaque envoi.
- **YouTube** : les vidéos envoyées par un projet Google Cloud non vérifié (créé après juillet 2020) restent privées
  jusqu'à un audit de conformité. Le quota d'upload par défaut est limité par jour.
- **Instagram** : 50 publications par compte sur 24 h glissantes via l'API ; vidéo SDR, débit ≤ 25 Mbps.
- **Contenu réutilisé** : YouTube démonétise les chaînes dont les vidéos reprennent le contenu d'autrui sans apport
  original significatif, même avec l'autorisation du créateur ; TikTok et Instagram réduisent la portée du contenu non original.
- **Droits** : publier des extraits de vidéos dont tu n'as pas les droits t'expose aux réclamations Content ID,
  aux retraits pour atteinte au droit d'auteur et à la suppression des comptes. Pour des sources sûres, utilise des
  créateurs qui ont un programme de clipping ou qui t'ont donné une autorisation écrite.

## Tests

```bash
pip install -e ".[worker,publisher,dev]"
pytest
```

## Structure

```
src/videocam/
  config.py        configuration YAML + secrets par variables d'environnement
  ingest.py        yt-dlp : chaînes, métadonnées, heatmap, audio, vidéo
  transcribe.py    faster-whisper, mots horodatés, cache JSON
  highlights.py    API Claude (sortie JSON structurée) + recalage sur les phrases
  reframe.py       suivi de visage YuNet + plan de recadrage
  subtitles.py     sous-titres ASS « mot actif » + accroche
  render.py        rendu ffmpeg une passe, NVENC/x264
  pipeline.py      orchestration et boucle automatique
  shipper.py       envoi des clips au VPS
  publisher/       service VPS : réception, planification, publication, OAuth
```
