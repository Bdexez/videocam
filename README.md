# videocam

Nouveautés et mise à jour depuis la version du 13 décembre : [CHANGELOG.md](CHANGELOG.md) et
[docs/MISE_A_JOUR.md](docs/MISE_A_JOUR.md).

Pipeline automatique : surveille des chaînes YouTube (ou un dossier de tes propres vidéos), repère les
meilleurs moments de chaque nouvelle vidéo, en fait des shorts verticaux sous-titrés et les publie sur
**YouTube Shorts**, **TikTok** et **Instagram Reels**, sur autant de comptes que tu veux, sans intervention.

```
PC (GPU) — videocam run                                    VPS (HTTPS) — videocam publisher
┌──────────────────────────────────────────────────┐       ┌───────────────────────────────────────┐
│ sources : chaînes / playlists / dossier local    │       │ /api/clips  réception idempotente     │
│ yt-dlp : métadonnées + heatmap + audio seul      │       │ routage vers les comptes (langue,     │
│ faster-whisper : mots horodatés (GPU)            │       │   charge, 1 compte par plateforme)    │
│ Claude : moments forts, titres, hooks (JSON)     │ HTTP  │ file à la demande : à chaque créneau, │
│ yt-dlp : seulement les passages retenus          │ ────▶ │   le meilleur clip (score × fraîcheur)│
│ YuNet : suivi de visage / split 2 intervenants   │Bearer │ YouTube · TikTok · Instagram (OAuth)  │
│ ffmpeg : 1 passe, sous-titres, NVENC, parallèle  │ ◀──── │ pauses de compte (quota, jeton...)    │
│ contre-pression selon le stock du VPS            │status │ /dashboard, /api/status               │
└──────────────────────────────────────────────────┘       └───────────────────────────────────────┘
```

## Ce qui le rend rapide

- l'audio seul est téléchargé d'abord : une vidéo sans moment intéressant ne coûte jamais la vidéo ;
- ensuite **seuls les passages retenus** sont téléchargés (± 2 s), au lieu de toute la vidéo : pour un
  podcast de 2 h dont on tire 6 clips, ~7 min au lieu de 2 h. Le découpage est exact à l'image près ;
- Whisper `large-v3-turbo` en float16 et par lots sur GPU, transcription mise en cache ;
- détection de visage sur ~3 images/s via un flux ffmpeg (décodage multi-thread) ;
- un seul passage ffmpeg par clip (découpe, recadrage, sous-titres ASS, -14 LUFS, NVENC) et
  plusieurs clips rendus en parallèle (`render.workers`).
- chaque MP4 est vérifié avec ffprobe avant envoi (1080x1920, H.264 + AAC, durée et taille selon les
  plateformes visées) : un rendu non conforme part dans `data/clips/rejected/` au lieu d'être publié.

## Ce qui le rend pertinent

- Claude reçoit la transcription **phrase par phrase** avec les horodatages et la heatmap « moments les
  plus revus » de YouTube : les bornes tombent sur de vraies phrases, recalées ensuite sur les mots ;
- vidéos très longues (> 45 min) découpées en **fenêtres glissantes avec recouvrement** : chaque fenêtre
  reçoit un budget de clips proportionnel à sa durée, les doublons des zones de recouvrement sont fusionnés,
  puis un **appel court re-classe** tous les candidats ensemble (les scores bruts de fenêtres différentes
  ne sont pas comparables) ;
- **Prompt Caching** effectif : le préfixe commun aux fenêtres d'une vidéo (consignes, grille de notation,
  métadonnées, description) dépasse le minimum du modèle et porte le point de cache (`prompt_caching: auto`) ;
  tokens lus/écrits en cache journalisés et coût suivi dans `state.db`, tarifs par modèle dans
  `highlights.pricing` ;
- **grille de notation explicite** dans le prompt (85+ exceptionnel, 70-84 publiable, 50-69 moyen...),
  cohérente avec `min_score: 70` ; nombre de clips proportionnel à la durée (`minutes_per_clip`) ;
- providers interchangeables : Anthropic (défaut) ou OpenAI (`provider: openai`, `OPENAI_API_KEY`) ;
- dans le même appel, des **textes par plateforme** : titre YouTube, légende TikTok, légende Instagram et
  deux variantes d'accroche (éditables dans le tableau de bord) ; les clips reçus avant gardent les légendes
  construites depuis titre et description ;
- ligne éditoriale globale et par source (`extra_instructions`) ;
- mise en page automatique : suivi de l'**interlocuteur actif** (mouvement zone bouche/visage, seuils
  relatifs à la largeur de la source), **split haut/bas** et **transitions dynamiques crop/split** au sein
  d'un même clip, sinon fond flouté ; **changements de plan détectés** (score de scène ffmpeg) : recadrage
  net sur la coupe, suivi réinitialisé, bascules crop/split calées sur les coupes ; **diarisation** audio
  optionnelle (`render.diarization`, pyannote) pour savoir qui parle ;
- **source en 2160p pour le recadrage** (`ingest.reframe_max_height: 2160`, VP9/AV1 acceptés au-dessus de
  1080p, repli automatique) : le crop 9:16 n'est plus étiré ×1,78 ; **glissement du cadre** (`render.motion:
  ease`) au lieu du saut, instantané seulement sur un changement de plan ;
- **coupes précises** (`render.cut_refine`) : pré/post-roll, coupe au point le plus calme à ±150 ms de la
  frontière du mot (énergie RMS par 10 ms), jamais dans un mot ; un changement de plan à moins de 0,4 s du
  bord devient la coupe (ou la première image du bon plan est figée si un mot est à cheval) ; réaction
  (rires, applaudissements) gardée en option ; micro-fondus audio au bord et à chaque jump-cut ;
- signaux en option pour la sélection : **filtre des hallucinations Whisper** (phrases fantômes sur les
  silences, boucles, mots peu sûrs), **indicateurs audio par phrase** envoyés au LLM (pic de volume, débit,
  rires ou applaudissements), **alignement forcé** des mots des seuls passages retenus (extra `align`),
  **cold open** (la chute jouée avant le début) et **clips en 2 morceaux** (digression retirée) ;
- **jump-cuts calculés sur les mots Whisper** (trous entre les mots, pas le niveau sonore) et suppression
  optionnelle des mots de remplissage (« euh », « um »...) par langue, sous-titres recalés ;
- conversion **HDR → SDR** automatique, gestion des vidéos sans piste audio, presets de sous-titres
  (`default`, `hormozi`, `clean`, `box`, `neon`) dans les *safe zones* UI, jump-cuts doux optionnels,
  filigrane discret et musique de fond avec *ducking* audio ;
- côté VPS, le meilleur clip disponible part à chaque créneau, mode optionnel de **validation humaine**
  (`require_approval` / `pending_review`), alerting webhooks (Discord/Telegram/JSON) et suivi **analytics**.

> Première installation : suis le guide pas à pas [docs/MISE_EN_ROUTE.md](docs/MISE_EN_ROUTE.md)
> (serveur, apps YouTube/TikTok/Instagram, clé Anthropic, connexion des comptes).

## Installation du worker (PC)

Le `.env` du dossier courant est chargé automatiquement par la commande `videocam`.

Prérequis : Python 3.11+, ffmpeg dans le PATH, Deno ou Node (yt-dlp en a besoin pour les challenges
JavaScript de YouTube), pilote NVIDIA + CUDA 12 / cuDNN 9 pour la transcription GPU, police Montserrat.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[worker]"
videocam setup                              # assistant : .env, config.yaml, publisher.yaml, liens
videocam doctor                             # ffmpeg, GPU, NVENC, police, disque, clés, VPS joignable
videocam smoke llm                          # vrai appel à Claude sur une transcription fictive (tokens, coût)
videocam smoke upload yt-main               # vrai upload de test, en privé, sur un compte du VPS
videocam eval -m claude-sonnet-5-5 -m claude-haiku-5-5  # banc d'évaluation (docs/EVALUATION.md)
videocam bench                              # bench de la chaîne vidéo : temps par étape, taille, qualité (docs/BENCH.md)
videocam preview "https://www.youtube.com/watch?v=..."   # aperçu rapide en local sans envoyer au VPS
videocam process "https://www.youtube.com/watch?v=..."   # traite une vidéo (URL ou fichier local)
videocam run                                # mode automatique (arrêt propre SIGTERM/SIGINT)
```

Pour qu'il tourne en permanence : `deploy/videocam-worker.service` (service systemd utilisateur).
Si YouTube répond « Sign in to confirm you're not a bot », exporte tes cookies dans `cookies.txt`
et renseigne `ingest.cookies_file`.

## Installation du publisher (VPS)

Copie le dépôt (avec le `.env` et le `publisher.yaml` produits par `videocam setup`) sur un VPS
Debian/Ubuntu dont le domaine pointe vers son IP, puis :

```bash
sudo bash deploy/install-vps.sh clips.mondomaine.fr
```

Le script installe Python, Caddy (HTTPS automatique), le service systemd, et affiche l'adresse du
tableau de bord. Installation manuelle : `pip install -e ".[publisher]"`, `videocam publisher`,
derrière `deploy/Caddyfile` et `deploy/videocam-publisher.service`.

## Connexion des comptes existants

1. Crée une app développeur par plateforme (une seule app suffit pour tous tes comptes) :

| Plateforme | App à créer | Redirect URI |
|---|---|---|
| YouTube | Projet Google Cloud, API YouTube Data v3 activée, client OAuth **« Application Web »** | `https://<vps>/oauth/youtube/callback` |
| TikTok | App TikTok for Developers, produit Content Posting API (Direct Post) | `https://<vps>/oauth/tiktok/callback` |
| Instagram | App Meta avec « Instagram API with Instagram Login » ; comptes pro (Créateur ou Entreprise) | `https://<vps>/oauth/instagram/callback` |

2. Mets les identifiants dans le `.env` du VPS, puis ajoute les comptes depuis le tableau de bord
   (plateforme → autorisation → réglages préremplis) ; les `accounts` de `publisher.yaml` restent acceptés.
3. Ouvre `https://<vps>/dashboard` et connecte-toi avec `VIDEOCAM_DASHBOARD_PASSWORD` (à défaut
   `VIDEOCAM_TOKEN` ; session cookie `HttpOnly`, `Secure`, `SameSite=Lax`, signée par `VIDEOCAM_SIGNING_KEY`,
   5 échecs de connexion par minute et par IP au plus — le secret ne passe jamais dans l'URL). Le tableau de bord affiche un lien
   « connecter » (`https://<vps>/oauth/<nom du compte>/start`) pour chaque compte. Les jetons OAuth
   peuvent être chiffrés au repos en définissant `VIDEOCAM_TOKENS_KEY` dans `.env`.

`videocam check` (depuis le PC) interroge ensuite chaque plateforme **sans rien publier** et confirme,
compte par compte, que la connexion est utilisable (nom du compte, niveaux de confidentialité permis,
quota restant). La page affichée après chaque connexion fait la même vérification.
`videocam status` ou le tableau de bord montrent ensuite, par compte : connexion, stock
en file, publications, échecs, prochain créneau et dernière erreur.

## Maximiser le nombre de publications

Débit maximal par jour = somme des `max_per_day` de tes comptes. Pour l'augmenter :

- **ajoute des comptes** (`accounts`), par exemple un par langue (`languages: [en]`) ou par thème
  (`accounts:` côté source pour router une chaîne vers un compte) ;
- **ajoute des sources** : plus de chaînes, des playlists, ou ton dossier de vidéos (`local_dirs`) ;
- règle `max_per_day`, `window` / `slots` et `min_gap_minutes` par compte ;
- la contre-pression (`shipper.max_backlog_days`) évite de produire pour rien : le PC met la production
  en pause quand **tous** les comptes actifs ont assez de stock, et reprend dès qu'un compte en manque.

`one_account_per_platform: true` (par défaut) envoie chaque clip sur un seul compte par plateforme : les
plateformes pénalisent le même contenu republié sur plusieurs comptes.

Les clips restent dans une bibliothèque sur le VPS (30 jours, 10 Go par défaut, section `library`) : un compte
ajouté plus tard, ou une file qui se vide, reçoit les clips éligibles (langue, niche, âge) sans attendre le PC.

## Ce que le système gère seul

- quota YouTube épuisé, plafond Instagram atteint, anti-spam TikTok, jeton expiré : le **compte** est mis
  en pause (jusqu'à la réinitialisation du quota, par exemple) et ses clips restent en file ;
- contenu refusé par une plateforme : le job est abandonné pour ce compte seulement ;
- erreur réseau : nouvel essai avec délai croissant, sans bloquer les autres comptes ;
- vidéo source en échec : nouvelle tentative au tour suivant (`sources.max_attempts`) ;
- renvoi d'un clip déjà reçu (coupure réseau) : ignoré grâce à `clip_key`.

## Limites des plateformes à connaître

- **TikTok** : tant que l'app n'a pas passé l'audit TikTok, toutes les publications sont privées
  (`SELF_ONLY`), au maximum 5 comptes par 24 h, et ces comptes doivent être en privé. L'audit vérifie
  l'usage prévu et l'expérience de publication, qui demande notamment le consentement explicite de
  l'utilisateur avant chaque envoi. Le mode `tiktok_mode: inbox` dépose les clips dans les brouillons de
  l'appli TikTok (droit `video.upload`, 5 brouillons en attente au plus sur 24 h) : tu les publies à la main.
- **YouTube** : les vidéos envoyées par un projet Google Cloud non vérifié (créé après juillet 2020)
  restent privées jusqu'à un audit de conformité. Le quota d'API par défaut ne permet que quelques uploads
  par jour : demande une extension de quota à Google si tu vises plus.
- **Instagram** : nombre de publications via l'API limité sur 24 h glissantes (vérifié avant chaque envoi) ;
  vidéo SDR, débit ≤ 25 Mbps.
- **Contenu réutilisé** : YouTube démonétise les chaînes dont les vidéos reprennent le contenu d'autrui sans
  apport original significatif, même avec l'autorisation du créateur ; TikTok et Instagram réduisent la
  portée du contenu non original.
- **Droits** : publier des extraits de vidéos dont tu n'as pas les droits t'expose aux réclamations
  Content ID, aux retraits pour atteinte au droit d'auteur et à la suppression des comptes. Pour des sources
  sûres, utilise tes propres vidéos (`local_dirs`), des créateurs qui ont un programme de clipping ou qui
  t'ont donné une autorisation écrite, ou des vidéos sous licence Creative Commons.
  Chaque source déclare donc obligatoirement `rights: own | whitelist | creative_commons` (`clipping_program`
  et `permission` restent acceptés) ; une source sans ce champ est refusée au chargement de la config, et la
  valeur suit chaque clip jusqu'au VPS (`meta.rights`). Les recherches (`sources.searches`) n'acceptent que
  `creative_commons`, et la licence est revérifiée sur chaque vidéo avant tout téléchargement.

## API du publisher

| Méthode | Chemin | Rôle |
|---|---|---|
| POST | `/api/clips` | réception d'un clip (multipart `file` MP4 validé + `meta`, taille plafonnée) |
| PATCH | `/api/clips/{id}` | édition rapide titre, hook, description, hashtags, textes YouTube / TikTok / Instagram |
| GET | `/api/status` | comptes, files, créneaux, stock minimal (`backlog_days`) |
| GET | `/api/check` | vérifie chaque compte auprès de sa plateforme, sans publier |
| GET | `/api/jobs?status=&account=` | historique, file et clips en `pending_review` |
| POST | `/api/jobs/{id}/approve` · `/reject` · `/publish-now` | validation humaine et publication immédiate |
| POST | `/api/jobs/{id}/retry` · `/cancel` | relancer un job · retirer un job de la file |
| POST | `/api/accounts/{nom}/resume` · `/check` | lever la pause d'un compte · vérifier la connexion |
| POST | `/api/accounts/{nom}/smoke-upload` | upload de test en privé hors file (`videocam smoke upload`) |
| GET / POST | `/api/analytics` · `/api/analytics/refresh` | métriques vues/likes/commentaires et corrélation par score (YouTube : `YOUTUBE_API_KEY` ; TikTok : droit `video.list` ; Instagram : `instagram_business_manage_insights`) |
| GET | `/media/{fichier}?exp=&sig=` | téléchargement sécurisé par URL signée temporaire (Instagram) ou session |
| GET / POST | `/login` · `/logout` · `/dashboard` | connexion par cookie de session et tableau de bord interactif |

Toutes les routes `/api` demandent `Authorization: Bearer <VIDEOCAM_API_TOKEN>` (à défaut `VIDEOCAM_TOKEN`) ou un
cookie de session valide.

## Tests

```bash
pip install -e ".[worker,publisher,dev]"
pytest
```

## Structure

```
src/videocam/
  onboarding.py    assistant `videocam setup`
  config.py        configuration YAML (worker, publisher, comptes) + secrets par variables d'environnement
  ingest.py        yt-dlp : chaînes, métadonnées, heatmap, audio, sections ; sources locales
  transcribe.py    faster-whisper, mots horodatés, cache JSON
  highlights.py    API Claude / OpenAI (sortie JSON structurée, streaming, cache) + recalage sur les phrases
  evaluation.py    banc d'évaluation `videocam eval` (précision/rappel à IoU ≥ 0,5, coût, latence)
  smoke.py         tests réels minimaux `videocam smoke llm|upload`
  bench.py         bench de la chaîne vidéo sur des sources ffmpeg synthétiques (`videocam bench`)
  quality.py       indicateurs qualité d'un clip (loudness, pic, clics, noir, figé, plans au bord)
  timing.py        chronométrage des étapes (table `timings` de state.db, `videocam status`)
  reframe.py       suivi de visage YuNet via ffmpeg, changements de plan, plan de recadrage, split 2 intervenants
  diarize.py       diarisation optionnelle (pyannote) : quel visage parle
  cutpoints.py     coupes précises : énergie RMS, point calme, plans, réaction, garde-fous des jump-cuts
  hallucinations.py  filtre des hallucinations Whisper (phrases fantômes, boucles, mots peu sûrs)
  audiocues.py     indicateurs audio par phrase pour le LLM (volume, débit, réaction)
  align.py         alignement forcé optionnel des mots des passages retenus (ctc-forced-aligner)
  subtitles.py     sous-titres ASS « mot actif » + accroche
  render.py        rendu ffmpeg une passe, NVENC/x264
  pipeline.py      orchestration, rendu parallèle, contre-pression, boucle automatique
  shipper.py       envoi des clips au VPS, état du VPS
  publisher/       service VPS : réception, routage, file à la demande, publication, OAuth, tableau de bord
```
