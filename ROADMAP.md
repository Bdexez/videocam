# Feuille de route — automatisation complète

Objectif : produire un maximum de shorts pertinents et les publier sans intervention sur
des comptes YouTube, TikTok et Instagram existants.

Légende : [x] fait · [ ] à faire

## 1. Worker : robustesse et pertinence
- [x] un seul appel `fetch_meta` par vidéo (il était fait deux fois)
- [x] nouvelles tentatives sur les vidéos en échec (compteur `attempts`), migration du schéma SQLite
- [x] transcription envoyée à l'IA découpée en phrases horodatées (bornes plus précises)
- [x] nombre de clips proportionnel à la durée de la vidéo (`minutes_per_clip`)
- [x] appel Claude en streaming, effort réglable, gestion des refus, repli serveur (`fallbacks`)
- [x] réglages par chaîne : nombre de clips, ligne éditoriale, comptes cibles

## 2. Ingestion : efficacité et sources
- [x] téléchargement des seuls passages retenus (sections yt-dlp, exactes à l'image près)
- [x] sources locales : dossier surveillé de vidéos (tes propres contenus)

## 3. Rendu
- [x] suivi de visage via un flux ffmpeg (rapide, multi-thread, respecte les edit lists)
- [x] mise en page « split » automatique pour les podcasts à deux intervenants
- [x] rendu de plusieurs clips en parallèle

## 4. Publisher : multi-comptes et planification intelligente
- [x] plusieurs comptes par plateforme, routage des clips par compte
- [x] connexion YouTube par OAuth web sur le VPS (plus besoin de copier le refresh token)
- [x] file « à la demande » : à chaque créneau on publie le meilleur clip en attente (score × fraîcheur)
- [x] créneaux automatiques répartis dans une plage horaire, plafond par jour et par compte
- [x] erreurs de compte (quota, jeton) : pause du compte sans brûler les clips
- [x] quota YouTube dépassé traité comme temporaire (il était considéré comme définitif)
- [x] publication en parallèle par compte (un upload Instagram lent ne bloque plus tout)
- [x] réception idempotente des clips (pas de doublon si le PC renvoie)
- [x] expiration des clips trop vieux, endpoint `/api/status`

## 5. Exploitation
- [x] contre-pression : le worker ralentit quand la file du VPS dépasse N jours
- [x] `videocam status` depuis le PC, service systemd du worker, `.env.example`
- [x] README à jour

## 6. À faire de ton côté (impossible à automatiser dans le code) — guide : docs/MISE_EN_ROUTE.md
État au 2026-12-03 : pas encore de VPS, d'apps développeur ni de clé Anthropic.
- [ ] louer un VPS + sous-domaine pointant dessus
- [ ] créer la clé API Anthropic
- [ ] créer les apps développeur : Google Cloud (OAuth « Application Web »), TikTok for Developers
      (Content Posting API), Meta (Instagram API with Instagram Login)
- [ ] remplir le `.env` du VPS, puis appairer le PC (`videocam pair`, code sur le tableau de bord)
- [ ] ajouter chaque compte depuis `https://<vps>/dashboard` (« Ajouter un compte » : plateforme → autorisation → réglages)
- [ ] demander l'audit TikTok (sinon publications privées uniquement) et l'audit / extension de quota YouTube
- [ ] vérifier les droits sur les sources (tes vidéos, programmes de clipping, autorisations écrites)

## Validé
- 60 tests automatiques (sécurité publisher, concurrence SQLite, arrêt propre, rendu ffmpeg réel crop/split/dynamique/flou/sans audio/HDR→SDR/jump-cuts/musique avec ducking, chunking longues vidéos, validation humaine `pending_review`, notifications webhooks, analytics, `videocam preview`, migration)
- téléchargement réel par sections sur YouTube + rendu NVENC 1080x1920 exact à l'image près
- service publisher lancé via `videocam publisher`, endpoints /health, /api/status, /api/analytics, /login, /dashboard, /oauth
- non testé en réel : appel à l'API Claude (client simulé), uploads sur les plateformes (pas de comptes) — à faire avec `videocam smoke llm` / `videocam smoke upload <compte>` (docs/MISE_EN_ROUTE.md §8)

## 7. Raccourcir la mise en route (ajouté après revue)
- [x] vérification réelle des comptes connectés sans rien publier (`videocam check`, `/api/check`)
- [x] assistant `videocam setup` : génère `.env`, `config.yaml`, `publisher.yaml` et les liens de connexion
- [x] script d'installation du VPS (`deploy/install-vps.sh`)

## 8. Durcissement, qualité éditoriale et exploitation (P0 → P1 → P2)
- [x] P0.1 : authentification par cookie de session (`HttpOnly`, `Secure`, `SameSite=Lax`), URLs `/media` signées temporaires, validation/plafond `POST /api/clips`, chiffrement optionnel des jetons OAuth au repos (`VIDEOCAM_TOKENS_KEY`)
- [x] P0.2 : verrous complets `WorkerDB`, `PRAGMA busy_timeout=5000`, arrêt propre (`SIGTERM`/`SIGINT` + attente uploads en cours), nettoyage des sections partielles
- [x] P0.3 : passage de `src_size` à `track_faces`, vidéos sans audio, conversion HDR → SDR, invalidation cache Whisper par modèle/langue, validation Pydantic stricte, vérifications police & espace disque dans `videocam doctor`
- [x] P1.4 : suivi intelligent de l'interlocuteur actif (mouvement zone bouche) et transitions dynamiques `crop`/`split`
- [x] P1.5 : fenêtres glissantes avec recouvrement pour longues vidéos, Prompt Caching Anthropic, suivi tokens/coûts dans `state.db`, interface abstraite `HighlightProvider`
- [x] P1.6 : presets sous-titres & accroches, safe zones UI TikTok/Reels/Shorts, suppression douce des silences (jump-cuts), filigrane discret, musique de fond avec ducking audio
- [x] P1.7 : mode validation humaine (`require_approval` / `pending_review`) et dashboard interactif (lecteur `<video>`, édition rapide, filtres, actions directes)
- [x] P2.8 : notifications webhooks (Discord / Telegram / JSON) avec anti-spam & résumé quotidien, commande `videocam preview`
- [x] P2.9 : boucle analytique (`metrics` dans `publisher.db`, récupération YouTube/TikTok/Instagram, `/api/analytics` et affichage dashboard)
- [x] P2.10 : configuration `ruff` + `mypy` dans `pyproject.toml`, workflow GitHub Actions CI et suite de tests étendue

## 9. Mise à l'épreuve et calibrage (lots 0 → 7, une PR par lot)
- [x] Lot 0 : tests réels minimaux `videocam smoke llm` (tokens, cache, coût) et `videocam smoke upload <compte>` (privé)
- [x] Lot 1 : analytics fonctionnelles (scopes, clé API YouTube, erreurs visibles dans status/check/dashboard, TikTok sans identifiant public)
- [x] Lot 2 : mode TikTok « inbox » (brouillons à finaliser dans l'appli, légende à coller, stats après publication)
- [x] Lot 3 : sélection IA — prompt caching effectif, tarifs en config, grille de notation, fenêtres et re-classement, provider OpenAI
- [x] Lot 4 : banc d'évaluation `videocam eval` (jeu d'exemple fictif, guide docs/EVALUATION.md)
- [x] Lot 5 : recadrage par plans, seuils relatifs, jump-cuts sur les mots + mots de remplissage, diarisation optionnelle
- [x] Lot 6 : validation ffprobe des MP4, cryptography déclaré, secrets séparés + limite /login, droits par source, services systemd durcis
- [x] Lot 7 : textes par plateforme (titre YouTube, légendes TikTok/Instagram, 2 variantes d'accroche) générés dans le même appel

## 10. Chaîne vidéo : précision, qualité, temps (lots 0, A, B, C, D)
- [x] Lot 0 : chronos par étape dans state.db (`videocam status`) et `videocam bench` (docs/BENCH.md)
- [x] Lot A1 : coupes précises (point calme, plans, réaction, micro-fondus, garde-fous des jump-cuts)
- [x] Lot A2 : filtre des hallucinations, alignement forcé (extra), indicateurs audio pour le LLM, cold open / 2 segments
- [x] Lot B1 : passages jusqu'en 2160p pour le recadrage (repli auto), glissement du cadre (motion: ease) ; B3 et seuils/diarisation de B5 faits au lot 5
- [ ] Lot B2 : zoom adaptatif, intervenant actif par corrélation avec l'enveloppe de parole, contenu sans visage (suivi du mouvement, stack)
- [ ] Lot C : performance
- [ ] Lot D : contrôle qualité automatique

## 11. Autonomie : « je n'ai qu'à créer des comptes » (lots 1 → 9)
- [x] Lot 1 : comptes en base (import auto du YAML), ajout / modification / suppression depuis le dashboard, prise en compte à chaud, profil lu à la connexion
- [x] Lot 2 : bibliothèque de clips (conservation en jours et en Go) et redistribution vers les nouveaux comptes et les files qui se vident
- [x] Lot 3 : config du PC centralisée sur le VPS, appairage (`videocam pair`, jeton dédié), battement de cœur et alerte, prévision de stock par compte
- [x] Lot 4 : sources par niche (droits own / whitelist / creative_commons), recherches Creative Commons par l'API YouTube Data avec licence revérifiée, contrôle de niche par LLM, rendement par source, fonds de catalogue, production à la demande, thème et humeur par clip
- [x] Lot 5a : variantes par compte (filigrane, musique) avec le même clip_key et l'analyse du master réutilisée, banque de musique libre de droits par humeur, couverture choisie (TikTok, Instagram)
- [x] Lot 5b : séries « Partie 1/2 » (découpe aux fins de phrase, même compte, publication dans l'ordre), sous-titres, accroche et légendes traduits par compte
- [x] Lot 6 : SponsorBlock, modération par un modèle léger avant rendu, anti-doublon par empreinte perceptuelle, démarrage en douceur (ramp_up_days), période d'essai en privé (trial_posts)
- [x] Lot 7a : yt-dlp à jour avec canari et retour arrière, blocages YouTube détectés (alerte, pause progressive, sans contournement), budget LLM, ménage du disque, alertes d'expiration des connexions, sauvegarde quotidienne chiffrée
- [x] Lot 7b : `videocam upgrade` (retour arrière), workflow de déploiement du VPS (manuel ou release, tests puis update-vps.sh avec retour arrière), install-worker.sh, image Docker CUDA et mode CPU
- [x] Lot 8a : quota YouTube partagé par le projet Google (envois comptés, partage équitable, blocage commun), démarches détectées automatiquement (audits TikTok, YouTube, Meta, extension de quota)
- [x] Lot 8b : créneaux appris à partir des vues (avec exploration), validation en un geste depuis Telegram (boutons signés, webhook à jeton secret)
- [x] Lot 9 : faux serveurs YouTube, TikTok, Instagram (`videocam fake-platforms`, VIDEOCAM_FAKE_PLATFORMS) et test de bout en bout en CI (compte ajouté → OAuth → bibliothèque → publication au premier créneau) ; envoi YouTube réécrit en protocole « resumable » direct (reprise après coupure)
