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
- [ ] remplir le `.env` du VPS et déclarer tes comptes dans `publisher.yaml`
- [ ] connecter chaque compte : `https://<vps>/oauth/<compte>/start?key=<VIDEOCAM_TOKEN>`
- [ ] demander l'audit TikTok (sinon publications privées uniquement) et l'audit / extension de quota YouTube
- [ ] vérifier les droits sur les sources (tes vidéos, programmes de clipping, autorisations écrites)

## Validé
- 35 tests automatiques (rendu ffmpeg réel crop/split/flou, sections, pipeline local, publisher, migration)
- téléchargement réel par sections sur YouTube + rendu NVENC 1080x1920 exact à l'image près
- service publisher lancé via `videocam publisher`, endpoints /health, /api/status, /oauth
- non testé en réel : appel à l'API Claude (client simulé), uploads sur les plateformes (pas de comptes)

## 7. Raccourcir la mise en route (ajouté après revue)
- [x] vérification réelle des comptes connectés sans rien publier (`videocam check`, `/api/check`)
- [x] assistant `videocam setup` : génère `.env`, `config.yaml`, `publisher.yaml` et les liens de connexion
- [x] script d'installation du VPS (`deploy/install-vps.sh`)
