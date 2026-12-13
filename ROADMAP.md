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
- [ ] `videocam status` depuis le PC, service systemd du worker, `.env.example`
- [ ] README à jour
