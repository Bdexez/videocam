# Journal des versions

## v0.2.0 — 18 décembre 2026

Depuis la version du 13 décembre (`56087a8`). Mise à jour pas à pas : [docs/MISE_A_JOUR.md](docs/MISE_A_JOUR.md).

**Changements cassants** : `rights` obligatoire sur chaque source de `config.yaml` (sinon le worker ne démarre
pas) ; les comptes passent en base et se gèrent depuis le tableau de bord ; les clips restent 30 jours sur le VPS.

### Mise à l'épreuve et calibrage
- Lot 0 — Tests réels : `videocam smoke llm` (tokens, cache, coût) et `videocam smoke upload` en privé ; CI sur toutes les PR.
- Lot 1 — Statistiques : droits `video.list` et `instagram_business_manage_insights`, clé API YouTube, erreurs visibles.
- Lot 2 — TikTok en mode brouillon (inbox) par compte, légende à coller, statistiques après publication.
- Lot 3 — Sélection IA : prompt caching, tarifs en config, grille de notation, budget par fenêtre, re-classement, provider OpenAI.
- Lot 4 — Banc d'évaluation `videocam eval` (précision, rappel, IoU, coût, latence).
- Lot 5 — Recadrage et rythme : changements de plan, jump-cuts sur les mots, mots de remplissage, diarisation optionnelle.
- Lot 6 — Sortie et sécurité : MP4 vérifiés, secrets séparés, limite de `/login`, droits obligatoires par source, services durcis.
- Lot 7 — Textes par plateforme (titre YouTube, légendes TikTok et Instagram, variantes d'accroche) dans le même appel.

### Chaîne vidéo
- Lot 0 — Chronos par étape dans `state.db` et `videocam bench` sur sources synthétiques.
- Lot A1 — Coupes précises : point calme, plans, réaction, micro-fondus, garde-fous des jump-cuts, grille d'images.
- Lot A2 — Filtre des hallucinations Whisper, alignement forcé optionnel, indicateurs audio, cold open, clips en 2 morceaux.
- Lot B1 — Passages jusqu'en 2160p pour le recadrage, glissement du cadre (`motion: ease`).

### Autonomie : « je n'ai qu'à créer des comptes »
- Lot 1 — Comptes en base, ajout en 3 étapes depuis le tableau de bord, prise en compte à chaud, profil lu à la connexion.
- Lot 2 — Bibliothèque de clips (jours, Go) et redistribution vers les nouveaux comptes et les files qui se vident.
- Lot 3 — PC appairé (`videocam pair`), battement de cœur, config centrale, prévision de stock et alertes.
- Lot 4 — Sources par niche : droits `own` / `whitelist` / `creative_commons`, recherches Creative Commons, rendement, production à la demande.
- Lot 5a — Variantes par compte (filigrane, musique libre de droits selon l'humeur), couverture choisie.
- Lot 5b — Séries « Partie 1/2 » et sous-titres traduits par compte.
- Lot 6 — Garde-fous : SponsorBlock, modération, anti-doublon perceptuel, démarrage en douceur, période d'essai privée.
- Lot 7a — Maintenance : yt-dlp à jour avec canari, blocages YouTube détectés, budget LLM, disque, sauvegardes chiffrées.
- Lot 7b — Déploiement : `videocam upgrade`, workflow GitHub du VPS avec retour arrière, `install-worker.sh`, image Docker.
- Lot 8a — Quota YouTube partagé par le projet Google, démarches (audits) détectées au tableau de bord.
- Lot 8b — Créneaux appris à partir des vues, validation en un geste depuis Telegram.
- Lot 9 — Faux serveurs des 3 plateformes et test de bout en bout en CI ; envoi YouTube « resumable » direct.
