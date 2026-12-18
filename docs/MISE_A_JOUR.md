# Passer de la version du 13 décembre à cette version (v0.2.0)

La version du 13 décembre correspond au commit `56087a8` de `main`. La v0.2.0 regroupe 29 commits : tests
réels, statistiques, chaîne vidéo, et un VPS qui gère seul les comptes, la bibliothèque de clips et le PC de
rendu (liste complète : [CHANGELOG.md](../CHANGELOG.md)).

En bref : **sauvegarder les deux bases, mettre à jour le VPS, puis le PC en ajoutant `rights` à chaque source**.
Les bases se migrent seules au démarrage, sans perte ; les anciens `publisher.yaml` et `.env` restent valables.

## 1. Sauvegarder avant tout

Sur le VPS :

```bash
sudo systemctl stop videocam-publisher
cd /opt/videocam/publisher-data
sudo -u videocam python3 -c "import sqlite3; sqlite3.connect('publisher.db').backup(sqlite3.connect('publisher-avant-v0.2.0.db'))"
```

Sur le PC (dossier du projet) :

```bash
systemctl --user stop videocam-worker
python3 -c "import sqlite3; sqlite3.connect('data/state.db').backup(sqlite3.connect('data/state-avant-v0.2.0.db'))"
```

L'API de sauvegarde de SQLite copie une base cohérente même en mode WAL (copier seulement `publisher.db`
pourrait oublier les dernières écritures restées dans `publisher.db-wal`). Garde aussi une copie du `.env` et
des fichiers YAML.

## 2. Ordre : le VPS d'abord, puis le PC

Le nouveau VPS accepte l'ancien PC tel quel : mêmes routes, et le jeton `VIDEOCAM_TOKEN` reste accepté. À
l'inverse, un PC à jour face à un ancien VPS perdrait ses nouveautés : battement de cœur et config centrale
ignorés, variantes par compte refusées (elles seraient abandonnées, seul le master partirait). Mets donc le VPS
à jour en premier ; le PC peut suivre plus tard sans rien casser.

## 3. Mettre à jour le VPS

Depuis une copie du dépôt à la v0.2.0 (sur le VPS ou envoyée par `scp`) :

```bash
git clone --branch v0.2.0 https://github.com/Bdexez/videocam /tmp/videocam-v0.2.0
sudo bash /tmp/videocam-v0.2.0/deploy/update-vps.sh
```

Le script sauvegarde le code en place, installe, redémarre et vérifie `/health`, avec retour à l'ancienne
version en cas d'échec ; il ne touche ni `publisher-data/`, ni `.env`, ni `publisher.yaml`. Au premier
démarrage, les comptes de `publisher.yaml` sont importés dans la base (le tableau de bord devient l'endroit où
les gérer) et les nouvelles tables sont créées. Pour les mises à jour suivantes, le workflow GitHub
« Déploiement du VPS » fait la même chose (voir [MISE_EN_ROUTE.md](MISE_EN_ROUTE.md) §9).

## 4. Mettre à jour le PC

### `rights` obligatoire sur chaque source

Le worker refuse désormais de démarrer si une chaîne, un dossier surveillé ou une recherche ne dit pas sur
quoi reposent tes droits de publication. Valeurs : `own` (tes vidéos), `whitelist` (la chaîne t'a autorisé :
programme de clipping, accord écrit) ou `creative_commons` (licence CC BY, revérifiée sur chaque vidéo avant
tout téléchargement). Les noms `clipping_program` et `permission` sont aussi acceptés et valent `whitelist`.

Avant (version du 13 décembre) :

```yaml
sources:
  channels:
    - url: https://www.youtube.com/@NomDeLaChaine
      lang: fr
  local_dirs:
    - path: /home/moi/Videos/a-decouper
```

Après :

```yaml
sources:
  channels:
    - url: https://www.youtube.com/@NomDeLaChaine
      rights: whitelist
      lang: fr
  local_dirs:
    - path: /home/moi/Videos/a-decouper
      rights: own
```

Sans ce champ, le démarrage s'arrête avec un message qui nomme la source fautive.

### Installer la nouvelle version

L'ancienne version n'a pas encore la commande `videocam upgrade` ; la première fois :

```bash
cd ~/delivery/videocam
git fetch --tags && git checkout v0.2.0
.venv/bin/pip install -e ".[worker]"
systemctl --user restart videocam-worker
```

Ensuite, `videocam upgrade` fera tout cela (avec retour arrière si la nouvelle version ne se charge pas).

### Appairer le PC (recommandé)

Sur le tableau de bord, « PC de rendu » → « Appairer un PC », puis sur le PC :
`videocam pair https://<vps> <code>`. Le PC reçoit un jeton à lui, limité à l'envoi des clips et à la lecture
de l'état (`VIDEOCAM_WORKER_TOKEN` et `VIDEOCAM_VPS_URL` dans le `.env`). Sans appairage, l'ancien jeton
partagé continue de marcher.

## 5. Nouvelles variables du `.env` (toutes optionnelles)

| Variable | Où | Si elle est absente |
| --- | --- | --- |
| `VIDEOCAM_API_TOKEN` | PC + VPS | `VIDEOCAM_TOKEN` sert de jeton d'API |
| `VIDEOCAM_DASHBOARD_PASSWORD` | VPS | `VIDEOCAM_TOKEN` sert de mot de passe du tableau de bord |
| `VIDEOCAM_SIGNING_KEY` | VPS | `VIDEOCAM_TOKEN` signe les sessions et les liens `/media` |
| `VIDEOCAM_BACKUP_KEY` | VPS | la clé de signature, sinon `VIDEOCAM_TOKEN`, chiffre les sauvegardes quotidiennes |
| `VIDEOCAM_WORKER_TOKEN`, `VIDEOCAM_VPS_URL` | PC | écrits par `videocam pair` ; sinon l'ancien jeton et `shipper.vps_url` |
| `YOUTUBE_API_KEY` | VPS (stats), PC (recherches) | pas de statistiques YouTube, pas de recherches Creative Commons |
| `OPENAI_API_KEY` | PC | seulement pour `highlights.provider: openai` |
| `HUGGINGFACE_TOKEN` | PC | seulement pour `render.diarization` |

Seules les quatre premières retombent sur `VIDEOCAM_TOKEN` ; les autres activent une fonction précise et ne
manquent pas tant qu'elle n'est pas utilisée. Séparer les secrets reste recommandé : `install-vps.sh` génère
déjà `VIDEOCAM_SIGNING_KEY`. Garde `VIDEOCAM_BACKUP_KEY` aussi hors du VPS (gestionnaire de mots de passe) :
sans elle, une sauvegarde ne se déchiffre pas.

## 6. Comptes à reconnecter

De nouveaux droits sont demandés à la connexion ; un compte connecté avant les garde jusqu'à ce qu'on le
reconnecte (bouton « Reconnecter » dans ses réglages, ou `https://<vps>/oauth/<compte>/start`) :

- **TikTok** : `video.list` pour les statistiques ; `video.upload` seulement si tu passes un compte en mode
  brouillon (`tiktok_mode: inbox`), à reconnecter au moment de ce changement ;
- **Instagram** : `instagram_business_manage_insights` pour les statistiques ;
- **YouTube** (facultatif) : `youtube.readonly`, seulement pour afficher le nom de la chaîne au tableau de bord.

Sans reconnexion, la publication directe continue ; seules les statistiques (et l'affichage du profil)
manquent, et `videocam check` le signale compte par compte.

## 7. Ce qui change sans rien configurer

- Les comptes se gèrent depuis le tableau de bord ; un compte gardé dans `publisher.yaml` et jamais modifié au
  tableau de bord suit encore le YAML.
- Les clips reçus restent 30 jours sur le VPS (10 Go au plus, section `library`), au lieu d'être supprimés
  24 h après publication : prévois l'espace disque ou baisse `library.max_gb`.
- Sur le PC : modération par un modèle léger avant rendu, passages sponsorisés retirés (SponsorBlock), yt-dlp
  mis à jour chaque jour avec un canari, ménage du disque. Réglages dans `config.yaml` : `highlights.moderation`,
  `ingest.sponsorblock`, `ingest.ytdlp_auto_update`, `ingest.workdir_max_gb`.
- Sur le VPS : sauvegarde chiffrée quotidienne de la base, alertes d'expiration des connexions et de disque.
- Les comptes existants gardent leur comportement (pas de période d'essai ni de démarrage en douceur) ; ces
  réglages ne s'appliquent par défaut qu'aux comptes ajoutés depuis le tableau de bord.

## 8. Licence de l'alignement forcé

L'extra optionnel `align` (`pip install -e ".[align]"`, `transcribe.forced_alignment: true`) télécharge au
premier usage un modèle MMS d'environ 1 Go dont la licence par défaut est **CC-BY-NC 4.0 : usage non
commercial**. Il reste désactivé par défaut ; ne l'active pas pour des comptes monétisés sans avoir vérifié
cette licence ou choisi un autre modèle.

## 9. Revenir en arrière

Arrête les services, remets les bases sauvegardées à l'étape 1, puis reviens au code du 13 décembre :

- PC : `git checkout 56087a8 && .venv/bin/pip install -e ".[worker]"` ;
- VPS : depuis une copie du dépôt à `56087a8`, `sudo bash deploy/install-vps.sh <domaine>` (le script de cette
  version garde le `.env` et `publisher.yaml` en place).

L'ancienne version lit les comptes dans `publisher.yaml` : un compte ajouté ou modifié depuis le tableau de
bord après la mise à jour n'y figure pas. Remettre les bases sauvegardées est plus sûr que de garder les
nouvelles, même si l'ancienne version ignore les tables ajoutées.
