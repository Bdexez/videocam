# Mise en route : de zéro à la publication automatique

Ce qu'il te faut et que le code ne peut pas créer à ta place : un serveur HTTPS, une app développeur par
plateforme, une clé API Anthropic. Compte environ une heure, hors délais de validation des plateformes.

## 0. Essayer sans aucun compte (optionnel)

Avant de créer les apps, tout le parcours peut tourner sur ta machine avec de faux YouTube, TikTok et
Instagram : connexion des comptes depuis le tableau de bord (écran d'autorisation simulé), redistribution,
publication au créneau, statistiques.

```bash
videocam fake-platforms --port 9100            # dans un terminal
VIDEOCAM_FAKE_PLATFORMS=http://127.0.0.1:9100 YOUTUBE_CLIENT_ID=x YOUTUBE_CLIENT_SECRET=x \
  TIKTOK_CLIENT_KEY=x TIKTOK_CLIENT_SECRET=x INSTAGRAM_APP_ID=x INSTAGRAM_APP_SECRET=x \
  videocam publisher                           # dans un autre (public_base_url: http://127.0.0.1:8080)
```

Le même scénario tourne à chaque CI (`tests/test_bout_en_bout.py`) : nouveau compte → bibliothèque → publication
au premier créneau, pour les trois plateformes.

## 1. Le serveur (VPS) et le domaine

TikTok et Instagram exigent une adresse HTTPS publique : pour la connexion des comptes (redirect OAuth) et,
pour Instagram, pour télécharger la vidéo. Le publisher est léger : il ne fait que stocker et envoyer.

- **VPS** : n'importe quel VPS Debian 12 ou Ubuntu 24.04 avec 1 vCPU, 2 Go de RAM et 20 Go de disque
  (quelques euros par mois chez les hébergeurs courants).
- **Domaine** : un sous-domaine suffit (ex. `clips.mondomaine.fr`). Crée un enregistrement DNS **A** (et
  **AAAA** si IPv6) qui pointe vers l'IP du VPS, et attends qu'il réponde (`ping clips.mondomaine.fr`).
- Ouvre les ports 80 et 443 (pare-feu de l'hébergeur).

Garde l'URL finale sous la main, notée `https://<vps>` ci-dessous.

## 2. Clé API Anthropic

Sur la console Anthropic (console.anthropic.com) : *API Keys* → *Create Key*. Elle ira dans `.env` sous
`ANTHROPIC_API_KEY`. Coût indicatif : une vidéo d'une heure représente quelques dizaines de milliers de
tokens d'entrée par analyse.

## 3. App YouTube (Google Cloud)

1. console.cloud.google.com → crée un projet.
2. *APIs et services* → *Bibliothèque* → active **YouTube Data API v3**.
3. *Écran de consentement OAuth* : type « Externe », ajoute ton adresse dans les **utilisateurs test**, et le
   champ d'application `https://www.googleapis.com/auth/youtube.upload`.
4. *Identifiants* → *Créer des identifiants* → **ID client OAuth** → type **Application Web** :
   - URI de redirection autorisé : `https://<vps>/oauth/youtube/callback`
5. Copie l'ID client et le secret → `YOUTUBE_CLIENT_ID` / `YOUTUBE_CLIENT_SECRET`.
6. Statistiques (optionnel, pour `analytics`) : *Identifiants* → *Créer des identifiants* → **Clé API**,
   restreinte à l'API YouTube Data v3 → `YOUTUBE_API_KEY`. Le jeton de connexion (`youtube.upload`) ne permet
   pas de lire les vues : les statistiques publiques passent par cette clé. Les vidéos privées (projet non
   audité) n'ont pas de statistiques publiques.

À savoir : tant que le projet n'a pas passé l'audit de conformité de l'API YouTube, les vidéos envoyées
restent **privées**, et le quota par défaut ne permet que quelques uploads par jour. Le formulaire d'audit et
de demande de quota est dans la documentation de l'API YouTube (« YouTube API Services - Audit and Quota
Extension Form »). En mode « Test », le jeton de connexion expire au bout de 7 jours : publie l'application
(écran de consentement → « Publier ») pour un jeton durable.

## 4. App TikTok (TikTok for Developers)

1. developers.tiktok.com → *Manage apps* → crée une app.
2. Ajoute le produit **Login Kit** et le produit **Content Posting API**, avec l'option **Direct Post**.
3. Scopes : `user.info.basic`, `video.publish` et `video.list` (lecture des vues/likes/commentaires de tes
   vidéos pour `analytics` ; s'il n'apparaît pas, ajoute le produit **Display API**).
4. Redirect URI : `https://<vps>/oauth/tiktok/callback`
5. Copie *Client key* et *Client secret* → `TIKTOK_CLIENT_KEY` / `TIKTOK_CLIENT_SECRET`.

À savoir : avant l'audit TikTok de l'app, les publications sont **privées** (`SELF_ONLY`), limitées à
5 comptes par 24 h, et ces comptes doivent être en mode privé. L'audit exige une expérience de publication
où l'utilisateur consent explicitement à chaque envoi : l'envoi entièrement automatique n'est accepté par
TikTok que dans ce cadre. Lis leurs règles avant de soumettre.

### Mode « brouillon » (inbox) : tu finalises dans l'appli

Par compte, `tiktok_mode: inbox` dans `publisher.yaml` remplace la publication directe par un dépôt dans les
brouillons du créateur. TikTok envoie une notification dans l'appli : tu ouvres le brouillon, tu colles la
légende, tu choisis la visibilité et tu publies. C'est la voie à prendre tant que l'app n'a pas passé l'audit
ou si tu veux garder la main sur chaque publication.

```yaml
  - name: tiktok-main
    platform: tiktok
    tiktok_mode: inbox            # direct (défaut) | inbox
    slots: ["12:00", "18:30"]
    max_per_day: 2                # TikTok refuse au-delà de 5 brouillons non publiés sur 24 h
```

- Côté app TikTok : ajoute le scope **`video.upload`** (produit Content Posting API, option *Upload*). Le mode
  inbox demande `user.info.basic,video.upload,video.list` au lieu de `video.publish` : après être passé en
  inbox, **reconnecte le compte** (`videocam check` l'indique : « droit video.upload non accordé »).
- L'API d'envoi en brouillon n'accepte ni légende ni confidentialité : la légende préparée (titre,
  description, hashtags, suffixe) s'affiche dans le tableau de bord (« Légende à coller ») et part en
  notification Discord/Telegram si elles sont configurées (`notifications.notify_on_tiktok_draft`).
- Le job passe en `done` dès que TikTok a déposé le brouillon. Une fois que tu l'as publié depuis l'appli et
  qu'il est public, la synchronisation des statistiques récupère son identifiant et ses vues ; un brouillon
  abandonné est marqué « métriques indisponibles ».
- `videocam smoke upload tiktok-main` dépose un brouillon de test : ne le publie pas, supprime-le.

## 5. App Instagram (Meta for Developers)

1. Le compte Instagram doit être **professionnel** (Créateur ou Entreprise) : dans l'app Instagram,
   *Paramètres* → *Type de compte*.
2. developers.facebook.com → *Créer une app* → cas d'usage **Instagram API with Instagram Login**
   (« Gérer les messages et le contenu sur Instagram »).
3. Permissions : `instagram_business_basic`, `instagram_business_content_publish` et
   `instagram_business_manage_insights` (vues des Reels pour `analytics`).
4. *Paramètres de connexion professionnelle Instagram* → URL de redirection OAuth :
   `https://<vps>/oauth/instagram/callback`
5. Copie l'*ID de l'app Instagram* et sa *clé secrète* → `INSTAGRAM_APP_ID` / `INSTAGRAM_APP_SECRET`.
6. Tant que l'app est en mode développement, ajoute tes comptes Instagram comme **testeurs** (rôles de
   l'app), puis accepte l'invitation depuis Instagram (*Paramètres* → *Apps et sites web*).

À savoir : pour publier sur des comptes qui ne sont pas les tiens, l'app doit passer l'examen de Meta.

## 6. Configuration et déploiement

Sur le PC, dans le dossier du projet :

```bash
videocam setup            # pose les questions, écrit .env, config.yaml, publisher.yaml, affiche les liens
```

Copie le dossier sur le VPS (avec `.env` et `publisher.yaml`), puis sur le VPS :

```bash
sudo bash deploy/install-vps.sh clips.mondomaine.fr
```

Le script génère aussi `VIDEOCAM_SIGNING_KEY` (clé des sessions et des liens média, propre au VPS) et crée
`publisher-data/`, le seul dossier où le service a le droit d'écrire (`deploy/videocam-publisher.service` est
durci : système en lecture seule, pas de privilèges). Pour séparer les autres secrets, ajoute dans le `.env`
du VPS `VIDEOCAM_API_TOKEN` (à recopier dans le `.env` du PC) et `VIDEOCAM_DASHBOARD_PASSWORD` ; tant qu'ils
sont absents, `VIDEOCAM_TOKEN` sert pour les deux.

Dans `config.yaml` (ou la config centrale du tableau de bord), chaque source doit déclarer sur quoi reposent
tes droits de publication : `rights: own` (tes vidéos), `whitelist` (la chaîne t'a autorisé : programme de
clipping, accord écrit) ou `creative_commons` (licence CC BY, vérifiée sur chaque vidéo avant tout
téléchargement). Les anciens noms `clipping_program` et `permission` restent acceptés et valent `whitelist`.
Sans ce champ, la config est refusée au démarrage avec un message qui nomme la source.

### Sources automatiques par niche

Donne une `niche` à chaque source et à chaque compte (tableau de bord) : un compte avec niche ne reçoit que
les clips de sa niche, et le PC ne traite une source que si un compte qu'elle alimente manque de clips
(`sources.need_driven`), en commençant par celles au meilleur rendement (`videocam sources` : clips par vidéo
× score moyen, vidéos écartées).

- **Chaînes et playlists autorisées** (`channels`, `rights: own` ou `whitelist`) : ajoute `backfill: true`
  pour qu'une chaîne remonte dans ses anciennes vidéos (jusqu'à `backfill_depth`) quand rien de neuf ne sort.
- **Recherches Creative Commons** (`searches`) : le PC interroge l'API YouTube Data officielle
  (`search.list` filtré sur `videoLicense=creativeCommon`), avec la clé `YOUTUBE_API_KEY` du `.env` (la même
  que pour les statistiques, §3). Chaque vidéo trouvée est revérifiée (licence lue par yt-dlp) puis passe un
  contrôle de niche court par un modèle léger, avant tout téléchargement. Le crédit « Source : chaîne — lien
  (licence CC BY) » est ajouté à chaque publication, même si `credit_source` est désactivé : la licence
  l'exige. `max_searches_per_day` (20 par défaut) reste sous la limite de 100 recherches par jour de l'API.

```yaml
sources:
  searches:
    - query: vulgarisation astronomie
      rights: creative_commons
      niche: science
      lang: fr
```

### PC de rendu : appairage

Plus besoin de recopier un jeton du VPS vers le PC. Sur le tableau de bord, « PC de rendu » → « Appairer un PC »
affiche une commande valable 15 minutes, à lancer une fois dans le dossier du projet sur le PC :

```bash
videocam pair https://clips.mondomaine.fr K7Q2-M9XD
```

Elle écrit dans le `.env` du PC un jeton propre à ce PC (`VIDEOCAM_WORKER_TOKEN`, qui ne peut qu'envoyer des clips
et lire l'état, pas gérer les comptes) et l'adresse du VPS (`VIDEOCAM_VPS_URL`). Un PC se révoque depuis la même
page. Un PC qui utilise encore `VIDEOCAM_API_TOKEN` ou `VIDEOCAM_TOKEN` continue de marcher.

Ensuite, la page « PC de rendu » montre ce que fait chaque PC (en attente, vidéo en cours, en pause car le stock
suffit), et tu reçois une alerte s'il se tait plus de 30 minutes. La **config centrale** s'y édite : sources,
découpage, rendu… Elle est validée avant d'être enregistrée, puis appliquée par chaque PC à son tour suivant. Le
premier PC appairé y propose sa config locale. Restent dans le `config.yaml` de chaque PC les réglages propres à
la machine : dossiers locaux, GPU (`transcribe.device`, `render.encoder`), cookies, musique de fond. Un nouveau
PC peut même démarrer sans `config.yaml` : `videocam pair`, puis `videocam run`.

Le tableau de bord et `videocam status` donnent pour chaque compte une prévision : jours de stock au rythme de
publication, et date « à sec » si les clips reçus ne suivent pas. Une alerte part (une fois par jour) quand un
compte sera vide dans moins d'un jour (`notifications.low_stock_days`).

### Montage par compte, musique et couverture

Le PC rend un master par clip. Pour les comptes qui ont un **filigrane** (ex. `@moncompte`) ou la **musique
de fond** dans leurs réglages (tableau de bord), il rend aussi une variante, avec le même `clip_key` : le
découpage, le suivi de visage et le cadrage du master sont réutilisés, seul l'encodage est refait. Le VPS
publie sur chaque compte sa variante, ou le master s'il n'en a pas (compte ajouté après le rendu, par exemple).

La musique vient d'une banque libre de droits sur le PC (`render.music_bank`, réglage propre à la machine) :
un dossier avec les fichiers audio et un `bank.yaml` qui déclare pour chaque piste ses humeurs et sa licence
(`cc0`, `cc_by` avec `attribution`, `royalty_free` ou `own`). Une piste sans licence est refusée ; le crédit
d'une piste `cc_by` est ajouté à la légende (« Musique : … »). La piste suit l'humeur du clip choisie par l'IA.

```yaml
tracks:
  - file: calme-01.mp3
    moods: [inspiring, emotional]
    license: cc0
```

La couverture est choisie sur le PC (image nette et bien exposée des premières secondes, visage en priorité)
et transmise à TikTok (`video_cover_timestamp_ms`, mode direct ; le mode brouillon garde la couverture par
défaut) et à Instagram (`thumb_offset`). YouTube ne permet pas de choisir la couverture d'un Short par l'API.

### Séries « Partie 1/2 » et sous-titres traduits

`highlights.series: true` permet à l'IA de garder un moment trop long pour un seul clip (jusqu'à
`series_max_parts` fois `max_duration`) : il est coupé en parties aux fins de phrase, avec « Partie 1/2 » en
haut à gauche de l'image et dans le titre ou la légende. Toutes les parties vont sur le même compte ; une
partie n'est publiée qu'après la précédente, au créneau suivant. La redistribution transmet la série entière.

Un compte avec « Sous-titres traduits » (`subtitles_lang`, ex. `en`) accepte les clips de toutes les langues :
le PC rend pour lui une variante dont les sous-titres, l'accroche, le titre et les légendes sont traduits (un
appel au modèle `highlights.translation_model`, ou à celui de la sélection), avec les mêmes coupes que le master.
Le VPS attend cette variante avant de publier sur ce compte ; un clip rendu avant l'ajout du compte, sans
version traduite, ne lui est pas redistribué.

### Garde-fous de publication

- **SponsorBlock** (`ingest.sponsorblock`) : les passages sponsorisés signalés par la communauté sont retirés de
  ce que lit l'IA, et un clip qui les chevauche est écarté. La requête n'envoie qu'un préfixe de hash de
  l'identifiant de la vidéo.
- **Modération** (`highlights.moderation`) : avant le rendu, un modèle léger relit chaque clip retenu au regard
  des règles des plateformes. Un clip clairement contraire est écarté ; un clip sensible part en validation
  (« À valider » sur le tableau de bord, avec une notification). Si la modération ne répond pas, le clip part
  en validation plutôt que d'être publié sans relecture.
- **Anti-doublon** (`dedupe_distance` dans `publisher.yaml`) : le PC envoie une empreinte perceptuelle de chaque
  clip ; le VPS refuse un clip trop proche d'un clip déjà dans la bibliothèque (même moment repris par une autre
  chaîne, par exemple).
- **Démarrage en douceur** (`ramp_up_days`, 14 jours par défaut pour un compte ajouté depuis le tableau de bord) :
  un nouveau compte publie 1 clip par jour au début, puis son plafond monte jusqu'à `max_per_day`.
- **Période d'essai** (`trial_posts`, 3 par défaut pour un nouveau compte) : les premières publications partent
  en privé (YouTube « privée », TikTok « moi uniquement », Instagram en trial reel montré aux non-abonnés
  seulement, à partager depuis l'appli). Une notification signale chacune pour que tu vérifies le rendu.

### Maintenance autonome

- **yt-dlp** se met à jour seul une fois par jour (`ingest.ytdlp_auto_update`), et tout de suite après un
  blocage : la nouvelle version doit lire une vidéo connue (canari), sinon le PC revient à la précédente et
  t'alerte. Après une mise à jour réussie, le service redémarre sur la nouvelle version.
- **Blocage YouTube** (« confirm you're not a bot », trop de requêtes) : les sources YouTube sont mises en pause
  1 h, puis 2 h, 4 h… (24 h au plus), les dossiers locaux continuent, et tu reçois une alerte. videocam ne
  contourne pas la détection : il n'installe pas de fournisseur de PO token (le guide yt-dlp les présente comme
  le moyen de passer ce contrôle). Si le blocage dure, ajoute un `cookies.txt` de ton navigateur
  (`ingest.cookies_file`) ou espace les relevés.
- **Budget LLM** (`highlights.budget_daily_usd`, `budget_monthly_usd`) : une fois le coût estimé atteint, la
  production s'arrête jusqu'au lendemain ou au mois suivant, avec une alerte.
- **Disque** : le dossier de travail du PC est nettoyé chaque jour (`ingest.workdir_max_gb`) sans jamais toucher
  un clip pas encore envoyé ; sous `min_free_gb`, la production s'arrête. Le VPS alerte sous `min_free_gb`.
- **Connexions** : Instagram est renouvelé avant expiration ; pour TikTok (et Instagram si le renouvellement
  échoue), une alerte part 7 jours avant (`token_expiry_alert_days`) : clique sur « Reconnecter ».
- **Sauvegarde** : chaque jour, `publisher.db` est copié et chiffré dans `publisher-data/backups/` (14 gardées).
  Mets une clé `VIDEOCAM_BACKUP_KEY` dans le `.env` du VPS et garde-la aussi ailleurs (gestionnaire de mots de
  passe) ; sans elle, la clé de signature sert. Copie le dossier hors du VPS (rclone, par exemple). Restauration :
  `videocam restore-backup publisher-AAAAMMJJ-HHMMSS.db.enc publisher.db`.

### Quota YouTube et démarches détectées

Tous les comptes YouTube passent par le même projet Google Cloud : ils partagent son quota quotidien (remis à
zéro à minuit, heure du Pacifique). Le VPS compte les envois du jour (`youtube_quota.uploads_per_day`), n'en
tente plus une fois le plafond atteint, sert d'abord les comptes qui ont le moins publié, et met tous les comptes
YouTube en attente si Google répond « quota épuisé ». Le tableau de bord affiche « Quota YouTube du projet ».

La rubrique « À faire de ton côté (détecté) » du tableau de bord liste les démarches que les plateformes
réclament, déduites de leurs réponses, avec le lien du formulaire et une notification la première fois :
audit TikTok (seule la visibilité « moi uniquement » est proposée, ou erreur `unaudited_client`), audit YouTube
(vidéo demandée publique mais mise en privé par YouTube), examen de l'app par Meta (Instagram refuse la
publication à l'app), extension de quota YouTube (80 % du plafond d'envois atteint).

### Créneaux appris et validation depuis Telegram

Avec « Créneaux appris » (`learn_slots`, activé pour les comptes ajoutés depuis le tableau de bord), dès que
20 publications ont des statistiques (`analytics.enabled: true`), les heures qui font le plus de vues
(comparées à la médiane du compte) remplacent les créneaux configurés, espacées d'au moins deux heures et
dans la plage horaire ; environ un jour sur cinq, un créneau est tiré au hasard pour continuer d'apprendre.

Si Telegram est configuré (`TELEGRAM_BOT_TOKEN` et `notifications.telegram_chat_id`), chaque clip à valider
arrive avec les boutons « ✅ Publier », « ❌ Refuser » et un lien d'aperçu valable 24 h : un geste suffit. Le VPS
déclare lui-même son webhook au démarrage (adresse HTTPS obligatoire, jeton secret vérifié à chaque appel) ;
seuls les boutons venant de ta discussion et signés par le VPS sont acceptés.

## 7. Connexion des comptes et vérification

Les apps développeur (§3 à §5) se créent une seule fois. Ensuite, chaque nouveau compte s'ajoute depuis le
tableau de bord, sans toucher au VPS ni redémarrer :

1. Ouvre `https://<vps>/dashboard` et connecte-toi avec `VIDEOCAM_DASHBOARD_PASSWORD` (ou `VIDEOCAM_TOKEN`).
2. **Plateforme** : sous la liste des comptes, « Ajouter un compte » : choisis la plateforme, donne un nom court
   (`tiktok-fr`, `yt-science`…), puis « Ajouter et connecter ».
3. **Autorisation** : tu arrives sur la page de la plateforme. Ouvre-la dans un navigateur connecté au **bon**
   compte et accepte. Le profil (pseudo, type de compte) est lu et affiché à côté du nom. Instagram refuse
   clairement un compte personnel : passe-le en compte Créateur ou Entreprise dans l'appli, puis reconnecte.
4. **Réglages** : la page « Étape 3/3 » est préremplie (fuseau du VPS, plage 09:00–23:00, max/jour : 4 YouTube,
   5 TikTok, 4 Instagram). Ajoute la langue et la niche, puis « Enregistrer » : le compte est actif tout de suite.

Le bouton « Réglages » de chaque compte permet ensuite de modifier, désactiver (une publication en cours se termine
d'abord) ou supprimer le compte (ses clips en attente sont annulés). Depuis le PC, `videocam check` refait la
vérification de tous les comptes sans rien publier.

Les comptes déclarés dans `publisher.yaml` (`accounts:`) restent acceptés : ils sont importés dans la base au
démarrage, et le YAML reste leur source tant que tu ne les modifies pas depuis le tableau de bord (ensuite, la
base l'emporte). Un compte supprimé depuis le tableau de bord n'est pas réimporté. Pour un compte YouTube connecté
avant cette version, « Reconnecter » une fois ajoute le droit de lecture du nom de la chaîne (`youtube.readonly`).
TikTok n'affiche que le nom public (`display_name`) : le pseudo demanderait le droit `user.info.profile`.

**Bibliothèque et nouveaux comptes.** Les clips reçus restent sur le VPS (`library.retention_days`, 30 jours
par défaut, plafond `library.max_gb`, 10 Go : au-delà, les plus anciens et les moins bien notés partent d'abord).
Un compte ajouté reçoit aussitôt les clips éligibles de la bibliothèque (langue, niche, âge, jamais déjà proposés
à ce compte, un seul compte par plateforme), jusqu'à `library.stock_days` jours de publication d'avance : il a
un clip prêt à son premier créneau. La même règle remplit, à chaque tour, une file qui se vide. Un compte avec
une niche ne reçoit que les clips de cette niche : déclare `niche:` sur les sources du `config.yaml` du PC.

Statistiques (`analytics.enabled: true` dans `publisher.yaml`) : `videocam check`, `videocam status`, `/api/status`
et le tableau de bord (colonne « Statistiques ») signalent tout ce qui les empêche, compte par compte :

- `reconnexion nécessaire : droit video.list non accordé` (TikTok) ou `instagram_business_manage_insights`
  (Instagram) : le compte a été connecté avant l'ajout de ce droit, ou tu l'as décoché. Rouvre le lien
  « reconnecter » : les nouveaux droits sont demandés automatiquement ;
- `clé YOUTUBE_API_KEY absente` : ajoute la clé API YouTube au `.env` du VPS puis redémarre le service ;
- TikTok « métriques indisponibles » sur un job : tant que l'app n'a pas passé l'audit (posts `SELF_ONLY`), TikTok
  ne renvoie pas d'identifiant public de la vidéo ; on garde son `publish_id` mais aucune statistique n'est lisible.

## 8. Premiers tests réels (avant de lancer l'automatique)

Deux commandes vérifient pour de vrai ce que les tests automatiques simulent : l'appel à Claude et les
uploads. Elles se lancent depuis le PC, dans le dossier du projet (le `.env` est lu automatiquement).

### Appel à Claude : `videocam smoke llm`

```bash
videocam smoke llm                       # transcription fictive fournie (~4 min de podcast, en français)
videocam smoke llm --model claude-haiku-5-5 --effort low     # comparer un modèle moins cher
videocam smoke llm --transcript data/transcripts/<id>.json   # une de tes transcriptions en cache
```

Aucune vidéo n'est téléchargée : la commande envoie la transcription au modèle configuré dans `config.yaml`
(`highlights`), puis affiche les clips retenus (bornes, score, titre, accroche, raison), les tokens
consommés (entrée, sortie, **cache lu**, **cache écrit**) et le coût estimé. Ce qu'il faut vérifier :

- `✔ N clip(s) retenu(s)` : la clé API, le modèle et la sortie JSON structurée fonctionnent ;
- `⚠ aucun clip retenu` : l'appel a abouti mais rien n'a dépassé `min_score` ; baisse-le pour voir les scores ;
- `✘ appel au LLM impossible` : le message donne la cause (clé invalide, modèle inconnu, crédit épuisé...).

Coût : quelques centimes au plus par lancement avec un modèle Sonnet. Le coût affiché vient de la grille de
tarifs de `highlights.pricing` (valeurs par défaut : tarifs Anthropic de décembre 2026) ; pour un modèle absent
de la grille, la commande l'indique et le coût n'est pas estimé. Sur une transcription courte (une seule
fenêtre), le cache reste à 0 : il ne sert que sur les vidéos découpées en plusieurs fenêtres (> 45 min).

### Upload : `videocam smoke upload <compte>`

```bash
videocam smoke upload yt-main                     # YouTube : vidéo privée
videocam smoke upload yt-main --privacy unlisted  # YouTube : non répertoriée
videocam smoke upload tiktok-main                 # TikTok : SELF_ONLY (visible par toi seul)
videocam smoke upload insta-main                  # Instagram : conteneur traité, NON publié
videocam smoke upload yt-main --file mon_clip.mp4 # envoyer un de tes clips au lieu de la mire
```

Le PC génère un clip vertical de 6 s (mire + bip, 1080x1920, H.264 + AAC) et l'envoie au VPS, qui le
publie sur le compte demandé **hors de la file d'attente** et sans tenir compte des réglages de
confidentialité du compte : privé sur YouTube, `SELF_ONLY` sur TikTok. Instagram n'a pas de mode privé
pour les Reels : par défaut le conteneur est créé et traité par Instagram (ce qui valide le jeton, les
droits et le téléchargement via l'URL signée du VPS) mais **pas publié** ; il expire seul sous 24 h.
`--publish-instagram` publie réellement le Reel, en public : à supprimer ensuite depuis l'appli.

La commande répond quand la plateforme a fini (jusqu'à une quinzaine de minutes pour Instagram).
`reconnexion nécessaire` signifie que le jeton du compte est refusé : rouvre le lien affiché. Pense à
supprimer les vidéos de test depuis YouTube Studio et l'appli TikTok.

### Optionnel : diarisation (qui parle)

Sur les podcasts à plusieurs, `render.diarization: true` identifie les tours de parole à l'oreille et cadre
le visage de celui qui parle, au lieu de se fier seulement au mouvement des lèvres. Il faut :

1. `pip install -e ".[worker,diarize]"` (pyannote.audio, plusieurs centaines de Mo avec PyTorch) ;
2. un compte Hugging Face, accepter les conditions des modèles `pyannote/speaker-diarization-3.1` et
   `pyannote/segmentation-3.0`, puis créer un jeton (lecture) → `HUGGINGFACE_TOKEN` dans `.env`.

Sans l'un ou l'autre, le rendu continue sans diarisation (avertissement dans les journaux). Teste sur une
vidéo avec `videocam preview <url> --layout crop` et compare avec `diarization: false`.

### Optionnel : alignement forcé des mots

`transcribe.forced_alignment: true` réaligne, pour les seuls passages retenus par la sélection, les mots de
Whisper sur l'audio avec un modèle CTC (ctc-forced-aligner) : les bornes des mots, donc les coupes et les
sous-titres, deviennent plus précises. Avant de l'activer :

- `pip install -e ".[worker,align]"` installe la bibliothèque depuis son dépôt git ;
- **le premier passage télécharge le modèle MMS par défaut (de l'ordre du Go)** ;
- **la licence de ce modèle est CC-BY-NC 4.0 (usage non commercial)** : à vérifier si tes shorts sont
  monétisés.

En cas de souci (bibliothèque absente, langue non prise en charge, nombre de mots différent), les timestamps
de Whisper sont gardés et un avertissement est journalisé.

## 9. Lancement

Sur le PC (Ubuntu/Debian, avec ou sans GPU NVIDIA), une seule commande installe tout, appaire le PC avec le
code du tableau de bord et lance le service :

```bash
git clone https://github.com/Bdexez/videocam ~/delivery/videocam && cd ~/delivery/videocam
bash deploy/install-worker.sh https://clips.mondomaine.fr K7Q2-M9XD
```

Sans installer Python sur la machine : `deploy/Dockerfile.worker` (image CUDA 12 + cuDNN, NVENC par le pilote de
l'hôte) ou, sans GPU, la même image construite avec `--build-arg BASE=ubuntu:24.04` ; voir
`deploy/docker-compose.worker.yml`. Le `.env` du conteneur contient `VIDEOCAM_VPS_URL`, `VIDEOCAM_WORKER_TOKEN`
et `ANTHROPIC_API_KEY`.

```bash
videocam doctor           # ffmpeg, GPU, clés, VPS joignable
videocam process "https://www.youtube.com/watch?v=..."    # un premier test
```

### Mises à jour

- **PC** : `videocam upgrade` récupère la dernière version (git), réinstalle, vérifie qu'elle se charge et
  redémarre le service ; si quelque chose échoue, il revient à la version précédente. `--ref v1.2.0` pour une
  version précise.
- **VPS** : workflow GitHub « Déploiement du VPS » (onglet Actions, bouton *Run workflow*, ou publication d'une
  release ; jamais sur un simple push). Il lance les tests, envoie le code par SSH puis `deploy/update-vps.sh`
  sauvegarde le code en place, installe, redémarre et vérifie `/health`, avec retour à l'ancienne version en
  cas d'échec. La base, le `.env` et `publisher.yaml` ne sont pas touchés ; les migrations se font seules.
  Une fois : crée sur le VPS un utilisateur avec sudo et une clé SSH dédiée, puis ajoute dans les secrets du
  dépôt `VPS_HOST`, `VPS_USER`, `VPS_SSH_KEY` et `VPS_KNOWN_HOSTS` (sortie de `ssh-keyscan <domaine>`).
  Sans GitHub : copie le dépôt sur le VPS et lance `sudo bash deploy/update-vps.sh` depuis cette copie.

Le PC surveille les sources, produit les clips et les envoie ; le VPS les publie à chaque créneau et met en
pause les comptes qui atteignent un quota. `videocam status` résume l'état à tout moment.
