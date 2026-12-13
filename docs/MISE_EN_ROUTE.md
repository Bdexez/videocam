# Mise en route : de zéro à la publication automatique

Ce qu'il te faut et que le code ne peut pas créer à ta place : un serveur HTTPS, une app développeur par
plateforme, une clé API Anthropic. Compte environ une heure, hors délais de validation des plateformes.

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

À savoir : tant que le projet n'a pas passé l'audit de conformité de l'API YouTube, les vidéos envoyées
restent **privées**, et le quota par défaut ne permet que quelques uploads par jour. Le formulaire d'audit et
de demande de quota est dans la documentation de l'API YouTube (« YouTube API Services - Audit and Quota
Extension Form »). En mode « Test », le jeton de connexion expire au bout de 7 jours : publie l'application
(écran de consentement → « Publier ») pour un jeton durable.

## 4. App TikTok (TikTok for Developers)

1. developers.tiktok.com → *Manage apps* → crée une app.
2. Ajoute le produit **Login Kit** et le produit **Content Posting API**, avec l'option **Direct Post**.
3. Scopes : `user.info.basic` et `video.publish`.
4. Redirect URI : `https://<vps>/oauth/tiktok/callback`
5. Copie *Client key* et *Client secret* → `TIKTOK_CLIENT_KEY` / `TIKTOK_CLIENT_SECRET`.

À savoir : avant l'audit TikTok de l'app, les publications sont **privées** (`SELF_ONLY`), limitées à
5 comptes par 24 h, et ces comptes doivent être en mode privé. L'audit exige une expérience de publication
où l'utilisateur consent explicitement à chaque envoi : l'envoi entièrement automatique n'est accepté par
TikTok que dans ce cadre. Lis leurs règles avant de soumettre.

## 5. App Instagram (Meta for Developers)

1. Le compte Instagram doit être **professionnel** (Créateur ou Entreprise) : dans l'app Instagram,
   *Paramètres* → *Type de compte*.
2. developers.facebook.com → *Créer une app* → cas d'usage **Instagram API with Instagram Login**
   (« Gérer les messages et le contenu sur Instagram »).
3. Permissions : `instagram_business_basic` et `instagram_business_content_publish`.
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

## 7. Connexion des comptes et vérification

1. Ouvre `https://<vps>/dashboard` et connecte-toi avec `VIDEOCAM_TOKEN` : chaque compte non connecté a un lien
   « connecter ». Ouvre-le dans un navigateur connecté au **bon** compte et accepte.
2. La page de retour vérifie aussitôt le compte (nom, droits, quota) sans rien publier.
3. Depuis le PC : `videocam check` refait la vérification pour tous les comptes.

## 8. Lancement

```bash
videocam doctor           # ffmpeg, GPU, clés, VPS joignable
videocam process "https://www.youtube.com/watch?v=..."    # un premier test
systemctl --user enable --now videocam-worker             # puis en continu (deploy/videocam-worker.service)
```

Le PC surveille les sources, produit les clips et les envoie ; le VPS les publie à chaque créneau et met en
pause les comptes qui atteignent un quota. `videocam status` résume l'état à tout moment.
