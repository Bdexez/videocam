# Banc d'évaluation de la sélection IA

`videocam eval` mesure, sur des vidéos dont tu connais les bons moments, ce que la sélection IA en retient.
Il sert à choisir un modèle et un effort, à vérifier qu'une modification du prompt améliore les choses, et à
suivre le coût et la latence.

```bash
videocam eval                                            # eval/dataset.yaml, réglages de config.yaml
videocam eval -m claude-sonnet-5-5 -m claude-haiku-5-5   # deux modèles
videocam eval -m claude-sonnet-5-5 -e low -e high        # deux efforts (toutes les combinaisons modèle × effort)
videocam eval --provider openai -m gpt-5.1               # un autre provider (OPENAI_API_KEY)
videocam eval --iou 0.3 --out eval/results/essai.json    # seuil plus tolérant, rapport nommé
```

Chaque lancement fait de vrais appels au LLM (coût affiché par vidéo) et écrit un rapport JSON dans
`eval/results/` (ignoré par git).

## Ce qui est mesuré

| Mesure | Définition |
|---|---|
| précision | clips appariés à un moment attendu / clips proposés |
| rappel | moments attendus trouvés / moments attendus |
| IoU moyen | pour chaque moment attendu, meilleure IoU obtenue (0 si aucun clip ne le touche), moyennée |
| clips, trouvés | nombre de clips proposés, et moments trouvés sur moments attendus |
| coût, latence | coût estimé (`highlights.pricing`) et durée de la sélection, transcription exclue |

L'IoU (intersection sur union) de deux intervalles vaut 1 s'ils sont identiques et 0 s'ils sont disjoints.
Un clip trouve un moment si leur IoU est ≥ 0,5 (`--iou`), avec un appariement un pour un. Les totaux d'une
variante sont calculés sur l'ensemble des clips et des moments de toutes les vidéos.

Le rapport JSON contient, par variante et par vidéo, les clips proposés (bornes, score, titre), les mesures,
la version du prompt (`prompt_version`, à changer dans `highlights.py` à chaque modification des consignes) :
garde les rapports de deux versions pour les comparer.

## Ajouter tes vidéos

Dans `eval/dataset.yaml` :

```yaml
  - name: mon-podcast-ep12
    url: https://www.youtube.com/watch?v=XXXXXXXXXXX   # ou un fichier local : /home/moi/Videos/ep12.mp4
    lang: fr                                           # optionnel : langue forcée pour Whisper
    max_clips: 6                                       # optionnel : plafond pour cette vidéo
    expected:
      - [754, 801]
      - [1820, 1866]
```

- **Moments attendus** : note, en secondes, le début et la fin de chaque passage que tu aurais toi-même
  découpé (en regardant la vidéo, ou dans la transcription en cache). Vise les bornes d'un vrai short, 20 à
  60 s, sur des débuts et fins de phrases.
- **Combien** : 5 à 10 vidéos variées (formats, langues, durées, dont une de plus de 45 min pour tester les
  fenêtres glissantes) donnent déjà une tendance ; note tous les bons moments, pas seulement les meilleurs,
  sinon la précision est sous-estimée.
- **URL** : le PC télécharge l'audio et transcrit une fois (cache dans `data/transcripts/`), il faut donc les
  dépendances du worker. Pour une vidéo déjà traitée, tu peux aussi pointer `transcript:` vers son fichier
  de cache (`data/transcripts/<id>.json`).
- Une vidéo qui ne se charge pas est comptée en échec dans le rapport sans arrêter le banc.

## Lire les résultats

- précision basse : le modèle propose des moments que tu n'aurais pas gardés → monter `min_score`, préciser
  `extra_instructions`, ou changer de modèle ;
- rappel bas : il rate des moments → baisser `min_score`, vérifier le budget (`max_clips`,
  `minutes_per_clip`) ;
- IoU moyen bas avec un bon rappel : bons moments, bornes trop larges ou trop serrées.
