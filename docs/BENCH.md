# Mesurer la chaîne vidéo : chronos et `videocam bench`

## Chronos en production

Chaque vidéo traitée enregistre dans `data/state.db` (table `timings`) la durée de chaque étape :
téléchargement audio, transcription, appel LLM, téléchargement des passages ; et pour chaque clip : suivi
de visage, analyse des plans, diarisation, analyse audio, rendu ffmpeg. `videocam status` affiche la moyenne
par étape sur les 20 dernières vidéos et le détail de la dernière (sans VPS configuré, seulement cette partie).

## Bench

```bash
videocam bench                                  # tous les cas synthétiques
videocam bench -k visage60 -k son_coupe         # quelques cas (-c reste la config)
videocam bench --file ~/Videos/podcast.mp4 --start 120 --end 150   # + un fichier réel
videocam bench --encoder nvenc                  # forcer l'encodeur
videocam bench --compare data/bench/avant.json --markdown          # tableau avant → après pour une PR
```

Les sources (10 s, générées par ffmpeg) sont gardées dans `data/bench/sources/` ; les clips rendus sont
supprimés sauf avec `--keep`. Le rapport JSON va dans `data/bench/<date>.json`.

| Cas | Ce qu'il exerce |
|---|---|
| `visage30` / `visage60` | mire 1080p30 / 1080p60, un visage qui change de place : recadrage crop, coût du 60 i/s |
| `visage2160` | mire 2160p30 : recadrage depuis une source 4K (coût du décodage, agrandissement < 1) |
| `deux_sources` | deux sources côte à côte, deux visages qui parlent à tour de rôle : split / dynamic |
| `son_coupe` | son pur avec silences et mots espacés, jump-cuts actifs : clics aux coupes |
| `faux_plan` | changement de plan 0,25 s après le début du clip : images de l'autre plan au bord |
| `fichier` | ton fichier réel (`--file`) : suivi de visage et mise en page réels, sans sous-titres |

Une mire n'a pas de visage : dans les cas synthétiques, YuNet tourne sur chaque image (son coût est mesuré)
puis son résultat est remplacé par un visage scénarisé, pour que la mise en page soit reproductible.

| Colonne | Mesure |
|---|---|
| total s, ×temps réel | durée de `render_clip`, et rapportée à la durée du clip (< 1 : plus rapide que le temps réel) |
| suivi de visage, analyse des plans, analyse audio, rendu ffmpeg | secondes par étape |
| Mo | taille du MP4 |
| agrand. × | facteur d'agrandissement de l'image source (sortie / hauteur du cadre ; > 1 : image étirée) |
| saut cadre px | plus grand déplacement du cadre d'une image à la suivante hors changement de plan (`motion`) |
| LUFS, pic dBTP | loudness intégrée et pic réel (`ebur128`), cible -14 LUFS / -1,5 dBTP |
| saut max, clic × | plus grand écart entre deux échantillons ; sur `son_coupe`, rapporté à l'écart naturel du sinus (≈ 1 : pas de clic) |
| Δ A/V s | écart de durée entre pistes audio et vidéo |
| noir s, figé s | images noires (`blackdetect`) et figées (`freezedetect`) |
| plan au bord | changements de plan à moins de 0,4 s du début ou de la fin du clip |

Les mesures varient d'une machine à l'autre : compare toujours deux rapports faits sur la même machine.
