# entrainement

Scripts d'entraînement et d'export ONNX, exécutés sur un poste avec GPU. MultiSports est sous licence CC BY-NC 4.0 : usage non commercial uniquement.

## Poids à copier à la main

Six fichiers, jamais dans Git, à placer sous `donnees/modeles/` sur chaque poste ou VM :

| Fichier | Rôle | Script |
|---|---|---|
| `joueurs_kinetix/best.pt` | Joueurs, arbitres et staff (YOLO11s, 2 classes) | `jeu_joueurs.py` |
| `ballon_kinetix/best.pt` | Ballon (YOLO11s sur tuiles) | `entrainer_ballon.py` |
| `ballon_kinetix/universel_v8.pt` | Ballon, second avis, autres caméras | `entrainer_ballon.py` |
| `ballon_kinetix/verificateur.pt` | Ballon, second avis sur cinq images (7 Mo) | `verificateur_ballon.py` |
| `apparence/apparence.pt` | Équipes, identités, non-joueurs (ResNet18) | `apparence_joueurs.py` |
| `numeros/numeros.pt` | Numéros de maillot (petit réseau, 3 Mo) | `numeros_maillots.py` |

Après un changement du modèle d'apparence ou du suivi, relancer `run.py --sauver-suivi` sur les
matchs annotés, puis `identites.py`, et recopier les coefficients dans `configs/football.yaml`.

## Détecteurs valables sur d'autres caméras (24/12)

Le premier détecteur de ballon ne connaissait que les caméras de SoccerTrack v2, avec un ballon
blanc. Un **second** détecteur (`donnees/modeles/ballon_kinetix/universel_v8.pt`) apprend en plus
TeamTrack, cinq autres matchs et des ballons de toutes les couleurs ; `run.py` fait la moyenne des deux avis.

```bash
# Tuiles de 320 px autour du ballon annoté de TeamTrack
python entrainement/preparer_teamtrack.py --help
python entrainement/tuiles_ballon_teamtrack.py --help
# Autres matchs de SoccerTrack v2 : ballon cherché de près autour de la position annotée
python entrainement/etiquettes_guidees.py --help
# Copies avec un ballon orange, jaune, rose... et un autre éclairage
python entrainement/varier_ballon.py <train.txt> --sortie <dossier>
python entrainement/entrainer_ballon.py <data.yaml> --modele <poids de départ> --epochs 8
```

Essayé et **pas retenu** (chiffres dans le [journal](../eval/journal.md)) : joueurs réentraînés sur
TeamTrack et 7 tailles de tuiles (`jeu_joueurs.py`), ballon affiné sur ses propres erreurs
(`erreurs_ballon_teamtrack.py`), moyenne des poids de deux modèles.

## Vérificateur de ballon (24/12)

Le détecteur ne voit qu'une image et prend des chaussures blanches pour le ballon. Un petit réseau
regarde chaque candidat sur cinq images et corrige sa confiance. Il apprend sur les vraies erreurs du
détecteur : lancer d'abord `run.py --cache-detections --detections-seules` sur chaque vidéo, avec
`verificateur` vide dans la config.

```bash
python entrainement/verificateur_ballon.py --help
python entrainement/verificateur_ballon.py vignettes <video> <cache .npz> <dossier> [--verite <annotation MOT>]
python entrainement/verificateur_ballon.py poses <match> <cache .npz> <dossier> --bonnes <images>
python entrainement/verificateur_ballon.py entrainer <dossier> verificateur.pt --validation 118576
```

Les 4 matchs de mesure, les clips TeamTrack de mesure et toutes les images d'Alfheim restent hors de
l'entraînement : liste `reserves` de [eval/videos.yaml](../eval/videos.yaml), que
`verificateur_ballon.py` refuse d'apprendre.
