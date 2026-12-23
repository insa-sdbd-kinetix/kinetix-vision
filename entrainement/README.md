# entrainement

Scripts d'entraînement et d'export ONNX, exécutés sur un poste avec GPU. MultiSports est sous licence CC BY-NC 4.0 : usage non commercial uniquement.

## Poids à copier à la main

Trois fichiers, jamais dans Git, à placer sous `donnees/modeles/` sur chaque poste ou VM :

| Fichier | Rôle | Script |
|---|---|---|
| `joueurs_kinetix/best.pt` | Joueurs, arbitres et staff (YOLO11s, 2 classes) | `jeu_joueurs.py` |
| `ballon_kinetix/best.pt` | Ballon (YOLO11s sur tuiles) | `entrainer_ballon.py` |
| `apparence/apparence.pt` | Équipes, identités, non-joueurs (ResNet18) | `apparence_joueurs.py` |

Après un changement du modèle d'apparence ou du suivi, relancer `run.py --sauver-suivi` sur les
matchs annotés, puis `identites.py`, et recopier les coefficients dans `configs/football.yaml`.
