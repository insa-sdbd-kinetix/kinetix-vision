# kinetix-vision

Service d'intelligence artificielle de Kinetix : il transforme une vidéo en positions, identités et actions.

| Dossier | Rôle |
|---|---|
| `vision/modules` | Les 8 modules du pipeline |
| `entrainement` | Entraînement des modèles et export ONNX, exécutés hors production |
| `tests` | Tests automatisés |

## Modules

| # | Module | Rôle |
|---:|---|---|
| 1 | `preparation` | Découpe l'extrait et convertit la vidéo en 720p |
| 2 | `terrain` | Repère le terrain et calcule les homographies |
| 3 | `joueurs` | Détecte les personnes |
| 4 | `equipes` | Sépare les équipes selon les maillots |
| 5 | `suivi` | Suit les joueurs et lit leurs numéros |
| 6 | `ballon` | Localise le ballon |
| 7 | `trajectoires` | Convertit les pixels en positions sur le terrain |
| 8 | `actions` | Reconnaît les actions (modèle entraîné sur MultiSports) |

## Démarrer

```bash
pip install pre-commit
pre-commit install
```

Les vidéos, jeux de données et poids de modèles ne vont jamais dans Git.

## Analyser une vidéo de football

```bash
python run.py ma_video.mp4
```

Conditions : caméra fixe qui voit tout le terrain. Le reste est automatique :

- **calibration** : trouvée sur les lignes blanches, une fois par vidéo (environ une minute sur
  8 cœurs), puis gardée dans `donnees/cache/`. Si les lignes sont trop effacées, ou si les joueurs
  n'auraient pas une taille humaine avec la caméra trouvée, `run.py` s'arrête et demande au moins
  6 points (10 conseillés) dans `configs/matchs/<nom de la vidéo>.yaml` :

  ```yaml
  calibration:
    type: points
    taille: [3840, 2160]          # largeur et hauteur de la vidéo
    points:                       # x, y sur le terrain (mètres), colonne, ligne dans l'image
      - [0, 0, 412, 655]          # coin lointain gauche ; y va vers la caméra
      - [52.5, 34, 1920, 870]     # centre du terrain
  ```

- **réglages** en pixels et en images : adaptés à la taille des joueurs et à la cadence.
- **vidéo à plat très large** (gens étirés au bord de l'image) : redressée avant l'analyse. Les
  boîtes du résultat restent dans les pixels de la vidéo d'origine.

Les poids à copier sont listés dans [entrainement/README.md](entrainement/README.md).
