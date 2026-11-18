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
