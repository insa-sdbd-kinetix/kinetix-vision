# Kinetix Vision · Volleyball intérieur

**Cadrage v0.2 · 25 décembre 2026 · Branche `feature/volleyball-mambeault`**

Objectif de démonstration avant le 5 janvier 2027 : analyser un extrait de volleyball 6 contre 6 dans le service Vision commun, revoir les échanges et comprendre les limites des mesures. La portée démontrable dépendra des essais.

| Document | Question traitée |
|---|---|
| [SRS](SRS.md) | Que doit pouvoir faire l’utilisateur et dans quelles limites ? |
| [Architecture arc42](arc42.md) | Comment intégrer le volley et pourquoi ces choix ? La section 9 recense D01 à D60. |
| [Plan qualité et tests](Plan-qualite-et-tests.md) | Comment mesurer la fiabilité et l’empreinte de chaque solution ? |

## État de la branche

**27 décembre 2026 · Calibration.** La [décision D64](D64-calibration.md) retient la géométrie adaptative pour le MVP. Les six vues respectent la cible moyenne sur les points mesurés. L’intégration au service Vision et la validation sur un match inédit restent à faire. Voir la [progression](PROGRESSION.md) pour reprendre les essais.

Le socle examiné est le commit `8460bbd` de `kinetix-vision`. Les documents décrivent la cible. Aucun résultat de performance volley n’est acquis. Le programme existant charge par défaut la configuration football. L’argument `--sport` seul ne valide donc pas une exécution volley.

## Vérifier l’environnement de développement

Depuis la racine du dépôt sous Ubuntu WSL 2, avec l’environnement commun déjà installé, exécuter les contrôles suivants.

```bash
git status --short --branch
source "$HOME/.venvs/kinetix-vision/bin/activate"
python --version
uv pip check
python -m pytest -q
```

Le projet cible Python 3.12 sur CPU. En cas de dépendance manquante, vérifier les versions de `requirements.txt` et la variante CPU de PyTorch indiquée dans le Dockerfile avant de modifier l’environnement commun. Consigner les éventuels échecs initiaux pour distinguer les régressions.

## Parcours de démonstration visé

1. Choisir le volleyball et importer une séquence fixe présentant suffisamment de repères géométriques.
2. Vérifier la calibration automatique, puis les positions des joueurs et la trajectoire du ballon.
3. Revoir une action, l’exclure puis la réintégrer. Vérifier les changements dans les statistiques.
4. Comparer les résultats à la référence annotée et relever le coût de l’analyse.

## Ordre de travail

- Vérifier le contrat réel avec le backend et les composants disponibles dans le frontend.
- Choisir un extrait de 30 s. Tester la calibration et la visibilité du ballon dès ce premier extrait.
- Valider les joueurs, les identifiants et les équipes, puis les événements prioritaires et leurs statistiques.
- Valider le parcours commun aux deux sports avant d’élargir aux séquences longues.

## Données et éco-conception

Conserver hors de Git les vidéos, poids, secrets et données personnelles. Vérifier les droits de chaque ressource avant usage. Prélever des extraits ciblés, réutiliser les résultats et réserver les traitements coûteux aux comparaisons utiles. Versionner les configurations et les mesures agrégées avec le commit évalué.

## Préparation des expérimentations — 25 décembre 2026

- Environnement Ubuntu WSL, Python 3.12.3, exécution locale sur CPU.
- 68 tests du socle existant réussis avant développement volley.
- Quatre extraits VolliQ de 30 secondes disponibles localement.
- Vidéos et annotations conservées séparément.
- Modèles préentraînés récupérés pour les premiers essais.
- Aucune performance propre à Kinetix encore mesurée pour le volley.

Les données et les poids expérimentaux restent hors du dépôt Git.

Répertoire de travail local : `~/kinetix-experiments/volleyball/`.

La priorité est de réutiliser les solutions existantes qui satisfont
les exigences fonctionnelles, de qualité et d’écoconception.
