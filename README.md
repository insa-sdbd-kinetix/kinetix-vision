# kinetix-vision

Service d'intelligence artificielle de Kinetix : il transforme une vidéo en positions, identités et actions.

| Dossier | Rôle |
|---|---|
| `vision/modules` | Les 9 modules du pipeline |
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
| 7 | `trajectoires` | Convertit les pixels en positions sur le terrain, y compris le ballon en l'air (`vol.py`) |
| 8 | `actions` | Reconnaît les actions : possession, passes, conduites, tirs, sorties (petit réseau et règles sur les trajectoires) |
| 9 | `statistiques` | Distances, vitesses, jeu avec le ballon, forme des équipes |

## Démarrer

```bash
pip install pre-commit
pre-commit install
```

Les vidéos, jeux de données et poids de modèles ne vont jamais dans Git.

## Analyser une vidéo de football

```bash
python tester.py ma_video.mp4
```

Crée `donnees/tests/ma_video/` avec `video.mp4` (joueurs, équipes, ballon et actions dessinés),
`rapport.html` (le rapport du match) et `bilan.txt` (six lignes). Pour le résultat seul, sans la
vidéo dessinée : `python run.py ma_video.mp4`.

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

- **caméra qui bouge un peu** (mât dans le vent) : suivie sur le décor, puis corrigée. Sans effet
  si elle est immobile. Une caméra qui pivote ou zoome pour suivre le jeu reste hors périmètre.
- **réglages** en pixels et en images : adaptés à la taille des joueurs et à la cadence.
- **vidéo à plat très large** (gens étirés au bord de l'image) : redressée avant l'analyse. Les
  boîtes du résultat restent dans les pixels de la vidéo d'origine.

Les poids à copier sont listés dans [entrainement/README.md](entrainement/README.md).

## Analyse de match

`run.py` écrit aussi `<résultat>.analyse.json`. Pour refaire l'analyse sans relire la vidéo (2 s pour
4 minutes) et obtenir une page web à montrer à un entraîneur :

```bash
python analyser.py resultat.json --rapport rapport.html --csv
```

`--csv` ajoute deux tables pour tableur (joueurs, actions). Pour voir l'analyse sur la vidéo :
`python eval/rendu_video.py resultat.json --video match.mp4 --analyse resultat.analyse.json`.

| Clé | Contenu |
|---|---|
| `metadata` | celles du résultat, plus `duration_s`, `ball_seen` (part des images où le ballon est assez sûr) et `possession_known` (part des images où l'on sait quelle équipe l'a), `playing_time_s` (temps de jeu effectif, arrêts retirés ; vide sans les poids `jeu_v1.pt`) |
| `teams.home`, `teams.away` | sens d'attaque, possession, passes (nombre, réussite, longueur, progression, adversaires éliminés, pression), tirs, récupérations, distance, sprints, ballon par tiers de terrain, forme du bloc avec et sans ballon, gardien, réseau de passes |
| `players` | par joueur suivi au moins 10 s : numéro de maillot (`shirt_number`, vide s'il n'a pas été assez lu), distance, distance par minute, distance au-dessus de 20 km/h, sprints, vitesse de pointe, position moyenne, ballons joués, passes, récupérations, tirs, `heatmap_s` (secondes par case de 5 m) |
| `events` | `pass`, `carry`, `recovery`, `shot`, `goal` (déduit de l'engagement qui suit), `ball_out`, avec image, joueur, équipe, départ et arrivée en mètres ; `set_piece` d'une passe : `throw_in`, `corner`, `free_kick`, `goal_kick` ou vide |
| `possession`, `on_ball` | morceaux de temps où une équipe, puis un joueur, a le ballon |

Dans `<résultat>.json`, l'objet `ball` porte aussi `held_by` (par exemple `player_12`) quand un gardien
ou le lanceur d'une touche a le ballon dans les mains. Il est alors placé aux pieds de ce joueur. La
clé `contact_scores` garde ce que l'image montre autour du ballon (passe, duel, équipe qui le touche),
12,5 fois par seconde : l'analyse s'en sert et n'a donc pas besoin de la vidéo.

Dans le rapport et sur la vidéo, un joueur porte son numéro de maillot s'il a été lu, sinon « ? »
suivi de son identifiant de suivi : « ?8 » n'est pas le numéro 8.

`home` et `away` sont les deux équipes du résultat : le programme ne sait pas laquelle reçoit. Un
extrait doit tenir dans une seule mi-temps, car le sens d'attaque est supposé fixe.

Fiabilité mesurée sur des matchs jamais appris (`eval/journal.md`, entrées du 25 au 31/12). Les actions
viennent de 22 extraits de deux matchs, 2 h 27 en tout :

- bonne : possession (98 % à la bonne équipe), distances (2 % d'écart par joueur), vitesses, forme du
  bloc ;
- correcte : passes (92 % des passes annoncées sont vraies, 91 % des vraies sont trouvées, 96 % à la bonne
  équipe et 91 % au bon joueur), touches (40 justes sur 50 annoncées, 54 vraies), numéros de maillot (en
  4 minutes, 82 % des joueurs ont le leur, 97 % de ces numéros sont justes) ;
- à vérifier sur la vidéo : buts (6 justes sur 7 annoncés, 7 vrais : trop peu de cas pour conclure), tirs
  (33 justes sur 48 annoncés, 43 vrais), sorties (61 justes sur 85, 91 vraies) et récupérations (57 % de
  celles annoncées sont vraies, 57 % des vraies sont trouvées) ;
- de nuit : un peu en dessous, sur 12 minutes d'un seul match (91 % des passes annoncées sont vraies, 84 % des
  vraies sont trouvées, possession 98 %). Un autre stade éclairé peut donner moins bien.
