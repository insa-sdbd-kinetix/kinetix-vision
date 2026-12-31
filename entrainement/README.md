# entrainement

Scripts d'entraînement et d'export ONNX, exécutés sur un poste avec GPU. MultiSports est sous licence CC BY-NC 4.0 : usage non commercial uniquement.

## Poids à copier à la main

Huit fichiers, jamais dans Git, à placer sous `donnees/modeles/` sur chaque poste ou VM :

| Fichier | Rôle | Script |
|---|---|---|
| `joueurs_kinetix/best.pt` | Joueurs, arbitres et staff (YOLO11s, 2 classes) | `jeu_joueurs.py` |
| `ballon_kinetix/fond_v12.pt` | Ballon (YOLO11s sur tuiles), de jour et de nuit | `entrainer_ballon.py` |
| `ballon_kinetix/verificateur_v2.pt` | Ballon, second avis sur cinq images (7 Mo) | `verificateur_ballon.py` |
| `ballon_kinetix/mains_v2.pt` | Ballon tenu par le gardien ou le lanceur d'une touche (ResNet18, 45 Mo) | `ballon_tenu.py` |
| `apparence/apparence.pt` | Équipes, identités, non-joueurs (ResNet18) | `apparence_joueurs.py` |
| `numeros/numeros_v3.pt` | Numéros de maillot, lus chiffre par chiffre (ResNet18, 27 Mo) | `numeros_maillots.py` |
| `actions/actions_v8.pt` | Qui touche le ballon : passes, conduites, tirs, sorties (12 petits réseaux, 43 Mo) | `actions_match.py`, `matchs_publics.py`, `skillcorner.py` |
| `actions/regard_v2.pt` | L'image autour du ballon : quelle équipe le touche, et comment (2 ResNet-18, 51 Mo) | `regard_contacts.py` |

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
TeamTrack et 7 tailles de tuiles (`jeu_joueurs.py`), moyenne des poids de deux modèles.

### Un seul détecteur : `fond_v10.pt` (26/12)

Il remplace le duo `best.pt` + `universel_v8.pt`. Deux étapes, depuis `universel_v8.pt` :

```bash
# 1. Ballon lointain ou flou : étiquettes tirées de nos propres trajectoires, matchs d'entraînement
python run.py <mi-temps> --match 118575 --cache-detections --detections-seules
python entrainement/tuiles_ballon_suivi.py <mi-temps> <cache .npz> <dossier> --match 118575
python entrainement/entrainer_ballon.py <data.yaml> --modele universel_v8.pt --epochs 6 --lr0 0.0007
# 2. Ses propres erreurs sur 30 clips TeamTrack : drapeau du juge de touche, chaussures, reflets
python entrainement/erreurs_ballon_teamtrack.py <dossier TeamTrack> <dossier> --poids fond_v9.pt \
    --taille 448 --pas 5 --clips ...
python entrainement/entrainer_ballon.py <data.yaml> --modele fond_v9.pt --epochs 4 --lr0 0.0005
```

Le match 118576 sert de validation : aucune de ses images dans ces deux étapes. Le modèle de départ,
lui, avait appris sur ses quatre premières minutes : mesurer sur d'autres minutes.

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

## Ballon de nuit : `fond_v12.pt` et `verificateur_v2.pt` (31/12)

Appris sur la 1re mi-temps de 117092, sous les projecteurs, et jugé sur la 2e. Les deux partent des
poids précédents et gardent tous leurs exemples de jour.

```bash
# Ballons sûrs autour de la position annotée ; écrit aussi exemples.npy pour le vérificateur.
# --videos : un fichier comme eval/videos.yaml, où 117092 pointe vers la mi-temps complète
python entrainement/etiquettes_guidees.py --match 117092 --resultat <result.json> \
    --detections <cache .npz> --videos <videos.yaml> --sortie <dossier>
# Tuiles de fond_v10, celles de TeamTrack en double, et celles de nuit
python entrainement/entrainer_ballon.py <data.yaml> --modele fond_v10.pt --epochs 4 --lr0 0.0002
python entrainement/verificateur_ballon.py vignettes <mi-temps> <cache .npz> <vignettes> \
    --exemples <dossier>/exemples.npy
python entrainement/verificateur_ballon.py entrainer <vignettes> verificateur_v2.pt \
    --depart verificateur.pt --pas 4000
```

Le tri des faux candidats de nuit a été fait par un script d'essai, un peu différent de celui du
dépôt : jusqu'à 3 000 nets et 1 500 faibles par fenêtre de 4 minutes, au lieu de deux par image.

## Ballon dans les mains : gardien et touches (25/12)

Contre le corps du gardien, le détecteur ne propose aucun ballon. Un réseau regarde le haut du corps
sur cinq images et répond « il le tient » ; `run.py` ne le croit que si le ballon a été vu près de ce
gardien juste avant ou juste après. Les passages à apprendre sont notés à l'œil dans
`ballon_tenu.csv` (numéros d'image dans l'extrait) : 112 extraits de 5 matchs, aucun de mesure.

Le même réseau reconnaît le lanceur d'une touche, même du côté loin où il ne fait que 30 pixels.
`touches.csv` note 138 touches des mêmes 5 matchs : le lanceur (« tient »), les autres personnes au
bord du terrain (« autre ») et des gestes trompeurs (« geste »). Une boîte par ligne, en pixels.

```bash
python entrainement/ballon_tenu.py extraits <match> <mi-temps> <extraits>   # demande un compte Hugging Face
python entrainement/ballon_tenu.py vignettes <extraits> <dossier>           # et une planche par extrait
python entrainement/ballon_tenu.py teamtrack <video> <annotation MOT> <dossier>
python entrainement/ballon_tenu.py touches <match> <mi-temps> <video> <dossier>
python entrainement/ballon_tenu.py entrainer <dossier> mains_v2.pt --validation 118576
```

## Passes : qui touche le ballon (25/12)

Un petit réseau lit 15 s de trajectoires (boîtes, positions, ballon), jamais l'image. Il apprend sur les
résultats de `run.py`, avec leurs erreurs, et sur les actions annotées de SoccerTrack v2. Les matchs de
mesure sont refusés. Sans `actions_v8.pt`, `analyser.py` revient aux règles.

Nos vidéos n'ont que 37 tirs. `matchs_publics.py` ajoute 7 matchs de Bundesliga (jeu IDSSE : positions et
actions, sans vidéo, 171 tirs), vus par une caméra simulée. Source à citer : Bassek et al. (2025), *An
integrated dataset of spatiotemporal and event data in elite soccer*, Scientific Data 12, 195 ; données
Deutsche Fußball Liga, licence CC BY 4.0,
[figshare](https://doi.org/10.6084/m9.figshare.28196177).

`skillcorner.py` ajoute 20 matchs de la ligue australienne 2024/2025 (31/12), vus par la même caméra
simulée : environ 16 400 passes, 530 tirs, 1 200 sorties et 700 touches. Source à citer : SkillCorner Open Data,
[github.com/SkillCorner/opendata](https://github.com/SkillCorner/opendata), licence MIT. Les fichiers de positions
sont dans Git LFS : les télécharger un par un, sans cloner.

`soccernet.py` prépare les 51 matchs annotés de SoccerNet (jeu FOOTPASS, 31/12) : **pas encore utilisés**, accès
demandé, et le module n'a jamais lu les vrais fichiers. Le ballon n'y est pas : il est reconstitué à partir des
actions. Ranger le résultat avec nos matchs annotés (`<dossier>`), pas avec les matchs publics : l'essai du 31/12
y est nettement meilleur. Source à citer : Ochin et al. (2026), *FOOTPASS*, Computer Vision and Image Understanding
269, 104790. Usage non commercial, aucun partage : garder à part les poids appris dessus.

```bash
python run.py <mi-temps> --match 118576 --debut 0 --fin 22500 --sortie 118576_0.json
python entrainement/actions_match.py preparer 118576_0.json 118576 1 118576_12_class_events.json <dossier>
python entrainement/matchs_publics.py <idsse> J03WMX <publics> --graine 0   # 7 matchs, graines 0 et 1
python entrainement/skillcorner.py <opendata> 1886347 <publics> --graine 0  # 20 matchs, graine 0
python entrainement/actions_match.py entrainer <dossier> controle.pt --sans 118576   # pour régler
# Modèle retenu, actions_v8.pt : trois durées, puis tout dans un fichier
alias entrainer="python entrainement/actions_match.py entrainer <dossier>"
entrainer long0.pt --publics <publics> --pas 15000 --part 0.6 --graine 0    # et long1.pt, graine 1
entrainer moyen0.pt --publics <publics> --pas 5000 --part 0.6
entrainer moyenp0.pt --publics <publics> --pas-publics 9000 --pas 900 --part 0.25
entrainer court0.pt --publics <publics> --pas 1500 --part 0.5
entrainer courtp0.pt --publics <publics> --pas-publics 3000 --pas 600 --part 0.25
python entrainement/actions_match.py assembler actions_v8.pt long0.pt long1.pt moyen0.pt moyenp0.pt \
    --tirs m0.pt p0.pt court0.pt courtp0.pt moyen0.pt moyenp0.pt long0.pt long1.pt
```

Les tirs sont jugés par plus de réseaux, car ils sont rares. `m0.pt` et `p0.pt` sont ceux de
`actions_v7.pt`, appris sur les 7 matchs de Bundesliga sans les 20 de SkillCorner : mêmes commandes que
`court0.pt`, et `courtp0.pt` avec 2 000 pas publics. `<dossier>` contient six matchs, dont la 1re mi-temps
de nuit de 117092, analysée par `fond_v12.pt` et `verificateur_v2.pt`. `regard_v2.pt` apprend sur les
mêmes six matchs.

## Duels : ce que montre l'image (31/12)

Dans un duel, les trajectoires ne disent pas qui a touché le ballon. Un second réseau regarde donc
l'image autour du ballon, 12,5 fois par seconde, agrandie à la taille des joueurs. Ses notes sont
mélangées à celles des trajectoires. Sans `regard_v2.pt`, les trajectoires servent seules.

```bash
python entrainement/regard_contacts.py preparer 118576_0.json 118576 1 118576_12_class_events.json \
    <mi-temps> <dossier>
python entrainement/regard_contacts.py entrainer <dossier> controle.pt --sans 118576   # pour régler
python entrainement/regard_contacts.py entrainer <dossier> g0.pt --graine 0   # puis graine 1
python entrainement/regard_contacts.py assembler regard_v1.pt g0.pt g1.pt
```

Les images préparées viennent des vidéos du jeu de données : elles ne vont ni dans Git, ni ailleurs.
