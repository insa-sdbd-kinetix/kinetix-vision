# Journal des essais

Machine : Intel i7-1165G7 (8 threads), **CPU seul (pas de GPU)**, WSL2 avec ~3 Go de RAM.
Toutes les durées sont sur CPU.

## Résumé (19/11, fin de journée)

1. Rangement fait : `requirements.txt`, CodeCarbon (énergie **estimée** sous WSL), scripts dans `eval/`, `synthese.csv` (14 essais), 19 tests verts.
2. V1 = images 400–1149 (jeu ouvert), V2 = 3450–4199 (coup de pied arrêté), lues directement dans le clip MOT du match 128057.
3. Pipeline en mètres avec la calibration fournie, filtre hors terrain avant le suivi : −17 % de détections sur V1 (spectateurs, bancs).
4. **Plafond de mesure** : même la vérité MOT parfaite n'obtient que 0,69 de rappel sur V1 et 0,54 sur V2 à 2 m. Les objectifs de rappel, de précision, de changements d'ID et de vitesses sont inatteignables avec ce protocole.
5. Meilleur V1 : YOLO11n 2560 + ByteTrack + k=2 : rappel 0,65 (94 % du plafond), précision 0,63, IDF1 0,54, 4,8 min, 2,2 Wh, 1,0 Go.
6. V2 (phase dense) : rappel 0,39 (72 % du plafond), IDF1 0,28, accord des équipes 0,70 : les occlusions coûtent cher.
7. Le k=3 pour les arbitres est instable (il coupe une équipe entre ombre et soleil) : repli k=2, meilleur partout, désormais dans la config.
8. ByteTrack ≈ BoT-SORT. YOLO11s et les tuiles gagnent +0,015 de rappel pour 2,2 à 2,7 fois plus de temps et d'énergie, et dépassent 10 min : pas justifié.
9. Ballon : 0 % partout. Le faux positif (ballon posé hors terrain) est corrigé, mais la baseline COCO ne voit pas le ballon dans les pieds, et l'échantillon est minuscule (13 + 2 événements).
10. Calibration : la plaque mince à 20–23 points fait 4,5–10 m sur les pieds, contre 1,33 m pour la calibration fournie. Piste à abandonner au profit d'un modèle de distorsion.

## Décisions à te soumettre

1. **Protocole de mesure.** Le plafond (point 4) rend les objectifs inatteignables. Je propose : rappel, précision, IDF1 et changements d'ID **en pixels** (IoU ≥ 0,5 contre la vérité MOT), et les mètres seulement pour l'erreur de position et les vitesses ; le plafond à rapporter à chaque fois. Autres options : un seuil de 3 m, ou des objectifs relatifs au plafond.
2. **Calibration de nos vidéos.** Abandonner la plaque mince et tester un modèle de distorsion OpenCV (points cliqués le long des lignes) + homographie ?
3. **Format de sortie.** `homography_matrix` seule ne suffit pas quand l'objectif déforme. Il faut ajouter la distorsion (paramètres de la caméra ou référence à une carte). Confirmer aussi le repère de `position_m` (j'ai pris l'origine au coin, comme l'exemple) et le fait que `state` vaut toujours `detected`.
4. **Vitesses.** 8,8 % de pas > 10 m/s même avec la vérité MOT. Ajouter un lissage simple dans `trajectoires` (moyenne glissante ou Savitzky-Golay) ?
5. **Ballon.** On s'arrête à la baseline, ou on mesure sur toute la mi-temps (942 événements, vidéo complète de 3,3 Go à télécharger) avant de choisir un modèle dédié ?
6. **Arbitres.** Essayer un k=3 plus robuste (teinte a/b sans la luminosité, une couleur par piste) ou rester en k=2 ?
7. **Venv et cache sur `C:`.** `~/.venvs/sdbd` (2,1 Go) et le cache pip (0,74 Go) sont dans le disque WSL, sur `C:`, contre la règle du brief du projet. Options : `pip cache purge` ; recréer un venv sur `D:` (imports plus lents) ; ou déplacer la distribution WSL sur `D:` (`wsl --export` / `--import`, à faire par toi). La RAM n'est pas un frein : 1,2 Go au maximum, pas besoin de `.wslconfig` pour l'instant.
8. **Résultats dans Git ?** Les `result.json` font 3 à 3,5 Mo pièce (66 Mo au total dans `eval/resultats/`). Je propose de n'y versionner que `synthese.csv`, les `.mesures.json`, les `.essai.json` et le journal, et d'ignorer les gros JSON.
9. **Brief du projet à corriger.** Le tableau des données indique encore « Ballon annoté : Non » pour SoccerTrack v2 (c'est une reconstruction interpolée) ; « V3 = 10 s extraites de V1 » contredit la décision 5 ; la ligne « Équipes : k-means à 2 groupes » est à confirmer après ce repli.
10. **Nettoyage.** `donnees/extraits/v3_128057_0-10s.mp4` (47 Mo, réencodé, plus utilisé) : je le supprime ?

---

---

## 19/11 — Étape 1 : rangement

**Fait**
- `requirements.txt` avec les versions installées. CodeCarbon 3.3.2 installé.
- Scripts de mesure sortis du scratchpad vers `eval/` :
  - `eval/chargeurs.py` : MOT, GSR (lecture en flux + copie compacte), ballon, événements,
    points de calibration ;
  - `eval/compacter_gsr.py` : ligne de commande qui produit la copie compacte du GSR ;
  - `eval/mesures.py`, `eval/evaluer.py` (voir étape 3).
- `configs/football.yaml` : dimensions, détection, filtre, suivi, équipes, calibration.
- `eval/videos.yaml` : plages d'images de V1, V2 et V3.

**Choix**
- Les extraits sont **lus directement dans le clip MOT** (saut d'image OpenCV vérifié exact),
  sans réencodage. L'ancien `donnees/extraits/v3_128057_0-10s.mp4` était réencodé en mp4v : les
  chiffres V3 du 19/11 au matin ont été obtenus dessus, et ils ne sont plus comparables tels quels.
- `status` du ballon : sens introuvable (ni la doc GitHub, ni la fiche Hugging Face, ni le code du
  chargeur officiel). On n'utilise que `-1` (pas de donnée). La fiche précise que `ball/` est une
  **reconstruction interpolée entre les événements**, pas une mesure image par image. On mesure donc
  le ballon **aux images des événements annotés** (BAS v1.2, champ `frame`), où la position est
  ancrée.
- Licence confirmée sur la fiche Hugging Face : `cc-by-4.0`.

**À signaler**
- Règle « rien sur `C:` » : le venv `~/.venvs/sdbd` (2,1 Go) et le cache pip (0,74 Go) sont dans le
  disque virtuel de WSL, `C:\Users\pc\AppData\Local\wsl\...\ext4.vhdx`, donc sur `C:`. Je n'y ai pas
  touché (le venv sert peut-être à d'autres projets). Voir les décisions à soumettre.

## 19/11 — Étape 2 : V1 et V2

Source : `mot/clips/128057.mp4`, qui couvre les images 0 à 5975 de la 1re mi-temps (4 min).

| ID | Images | Temps | Choix |
|---|---|---|---|
| V1 | 400 – 1149 | 16,0 – 46,0 s | Fenêtre de 30 s avec le plus de passes et conduites (13), sans arrêt de jeu (ni OUT, ni THROW IN, ni FREE KICK, ni GOAL) |
| V2 | 3450 – 4199 | 138,0 – 168,0 s | Fenêtre où les boîtes MOT se chevauchent le plus (18,8 paires par image, contre 5,1 en moyenne sur le clip). C'est aussi la plus dense de toute la mi-temps d'après le GSR (paires de joueurs à moins de 2 m). Mise en place d'un coup de pied arrêté dans la surface gauche, puis centre (image 4029) et tête (4078), vérifié à l'œil |
| V3 | 0 – 249 | 0 – 10 s | Tests rapides |

V1 ne contient pas V3 (le brief disait « V3 = 10 s extraites de V1 », la décision 5 demande des
moments différents).

## 19/11 — Étape 3 : pipeline en mètres

**Calibration fournie (décision 1)** : table pixel brut → mètres, calculée une fois (12 s), dans
`donnees/cache/table_128057.npy`. Méthode : chaque pixel de l'image corrigée est projeté par
`inv(homography)`, puis la carte `mapx` est inversée par plus proche voisin.

- Repère vérifié : `GSR = repère coin − (52,5 ; 34)`, sans retournement d'axe.
- Sur les 65 points de calibration : erreur médiane 1,62 m, max 14 m.
- **Plancher de l'erreur de position** : pieds des boîtes de la vérité MOT projetés, comparés au
  GSR (21 images réparties sur le clip, appariement optimal) : **médiane 1,32 m, p90 6,07 m**.
  Même avec une détection parfaite, l'objectif « erreur médiane ≤ 1,5 m » n'a donc que 0,2 m
  de marge, et le p90 sera élevé quoi qu'on fasse. Les grosses erreurs sont sur les bords du
  panoramique.

**Pipeline (`run.py`)** : lecture → détection (YOLO, personnes + ballon dans le même passage) →
projection des pieds par la table → **filtre hors terrain (marge 2 m)** → suivi (tracker
Ultralytics appelé image par image sur les détections gardées) → couleur du torse → à la fin,
k-means à 3 groupes sur toute la vidéo, vote par piste, **plus petit groupe = arbitres**
(`type: referee`, `team: null`, exclus des mesures).

- Sortie au format de l'équipe (`eval/resultats/<essai>.json`). Pour les mesures, on écrit aussi
  `<essai>.essai.json` (temps par étape, médiane de 3 répétitions, RAM, énergie CodeCarbon,
  machine, versions, paramètres) et `<essai>.mesures.json`.
- `eval/evaluer.py` ajoute une ligne par essai à `eval/resultats/synthese.csv`.
- Captures : 3 images par essai dans `eval/captures/`, nommées `<essai>_f<image>.jpg`. Home en
  rouge, away en cyan, arbitres en jaune, ballon en violet.

**Choix**
- `position_m` est en **repère coin** (0..105, 0..68), comme `top_left_corner = [0, 0]` dans
  l'exemple du format de sortie de l'équipe. L'évaluation le convertit en repère centre (GSR).
- `homography_matrix` = `inv(128057_homography.npy)`, qui vaut pour l'image **corrigée de la
  distorsion**. La projection utilise en plus la carte `mapx`. Le format ne permet pas de le
  dire : à soumettre (voir les décisions).
- `state` vaut toujours `detected` : les trackers Ultralytics ne rendent pas les pistes perdues.
  Rien n'est `interpolated` ni `occluded` pour l'instant.
- Ballon : on garde la détection `sports ball` la plus confiante de l'image et on projette le bas
  de sa boîte. Si le ballon est en l'air, la position est fausse, c'est assumé pour une baseline.
- Énergie : CodeCarbon en mode hors ligne (`OfflineEmissionsTracker`, pays FRA, aucun appel
  réseau). WSL ne donne pas accès aux compteurs RAPL : l'énergie CPU est **estimée** à partir
  du TDP et de la charge. C'est un ordre de grandeur, pas une mesure.
- Mesures (`eval/mesures.py`, py-motmetrics, seuil 2 m, repère centre) : rappel, précision, IDF1,
  changements d'ID par minute, fragmentations, MOTA, erreur de position médiane et p90 (sur les
  appariements), part des points à plus de 2 m hors du terrain, part des pas > 10 m/s entre deux
  images consécutives d'une même piste, ballon à < 1 m aux images d'événements, accord des
  équipes (meilleure des 2 correspondances home/away ↔ left/right). En plus : la précision
  **sans** exclure les arbitres, pour voir l'effet du k=3.
- « Points hors terrain » : avec le filtre avant le suivi, cette mesure est quasi nulle par
  construction. Elle ne contrôle plus que les positions lissées par le tracker.

**Premier essai de fonctionnement** (50 images, imgsz 1280, ne compte pas dans la synthèse) :
la chaîne tourne de bout en bout. Signal à surveiller : le k=3 a mis 26 % des détections dans le
« groupe arbitres », alors que 3 arbitres pour 22 joueurs devraient faire ~12 %.

## 19/11 — Étape 5 : calibration (étude, pipeline inchangé)

Script : `eval/calibration.py`, sortie complète dans `eval/resultats/calibration_20261119.txt`.

**Points de calibration non vus** (65 points du dataset ; ajustement sur un sous-ensemble,
mesure sur le reste)

| Méthode | Médiane | p90 | max |
|---|---|---|---|
| Calibration fournie (mêmes 45 points) | **1,31 m** | 8,5 m | 13,8 m |
| Plaque mince, 20 points « cliquables » (coins, surfaces, ligne médiane) | 8,48 m | 20,8 m | 29,7 m |
| Plaque mince, 23 points (les mêmes 20 + point central et rond central) | 8,06 m | 19,8 m | 32,2 m |
| Plaque mince, 20 points au hasard (200 tirages) | 5,05 m (médiane des médianes) | 7,1 m | — |
| Plaque mince, 30 points au hasard (200 tirages) | 3,29 m | 4,9 m | — |
| Homographie 4 coins, image brute | 12,0 m | 22,6 m | 26,1 m |

**Pieds des joueurs** (boîtes de la vérité MOT projetées → positions GSR, 120 images du clip)

| Méthode | Médiane | p90 | max |
|---|---|---|---|
| Calibration fournie | **1,33 m** | 6,1 m | 17,2 m |
| Plaque mince, 20 points cliquables | 9,88 m | 18,8 m | 48,6 m |
| Plaque mince, 23 points | 4,51 m | 11,3 m | 43,8 m |
| Plaque mince, 65 points | 2,93 m | 8,0 m | 13,9 m |
| Homographie 4 coins, image brute | 11,7 m | 19,2 m | 35,5 m |

**Conclusion** : le 1,3 m du matin (en laissant un seul point de côté sur 64) était très
optimiste. Avec un nombre de points réaliste à cliquer (~20), la plaque mince fait **4,5 à 10 m**
sur les pieds, loin de l'objectif de 1,5 m. Même avec les 65 points, elle fait 2,9 m, deux fois
plus que la calibration fournie. Les points cliquables sont presque tous sur le bord du
terrain, et l'interpolation ne contraint pas l'intérieur. La calibration fournie gagne parce
qu'elle **modélise l'objectif** (distorsion) au lieu d'interpoler.

**Piste à soumettre** : pour nos propres vidéos, estimer la distorsion de l'objectif (OpenCV, à
partir de points cliqués **le long des lignes**, qui doivent être droites), puis une homographie.
C'est ce que fait SoccerTrack. À mesurer avant d'en parler à l'équipe. Je ne l'ai pas codé.

## 19/11 — Étape 6 : tests

19 tests, tous sur données synthétiques ou faux modèle, `pytest` et `ruff` passent :
`test_joueurs` (faux YOLO, tuiles), `test_suivi` (2 objets gardent leur ID), `test_equipes`
(2 et 3 groupes, vote), `test_terrain_trajectoires` (homographie, table, filtre, plaque mince),
`test_ballon`, `test_eval` (mesures sur cas parfaits et cas avec changement d'ID, chargeurs sur
fichiers synthétiques).

## 19/11 — Étape 4 : essais sur V1 et V2

File : `eval/essais_19-11.sh` (log : `eval/resultats/file_essais.log`). YOLO11n en 2560,
ByteTrack puis BoT-SORT, 3 répétitions chacun. Puis YOLO11s en 2560 et YOLO11n en tuiles de
1280 (principe de SAHI, codé dans `joueurs.detecter_tuiles` sans la bibliothèque `sahi`),
1 seule répétition faute de temps (temps indicatifs).

### Plafond de mesure (important pour lire tous les chiffres)

On fait passer la **vérité MOT elle-même** (boîtes parfaites, vrais identifiants) dans les mêmes
mesures : pieds projetés par la calibration fournie, comparés au GSR à < 2 m, V1.

| | Rappel | Précision | IDF1 | Changements d'ID/min | Erreur méd. | p90 |
|---|---|---|---|---|---|---|
| **Plafond (vérité MOT)** | **0,694** | 0,694 | **0,674** | **52** | 0,74 m | 1,58 m |

Avec la calibration fournie, ~31 % des joueurs projetés tombent à plus de 2 m de leur position
GSR. Ces cas comptent comme ratés, et l'appariement échange les identifiants des joueurs
voisins. **Conséquences** :
- les objectifs rappel/précision ≥ 0,85 et changements d'ID ≤ 5/min sont **inatteignables** avec
  ce protocole sur ce match, quel que soit le modèle ;
- il faut lire nos chiffres **par rapport au plafond**, pas aux objectifs ;
- l'erreur de position médiane n'est calculée que sur les appariements (< 2 m) : elle sera
  toujours < 2 m, et donc trop flatteuse.

Je ne sais pas trancher entre deux causes possibles : des erreurs de la calibration (p90 de
8,5 m sur ses propres points non vus, surtout aux bords du panoramique) ou des positions GSR
décalées dans le temps (vu à l'œil sur l'image 200 : certains points sont en retard sur le
joueur). C'est à soumettre (voir les décisions).

### V1, YOLO11n 2560, k=3 : premiers résultats

| Tracker | Rappel | Précision | IDF1 | ID/min | Accord équipes | Temps | Énergie | RAM |
|---|---|---|---|---|---|---|---|---|
| Plafond (vérité MOT) | 0,694 | 0,694 | 0,674 | 52 | — | — | — | — |
| ByteTrack | 0,604 | 0,677 | 0,532 | 180 | 0,93 | 325 s | 2,46 Wh | 1,11 Go |
| BoT-SORT | 0,433 | 0,604 | 0,455 | 82 | **0,53** | 315 s | 2,19 Wh | 1,10 Go |

**Le k=3 (décision 4) ne marche pas de façon fiable.** Sur les **mêmes détections**, les trois
groupes font 2 480 / 4 570 / 10 052 détections avec ByteTrack, et 4 342 / 8 137 / 4 939 avec
BoT-SORT. Seules changent les boîtes lissées par le tracker. Sur la capture BoT-SORT
(`v1_yolo11n_2560_botsort_k3_f00775.jpg`), le k-means **coupe l'équipe bleue en deux** (ombre et
soleil), et le « plus petit groupe » est **toute l'équipe blanche**. L'arbitre en rose atterrit
dans une équipe. Le rappel de BoT-SORT s'effondre parce qu'une équipe entière est exclue comme
« arbitres ». Avec ByteTrack, le découpage tombe mieux (15 % de détections « arbitres », pour
~12 % attendus), mais c'est de la chance.

**Repli (prévu par la décision 4)** : k=2 sur V1 et V2, avec ByteTrack et BoT-SORT
(`eval/essais_19-11_k2.sh`, lancé après la file principale). J'ajoute aussi à l'évaluation les
colonnes `rappel_avec_arbitres`, `idf1_avec_arbitres` et `id_switch_par_min_avec_arbitres`,
pour séparer l'effet du tracker de celui du k-means. `synthese.csv` sera régénéré en entier à la
fin, parce que son en-tête a changé.

Pistes pour un k=3 plus robuste (non testées) : ne garder que la teinte (canaux a/b du Lab,
sans la luminosité) pour ne plus séparer ombre et soleil ; une couleur par piste au lieu d'une
par détection ; choisir le plus petit groupe en nombre de pistes.

### File principale terminée (k=3, tous CPU)

| Essai | Rép. | Rappel | Préc. | IDF1 | ID/min | Accord éq. | Temps | Énergie | RAM |
|---|---|---|---|---|---|---|---|---|---|
| V1 n 2560 ByteTrack | 3 | 0,604 | 0,677 | 0,532 | 180 | 0,93 | 325 s | 2,46 Wh | 1,11 Go |
| V1 n 2560 BoT-SORT | 3 | 0,433 | 0,604 | 0,455 | 82 | 0,53 | 315 s | 2,19 Wh | 1,10 Go |
| V1 **s** 2560 ByteTrack | 1 | 0,622 | 0,677 | 0,537 | 110 | 0,93 | **642 s** | 5,16 Wh | 1,22 Go |
| V1 n **tuiles 1280** ByteTrack | 1 | 0,621 | 0,666 | 0,542 | 152 | 0,93 | **770 s** | 6,27 Wh | 1,00 Go |
| V2 n 2560 ByteTrack | 3 | 0,240 | 0,427 | 0,175 | 384 | 0,65 | 275 s | 2,08 Wh | 1,08 Go |
| V2 n 2560 BoT-SORT | 3 | 0,253 | 0,418 | 0,178 | 400 | 0,60 | 298 s | 2,10 Wh | 1,12 Go |

Temps par étape (V1 n ByteTrack, médiane de 3) : lecture 7 s, **détection 295 s (91 %)**,
projection + filtre 2 s, suivi 3 s, équipes 18 s. BoT-SORT : suivi 23 s, à cause de la
compensation de mouvement de caméra (`sparseOptFlow`), inutile avec une caméra fixe.

**Lecture**
- **Temps** : seul YOLO11n en 2560 tient l'objectif de 10 min pour V1 (5,4 min sur CPU).
  YOLO11s (10,7 min) et les tuiles (12,8 min) le dépassent, pour un gain de rappel de +0,02
  seulement, avec 2,1 à 2,5 fois plus d'énergie. Sur ce match, la mesure ne justifie ni l'un ni
  l'autre (règle du brief : « passe à la suivante seulement si la mesure le justifie »).
  Mais avec un plafond à 0,69, un gain de 0,02 est peut-être significatif : à revoir quand le
  protocole sera corrigé.
- **Filtre hors terrain** : 23 709 détections brutes → 19 701 gardées (−17 %) sur V1. Il retire
  bien les spectateurs, les remplaçants et les gens derrière les buts (captures).
- **Ballon** : 0 sur 13 événements de V1 et 0 sur 2 de V2, pour tous les essais. Analyse plus bas.
- **Vitesses > 10 m/s** : 8 à 12 % des pas. C'est le tremblement de la boîte d'une image à l'autre,
  amplifié par la projection : 1 px au fond du terrain vaut plusieurs décimètres. L'objectif de
  1 % est loin. Un lissage des trajectoires sera nécessaire, ce n'est pas un problème de détection.
- **V2** : tout s'effondre (rappel 0,24). Plafond à calculer pour savoir si c'est le suivi ou la
  calibration : le regroupement est dans la surface lointaine, au bord du panoramique.

### Repli k=2 (décision 4) et plafonds de V1 et V2

| Essai | Rappel | Préc. | IDF1 | ID/min | Accord éq. | Temps | Énergie |
|---|---|---|---|---|---|---|---|
| **Plafond V1** (vérité MOT) | 0,694 | 0,694 | 0,674 | 52 | — | — | — |
| V1 ByteTrack k=3 | 0,604 | 0,677 | 0,532 | 180 | 0,93 | 325 s | 2,46 Wh |
| V1 ByteTrack **k=2** | **0,652** | 0,629 | 0,538 | 190 | **0,97** | 288 s | 2,17 Wh |
| V1 BoT-SORT k=3 | 0,433 | 0,604 | 0,455 | 82 | 0,53 | 315 s | 2,19 Wh |
| V1 BoT-SORT **k=2** | **0,652** | 0,618 | 0,529 | 168 | 0,95 | 299 s | 2,11 Wh |
| **Plafond V2** (vérité MOT) | 0,544 | 0,544 | 0,419 | 368 | — | — | — |
| V2 ByteTrack k=3 | 0,240 | 0,427 | 0,175 | 384 | 0,65 | 275 s | 2,08 Wh |
| V2 ByteTrack **k=2** | **0,389** | 0,499 | 0,280 | 452 | 0,70 | 286 s | 2,16 Wh |
| V2 BoT-SORT k=2 | 0,391 | 0,498 | 0,277 | 436 | 0,70 | 298 s | 2,08 Wh |

(Essais k=2 : 1 répétition, détection identique aux essais k=3.)

**Lecture**
- **k=2 vaut mieux que k=3** sur les 4 essais : +0,05 de rappel sur V1 avec ByteTrack, +0,15 sur
  V2. La précision baisse de 0,05 sur V1, parce que les arbitres sont comptés comme joueurs. C'est
  la baisse attendue par la décision 4. Je recommande k=2 tant que le k=3 n'est pas plus robuste.
- **ByteTrack et BoT-SORT sont équivalents** une fois le k-means stabilisé (V1 : 0,652 tous les
  deux). L'écart vu en k=3 venait du k-means, pas du tracker. BoT-SORT a un peu moins de
  changements d'ID (168 contre 190/min sur V1), mais il passe 23 s au lieu de 3 s dans le suivi
  (compensation de mouvement inutile ici). Pas de quoi justifier Deep-EIoU tant que le plafond
  de mesure domine.
- **Par rapport au plafond** : rappel V1 0,652 / 0,694 = **94 %**, V2 0,389 / 0,544 = **72 %**.
  La phase dense coûte bien au pipeline (occlusions), mais la moitié de l'écart avec l'objectif
  vient déjà de la mesure.
- **Changements d'ID** : le plafond lui-même fait 52/min (V1) et 368/min (V2). Cette mesure en
  mètres, avec cette calibration, n'est pas exploitable telle quelle. Elle mesure surtout
  l'échange d'identifiants entre joueurs voisins mal projetés.
- **Vitesses > 10 m/s** : 8,8 % (V1) et 14,8 % (V2) **même avec la vérité MOT**. L'objectif de 1 %
  demande de lisser les trajectoires. Ce n'est pas un problème de détection.
- **Accord des équipes en V2 : 0,70.** Dans la mêlée, les boîtes se chevauchent, et le torse
  mesuré mélange deux maillots.

### Ballon : 0 % expliqué

Sur V1, la détection `sports ball` la plus confiante est **le même objet immobile sur les 750
images** (pixel 3484, 822 ; confiance ~0,65) : un ballon posé au bord de la touche proche, **hors
du terrain** (y = 40 m dans le repère centre, au-delà de 34 + 2). Le vrai ballon n'est jamais
choisi. La vérité terrain est cohérente : aux 13 événements de V1, le ballon VT est à 0–2 m du
joueur le plus proche.

**Correction** (dans l'esprit de la décision 3) : le même filtre hors terrain (marge 2 m)
s'applique aux ballons avant de choisir le plus confiant. Relance de V1 et V2 (ByteTrack, k=2,
1 répétition) : `eval/essais_19-11_ballon.sh`.

Attention, l'échantillon est petit : 13 événements dans V1 et 2 dans V2. Un taux sur 2 images ne
veut rien dire. Pour mesurer le ballon sérieusement, il faudra des extraits plus longs, ou toute
la mi-temps (942 événements), ce qui demande la vidéo complète (3,3 Go).

### GSR brut (décision 8)

`eval/compacter_gsr.py` régénère la copie compacte en 68 s (0,55 Go de RAM). Elle est
**identique** à celle du matin (1 487 750 lignes, différence max 0). Le JSON brut de 2,7 Go est
supprimé, `donnees/` pèse maintenant ~0,5 Go. Pour le retrouver :
`hf download atomscott/soccertrack-v2 --repo-type dataset --local-dir donnees/soccertrack_v2 --include "gsr/128057/128057_1st.json"`.

### Ballon après le filtre hors terrain

V1 et V2 relancés (ByteTrack, k=2, 1 répétition) : **toujours 0 sur 13 (V1) et 0 sur 2 (V2)**.
Le faux positif a disparu : un ballon n'est plus détecté que sur 179 images sur 750 en V1, contre
750 avant. Mais aux événements, le ballon n'est vu que 2 fois sur 13, et à 5–10 m de sa position
VT. Au moment d'une passe, le ballon est dans les pieds du joueur : ~10 px, caché ou collé à la
boîte. C'est le raté attendu de la baseline COCO `sports ball` (prévu dans le brief). Les autres mesures
sont inchangées (le filtre ne touche que le ballon).

Les deux `.essai.json` de ces relances ont été complétés **à la main** avec `filtre_ballon: true` :
ils ont démarré avant que `run.py` écrive ce champ. Les essais suivants l'écriront eux-mêmes.

### Variabilité des temps

| Essai | Rép. 1 | Rép. 2 | Rép. 3 | Médiane gardée |
|---|---|---|---|---|
| V1 ByteTrack k=3 | 461 s | 325 s | 283 s | 325 s |
| V1 BoT-SORT k=3 | 342 s | 315 s | 291 s | 315 s |
| V2 ByteTrack k=3 | 297 s | 275 s | 275 s | 275 s |
| V2 BoT-SORT k=3 | 310 s | 292 s | 298 s | 298 s |

La 1re répétition est plus lente : vidéo pas encore dans le cache (disque `D:` vu depuis WSL),
préchauffage du modèle, fréquence variable du CPU portable. La médiane de 3 est donc nécessaire. Les
essais à 1 répétition (YOLO11s, tuiles, k=2) n'ont qu'un temps **indicatif**. Pendant la 1re
répétition de V1 BoT-SORT, j'ai lancé un calcul de quelques secondes (plafond, en `nice 19`), ce qui
peut l'avoir un peu ralentie. Ça n'affecte pas la médiane.

### Rangement final

- `eval/resultats/synthese.csv` régénéré en entier (14 lignes, plafonds V1 et V2 compris,
  51 colonnes). L'ancien en-tête n'avait pas les colonnes « avec arbitres » ni `filtre_ballon`.
- La vidéo annotée UrbanSoccer (27 Mo) est déplacée de `eval/resultats/` vers `donnees/urbansoccer/`.
  Aucune vidéo ne doit être sous `eval/` (décision 9, et les hooks bloquent les `.mp4`).
- `ruff check .`, `ruff format --check .` et `pytest` (19 tests) passent.
- Rien n'est commité.

## 23/11 — Vidéo de contrôle

`eval/rendu_video.py <result.json> [--verite]` : image annotée (réduite à 1920 px) en haut,
terrain 2D en bas avec une traîne de 1 s par piste, et en option les positions GSR en gris.
Sortie dans `donnees/rendus/` (ignoré par Git, images du dataset). ~45 s pour V1, 320 Mo de RAM.
Codec `mp4v` : OpenCV n'encode pas en H.264 ici et `ffmpeg` n'est pas installé.
Rendus faits pour le meilleur essai k=2 ByteTrack sur V1 et V2.

## 23/11 — Équipes et arbitres : essai de prétraitement des couleurs

Essais hors pipeline (sur les pistes de V1 et V2 déjà calculées, sans relancer la détection).

- Le match a au moins 5 tenues, pas 3 : bleu, blanc, gardien orange, gardien gris foncé,
  arbitre noir (+ juges de touche sombres, chasuble rose au bord). Les gardiens sont des joueurs
  dans le GSR : un « 3e groupe » les mélange forcément aux arbitres.
- Teinte seule (a/b, sans L) : écartée. Blanc et noir ont la même teinte neutre ; seule la
  luminosité sépare l'équipe blanche de l'arbitre.
- Correction d'éclairage par la pelouse (couleur du maillot / couleur de l'herbe de la boîte
  × herbe moyenne de l'image) + masque de l'herbe dans le torse : la dispersion des couleurs
  d'une équipe ne baisse pas (écart-type de L ≈ 30-44 avant et après). Accord équipes V1
  0,967 → 0,966 ; V2 0,751 → 0,793 (gain incertain, voir point suivant).
- La dispersion ne vient pas de l'ombre : sur V2 les « erreurs » sont toutes dans le
  regroupement devant le but (x ≈ -40 à -51 m) : boîtes qui contiennent un bleu et un blanc,
  et appariement à 2 m en mètres qui associe la détection au mauvais joueur GSR (vignettes
  bleues comptées « blanc » et inversement). L'accord V2 n'est donc pas une mesure fiable.
- Arbitre comme « couleur aberrante » (k=2 puis distance aux deux équipes, euclidienne ou de
  Mahalanobis) : échec. L'arbitre (17 sur V1, 3 sur V2) n'est pas plus loin des équipes que
  des pistes de joueurs mélangées ou lointaines ; le gardien orange l'est autant que lui.

Choix : on garde le module `equipes` tel quel (k=2, médiane Lab du torse). Rien n'est modifié.
Pistes : mesurer les équipes en pixels (MOT + équipe GSR) pour avoir un chiffre fiable ;
pour les arbitres, une autre information que la couleur seule (couleur de l'arbitre donnée
dans la config du match, règles de position/mouvement, ou petit classifieur de rôle).

## 23/11 — Arbitre donné par sa couleur (config `equipes.arbitre`)

Code : `attribuer_roles` dans `equipes` (k-means à 2 groupes + vote par piste ; une piste dont
la couleur médiane est plus proche de la couleur de l'arbitre que des deux équipes devient
arbitre). Palette de 11 couleurs nommées. `run.py --arbitre <couleur|aucun>`. `groupe_arbitres`
(k=3) supprimé. Colonne `arbitre` ajoutée à `synthese.csv` (vide pour les anciens essais).

| Essai (YOLO11n 2560, ByteTrack) | Précision | IDF1 | Accord équipes | Pistes arbitres |
|---|---|---|---|---|
| V1 k=2 sans arbitre | 0,629 | 0,538 | 0,966 | 0 |
| V1 arbitre noir | **0,660** | **0,552** | 0,966 | 8 (arbitre + juge de touche) |
| V2 k=2 sans arbitre | 0,499 | 0,280 | 0,697 | 0 |
| V2 arbitre noir | **0,529** | **0,287** | 0,697 | 1 (l'arbitre) |

Aucune piste marquée arbitre n'est appariée à un joueur GSR. Rappel inchangé (gardiens gardés).
Détection identique aux essais du 19/11 (mêmes chiffres de rappel).

Temps : V2 305 s (normal). **V1 à 5 422 s, non valable** : l'étape de suivi a pris 4 808 s au
lieu de ~3 s, le swap de WSL était plein (1 023 / 1 024 Mo, VS Code ~1 Go en parallèle).
Les mesures de qualité ne dépendent pas du temps ; ce temps-là est à ignorer. Encore une raison
de passer WSL à 8 Go (`.wslconfig`).

## 23/11 — SCRUM-121 : PR propre (branche feature/SCRUM-121-pipeline-foot)

- Branche créée depuis `origin/main` (la PR CI de Clément, #1, est fusionnée).
- CI : entrée `installation` = torch / torchvision CPU (versions de requirements.txt, sinon pip
  réinstalle la version CUDA depuis PyPI) puis `pip install -r requirements.txt`.
- ruff aligné : `v0.17.5` dans pre-commit et requirements.txt.
- `.gitignore` : le brief local, et les gros `eval/resultats/*.json` (sauf `*.essai.json` et
  `*.mesures.json`).
- Code réécrit en style simple (boucles explicites, une étape par ligne, `with open`) avec des
  docstrings numpy. Vérifié sans changement de résultat : `evaluer` donne les mêmes chiffres sur
  2 essais, `run.py` sur 40 images rend un result.json identique à l'octet, `calibration.py`
  les mêmes erreurs.
- `eval/essai.sh` remplace les 3 scripts d'essais du 19/11 (ils utilisaient `--k-equipes`,
  supprimé). `eval/test_rapide.py` (1er test UrbanSoccer) supprimé, son log déplacé dans
  `donnees/urbansoccer/`.
- Les JSON écrits finissent par un retour à la ligne (hook `end-of-file-fixer`).
- `pre-commit run --all-files` et `pytest` (19 tests) passent.

## 24/11 — SCRUM-122 : mesure en pixels (branche feature/SCRUM-122-mesure-pixels)

**Décalage GSR / vidéo** (`eval/decalage_gsr.py`, 593 images du clip, GSR décalé de -25 à
+25 images, pieds MOT projetés appariés au GSR) : minimum à +1 image (1,331 m) contre 1,339 m
à 0. Écart de 8 mm, courbe plate entre 0 et +1 : pas de décalage, on garde 0. Le plafond en
mètres n'est pas à recalculer. L'erreur vient de la calibration, pas du temps.

**Nouveau protocole** : détection et suivi en pixels (IoU ≥ 0,5 contre MOT), erreur de position
en mètres sur toutes les paires (correspondance MOT -> GSR par vote, 22 -> 22 distincts).
Réévaluation des result.json existants : YOLO n'est pas relancé.

| Essai | Protocole | Rappel | Précision | IDF1 | ID switch / min | Erreur pos. méd. / p90 (m) | Accord équipes |
|---|---|---|---|---|---|---|---|
| Plafond V1 (vérité MOT) | mètres 2 m | 0,694 | 0,694 | 0,674 | 52 | 0,74 / 1,58 | – |
| Plafond V1 (vérité MOT) | **pixels** | **1,000** | **1,000** | **1,000** | **0** | 1,09 / 6,68 | – |
| V1 n 2560 ByteTrack arbitre noir | mètres 2 m | 0,651 | 0,660 | 0,552 | 186 | 0,75 / 1,56 | 0,966 |
| V1 n 2560 ByteTrack arbitre noir | **pixels** | **0,923** | **0,935** | **0,716** | **182** | 1,06 / 6,36 | 0,915 |
| Plafond V2 (vérité MOT) | mètres 2 m | 0,544 | 0,544 | 0,419 | 368 | 1,08 / 1,79 | – |
| Plafond V2 (vérité MOT) | **pixels** | **1,000** | **1,000** | **1,000** | **0** | 2,49 / 4,27 | – |
| V2 n 2560 ByteTrack arbitre noir | mètres 2 m | 0,389 | 0,529 | 0,287 | 452 | 1,11 / 1,79 | 0,697 |
| V2 n 2560 ByteTrack arbitre noir | **pixels** | **0,587** | **0,799** | **0,416** | **448** | 2,00 / 4,73 | 0,761 |

Lecture :
- En pixels, le plafond vaut 1 : on mesure enfin la détection et le suivi seuls.
- V1 atteint les objectifs de rappel (≥ 0,85), de précision (≥ 0,85) et d'IDF1 (≥ 0,60).
  Il reste loin pour les changements d'identifiant (182/min contre ≤ 5) : 188 fragmentations,
  les pistes se coupent et repartent avec un nouvel id. C'est l'objet de SCRUM-123.
- V2 (phase groupée) : rappel 0,59, IDF1 0,42, 448 changements/min.
- L'erreur de position porte maintenant sur toutes les paires (avant : seulement celles à
  moins de 2 m, d'où des médianes plus basses). Son p90 (6,4 à 6,7 m sur V1) vient de la
  calibration fournie aux bords du panoramique, pas de la correspondance : le joueur le plus
  mal placé du plafond V1 est le gardien du but de droite (x ≈ +47 m, 8,7 m d'erreur), celui
  de V2 le joueur au poteau de corner gauche (9,7 m). Vers le centre, ~1 m.
- Accord des équipes V1 : 0,915 (0,966 avant). Les paires appariées en pixels incluent plus
  de joueurs groupés que l'appariement à 2 m.
- Vitesses > 10 m/s inchangées (8,8 % sur le plafond V1) : SCRUM-125.

Incident : le `synthese.csv` de travail était vide au début de l'étape. Restauré depuis Git
(16 lignes) avant d'ajouter les 4 lignes en pixels. Colonne `protocole` ajoutée (`metres_2m`
pour les anciennes lignes). Recherche de la cause :
- aucun code du dépôt n'ouvre `synthese.csv` en écriture `"w"` (`evaluer.py` ajoutait en `"a"`) ;
- seuls mes scripts de maintenance ponctuels (ajout de colonnes) le relisaient puis le
  réécrivaient en `"w"` : un plantage entre les deux l'aurait vidé. Celui du 24/11 a lu 0 ligne,
  le fichier était donc déjà vide avant lui ;
- cause probable, non prouvée : VS Code a `files.autoSave: afterDelay` et l'extension
  Rainbow CSV ; un onglet ouvert sur le CSV peut réécrire le fichier avec son propre contenu.
Correction : `ajouter_a_la_synthese` relit les lignes, ajoute la nouvelle, complète les colonnes
manquantes et écrit dans `synthese.csv.tmp` puis renomme (`os.replace`). Plus besoin de script
de maintenance en `"w"`, et un plantage laisse l'ancien fichier intact. Test ajouté. Conseil :
ne pas garder `synthese.csv` ouvert dans l'éditeur pendant un essai.
Temps : non concernés (pas de relance de YOLO).

## 24/11 — SCRUM-125 : lissage des trajectoires (branche feature/SCRUM-125-lissage-trajectoires)

`trajectoires.lisser_piste` : Savitzky-Golay d'ordre 2 sur 13 images (0,5 s à 25 im/s), piste
par piste et morceau continu par morceau continu (un trou coupe la piste ; un morceau de moins
de 13 images reste tel quel). Le ballon n'est pas lissé. Réglage `trajectoires.lissage_s` dans
la config (0 = sans lissage), noté dans `.essai.json` et dans la colonne `lissage_s`.
Mesure sans relancer YOLO : `eval/lisser_resultat.py` applique la même fonction que `run.py`
à un result.json existant. Vérifié sur 40 images : boîtes identiques, positions déplacées de
0,12 m en moyenne (2,2 m au plus, un saut aplati).

| Essai (pixels, IoU 0,5) | Lissage | Vitesses > 10 m/s | Erreur pos. méd. / p90 (m) | Hors terrain > 2 m |
|---|---|---|---|---|
| Plafond V1 | non | 8,83 % | 1,09 / 6,68 | 0 % |
| Plafond V1 | 0,5 s | **0,32 %** | 1,08 / 6,70 | 0 % |
| V1 n 2560 ByteTrack arbitre noir | non | 9,67 % | 1,06 / 6,36 | 0 % |
| V1 n 2560 ByteTrack arbitre noir | 0,5 s | **1,31 %** | 1,05 / 6,36 | 0 % |
| Plafond V2 | non | 14,83 % | 2,49 / 4,27 | 4,09 % |
| Plafond V2 | 0,5 s | **0,98 %** | 2,49 / 4,26 | 4,04 % |
| V2 n 2560 ByteTrack arbitre noir | non | 12,26 % | 2,00 / 4,73 | 0 % |
| V2 n 2560 ByteTrack arbitre noir | 0,5 s | **2,62 %** | 2,01 / 4,69 | 0 % |

Lecture :
- Le lissage divise les vitesses aberrantes par 7 à 27. Le plafond passe sous l'objectif
  (≤ 1 %) sur V1 et V2 ; le pipeline V1 en est proche (1,31 %).
- L'erreur de position ne bouge pas : elle vient de la calibration, pas du tremblement.
- Rappel, précision, IDF1 inchangés (les boîtes ne changent pas).
- Ce qui reste sur V1 (222 pas sur 16 927) : 92 dans les morceaux de moins de 13 images,
  non lissés (32 % de leurs pas), et 130 dans les morceaux lissés (0,8 %, ~13 m/s : sauts
  d'identité d'un joueur à l'autre ou bords du panoramique). Moins de pistes coupées
  (SCRUM-123) devrait réduire les deux.
- Plafond V2, 4 % hors terrain : le joueur au poteau de corner (-50, +34), que la calibration
  fournie place à plus de 2 m dehors (déjà vu à l'étape 2). Le pipeline n'en a pas : ce joueur
  est retiré par le filtre hors terrain avant le suivi.

## 24/11 — SCRUM-123 : suivi dans les phases groupées (branche feature/SCRUM-123-phases-groupees)

Méthode : YOLO tourne une fois par extrait, ses détections sont gardées dans
`donnees/cache/detections/` (`run.py --cache-detections`, 0,8 Mo par extrait). Rejoué depuis le
cache, V2 redonne exactement les chiffres de référence. Réglages du tracker en ligne de commande
(`--reglage-suivi cle=valeur`). Essais : `eval/essais_suivi.sh`. Mesures en pixels (IoU 0,5),
lissage 0,5 s. Temps et énergie : **suivi seul** (sans YOLO, qui coûte en plus ~400 s et 3,1 Wh
sur V2, ~620 s et 4,9 Wh sur V1), CPU seul, WSL à 3 Go : temps peu fiables.

**V2 (phase groupée)**

| Essai | Rappel | Précision | IDF1 | ID switch / min | Fragm. | Accord équipes | Temps / énergie |
|---|---|---|---|---|---|---|---|
| ByteTrack par défaut (référence) | 0,587 | 0,799 | 0,416 | 448 | 490 | 0,761 | – |
| track_buffer=90 | 0,587 | 0,789 | 0,419 | 470 | 495 | – | 31 s / 0,12 Wh |
| match_thresh=0.9 | 0,610 | 0,798 | 0,446 | 396 | 494 | 0,739 | 35 s / 0,13 Wh |
| new_track_thresh=0.5 | 0,515 | 0,835 | 0,433 | 238 | 342 | 0,729 | 27 s / 0,10 Wh |
| new_track_thresh=0.4 | 0,565 | 0,841 | 0,432 | 334 | 434 | 0,722 | 27 s / 0,10 Wh |
| match 0.9 + new 0.5 | 0,527 | 0,836 | 0,442 | 218 | 339 | 0,722 | 38 s / 0,14 Wh |
| **match 0.9 + new 0.4** | **0,587** | **0,843** | **0,453** | **326** | 456 | 0,730 | 27 s / 0,10 Wh |
| BoT-SORT par défaut | 0,592 | 0,799 | 0,402 | 452 | 529 | – | 52 s / 0,19 Wh |
| BoT-SORT + ré-identification (yolo11n) | 0,625 | 0,775 | 0,410 | 590 | 604 | 0,726 | 1 524 s / 12,4 Wh |

**V1 (jeu ouvert), vérification**

| Essai | Rappel | Précision | IDF1 | ID switch / min | Fragm. | Accord équipes | Vitesses > 10 m/s |
|---|---|---|---|---|---|---|---|
| ByteTrack par défaut (référence) | 0,923 | 0,935 | 0,716 | 182 | 188 | 0,915 | 1,31 % |
| match_thresh=0.9 | 0,933 | 0,924 | 0,738 | 120 | 170 | 0,854 | 1,59 % |
| new_track_thresh=0.5 | 0,916 | 0,942 | 0,730 | 142 | 170 | 0,914 | 1,10 % |
| new_track_thresh=0.4 | 0,919 | 0,942 | 0,736 | 160 | 178 | 0,913 | 1,24 % |
| match 0.9 + new 0.5 | 0,930 | 0,936 | 0,745 | 106 | 163 | 0,856 | 1,55 % |
| **match 0.9 + new 0.4** | **0,931** | **0,935** | **0,744** | **108** | 167 | **0,854** | 1,56 % |

Lecture :
- Meilleur compromis : ByteTrack `match_thresh=0.9` + `new_track_thresh=0.4`. V2 : IDF1 +0,037,
  précision +0,044, rappel inchangé, changements d'identifiant -27 %. V1 : IDF1 +0,028, rappel
  +0,008, précision inchangée, changements d'identifiant -41 % (182 -> 108/min).
- Contrepartie : accord des équipes en baisse sur V1 (0,915 -> 0,854) et V2 (0,761 -> 0,730),
  à chaque fois que match_thresh=0.9 est utilisé. Association plus tolérante : une piste passe
  plus souvent d'un joueur à un autre de l'autre équipe, et le vote d'équipe par piste se trompe
  sur une partie de ses images. Vitesses > 10 m/s : 1,31 -> 1,56 % sur V1 (mêmes sauts).
- new_track_thresh=0.4 seul garde l'accord des équipes (0,913) avec un gain plus faible
  (IDF1 V1 +0,020, V2 +0,016).
- Garder une piste perdue plus longtemps (track_buffer=90) n'aide pas ; BoT-SORT non plus.
- Ré-identification : pire et très coûteuse (25 min et 12,4 Wh pour 30 s, 4 fois l'énergie de
  YOLO). L'empreinte vient du YOLO COCO, pas d'un modèle de ré-identification de personnes, et
  deux coéquipiers de 40 px de haut en maillot identique ne se distinguent pas par l'apparence.
- On reste très loin de l'objectif de changements d'identifiant (≤ 5/min). Réglages de seuils
  épuisés : la suite passerait par un autre tracker (Deep-EIoU), à décider (dépendance).

**Vote d'équipe sur une fenêtre glissante (24/11).** Condition posée pour garder A
(`match_thresh=0.9` + `new_track_thresh=0.4`) : retrouver l'accord des équipes de la
référence à 1-2 points près. Essai : `equipes.vote_glissant`, chaque détection prend le groupe
majoritaire de sa piste sur ±12 images (~1 s), au lieu du vote sur toute la piste. Pistes
recalculées depuis le cache (mêmes pistes que les essais A).

| Accord des équipes | Référence | A, vote sur la piste | A, vote glissant 1 s |
|---|---|---|---|
| V1 | 0,915 | 0,854 | 0,833 |
| V2 | 0,761 | 0,730 | 0,800 |

Sur V2 le vote glissant fait mieux que la référence (il suit les pistes qui passent d'un joueur
à l'autre). Sur V1 il fait moins bien : les couleurs mesurées image par image sont bruitées,
et le vote sur toute la piste les moyennait. Condition non remplie : **on prend B**.

**Config retenue : ByteTrack + `new_track_thresh=0.4`** (`suivi.reglages` dans
`configs/football.yaml`, vote d'équipe sur toute la piste, `equipes.vote_fenetre_s: 0`).
Vérifié depuis la config (sans option en ligne de commande) : mêmes chiffres que l'essai.

| | Rappel | Précision | IDF1 | ID switch / min | Accord équipes | Vitesses > 10 m/s |
|---|---|---|---|---|---|---|
| V1 référence -> B | 0,923 -> 0,919 | 0,935 -> 0,942 | 0,716 -> 0,736 | 182 -> 160 | 0,915 -> 0,913 | 1,31 -> 1,24 % |
| V2 référence -> B | 0,587 -> 0,565 | 0,799 -> 0,841 | 0,416 -> 0,432 | 448 -> 334 | 0,761 -> 0,722 | 2,62 -> 2,41 % |

À noter : B fait aussi perdre 4 points d'accord des équipes sur V2 (V1 inchangé). L'accord sur
V2 reste peu fiable (appariement dans la foule, voir 23/11). Le rappel V2 baisse de 2 points.
Coût du suivi inchangé (~30 s, ~0,1 Wh par extrait, sans YOLO).

**Deep-EIoU : non ajouté.** Piste pour un poste avec GPU. Raisons : la ré-identification
essayée ici a dégradé le suivi (coéquipiers de 40 px en maillot identique indiscernables par
l'apparence) et coûte trop cher sur CPU (25 min et 12,4 Wh pour 30 s, avec yolo11n comme
extracteur). Deep-EIoU repose lui aussi sur un modèle de ré-identification.

**Objectif de 5 changements d'identifiant par minute : à recaler.** Au mieux 106-108/min sur V1
(A), 160/min avec B, et les réglages de seuils sont épuisés. Pour 22 joueurs suivis 30 s,
5/min revient à moins de 3 changements sur tout l'extrait : hors d'atteinte avec une détection
COCO sur des joueurs de 40 px. À rediscuter avec l'équipe, par exemple en suivant IDF1 (V1 :
0,736, objectif ≥ 0,60 atteint) plutôt que le nombre brut de changements.

## 04/12 — SCRUM-124 : 2e match, 132831 (branche feature/SCRUM-124-deuxieme-match)

**Choix du match.** 132831 (M9) : l'autre match de test officiel du benchmark, avec un autre
stade (Chuogakuin) et une autre caméra (3840 × 1504 contre 4096 × 1080). 128058 (316 Mo) était
plus léger mais probablement la même caméra que 128057. Téléchargement validé : 634 Mo plus le
GSR (2,76 Go), compacté en 65 Mo (2 min 36 s, 0,57 Go de RAM) puis supprimé.

**Config par match.** `configs/matchs/<match>.yaml` (calibration, couleur de l'arbitre),
`run.py --match`, vérité rangée par match dans `eval/videos.yaml`. V1 et V2 inchangés :
l'évaluation de V1 et le plafond de V1 redonnent les mêmes chiffres. Formats de 132831
vérifiés et notés dans `eval/README.md` (ballon `status` 4 et positions NaN, GSR ramené dans
le terrain). Pas de décalage temporel GSR / vidéo (minimum à 0 image, 1,52 m).

**Extraits.** Densité mesurée sur les boîtes MOT (paires de boîtes qui se chevauchent, par image) :
V1 3,5, V2 18,8 ; 132831 au plus 4,3 sur tout le clip. Ce clip n'a pas de vraie phase groupée.
- V4 = images 1750-2500 : jeu ouvert, 19 actions, aucun arrêt, 2,3 chevauchements par image.
- V5 = images 125-875 : le passage le plus dense du clip (touche, centre, sortie de but),
  4,3 chevauchements par image, bien moins dense que V2.

**Arbitre.** Avec `noir` : aucun arbitre trouvé sur 132831. La tenue est sombre mais mesurée
en gris moyen (L ≈ 100-120 : soleil, silhouettes de 40 px), plus proche de l'équipe bleue,
elle-même délavée (L 155), que du noir. Avec `gris` : 4 pistes d'arbitre sur V4, 14 sur V5,
précision V4 0,883 -> 0,977 et V5 0,850 -> 0,921, rappel inchangé (V5 -0,004). Config 132831
en `gris`. À retenir pour le produit : la couleur à saisir est celle que montre la caméra.

**Résultats, config retenue** (YOLO11n 2560, ByteTrack new_track_thresh=0.4, lissage 0,5 s,
mesure en pixels IoU 0,5 ; plafond = vérité MOT, qui vaut 1 en rappel, précision et IDF1) :

| Extrait | Rappel | Précision | IDF1 | ID switch / min | Erreur pos. méd. / p90 (m) | Vitesses > 10 m/s (plafond) | Accord équipes | Ballon (< 1 m) |
|---|---|---|---|---|---|---|---|---|
| V1, 128057, jeu ouvert | 0,919 | 0,942 | 0,736 | 160 | 1,04 / 6,27 | 1,24 % (0,32 %) | 0,913 | 0 / 13 |
| V2, 128057, phase dense | 0,565 | 0,841 | 0,432 | 334 | 1,99 / 4,64 | 2,41 % (0,98 %) | 0,722 | 0 / 2 |
| V4, 132831, jeu ouvert | 0,845 | 0,977 | 0,694 | 130 | 1,54 / 3,96 | 7,78 % (8,67 %) | 0,841 | 0 / 19 |
| V5, 132831, passage dense | 0,634 | 0,921 | 0,447 | 204 | 1,80 / 3,83 | 9,79 % (11,15 %) | 0,899 | 0 / 9 |

Coût d'un essai complet (YOLO + suivi, 1 répétition, CPU seul, WSL à 3 Go : temps peu fiables) :
V1 623 s / 4,9 Wh, V2 400 s / 3,1 Wh, V4 499 s / 3,9 Wh, V5 662 s / 5,2 Wh ; RAM max 1,06 à
1,26 Go. Le suivi seul depuis le cache : 30 à 46 s, 0,12 à 0,17 Wh.

Lecture :
- Ça généralise en partie. Sur l'autre stade, en jeu ouvert : rappel 0,845 (objectif 0,85,
  juste en dessous), précision 0,977 et IDF1 0,694 (objectifs atteints).
- V5 est moins bon que V4 alors qu'il est peu dense : rappel 0,634. À regarder (joueurs du
  côté opposé, plus petits sur cette caméra ?).
- Ballon : toujours 0 % (19 et 9 images d'événements).
- **Vitesses aberrantes sur 132831 : défaut de la table de projection**, pas des données.
  `terrain.table_projection` inverse la carte `mapx` (coordonnées entières) au plus proche voisin.
  Sur 132831, des pixels voisins reçoivent la même position puis la position saute (écart
  médian 0,000 m par pixel, contre 0,027 sur 128057) : un pas de 2 px peut faire un saut d'un
  mètre. Même le plafond lissé reste à 8,7 % sur V4. Essai hors code, table lissée par un flou
  gaussien de 3 px : plafond lissé V4 8,7 % -> 1,5 %, V1 inchangé (0,3 %), erreur de position
  inchangée sur les deux matchs (V4 1,79 -> 1,81 m, V1 1,08 -> 1,10 m). Correctif à décider
  (il touche le module terrain et change un peu tous les résultats en mètres).

## 16/12 — SCRUM-203 : étiquettes ballon automatiques (branche feature/SCRUM-203-ballon-yolo-gpu)

Idée (décision 5 du 19/11) : boîtes ballon en pixels aux images d'événements, à partir de la
position en mètres (`ball/*.npz`), pour affiner YOLO11n sur la seule classe ballon en tuiles
de 640 px à pleine résolution. Scripts : `entrainement/etiquettes_ballon.py` (V1 et V2 exclues,
validation = 20 % de fin de mi-temps), `entrainer_ballon.py`, `mesurer_ballon.py` (taux à
1 et 2 m sur la validation, V1 et V2). Vidéo de la 1re mi-temps (3,3 Go, 4096 x 1080, 67 625
images) sur `D:` et sur srv-gei-gpu2 (Quadro P4000 8 Go x 4, venv `~/venvs/kinetix`, tests verts).

Contrôle visuel sur les 62 événements du clip (hors V1 et V2), avant tout entraînement :

| Méthode | Résultat |
|---|---|
| Position du ballon projetée par la table inverse | le ballon est souvent à 15–40 px du point (1–2 m), environ 1 image sur 4 tombe dessus |
| Recalage par Roboflow (classe ball, recadrage 320 px autour du point) | ballon trouvé sur 18 % des images seulement |
| Correction par le joueur le plus proche (boîte GSR en pixels contre sa projection) | décalage corrigé de 11 px en médiane, mais le ballon reste à côté : le joueur le plus proche est à 1,05 m du ballon en médiane (2,2 m pour 10 % des images) |

Lecture : le ballon de SoccerTrack v2 est une reconstruction placée près du joueur qui fait
l'action, pas une mesure au pixel. Pour un ballon de 10 px, ces étiquettes apprendraient au
modèle à viser les pieds des joueurs. **Pas d'entraînement sur ces étiquettes.** Il faut des
boîtes posées à la main (SCRUM-202), au moins pour le jeu de validation.
Captures : `eval/captures/ballon_etiquettes_clip.jpg`, `ballon_etiquettes_corrigees.jpg`.

## 16/12 — SCRUM-203 : ballon, soccana mesuré et détecteur dédié (en cours)

Branche `feature/SCRUM-203-ballon-yolo-gpu`, repartie de `feature/SCRUM-186-ballon-soccana`
(Thibault, faite sur `main` : joueurs inchangés, ballon soccana avec `--ballon soccana`).
srv-gei-gpu2 (Quadro P4000), essais en parallèle : temps et énergie indicatifs seulement.
Nouveaux extraits C1 et C2 = clips MOT entiers (4 min) de 128057 et 132831, pour mesurer le
ballon sur 77 et 106 événements au lieu de 13 (V1) et 2 (V2). Nouvelle colonne `ballon_taux_2m` :
la vérité ballon est placée à ~1 m du joueur qui fait l'action.

| Clip | Méthode ballon | < 1 m | < 2 m | Images avec ballon |
|---|---|---|---|---|
| C1 (128057) | COCO yolo11n 2560 (baseline) | 2,6 % | 6,5 % | 20 % |
| C1 | soccana, tuiles 1280 | 5,2 % | 11,7 % | 23 % |
| C1 | soccana, tuiles 640 agrandies x2 | **9,1 %** | **23,4 %** | 29 % |
| C2 (132831) | COCO yolo11n 2560 | 0 % | 2,8 % | 7 % |
| C2 | soccana, tuiles 1280 | 0,9 % | 5,7 % | 37 % |

Joueurs identiques dans tous les essais (le détecteur des joueurs ne change pas). Aux
événements de C1, soccana tuiles 1280 ne donne un ballon que sur 28 images sur 77, à 3,2 m de
la vérité en médiane : le détecteur rate souvent le ballon. **Agrandir les tuiles x2 double le
taux** (idée de Yahya) : `run.py --ballon-tuile 640` (tuiles de 640 passées au modèle en 1280,
`ballon.<methode>.tuiles.imgsz`).

Détecteur dédié (`--ballon kinetix`, poids dans `donnees/modeles/ballon_kinetix/`) :
- Jeux externes CC BY 4.0 : box2boxcam (matchs amateurs filmés du bord du terrain, ballon
  ~12 px, 2 361 images annotées à la main) et Roboflow `football-ball-detection` (vue TV,
  1 237 images). `trackbench/soccertrack_v2` n'a que les joueurs. Téléchargés sous
  `donnees/externes/` (hors Git).
- `entrainement/jeu_ballon.py` : tuiles de 320 px autour du ballon (+ tuiles vides),
  entraînées en 640 (agrandies x2). 2 490 + 402 tuiles avec ballon (train + val).
- Entraînement YOLO11n et YOLO11s lancé (40 époques, arrêt anticipé à 10).
- `entrainement/pseudo_etiquettes.py` : étiquettes sur nos vidéos, justes au pixel, pour un
  2e tour. Aux événements de la mi-temps complète hors du clip MOT, on garde le candidat du
  détecteur à moins de 2,5 m du ballon GSR, puis on le suit sur ±3 images.

Suite du 16/12, après-midi :
- **Piège Ultralytics** : avec `single_cls`, la classe unique est renommée `item`, et le filtre
  par nom « ball » ne gardait rien (0 candidat). Corrigé avec `joueurs.ids_ballon` : un modèle à
  une seule classe est un détecteur de ballon.
- **Mesure rapide** (`entrainement/mesurer_ballon.py`) : seules les images d'événements des
  clips passent dans le détecteur, sans le pipeline (5 min au lieu de 40). `taux_2m` = le
  candidat le plus confiant est à moins de 2 m ; `rappel_2m` = au moins un candidat l'est
  (plafond de la trajectoire). srv-gei-gpu2, tuiles par lots de 16.

| Détecteur (tuile -> taille modèle) | 128057 taux_2m | rappel_2m | 132831 taux_2m | rappel_2m |
|---|---|---|---|---|
| soccana 640 -> 1280 | 19,5 % | 20,8 % | 8,5 % | 8,5 % |
| kinetix v1 YOLO11n 320 -> 640 | 23,4 % | 31,2 % | 9,4 % | 13,2 % |
| kinetix v1 YOLO11s 320 -> 640 | 20,8 % | 27,3 % | 4,7 % | 10,4 % |
| kinetix v1 n, tuile 214 -> 640 (x3) | 16,9 % | 24,7 % | 4,7 % | 5,7 % |
| v1 n + CLAHE | 7,8 % | 10,4 % | 5,7 % | 10,4 % |
| v1 n + netteté | 16,9 % | 23,4 % | 3,8 % | 12,3 % |
| v1 n + CLAHE + netteté | 0 % | 3,9 % | 0,9 % | 7,6 % |

  YOLO11n suffit (le s n'apporte rien et coûte 2 fois plus) ; x2 vaut mieux que x3 ; **les
  prétraitements font baisser la détection** (le modèle a appris sur des images brutes) : on
  n'en met pas à l'inférence.
- **La vérité ballon est bruitée.** Planche des 77 événements de C1
  (`eval/captures/ballon_planche_verite_128057.jpg`) : le détecteur trouve souvent le vrai
  ballon, mais la croix GSR tombe à côté (souvent sous le joueur, vers la caméra), ou le
  ballon est caché par le joueur au moment de l'action. Pas de décalage dans le temps (meilleur
  à 0 image, essais de −15 à +15) ni de biais (médiane détecté − GSR = (−0,4 ; +0,4) m),
  mais ±1,6 m de dispersion en y. Le taux « à moins de 1 m » est donc hors d'atteinte avec
  cette vérité ; on regarde surtout « à moins de 2 m ».
- Trajectoire : `chaines_max` = 20 sur tout l'extrait convenait à 30 s, pas à un clip de 4 min.
  Ajout de `ballon.fenetre_images` (250 images par fenêtre) et de `ballon.repli_joueur` :
  trous de moins de 2 s comblés en ligne droite, et le ballon caché est mis aux pieds du joueur
  le plus proche (< 40 px). `run.py --ballon-simple` revient à l'ancien comportement.

Détecteur v2 (16/12, soir) :
- Pseudo-étiquettes (`entrainement/pseudo_etiquettes.py`, détecteur v1) sur les mi-temps
  complètes hors clip MOT : 123 événements sur 861 gardés pour 128057 (391 tuiles avec ballon),
  169 sur 1 138 pour 132831 (894 tuiles).
- Négatifs durs (`entrainement/negatifs_durs.py`) : une image sur 25 hors clip, détection
  confiante à plus de 8 m du ballon GSR = tuile sans ballon. 4 798 + 4 799 tuiles : lettres
  peintes sur le gazon, plaques sur la piste, arbres, tribunes. Sur 128057, des ballons de
  réserve posés hors du terrain y tombaient aussi : on y écarte les tuiles où le détecteur v1
  voit un ballon à 0,5 ou plus (garde 2 140 tuiles). Captures
  `eval/captures/ballon_negatifs_durs.jpg`, `durs_gardes.jpg`, `durs_rejetes.jpg`.
- Jeu v2 = externes + pseudo-étiquettes (comptées deux fois) + négatifs durs, 15 437 tuiles.
  v2a : affiné depuis v1 ; v2b : depuis YOLO11n COCO. ~5 min par époque (P4000).

| Détecteur | 128057 taux_2m | rappel_2m | rappel_3m | 132831 taux_2m | rappel_2m | rappel_3m |
|---|---|---|---|---|---|---|
| v1 n | 23,4 % | 31,2 % | 40,3 % | 9,4 % | 13,2 % | 28,3 % |
| v2a époque 4 | 24,7 % | **44,2 %** | **55,8 %** | 6,6 % | 14,2 % | 33,0 % |
| v2b époque 4 | 24,7 % | 35,1 % | 49,4 % | 10,4 % | 14,2 % | 29,3 % |
| v2a époque 8 | 24,7 % | 36,4 % | 44,2 % | 11,3 % | 14,2 % | 30,2 % |
| v2b époque 8 | 23,4 % | 33,8 % | 42,9 % | 9,4 % | 17,9 % | 34,0 % |

  Les écarts entre époques sont de quelques événements : du bruit à cette taille d'échantillon.

Bilan du 16/12 (pipeline complet, srv-gei-gpu2, joueurs inchangés) :

| Clip | Ballon | < 1 m | < 2 m | Images avec ballon |
|---|---|---|---|---|
| C1 | COCO yolo11n (baseline) | 2,6 % | 6,5 % | 20 % |
| C1 | soccana (SCRUM-186) | 5,2 % | 11,7 % | 23 % |
| C1 | soccana, tuiles x2 | 9,1 % | 23,4 % | 29 % |
| C1 | kinetix v1 + trajectoire d'origine | 10,4 % | 24,7 % | 39 % |
| C1 | kinetix v1 + fenêtres + repli 2 s | 11,7 % | 29,9 % | 65 % |
| C1 | **kinetix v2a (époque 4) + fenêtres + repli 2 s** | **11,7 %** | **32,5 %** | **86 %** |
| C1 | kinetix v2a, repli 1 s (retenu) | 11,7 % | 31,2 % | 84 % |
| C2 | COCO yolo11n | 0 % | 2,8 % | 7 % |
| C2 | soccana | 0,9 % | 5,7 % | 37 % |
| C2 | **kinetix v2a (époque 4) + repli 2 s** | **4,7 %** | **14,2 %** | 97 % |

Audit à l'œil de 40 images de C1 tirées au hasard parmi celles où un ballon est donné
(`eval/captures/ballon_audit_c1.jpg`, v2a, repli 2 s) : ballon détecté juste 24 fois sur 27
(erreurs : chaussure jaune, filet de ballons au bord du terrain, ballon de réserve près du
banc) ; ballon interpolé juste 3 à 5 fois sur 13 (ballon en l'air, changement de direction).
D'où le repli ramené à 1 s. La mesure GSR sous-estime la qualité réelle (vérité à ±1-2 m,
ballon souvent caché au moment de l'événement) ; l'objectif « ≥ 50 % à moins de 1 m » n'est pas
mesurable avec cette vérité : à revoir avec l'équipe (par exemple 2 m, ou audit à l'œil).
Captures : `ballon_v2_c1.jpg` (3 images, joueurs et ballon).
Temps : ~1 h par clip de 4 min en partageant le GPU (non mesuré seul) ; un réglage de
trajectoire depuis le cache des détections prend ~4 min.

## 16/12, soir — SCRUM-203, tour 3 : auto-apprentissage sur les trajectoires

Fin de v2 (mesure rapide aux événements) : v2a époque 27 = 27,3 % / 32,5 % (taux / rappel à
2 m) sur 128057, 13,2 % / 15,1 % sur 132831 ; v2b époque 27 = 26,0 % / 31,2 % et 15,1 % /
15,1 %. Le plafond (rappel) ne monte plus, le choix du bon candidat s'améliore un peu. On
garde v2a époque 27 pour le tour 3. v2 fait beaucoup moins de fausses détections : 235
négatifs durs sur 128057 (une image sur 50), contre ~2 400 avec v1 au même rythme.

Les pseudo-étiquettes aux événements ne couvrent que 15 % des événements.
`entrainement/etiquettes_trajectoire.py` étiquette toute la mi-temps (hors clip MOT) : fenêtres
de 2 s, candidats hors terrain et immobiles retirés, trajectoires (`ballon.trajectoire_ballon`),
et seules les détections d'une trajectoire d'au moins 8 détections et de confiance moyenne
≥ 0,5 deviennent des étiquettes. Un faux ballon ne bouge pas comme le ballon. 1er essai sur
128057 (une fenêtre toutes les 20 s) : 235 tuiles, ~29 justes sur 30 à l'œil
(`eval/captures/ballon_etiquettes_trajectoire.jpg`), y compris des ballons en l'air et au
pied. Relancé plus large (une fenêtre toutes les 5 s, confiance moyenne ≥ 0,4) sur les deux
matchs.

Incident : la mi-temps 132831 sur le serveur avait été tronquée (1,2 Go au lieu de 6,8) par un
ancien envoi interrompu, après les passes du tour 2 (qui avaient lu le fichier entier). Renvoyée.

Tour 3, résultats (17/12, nuit) : jeu v3 = 19 446 tuiles (externes 3 973, événements 1 914,
trajectoires 5 213, négatifs durs v1 7 636, négatifs durs v2 355 x2). v3 affiné depuis v2a
époque 27 ; arrêt anticipé à l'époque 7 (la validation externe n'est pas notre domaine, ce
critère ne vaut pas ici). Variante YOLO11s depuis COCO coupée à l'époque 8 (perte du dossier
personnel du serveur : clé SSH refusée jusqu'à une connexion par mot de passe).

| Détecteur | 128057 taux_2m | rappel_2m | rappel_3m | 132831 taux_2m | rappel_2m | rappel_3m |
|---|---|---|---|---|---|---|
| v2a époque 27 | 27,3 % | 32,5 % | — | 13,2 % | 15,1 % | 31,1 % |
| v3 époque 1 | 26,0 % | 33,8 % | 45,5 % | 11,3 % | 15,1 % | 31,1 % |
| **v3 époque 3 (retenu)** | **27,3 %** | **33,8 %** | 42,9 % | **13,2 %** | **17,9 %** | **37,7 %** |
| v3 époque 6 | 26,0 % | 35,1 % | 48,1 % | 13,2 % | 17,0 % | 36,8 % |
| v3s époque 6 (YOLO11s) | 27,3 % | 37,7 % | 50,6 % | 10,4 % | 16,0 % | 36,8 % |

Lecture : à partir de v2, la mesure contre la vérité GSR ne bouge plus que de quelques
événements. Elle est saturée par la vérité elle-même (±1-2 m) et par le ballon caché au
moment de l'action. Pour mesurer les progrès du détecteur, il faut une autre vérité : par
exemple quelques centaines d'images annotées à la main au pixel sur C1/C2 (à proposer à
l'équipe). Poids retenus (v3 époque 3) copiés dans `donnees/modeles/ballon_kinetix/best.pt`
(hors Git) sur le serveur et sur ce PC.

## 17/12 (nuit) — SCRUM-203 : vérité ballon au pixel, détecteur temporel

**Pourquoi.** Depuis v2, la mesure aux événements (vérité SoccerTrack à ±1-2 m, ballon souvent
caché au moment de l'action) ne bouge plus que de quelques événements : elle ne départage plus
les modèles.

**Vérité au pixel.** `entrainement/planches_verite.py` tire 60 images au hasard dans chaque clip
MOT (C1 = 128057, C2 = 132831, exclus de l'entraînement), réunit les candidats de 5 détecteurs
(v1, v2, v3, v3s, soccana, confiance ≥ 0,02) et dessine des planches : zone autour du ballon
SoccerTrack et 8 meilleurs candidats agrandis. Annotation à l'œil image par image :
numéro du bon candidat, « non trouvé », ou position vue dans la zone sans candidat. Notes dans
`eval/verite_ballon/notes_*.txt`, positions dans `eval/verite_ballon/<match>.json`
(`eval/verite_pixel.py construire`). Ballon trouvé sur 31 images de C1 et 33 de C2 ; les autres
sont des arrêts de jeu (C1 : corner de 115 s à 160 s), des ballons cachés, ou des moments où
SoccerTrack interpole loin du ballon. Juste = centre à moins de 12 px.

Limite : une image n'entre que si le ballon a été trouvé, presque toujours parmi les candidats
d'un des 5 détecteurs. Le taux mesuré est donc optimiste pour des modèles proches de ceux-là ;
la précision (le ballon rendu est-il le bon ?) est fiable. 31 + 33 images : 1 image = 3 points.

| Pipeline complet (repli 1 s) | C1 juste | C2 juste |
|---|---|---|
| COCO | 19 % | 12 % |
| soccana | 29 % | 52 % |
| soccana tuiles x2 | 35 % | 70 % |
| kinetix v1 + repli | 68 % | 73 % |
| **kinetix v2 (époque 4)** | **81 %** | **76 %** |

| Détecteur seul (candidat le plus confiant) | C1 | C2 |
|---|---|---|
| v2 époque 27 | 77 % | 82 % |
| v3 époque 3 | 74 % | 91 % |
| v3, un candidat juste parmi tous | 81 % | 97 % |
| v3, 2 échelles (320 x2 et 640), un candidat juste | 84 % | 100 % |

Lecture :
- Le ballon est bien détecté : le détecteur seul trouve le bon ballon 3 à 9 fois sur 10.
- Erreurs du pipeline v2 (14) : ballon tenu à la main (touche, gardien) que le filtre « sur un
  joueur » retire puis que le repli place ailleurs (7) ; gros ballon près de la caméra (3) ;
  mauvais candidat (4).
- Sur C2, les candidats les plus confiants sont souvent de vrais ballons de réserve, posés près
  des buts et du banc : le détecteur a raison sur la forme, le retrait des immobiles les écarte.
- `eval/regler_ballon_pixel.py` rejoue le choix du ballon hors ligne sur les détections en cache
  et retrouve exactement les chiffres du pipeline. Les réglages (filtre joueur, repli,
  trajectoire) ne changent qu'une ou deux images : pas de gain mesurable à ce niveau.

**Détecteur temporel.** La caméra est fixe : `entrainement/tuiles_temporelles.py` met dans les 3
canaux d'une tuile les niveaux de gris des images t-2, t et t+2 (principe de TrackNet). Un
objet immobile reste gris, un objet qui bouge laisse une trace colorée (capture
`eval/captures/ballon_tuiles_temporelles.jpg`). Les tuiles du jeu v3 sont retrouvées dans
l'image par corrélation (112 rejetées sur 15 450), les tuiles externes ont 3 canaux égaux.
Validation sur nos matchs (images ≥ 62 000 des mi-temps, 1 449 tuiles dont 625 avec ballon)
au lieu des jeux externes. Entraînement sur srv-gei-gpu1 (2 x RTX A4500) : YOLO11n repris de
v3 et YOLO11s repris de v3s, sans variation de teinte ni de saturation (`--temporel`).
Témoins en couleur avec la même validation sur srv-gei-gpu2 (ballon_v3b_n, ballon_v3b_s).
Pipeline : `ballon.kinetix.temporel` (écart en images), lecture de 2 images d'avance
(`run.lire_images`).

**Vérité agrandie (2e lot).** 80 images de plus par clip (graine 1), même méthode, avec le
détecteur temporel parmi les sources de candidats. Ballon trouvé sur 52 images de C1 et 44 de
C2 : la vérité passe à **83 images (C1) et 77 (C2)**. Remarques d'annotation : sur C2, le ballon
SoccerTrack reste figé de 4845 à 5136 alors que le ballon vu suit une trajectoire cohérente ; un
ballon de réserve immobile dans un but (3033, 554) est vu par tous les détecteurs.

| Détecteur seul (160 images) | C1 le plus confiant | C1 un juste parmi tous | C2 le plus confiant | C2 un juste parmi tous |
|---|---|---|---|---|
| v2 (n, époque 27) | 88 % | 89 % | 83 % | 87 % |
| v3 (n, époque 3) | 86 % | 93 % | 88 % | 97 % |
| **v3s (YOLO11s, époque 6)** | **87 %** | **95 %** | **92 %** | **99 %** |
| temporel n (t-2, t, t+2), 30 époques | 82 % | 92 % | 83 % | 96 % |
| v3, 2 échelles (320 x2 et 640) | 84 % | 94 % | 88 % | 99 % |

**Le détecteur temporel est abandonné** : moins bon que v3 en couleur sur les deux clips, et il
donne 0,85 au ballon de réserve immobile (il n'a pas appris à ignorer ce qui ne bouge pas). Même
constat sur la validation : 0,818 de mAP50-95 après 30 époques, contre 0,821 pour le témoin en
couleur dès sa 1re époque. Le YOLO11s temporel a été arrêté.

| Choix du ballon (cache du pipeline, 160 images) | C1 juste | C2 juste |
|---|---|---|
| v2, réglage actuel | 78 % | 83 % |
| v2, sans filtre « sur un joueur » | 82 % | 82 % |
| v3, réglage actuel | 81 % (précision 89 %) | 86 % (89 %) |
| **v3, sans filtre « sur un joueur »** | **83 %** | **88 %** |
| v3, candidat le plus confiant seul, sans filtre | 86 % | 88 % |

Choix : le filtre « sur un joueur » est coupé pour le détecteur kinetix
(`ballon.kinetix.filtre_joueur.part_haute: 0`, réglage par détecteur dans `run.py`). Il avait
été écrit pour les fausses détections de soccana sur les têtes ; avec kinetix il retire surtout
de vrais ballons (touches, gardien, conduite). La trajectoire est gardée : le candidat seul gagne
1 à 2 images sur C1 mais saute d'un objet à l'autre entre les images annotées.

**Retrait des immobiles élargi.** Avec un bon détecteur, le choix par trajectoire faisait moins
bien que le candidat le plus confiant de chaque image (v3s, C1 : 81 % contre 87 %). La cause :
le retrait des immobiles (±15 images, immobile sur 50 % d'entre elles, à 4 px près) retirait le
vrai ballon dès qu'il restait 0,6 s au même endroit (au pied d'un joueur arrêté, tenu pour une
touche). Fenêtre portée à ±50 images (2 s de chaque côté) et part à 80 % : les ballons de réserve,
immobiles pendant des minutes, sont toujours retirés.

| Choix du ballon, 160 images | C1 juste | C2 juste |
|---|---|---|
| v3, immobiles ±15 / 50 % (avant) | 83 % | 88 % |
| v3, immobiles ±50 / 80 % | 89 % | 94 % |
| v3s, immobiles ±15 / 50 % (avant) | 81 % | 84 % |
| **v3s, immobiles ±50 / 80 %** | **92 %** | **92 %** |

Le résultat ne dépend presque pas du réglage exact : sur C1, toutes les fenêtres de ±25 à ±75
images et toutes les parts de 0,7 à 0,9 donnent le même score ; sur C2, de 93,5 à 94,8 % entre
±50 et ±75. Le pipeline complet sur C1 (`run.py`, v3s) donne 76 images justes sur 83 (91,6 %),
comme le banc d'essai hors ligne. Une marge hors terrain plus large pour le ballon seul (3, 5,
8 m) ne change rien sur C1 et gagne une image sur C2 : non retenue.

Les 7 erreurs restantes sur C1 (capture `eval/captures/ballon_erreurs_c1.jpg`) sont toutes des
ballons tenus à la main : touches (2), gardien (2), personnes en chasuble rose au bord du
terrain (3, peut-être des ramasseurs avec un 2e ballon : vérité douteuse).

**Le détecteur de ballon généralise aux autres stades.** Essai visuel de v3s sur 16 images des 8
autres matchs SoccerTrack (autres caméras fisheye en 3840 x 1906, un match de nuit) : le ballon
de jeu est trouvé avec une confiance de 0,65 à 0,87, y compris de nuit. Les candidats les plus
confiants sont souvent des ballons de réserve posés hors du terrain et, la nuit, des projecteurs :
le filtre hors terrain et le retrait des immobiles s'en occupent.

**Détecteur de joueurs affiné (YOLO11s).** Les 8 autres matchs SoccerTrack v2 ont un clip MOT de
4 min avec une vraie boîte par joueur. `entrainement/jeu_joueurs.py` découpe une image sur 20 en
tuiles de 1024 px (passées au modèle en 640 : même échelle que l'image entière en 2560 dans
`run.py`). Split officiel du SoccerTrack Challenge 2025 : entraînement sur 117092, 118575,
118576, 118577, 118578, 128058 (19 490 tuiles), validation sur 117093 et 132877 (2 400 tuiles),
**C1 (128057) et C2 (132831) sont les matchs de test du benchmark** et ne servent jamais.
Entraîné sur srv-gei-gpu1 (RTX A4500) à partir de YOLO11s COCO. Après 5 époques : P 0,95,
R 0,96 sur la validation. Limite : les arbitres ne sont pas annotés dans les clips MOT, le modèle
apprend à ne pas les détecter (le type `referee` disparaît de la sortie).

| C1 (clip entier, 4 min), détections + ByteTrack | Rappel | Précision | IDF1 | Changements d'ID / min |
|---|---|---|---|---|
| YOLO11n COCO 2560 (avant) | 0,859 | 0,918 | 0,271 | 178 |
| YOLO11s affiné, époque 5, 2560 | 0,910 | 0,966 | 0,401 | 91 |
| idem, `match_thresh=0.9` | 0,927 | 0,965 | 0,434 | 88 |
| idem, `track_high_thresh=0.5`, `new_track_thresh=0.6` | 0,901 | 0,974 | 0,406 | 72 |
| idem, `track_buffer=90` ou 150 | 0,919 | 0,966 | 0,39-0,40 | 93-95 |

Le suivi reste loin de l'objectif (IDF1 ≥ 0,60) sur 4 min. `match_thresh=0.9` est le meilleur
IDF1, mais il avait été écarté en SCRUM-123 (-6 points d'accord des équipes sur V1) : décision
laissée à l'équipe, la config n'est pas changée.

**Suivi avec le détecteur affiné (C1 et C2).** Le détecteur affiné est plus confiant que YOLO11n
COCO : les seuils de ByteTrack peuvent monter. Grille sur les deux clips (4 min chacun) :

| ByteTrack | C1 R / P | C1 IDF1 | C1 ID/min | C2 R / P | C2 IDF1 | C2 ID/min |
|---|---|---|---|---|---|---|
| `new_track_thresh=0.4` (config SCRUM-123) | 0,910 / 0,977 | 0,415 | 80 | 0,871 / 0,837 | 0,231 | 343 |
| `track_high=0.5`, `new_track=0.6` | 0,913 / 0,986 | 0,426 | 63 | 0,871 / 0,870 | 0,291 | 224 |
| **`track_high=0.6`, `new_track=0.7`** | 0,893 / 0,989 | **0,435** | **56** | 0,861 / **0,906** | **0,306** | **114** |
| idem + `track_low=0.3` (au lieu de 0.1) | 0,908 / 0,987 | 0,419 | 63 | 0,854 / 0,881 | 0,285 | 228 |

Retenu : `track_high_thresh=0.6`, `new_track_thresh=0.7`. Il coûte 1 à 2 points de rappel et
5 points d'accord des équipes sur C1 (0,745 -> 0,698), mais divise par trois les changements
d'ID sur C2. Sur C2, la précision reste à 0,91 à cause de personnes au bord du terrain (bancs,
au loin) que la calibration place à moins de 2 m des lignes ; une marge de 1 m ou 0,5 m ne
change rien (0,914 / 0,917). Les vitesses > 10 m/s restent à 8 % sur C2 (6 % avant) : à
regarder avec le plafond de C2.

**Choix final du ballon.** Le YOLO11s continué 12 époques (`s2_e12`) fait 90 % sur C1 et 96 %
sur C2 (149/160) contre 92 % et 92 % pour v3s (147/160) : écart de 2 images, et choisir sur les
clips de test biaiserait le résultat. On garde v3s, mesuré de bout en bout.

**Coût.** Sans cache, la détection du ballon domine : ~60 tuiles de 320 px agrandies en 640 par
image. Deux économies sans perte : les tuiles entièrement à plus de 5 m du terrain sont sautées
(55 tuiles sur 60 gardées sur C1, 69 sur 84 sur C2), et le détecteur de ballon tourne en
demi-précision sur GPU (`quantize=16`). Sur 100 images de C1 (RTX A4500) : 224 -> 205 -> 133 ms
par image, avec exactement les mêmes candidats. En demi-précision, le détecteur de joueurs passe
de 18 à 13 ms : gain négligeable, laissé en pleine précision.

**Configuration retenue (`configs/football.yaml`, 17/12).** Joueurs : YOLO11s affiné
(`donnees/modeles/joueurs_kinetix/best.pt`) en 2560 px. Suivi : ByteTrack 0,6 / 0,7. Ballon :
`kinetix` (YOLO11s v3s, `donnees/modeles/ballon_kinetix/best.pt`), tuiles de 320 px agrandies
en 640, immobiles ±50 images / 80 %, sans filtre « sur un joueur ». Équipes : k=2 avec
la luminance à 0,5 (voir plus bas). Les poids restent hors de
Git : à copier depuis srv-gei-gpu1 (`~/kinetix-ballon/donnees/modeles/`).

| Pipeline complet, config retenue, sans cache (RTX A4500, 1 répétition) | C1 | C2 |
|---|---|---|
| Rappel / précision joueurs | 0,893 / 0,989 | 0,861 / 0,906 |
| IDF1 / changements d'ID par min | 0,435 / 56 | 0,306 / 114 |
| Erreur de position médiane | 1,23 m | 1,32 m |
| Ballon juste (vérité pixel, 12 px) | 92 % (76/83) | 92 % (71/77) |
| Temps, avant les deux économies (2 clips sur le même GPU) | 2 584 s, 214 Wh | 3 114 s, 256 Wh |
| Temps, avec (un GPU par clip) | 1 057 s, 82 Wh | 1 365 s, 105 Wh |

Mesures identiques avant et après les deux économies. La baisse du temps vient aussi en
partie du GPU qui n'est plus partagé : à refaire avec 3 répétitions pour le rapport. Pour 30 s
de vidéo, ~2 min 15 sur ce GPU. Objectifs atteints : rappel et précision ≥ 0,85, erreur
médiane ≤ 1,5 m, ballon ≥ 50 %, temps. Non atteints : IDF1 (0,60) et changements d'ID
(≤ 5 /min) sur des clips de 4 min ; vitesses > 10 m/s à 8 % sur C2.

**Équipes : moins de poids à la luminance.** Sur la vidéo de rendu de C1 avec la config
retenue, presque tous les joueurs tombaient dans la même équipe (accord 0,70). Le k-means en Lab
sépare surtout l'ombre du soleil. Option `equipes.poids_luminance` : L est multiplié par ce poids
avant le k-means. Sur le cache des détections (mêmes pistes) :

| Poids de L | C1 accord des équipes | C2 accord des équipes |
|---|---|---|
| 1 (avant) | 0,698 | 0,822 |
| 0,75 | 0,765 | 0,849 |
| **0,5** | **0,873** | **0,864** |
| 0,25 | 0,851 | 0,859 |
| 0 (teinte seule) | 0,835 | 0,788 |

Retenu : 0,5. Les arbitres changent aussi un peu, d'où un rappel légèrement différent (C1
0,893 -> 0,904, C2 0,861 -> 0,864 ; les pistes classées arbitre sont exclues des mesures).

Autres essais de suivi sur le même cache, non retenus : BoT-SORT sans compensation de mouvement
(caméra fixe) : IDF1 0,439 (C1) et 0,327 (C2), accord des équipes -2 points ; BoT-SORT avec
ré-identification : 0,413 et 0,349, temps x2 ; ByteTrack + `match_thresh=0.9` avec L à 0,5 :
IDF1 0,441 et 0,336, mais accord des équipes 0,80 et 0,84 (-7 et -3 points).

## 17/12 (matin) — SCRUM-203 : rôles et équipes (arbitres de touche, gardiens, changements d'équipe)

Problèmes vus sur la vidéo de rendu : arbitres de touche en joueurs, gardien en arbitre,
joueurs qui changent d'équipe, ballon parfois perdu. Nouveau diagnostic
`eval/diagnostic_roles.py` (faux joueurs, gardiens, équipe fausse et changements d'équipe par
joueur MOT, trous du ballon). Clips de 4 min C1 (128057) et C2 (132831), srv-gei-gpu1
(RTX A4500), détections relues dans le cache.

**Causes trouvées.** C1 : arbitres de touche en chasuble rose, gardien orange pris pour
l'arbitre « noir » (25 % du temps). C2 : arbitre « gris » qui attrape des joueurs bleus à
l'ombre, remplaçants qui s'échauffent au coin, projetés 2 à 8 m dans le terrain par la
déformation. Équipe fausse : surtout des pistes qui passent d'un joueur à un autre (9,4 des
12,5 % sur C1), le reste vient du vote sur toute la piste ; la médiane Lab du torse sépare mal
les équipes sur les petites boîtes.

**Ce qui change** (`vision/modules/equipes`, `vision/modules/suivi`, `run.py`, config) :
1. Couleur par détection : médiane et moyenne Lab + histogramme teinte x saturation du torse et
   du short, sans l'herbe (60 valeurs), k-means à 2 groupes normalisé. Bonne équipe par
   détection : 0,86 -> 0,94 (C1), 0,89 -> 0,97 (C2).
2. Suivi avec l'équipe : ByteTrack paie +0,3 pour relier une piste sûre à une détection sûre de
   l'autre équipe (30 % des détections les moins sûres restent « inconnues »). 1,0 casse le suivi.
3. Équipe lissée le long de chaque piste (Viterbi, changement = 100 détections sûres) et piste
   coupée là où l'équipe change vraiment. Essayé de 5 à 200 : 100 est le meilleur compromis.
4. Rôles : gardien = personne la plus proche de sa ligne de but (bande centrale), son équipe =
   celle qui défend ce but (dernier défenseur) ; arbitre = piste surtout hors des lignes, ou
   surtout de classe « autre », ou dont la couleur est à plus de 1,7 fois l'écart médian des
   deux équipes. La couleur d'arbitre par match est supprimée.
5. Détecteur à 2 classes (`joueurs2_s`, affiné depuis `joueurs_s` sur 19 490 tuiles des 6 matchs
   d'entraînement + 2 400 de validation) : classe « autre » = boîtes d'un YOLO11x COCO qui ne
   recouvrent aucune boîte MOT (`entrainement/jeu_joueurs.py --professeur`). Meilleure époque
   5, mAP50 0,795. Les deux classes sont suivies ensemble (doublons retirés), la classe vote par
   piste. Seul, il prenait les gardiens pour des « autres » (41 % sur C1) : le gardien passe
   donc avant la classe.
6. Couleurs calculées sur la boîte seule : étape équipes 168 s -> 43 s sur C1.

| Clip de 4 min | C1 avant | C1 après | C2 avant | C2 après |
|---|---|---|---|---|
| Rappel / précision joueurs | 0,904 / 0,987 | **0,945 / 0,999** | 0,864 / 0,906 | **0,908 / 0,963** |
| IDF1 / changements d'ID par min | 0,432 / 57 | **0,471 / 53** | 0,305 / 116 | **0,388 / 63** |
| Faux joueurs par image | 0,26 | **0,03** | 1,99 | **0,78** |
| Gardien rendu en arbitre | 25,3 % | **0 %** | 5,1 % | **1,4 %** |
| Gardien dans la bonne équipe | — | 100 % | — | 99,99 % |
| Joueurs rendus en arbitre | — | 0,05 % | — | 0,96 % |
| Équipe fausse (détections) | 12,5 % | **4,5 %** | 10,5 % | **0,2 %** |
| Changements d'équipe par min | 23,1 | 21,1 | 25,1 | **11,0** |
| Joueurs à l'équipe instable (> 10 % faux) | 10 / 20 | **4 / 20** | 7 / 20 | **0 / 20** |
| Ballon juste (vérité pixel) | 92 % | 92 % | 92 % | 92 % |
| Erreur de position médiane | 1,23 m | 1,29 m | 1,32 m | 1,36 m |
| Accord des équipes (`evaluer.py`) | 0,873 | **0,960** | 0,864 | **0,998** |
| Temps après détection (cache), énergie | 196 s | 78 s, 3,3 Wh | — | 84 s, 3,6 Wh |

« Avant » = config retenue de la nuit (`js-h06-l0.5`). Les « changements d'équipe » comptent
aussi les changements d'identifiant (une piste qui passe à un joueur de l'autre équipe).

**Seuils essayés, non retenus.** Vote « autre » à 0,2 ou 0,3 : faux joueurs C2 0,93-1,01 mais
5-6 % de joueurs en arbitres. Écart de couleur 1,5 : 0,73 faux joueur par image sur C2 mais
0,23 % de joueurs en arbitres sur C1 ; 1,9 et 2,2 : 0,93 et 1,11.

**Ballon.** Rien de neuf qui marche : re-détection ciblée dans les trous (rognure de 320 px à
la position attendue, seuil 0,01 à 0,25) et filtre des points fixes testés, aucun gain ou une
perte (91,6 / 92,2 % -> 86-90 %). Dans les trous, le ballon n'est pas visible (caché, en
l'air, flou). Audit à l'œil de 48 images tirées au hasard sur C1 : ~75 % justes, 4 ballons
interpolés sur l'herbe, 1 logo peint, 2 images sans ballon en jeu.

**Ce qui reste.** C2 : 0,78 faux joueur par image, surtout des remplaçants au coin avec une
tenue proche d'une équipe. `referee` regroupe arbitres, remplaçants et staff. IDF1 et
changements d'ID loin des objectifs (0,60 et 5 /min) sur 4 min.

## 17/12 (après-midi) — SCRUM-203 : ballon, ponts entre détections et seuil bas

Retours après le rendu du matin : ballon parfois faux (faux positifs), perdu pendant les tirs
et les passes rapides. Machine : srv-gei-gpu1 (RTX A4500), détections en cache ; les réglages
sont rejoués hors ligne (`eval/regler_ballon_pixel.py`), puis le pipeline complet tourne une
fois sur C1 et C2.

**Nouvelle mesure : audit à l'œil** (`eval/audit_ballon.py`, planches dans
`donnees/audit_ballon/`, hors Git). 96 images de C1 (64 au hasard + 32 interpolées ou sans
ballon), chacune notée : ballon rendu juste, vrai ballon = candidat k ou point lu sur les
règles, ballon absent de la vignette, incertain. Elle compte aussi les **faux positifs**
(ballon rendu là où il n'y a rien), que la vérité au pixel (images où le ballon est visible)
ne voit pas. 71 images notées, 25 incertaines. Six notes fausses corrigées en cours de route :
un objet fixe au bord du terrain pris pour le ballon.

**Ce qui a été changé** (`vision/modules/ballon/ballon.py`, `choisir_ballons`) :

1. **Seuil bas** (0,05 -> 0,01) : les candidats faibles (ballon en l'air, flou de bougé) sont
   gardés, mais la trajectoire ne prend que ceux au-dessus de 0,05 (`conf_trajectoire`).
2. **Ponts entre deux détections** (`relier_trous`, `pont`) : c'est l'idée de prédire la
   trajectoire entre la dernière image où le ballon est vu et la première où il réapparaît.
   Entre deux détections retenues (1 s au plus), programmation dynamique ancrée aux deux
   bouts : on prend les candidats faibles compatibles avec une vitesse ≤ 80 px/image, puis
   ligne droite entre eux. Aucun pont entre deux positions incompatibles : l'une des deux est
   fausse, une ligne entre elles inventait un ballon sur l'herbe. Le ballon n'est collé au
   pied d'un joueur que s'il est lent (< 8 px/image), plus pendant une passe.
3. **Trajectoire plus rapide** : `v_max_px` 60 -> 150 et coût du déplacement 0,3 -> 0,05. Avec
   l'ancien coût, passer par le ballon d'un tir en l'air (56 px/image, confiance 0,55) coûtait
   plus que sa confiance : la trajectoire le contournait.
4. **Immobiles** : retirés s'ils sont fixes sur 90 % de ±2 s (80 % avant) ; le ballon posé
   pour un coup franc reste plus souvent.
5. Le nom du cache des détections porte le seuil du ballon (`-c0.01`) : un cache à 0,05 ne
   doit pas servir pour 0,01.

| Ballon | C1 avant | C1 après | C2 avant | C2 après |
|---|---|---|---|---|
| Vérité pixel : juste (images) | 91,6 % (76/83) | **92,8 % (77/83)** | 92,2 % (71/77) | **94,8 % (73/77)** |
| Vérité pixel : précision du ballon rendu | 91,6 % | **95,1 %** | 92,2 % | **94,8 %** |
| Audit C1 : justes / **faux** / manqués | 40 / **24** / 2 | 39 / **14** / 5 | — | — |
| Images avec ballon | 96,5 % | 92,2 % | 100 % | 94,8 % |
| Joueurs, équipes, IDF1 | inchangés | inchangés | inchangés | inchangés |
| Temps après détection (cache), énergie | 78 s, 3,3 Wh | 81 s, 3,2 Wh | 84 s, 3,6 Wh | 89 s, 3,4 Wh |

Temps sur GPU, C1 et C2 lancés en parallèle avec des réglages hors ligne sur la même machine :
ils ne se comparent qu'à quelques secondes près. Le seuil bas ajoute ~20 candidats par image
(C1) et ~40 (C2) ; la détection elle-même ne change pas de coût.

**Essayé, non retenu** (rejoué hors ligne, vérité pixel C1 + C2 et audit C1) :

- Zones fixes sur tout le clip (case de 6 à 10 px vue sur 100 à 750 images, avec ou sans
  garde par la confiance) contre le logo peint : quelques faux en moins sur C1, mais le vrai
  ballon repasse aux mêmes endroits (corner, six mètres) : C2 87-94 %, audit 33 justes au
  lieu de 39. Code retiré.
- Contraste du candidat (pic de luminance contre le gazon) : ballon et faux positifs ont les
  mêmes valeurs ; le candidat choisi à tort en 168 n'est pas une ombre.
- Score minimal 0,8 à 5, 5 à 40 chaînes par fenêtre, fenêtres de 125 ou 500 images, trou
  de 10 ou 15 images dans la trajectoire, ponts de 15 ou 40 images, immobiles sur ±30 / ±75 /
  ±100 images : égal ou moins bien. Sans retrait des immobiles : C1 86,8 %.
- Trajectoire gardée seulement si l'un de ses candidats dépasse 0,15 à 0,5 (« ancre ») :
  aucun faux en moins (les fausses trajectoires restantes ont des candidats à 0,65),
  des manqués en plus au-delà de 0,4. Code retiré.

**Ce qui reste.** Sur l'audit C1, les 14 faux sont surtout pendant un arrêt de jeu (images
3200-3760) : le ballon est hors du champ ou tenu, la trajectoire accroche les lettres du logo
peint ou un joueur. Le ballon d'un dégagement haut (image 168) et deux centres en l'air (5546,
5553) restent faux : un autre candidat, régulier, gagne. Un détecteur qui voit le ballon en
l'air (jeu d'entraînement avec plus de ballons aériens) ou un état « ballon hors jeu »
seraient les prochaines pistes. Essayé à 13 h 52 (gpu1 injoignable de 13 h 17 à 13 h 50) :
écarter une trajectoire immobile (étendue 4 à 15 px) qui ne se relie à aucune autre à
moins de 12 à 50 images : aucun changement, les faux sur le logo ne viennent pas de
trajectoires immobiles. Code retiré.

Rendus : `donnees/rendus/c1_ballon-ponts_20261217.mp4` (copié) et
`c2_ballon-ponts_20261217.mp4` (encore sur gpu1 seulement).

## 23/12 — SCRUM-203 : identités stables, rôles par personne, seuils du suivi

Machine : srv-gei-gpu1 (2 RTX A4500). Détecteurs de joueurs et de ballon inchangés depuis le
17/12 : tout ce qui suit vient après la détection.

**Deux matchs de contrôle** : 117093 et 132877 (`configs/matchs/`), clips de 4 min. Ils avaient
servi à valider le détecteur de joueurs, jamais à régler le suivi. Pas de GSR : seulement les
mesures en pixels, par `eval/diagnostic_suivi.py` (même IDF1 que py-motmetrics à 0,003 près ;
ses changements d'ID par minute sont plus élevés que les officiels, ne pas les comparer).

**Diagnostic.** L'identité était le vrai point faible, pas la détection : avec des pistes
parfaitement recollées, l'IDF1 serait de 0,91 sur C1 et 0,90 sur C2, contre 0,47 et 0,39.

**Ce qui a été ajouté** (`vision/modules/suivi/identites.py`, `apparence.py`) :

1. **Modèle d'apparence** (`entrainement/apparence_joueurs.py`) : ResNet18 affiné sur les
   joueurs des 6 matchs d'entraînement (65 446 vignettes, 132 joueurs) et sur 42 000 vignettes
   d'arbitres et de staff. 12 époques, 3 min. Sur des matchs jamais vus, 20 s plus tard, le bon
   joueur est 1er sur ~22 dans 46 à 70 % des cas (ImageNet seul : 31 à 40 %).
2. **Équipes** : on part de la couleur, puis une analyse discriminante sur l'apparence corrige.
   99,5 à 99,9 % des vignettes dans la bonne équipe sur les 4 matchs (couleur seule : 88 % sur
   117093, blanc contre bleu avec ombre et soleil).
3. **Identités** : pistes coupées quand deux coéquipiers se croisent, puis morceaux réunis
   selon une probabilité apprise (ressemblance, déplacement, place dans l'équipe ;
   `entrainement/identites.py`). Jamais deux morceaux présents en même temps.
4. **Intrus** : décision par personne et plus par piste. Un seul gardien par but ; une personne
   trop loin du maillot de son équipe est écartée (arbitre en gris de 132877 compté comme
   12e joueur pendant 4 min, remplaçants au poteau de corner de C2).
5. **Seuils de ByteTrack** assouplis (`track_high_thresh` 0,6 -> 0,4) : les fausses pistes
   sont maintenant écartées après coup. Trous de 12 images au plus comblés en ligne droite
   (`state: interpolated`).

| Pipeline complet | C1 17/12 | C1 23/12 | C2 17/12 | C2 23/12 | Objectif |
|---|---|---|---|---|---|
| IDF1 | 0,471 | **0,893** | 0,388 | **0,864** | 0,60 |
| Changements d'ID /min | 53,5 | **32,6** | 63,3 | **28,4** | 5 |
| Rappel | 0,945 | **0,950** | 0,908 | **0,931** | 0,85 |
| Précision | 0,999 | 0,998 | 0,963 | **0,982** | 0,85 |
| Accord des équipes | 0,960 | **0,989** | 0,998 | **0,999** | — |
| Temps après détection (cache), énergie | 81 s, 3,2 Wh | 96 s, 5,6 Wh | 89 s, 3,4 Wh | 106 s, 5,8 Wh | — |

| Contrôle (`diagnostic_suivi.py`) | IDF1 sans identités | IDF1 23/12 |
|---|---|---|
| 117093 | 0,449 | **0,902** |
| 132877 | 0,664 | **0,948** |

**Ces chiffres sont un peu optimistes** : les coefficients livrés sont appris sur ces 4 matchs.
Score croisé, chaque match mesuré avec des coefficients appris sur les 3 autres : 0,886 (C1),
0,858 (C2), 0,884 (117093), 0,928 (132877). Les autres réglages (seuils, `etrangete_max`,
régularisation) ont été choisis en regardant les 4 matchs. Il faudra un 5e match pour confirmer.

**Changements d'ID** : toujours loin de l'objectif de 5 /min. Il reste 24 à 27 identifiants pour
22 joueurs ; beaucoup de changements sont des échanges brefs quand deux boîtes se recouvrent.

**Vérité terrain** : sur 132877, les identités MOT des joueurs 5 et 12 (un blanc, un bleu) sont
échangées en cours de clip. Une partie des erreurs mesurées vient de là.

**Essayé, non retenu** :

- Recollage sur le déplacement seul : IDF1 0,67 / 0,70 (C1 / C2), 0,55 / 0,87 (contrôle).
- Apparence avec perte triplet, permutation des couleurs ou ResNet50 : égal ou moins bien.
- Équipes par k-means sur l'apparence : un joueur bleu aux chaussures rouges classé chez les
  blancs pendant tout le clip 117093.
- Détection des joueurs en 3200, 3840 et 5120 px : pas mieux que 2560, et bien pire sur C2.
- Ballon, comparaison au décor (médiane du clip, caméra fixe) : sépare bien le logo peint
  (36 % des faux candidats de C1 retirés sans perdre un vrai ballon de la vérité pixel), mais la
  trajectoire accroche alors un autre objet fixe et le ballon posé pour un coup franc est
  perdu. Audit C1 : 34 justes au lieu de 39. En baissant la confiance au lieu de retirer :
  aucun gain net. Code non gardé.

**Extraits courts** : la décision par personne a moins d'images. Sur les 200 premières images de
132877, un ailier arrêté sur la ligne de touche est pris pour un arbitre de touche.

**Ballon : inchangé** (vérité pixel 92,8 % sur C1, 94,8 % sur C2). Ce qui reste faux : surtout
les arrêts de jeu, où un ballon est affiché alors qu'il n'y en a pas en jeu, et les ballons hauts.

**Poids** (hors Git) : `donnees/modeles/apparence/apparence.pt`. Sans ce fichier, `run.py`
prévient et garde les pistes de ByteTrack telles quelles.

## 24/12 — SCRUM-203 : un modèle qui marche sur d'autres vidéos

Demande : le modèle doit servir sur n'importe quelle vidéo de foot à caméra fixe, pas seulement
sur SoccerTrack v2. Le pipeline a donc été mesuré sur deux caméras jamais vues, puis corrigé là où
il ne tenait pas. Formats et licences : `eval/README.md`. Machine : srv-gei-gpu1 (2 RTX A4500).

**Change une décision du 19/11** : la calibration de nos propres vidéos était remise à plus tard
(« ne le code pas »). Sans elle, aucune vidéo hors dataset ne passe. À valider avec l'équipe.

### Données de contrôle

- **TeamTrack** (licence MIT) : 2 matchs, vue très large et comprimée. Contrairement à ce qui
  était noté, le ballon **est** annoté (piste 22, sur chaque image). 30 clips servent à
  l'entraînement et 2 à la validation. 11 autres ont servi à trouver et corriger les défauts : ils
  ne sont donc pas aveugles. 6 derniers n'ont été téléchargés qu'à la fin (« test aveugle »), mais
  viennent des 2 mêmes matchs.
- **Alfheim** (recherche non commerciale) : stade professionnel, de nuit, **ballon orange**. Jamais
  d'entraînement. Il a révélé des défauts des points 7 et 8 : ce n'est donc plus tout à fait un
  test aveugle.

### Ce qui a été ajouté

1. **Calibration sans clic** (`terrain/lignes.py`, `terrain/camera.py`) : modèle de caméra à 11
   paramètres (cylindre ou perspective, distorsion) posé sur les lignes blanches et les pieds des
   joueurs. Une à deux minutes, une fois par caméra. Juste sur 9 vues sur 11. Les deux échecs
   (132831, lignes effacées ; 117092, de nuit avec deux objectifs collés) sont **refusés** :
   `run.py` demande alors des points cliqués.

   Défaut trouvé en fin de nuit : les clips TeamTrack ont tous la même caméra, et la recherche en
   donnait des différentes. 5 clips sur 11 étaient justes, et 0570_0600 montrait surtout le ciel.
   Cause : la recherche préférait les caméras où les joueurs couvrent tout le terrain, ce qui
   écarte la bonne quand le jeu est d'un seul côté. Règle supprimée : 27 recherches sur 28 justes
   sur 7 clips (0 sur 24 avant, sur les deux plus mauvais), et rien de changé sur SoccerTrack v2
   et Alfheim. En plus, un contrôle indépendant des lignes : la **taille des joueurs** vue par la
   caméra doit être entre 1,4 et 2,3 m. Elle vaut 1,72 à 1,78 m sur TeamTrack, 1,85 m sur Alfheim
   et 1,60 à 2,03 m sur SoccerTrack v2. La caméra fausse de 0570_0600 leur donnait 2,66 m.

   Ce contrôle sert aussi à **choisir** la caméra. Sur un clip du test aveugle (1470_1500), une
   caméra fausse (joueurs de 1,0 m) suivait un peu mieux les lignes que la bonne (accord 0,57
   contre 0,555) : le clip était refusé. Il passe maintenant.
2. **Caméra des 4 matchs SoccerTrack v2** ajustée sur les points du dataset, plus juste que la
   calibration fournie (erreur de position au 90e centile : 6,9 -> 2,4 m sur C1, 3,8 -> 2,4 sur C2).
3. **Réglages adaptés à la vidéo** : taille des joueurs en pixels et images par seconde.
4. **Ballon cherché aussi en l'air**, jusqu'à 15 m au-dessus du terrain. Avant, un ballon haut se
   projetait hors du terrain et était jeté. Sa position au sol est corrigée en ligne droite.
5. **Deux détecteurs de ballon, un seul avis** (`fusionner_candidats`) : l'ancien, spécialiste de
   SoccerTrack v2, et un second (`universel.pt`) entraîné en plus sur 9 044 tuiles TeamTrack et
   20 785 copies avec un ballon orange, jaune, rose... (`varier_ballon.py`). La confiance est la
   moyenne des deux : une chaussure ou un drapeau trompe rarement les deux.
6. **Trajectoire du ballon globale** : meilleur score sur tout l'extrait, « pas de ballon » compris.
   Un ballon posé n'est gardé que s'il repart.
7. **Décor et ballons de réserve retirés** (`retirer_decor`). Un candidat qui ne bouge pas est jugé
   selon l'endroit, donné par la calibration :
   - à plus de 5 m des lignes, un ballon en jeu est forcément en l'air : 2 s sur place suffisent
     pour le retirer (parabole sur un camion derrière le stade d'Alfheim, tache sur un mur) ;
   - au bord, un vrai ballon attend la remise en jeu : retiré seulement s'il est revu sur la moitié
     des 20 s autour (ballon de réserve au pied du poteau). Une première version à 2 s retirait un
     vrai ballon qui attend 6 s (clip 1500_1530 : 79 -> 100 % juste) ;
   - sur le terrain, seulement les candidats à moins de 0,05 de confiance : un bout du rond central
     était pris pour le ballon quand le vrai était caché.

   Sur 8 clips externes, les ballons faux passent de 16 à 8,5 % des images, et les justes de 58,9 à
   58,4 %. Rien ne change sur C1 et C2.

   Enfin, un ballon **lent et hors des lignes** est un peu défavorisé (`defavoriser_dehors`) : un
   ballon en l'air va vite, un ballon d'échauffement posé derrière la touche non. C2 passe de 71 à
   73 sur 77, C1 reste à 76 sur 83, et sur 14 clips externes les faux ballons baissent d'environ un
   point sans perdre de ballon juste. Deux fois plus fort, C2 monte à 74, mais 1500_1530 tombe de 100 à 81 %
   (vrai ballon qui attend la remise en jeu) : non retenu.
8. **Rôles**, des règles de bon sens :
   - une équipe en noir n'est plus prise pour des arbitres (Alfheim : 10 « arbitres » et 3 joueurs
     avant) ;
   - une équipe de plus de 11 perd d'abord la personne la plus loin du maillot : l'arbitre sort,
     plus le joueur que le détecteur voit mal ;
   - un joueur pris un moment pour un arbitre est rendu à son équipe s'il lui manque quelqu'un ;
   - il n'y a qu'un arbitre au milieu du jeu : d'abord celui dont l'équipe la plus ressemblante est
     complète, puis celui qu'on voit le plus longtemps. Les autres sont des joueurs, sauf si le
     détecteur est sûr à 90 % du contraire (juge de touche entré sur le terrain) ;
   - si l'arbitre a pris la place d'un joueur, les deux échangent leur rôle : l'arbitre est celui
     dont le maillot est le plus loin de l'équipe ;
   - une piste ne change pas de rôle ni d'équipe si sa boîte n'a touché personne et n'a pas eu de
     trou. Avant, un joueur seul devenait arbitre en cours de route (clip 0300_0330).

   Et quelqu'un sur la ligne de but n'est plus un gardien. Identités inchangées sur les 4 matchs
   SoccerTrack v2.

   **Pas encore solide.** L'arbitre central était juste sur les 11 clips TeamTrack regardés, avec
   les détections de la nuit. Détections refaites avec une vue à peine différente (hauteur
   arrondie) : il est de nouveau échangé avec un joueur sur 0300_0330, et l'erreur existe aussi
   sur 0810_0840 (test aveugle). La précision des joueurs y tombe à 0,95 environ.
9. **Vue redressée** (`camera.redresser_camera`) : TeamTrack est une image « à plat » de 150
   degrés. Au bord, un joueur y paraît jusqu'à 4 fois plus large qu'au centre et le ballon devient
   un trait : le détecteur ne les voyait pas. Chaque image est remise en cylindre d'après la
   calibration, tout le pipeline tourne dessus, et les boîtes reviennent dans les pixels de la
   vidéo à la fin. À échelle égale au centre, l'image passe de 6 500 à 2 263 px de large ; elle est
   ensuite agrandie en cubique pour que les joueurs fassent 64 px. Il reste 3 fois moins de tuiles
   à analyser pour le ballon. Automatique, au-delà de 1,5 fois d'étirement ; sans effet sur
   SoccerTrack v2 et Alfheim (panoramiques).
10. **Fichiers gardés sans mélange** : la calibration est rangée par nom et taille de vidéo (deux
   vidéos appelées `match.mp4` ne partagent plus la même caméra), et les détections par caméra
   (une nouvelle calibration les refait).

### Résultats

**SoccerTrack v2** (C1 et C2, 4 min chacun, en pixels ; ballon : vérité auditée au pixel).

| Mesure | C1 23/12 | C1 24/12 | C2 23/12 | C2 24/12 |
|---|---|---|---|---|
| Rappel joueurs | 0,950 | 0,952 | 0,931 | 0,947 |
| Précision joueurs | 0,998 | 0,998 | 0,982 | 0,987 |
| IDF1 | 0,893 | 0,889 | 0,864 | 0,903 |
| Changements d'identifiant par minute | 32,6 | 35,4 | 28,4 | 23,8 |
| Accord des équipes | 0,989 | 0,989 | 0,999 | 1,000 |
| Erreur de position, médiane (m) | 1,29 | 1,12 | 1,38 | 1,36 |
| Erreur de position, 90e centile (m) | 6,90 | 2,38 | 3,83 | 2,37 |
| Vitesses de plus de 10 m/s (%) | 0,5 | 0,6 | 7,2 | 1,4 |
| Ballon juste | 77/83 | 76/83 | 73/77 | 73/77 |

Sur ces deux matchs, le ballon ne progresse donc pas : une image de moins sur C1. Le gain est
ailleurs.

**Autres caméras.** « Avant » : pipeline du début de nuit. IoU à 0,3 pour les joueurs ; ballon à
20 px près sur TeamTrack.

| Clip | Rappel | IDF1 | Ballon juste (%) | Ballon faux (%) |
|---|---|---|---|---|
| TeamTrack 0000_0030 | 0,970 -> 0,986 | 0,983 -> 0,992 | 44 -> 81 | 40 -> 10 |
| TeamTrack 1500_1530 | 0,869 -> 0,995 | 0,929 -> 0,997 | 57 -> 100 | 25 -> 0 |
| TeamTrack 1680_1710 | 0,905 -> 0,988 | 0,949 -> 0,992 | 70 -> 89 | 22 -> 4 |
| TeamTrack 1830_1860 | 0,881 -> 0,945 | 0,936 -> 0,971 | 82 -> 92 | 15 -> 8 |
| Alfheim A_1 | — | — | 27 -> 49 | 61 -> 31 |
| Alfheim A_2 | — | — | 8 -> 0 | 62 -> 27 |
| Alfheim A_3 | — | — | 19 -> 32 | 63 -> 25 |

Sur les 7 autres clips TeamTrack regardés, le ballon est juste sur 38 à 88 % des images. Les plus
mauvais : 0570_0600 (38 %), 1170_1200 (55 %, deux vrais ballons visibles) et 1410_1440 (61 %).

**Test aveugle** (clips jamais vus) :

| Clip | Rappel | Précision | IDF1 | Ballon juste (%) | Ballon faux (%) |
|---|---|---|---|---|---|
| 0810_0840 | 0,952 | 0,956 | 0,952 | 98 | 2 |
| 0990_1020 | 0,978 | 1,000 | 0,956 | 86 | 13 |
| 1230_1260 | 0,980 | 1,000 | 0,947 | 99 | 1 |

La caméra est trouvée seule sur 5 des 6 clips du premier coup, et sur le 6e après la correction du
point 1.

**Mesures à refaire.** gpu1 a cessé de répondre à notre clé le 24/12 à 9 h 43. Restent à lire ou à
relancer : les 3 derniers clips aveugles, les clips externes avec les règles de ballon des 3 zones
et des ballons de réserve (mesurées à part, pas encore dans le tableau d'Alfheim), et C1/C2 de bout
en bout. Le ballon de C2 vient d'un essai à part, avant l'intégration de la règle dans `run.py`.

### Changements d'identifiant : ce que compte la mesure

Toujours loin des 5 par minute. Regardés un par un sur C1 (147) : 66 sont des sauts de moins de
3 s vers un voisin, avec ou sans retour. Sur les cas vus à l'image, un joueur passe **entièrement
devant** un autre : une seule boîte couvre les deux, et l'identité est de nouveau bonne après.
Les identités fausses plus de 3 s sont plus rares : 30 sur C1 (7,5 /min), 19 sur C2 (4,8 /min).

Essayé pour les corriger : couleur du maillot image par image (tous les sauts, puis seulement les
courts après un croisement), pénalité de changement d'équipe plus faible. Autant de changements
ajoutés que retirés : non gardé.

### Essayé, non retenu

- **Joueurs réentraînés** sur 7 tailles de tuiles et 2 datasets : rappel de C2 de 0,943 à 0,850, et
  rien de gagné sur TeamTrack une fois les rôles corrigés. Moyenne avec les anciens poids :
  intermédiaire. Les anciens poids restent.
- **Second détecteur de ballon seul** : 74/83 et 68/77 sur C1 et C2, moins bon que l'ancien.
- **Affiner le ballon sur ses propres erreurs** (drapeaux, poteaux de corner ; v6, v7) : moins bon
  sur C1 et C2.
- **Agrandir les tuiles du ballon en cubique** plutôt qu'en linéaire : rien de mieux sur C1, C2 et
  Alfheim (ballon en tête sur 89, 88 et 20 % des images, contre 89, 91 et 23 %).
- **Préférer le ballon posé sur le terrain** à celui qui est dehors (deux vrais ballons visibles sur
  1170_1200) : C2 passe de 71 à 73 sur 77, mais les ballons en l'air se perdent ailleurs (juste
  de 66 à 63 % en moyenne sur 13 clips externes).
- **Moyenne des poids** des deux détecteurs de ballon : le modèle s'effondre.
- **Reconnaître l'arbitre à la couleur mesurée de son maillot** : écart à l'équipe de 1,0 à 1,5 pour
  lui sur TeamTrack (gris, comme un maillot blanc à l'ombre), jusqu'à 2,1 pour des joueurs. Pas
  séparable.
- **Écarter l'arbitre par son apparence moyenne** : 1,50 pour l'arbitre d'Alfheim, jusqu'à 1,70
  pour une personne présente tout le match sur C2. Pas séparable.

### Limites connues

- L'arbitre central peut encore être échangé avec un joueur (point 8). Piste : l'effectif. Sur
  0300_0330, l'équipe où il est compté a 12 joueurs, et celle du joueur écarté 9.
- 2 vues sur 11 demandent des points cliqués (132831, 117092).
- Alfheim : l'arbitre en jaune est compté dans une équipe, et l'arbitre de but passe pour le
  gardien quand celui-ci est sorti loin. Le ballon n'y est juste que sur un tiers à la moitié des
  images, et jamais sur A_2.
- Ballon hors SoccerTrack v2 : voir le tableau. Il reste faux ou absent surtout quand il est caché,
  tenu à la main ou jeu arrêté.
- Vidéo en 1920 px : les joueurs passent, mais le ballon ne fait plus que 3 à 5 pixels.
- Il manque un 5e match SoccerTrack v2 jamais regardé pour confirmer les chiffres de C1 et C2.

### Coût

Entraînements : 2 h 15 de GPU au total, dont 39 min et 196 Wh pour le détecteur retenu.
Sans détections en cache, sur un GPU partagé avec d'autres calculs et avec le code du milieu de la
nuit : C1 en 68 min et 338 Wh, C2 en 92 min et 452 Wh, 3,5 Go de RAM. Avec le cache : 2 à 3 min,
2,8 Go. À refaire 3 fois sur un GPU libre, pour la médiane.

## 24/12, suite — SCRUM-203 : statistiques de match et actions

But : passer des positions à ce que lit un entraîneur. Deux modules (`actions`, `statistiques`), un
programme (`analyser.py`, appelé aussi à la fin de `run.py`), une mesure (`eval/evaluer_actions.py`).
Aucun modèle entraîné : des règles sur les boîtes déjà calculées, 2 s pour 4 minutes de jeu.

### Méthode

- **Qui a le ballon** : distance du ballon à la boîte de chaque joueur, en tailles de joueur et en
  pixels (un ballon en l'air se projette loin de sa vraie place au sol), puis choix de coût total le
  plus bas sur tout l'extrait (Viterbi). Changer de porteur coûte 8, ou 2 quand le ballon change
  brusquement de vitesse.
- **Ballon peu sûr ignoré** : les fausses possessions ont une confiance de moins de 0,2, les vraies
  de 0,4 à 0,9. Le seuil est la moitié du 90e centile de la vidéo, pour rester valable ailleurs.
- **Vitesse du ballon** : si deux possessions demandent plus de 35 m/s au ballon, la plus courte est
  retirée. Un ballon en l'air passe à l'image devant un joueur bien plus loin sur le terrain.
- **Passe** : d'une possession à la suivante, sur 4 m au moins (plus court : ballon disputé). Ces
  deux seuils viennent des 1 066 passes annotées des deux mi-temps, pas de C1 et C2 : 99 % vont à
  moins de 34 m/s de moyenne, 3 à 4 % font moins de 4 m.
- **Tir** : ballon à plus de 12 m/s, à moins de 25 m, dont la trajectoire coupe la ligne de but à
  moins de 9 m des poteaux. Large exprès : un ballon en l'air se projette de travers au sol, le tir
  de C1 semble passer à 6 m du poteau.
- **Valeur d'une passe** : adversaires éliminés (entre le ballon et leur but avant, plus après),
  progression (un quart du chemin vers le but), distance de l'adversaire le plus proche du passeur.
- **Bloc** : largeur, profondeur et hauteur de la défense (4 joueurs les plus reculés), avec et sans
  le ballon, sans le gardien.
- **Distances et vitesses** : moyenne glissante sur 1 s.

### Résultats

Vérité : actions annotées (`bas/`, à 1 s près) et positions GSR. Quatre minutes par extrait.

| Mesure | C1 | C2 |
|---|---:|---:|
| Passes trouvées, précision / rappel | 0,78 / 0,77 | 0,84 / 0,68 |
| F1 | 0,77 | 0,75 |
| Bonne équipe, parmi les justes | 0,83 | 0,90 |
| Bon joueur | 0,75 | 0,81 |
| Bon résultat (réussie ou non) | 0,72 | 0,88 |
| Équipe en possession, images justes | 0,95 | 0,93 |
| Possession de l'équipe de gauche, trouvée / vraie | 46 / 49 % | 89 / 90 % |
| Récupérations, précision / rappel | 0,44 / 0,56 | 0,60 / 0,50 |
| Largeur / profondeur du bloc, écart moyen | 3,3 / 1,3 m | 1,3 / 1,6 m |
| Hauteur de la défense, écart moyen | 2,3 m | 1,7 m |
| Distance par joueur, écart médian / maximal | 1,7 / 9,0 % | 1,8 / 5,9 % |
| Vitesse de pointe, écart médian | 0,17 m/s | 0,19 m/s |
| Distance totale couverte par le suivi | 94 % | 94 % |

### Lecture

- **À utiliser** : possession, distances, vitesses, forme du bloc. **À lire avec prudence** : passes
  par joueur (une sur cinq est fausse, un passeur sur quatre ou cinq est mal nommé).
  **Indicatif** : récupérations, une sur deux est juste. **Non validé** : tirs, les deux vrais
  sont trouvés sans faux, mais l'écart accepté a été choisi sur eux.
- La vitesse maximale du ballon et la longueur minimale font passer la précision des passes de 0,62
  à 0,78 (C1) et de 0,77 à 0,84 (C2).
- Le joueur le plus proche du ballon, sans Viterbi, donne la bonne équipe à 79 / 87 % seulement.
- Fausses passes : arrêts de jeu, ballon qui survole un joueur, contacts brefs. Passes manquées :
  touches et têtes, ballon en l'air.
- **Défaut trouvé en regardant le rapport, pas dans les mesures** : des pointes à 80 et 159 km/h.
  Le lissage se réduisait au bord de chaque morceau et une identité pouvait sauter d'un joueur à
  l'autre. Les trajets sont maintenant coupés au-dessus de 12 m/s et les bords ignorés : 30 km/h au
  plus, et l'écart sur C2 passe de 0,55 à 0,19 m/s. La vitesse maximale est ajoutée aux mesures.

### Essayé, non retenu

- **Nom du dispositif** (4-4-2, 4-3-3...) par comparaison à 11 schémas, sur les positions vraies des
  deux mi-temps : 3 à 6 fenêtres de 5 minutes sur 8 donnent le même nom. Trop instable pour être
  affiché. Les positions moyennes et la forme du bloc le remplacent.
- **Arrêts de jeu par la vitesse moyenne des joueurs** (moins de 1,2 m/s sur 6 s) : 48 et 9 % des
  arrêts trouvés, aucun gain sur les passes.
- **Récupération confirmée** seulement si l'équipe garde le ballon : retire autant de vraies
  récupérations que de fausses.

### Limites

- Réglé et mesuré sur les mêmes deux extraits : les chiffres sont un peu optimistes. À refaire sur
  d'autres matchs. Autour des réglages choisis, le F1 moyen bouge de 0,03 au plus.
- Une seule mi-temps par extrait (sens d'attaque fixe). Le programme ne sait pas quelle équipe reçoit.
- Pas de statistiques sur Alfheim : sa licence interdit les profils de joueurs et de clubs.

### Ballon : ne rien montrer plutôt qu'un faux

L'étude des possessions a montré que la confiance moyenne du ballon sépare bien le vrai du faux. Le
ballon n'est donc plus montré quand sa confiance, moyennée sur 7 images, passe sous 20 % de celle des
images bien vues (`ballon.incertain`). Un pont entre deux détections sûres reste : les passes et les
tirs prédits sont gardés. Une baisse d'une demi-seconde au plus aussi, contre le clignotement.

| Ballon | C1 avant | C1 après | C2 avant | C2 après |
|---|---:|---:|---:|---:|
| Juste, vérité au pixel | 76 / 83 | 76 / 83 | 74 / 77 | 74 / 77 |
| Faux | 7 | 4 | 3 | 3 |
| Images où il est montré | 89 % | 72 % | 96 % | 88 % |

La vérité au pixel ne contient que des images où l'œil a trouvé le ballon : elle ne dit pas ce que
valent les images cachées. Regardées à l'œil, 41 sur 48 tirées au hasard étaient fausses : chaussure,
point de penalty, pied du gardien, ballon de réserve. À 30 %, une sur deux environ serait vraie sur
C2 : seuil refusé. Passes et possession ne changent pas (F1 0,77 et 0,75).

Mesuré sur les résultats du matin, dont le ballon a été filtré après coup : à refaire avec le
pipeline complet, comme les autres mesures finales, et sur les autres caméras.

### Pour les analystes

- `analyser.py --rapport` : page web (possession, réseau de passes, fil du match, fiche par joueur) ;
  `--csv` : tables joueurs et actions pour tableur.
- `eval/rendu_video.py --analyse` : porteur du ballon entouré, passes en flèches, possession cumulée
  et fil des actions à côté du terrain.

### Remises en jeu : touches, corners, 6 mètres

Près des lignes, le ballon est projeté à 1 m près : on ne sait pas s'il est sorti. La place du passeur
le dit mieux. Sur les deux mi-temps annotées, 67 % des touches partent à moins de 50 cm de la ligne,
contre 0,8 % des passes. Trois règles, sans modèle (`actions.remise_en_jeu`) :

- **touche** : passeur debout plus de 70 cm derrière la ligne pendant la seconde d'avant ;
- **corner** : passeur à moins de 3 m du coin adverse, 5 s après le dernier porteur ;
- **6 mètres** : passeur dans sa surface de but, 5 s après le dernier porteur, un adversaire au plus
  dans la surface.

La sortie du ballon est déduite de la remise. Si le dernier joueur était à 8 m ou plus du lieu de la
touche, c'était une passe ratée (24 fois sur 28 dans les annotations), sinon une conduite.

| Mesure | C1 avant | C1 après | C2 avant | C2 après |
|---|---:|---:|---:|---:|
| Sorties justes / trouvées / vraies | 2 / 2 / 6 | 4 / 4 / 6 | 1 / 3 / 4 | 2 / 4 / 4 |
| Touches justes / trouvées / vraies | - | 3 / 3 / 3 | - | 1 / 1 / 4 |
| 6 mètres justes / trouvés / vrais | - | 1 / 1 / 1 | - | - |
| Passes, F1 | 0,78 | 0,77 | 0,75 | 0,76 |
| Bon résultat de la passe | 0,71 | 0,74 | 0,88 | 0,88 |
| Bon joueur | 0,78 | 0,81 | 0,81 | 0,81 |

- Les trois touches manquées de C2 n'ont pas de ballon vu : il est dans les mains du joueur.
- Le seul corner de C1 est manqué, pour la même raison. La règle n'est vérifiée que sur les positions
  vraies : 2 corners reconnus, aucun faux.
- 6 mètres, sur les positions vraies : 10 reconnus, 4 confondus avec un gardien qui garde le ballon,
  4 non annotés comme sorties (tirs à côté, 35 s plus tôt). À lire avec prudence.
- **Coups francs, non retenus** : dans les annotations, un joueur arrêté 5 s sans adversaire à moins de
  9 m est le plus souvent un défenseur qui construit. La place des joueurs ne suffit pas.

### Buts : déduits de l'engagement

Un but est toujours suivi d'un engagement, et l'engagement se voit sans le ballon : chaque équipe est
dans son camp et un joueur est à moins de 4,5 m du centre (`actions.engagements`). Sur les positions
vraies des deux mi-temps complètes (90 min), les deux buts sont suivis d'une telle image et rien
d'autre n'y ressemble, à part les deux coups d'envoi. Le but est daté par le dernier tir de l'équipe
qui n'engage pas. Avec le pipeline, sur C2 : but trouvé à 124,3 s, annoté à 124,2 s, bon tir.
C1 n'a pas de but et aucun n'est annoncé.

### Numéros de maillot

Le module d'apparence supposait les numéros illisibles en plan large. Ils se lisent sur 7 vignettes
sur 100 : de dos, côté caméra. `suivi/numeros.py` lit ces vignettes (réseau de 0,8 M de paramètres,
3 Mo) et cumule celles d'un même joueur.

- **Étiquettes** : le jeu de données ne donne pas le numéro des boîtes. Il est retrouvé en reliant les
  pistes en pixels aux positions en mètres, dont les numéros sont connus (écart de 1,4 à 2,4 m, contre
  7 à 20 m pour le deuxième choix). 5 matchs d'entraînement, 34 261 vignettes. C1 et C2 n'y sont pas.
- **Premier essai raté** : avec 22 maillots par match, le réseau reconnaît le joueur au lieu de lire
  (35 % de justes sur l'entraînement, 6 à 8 % ailleurs). Corrigé par des dossards dessinés de 1 à 99,
  et par un tri croisé : une vraie vignette ne sert que si un réseau entraîné sur d'autres matchs sait
  la lire. Les autres apprennent au réseau à répondre « je ne sais pas ».
- **Décision** : 8 vignettes nettes au moins, d'accord à la moitié. Sinon le numéro n'est pas donné.

| Sur 4 minutes, matchs jamais vus | C1 | C2 |
|---|---:|---:|
| Vignettes lues avec plus de 90 % de confiance | 4,1 % | 5,3 % |
| Justes parmi elles | 88 % | 91 % |
| Joueurs nommés / identités de joueur | 10 / 26 | 8 / 26 |
| Numéros faux | 0 | 0 |
| Part du temps de jeu avec un numéro | 43 % | 36 % |
| IDF1 sans / avec les numéros | 0,874 / 0,883 | 0,868 / 0,874 |

- Le numéro sert aussi à réunir les morceaux d'un même joueur (`identites.poids_numero`), d'où le
  gain d'IDF1 en rejouant le suivi du 23/12. **Pas confirmé avec le pipeline complet** : 0,889 ->
  0,891 sur C1, 0,903 -> 0,904 sur C2. Les numéros servent à nommer les joueurs, pas à mieux les
  suivre.
- Sur C2, un joueur est annoté 166. Ses 24 vignettes les plus nettes montrent un 27 : compté juste.
- **Erreurs de l'annotation** trouvées au passage : deux joueurs échangent leur piste sur C1 (77 et
  30) et deux paires sur 132877. Nos mesures les comptent comme nos erreurs.
- Limites : seuils choisis sur C1 et C2. Un joueur presque toujours de face n'aura pas de numéro. Pas
  de lecture sur Alfheim : sa licence interdit d'identifier les joueurs.

### Temps de calcul : recherche ciblée du ballon

La recherche du ballon prend l'essentiel du temps. **Fouille ciblée** (`ballon.fouille`) : image
entière une fois sur `pas`, et entre deux seulement autour des candidats de ces deux images et de
leur trajet. Mesuré sur les 4 minutes de C1 et de C2 :

| `pas` | Tuiles fouillées C1 / C2 | C1 : justes / faux / absents (83) | C2 (77) |
|---|---:|---:|---:|
| 1 (tout) | 100 % | 76 / 4 / 3 | 73 / 4 / 0 |
| **3** | 51 % / 49 % | 76 / 5 / 2 | 73 / 4 / 0 |
| 5 | 41 % / 39 % | 75 / 6 / 2 | 73 / 4 / 0 |

Joueurs et actions identiques, sauf une récupération de C2 avec 5. **3 est retenu.** Sur l'autre
caméra (TeamTrack), même code, tout fouiller ou 3 : 0,765 / 0,733 de justes sur 0000, 0,567 / 0,569
sur 1410, 0,716 / 0,713 sur 0300.

| 100 images de C1, gpu1 libre, médiane de 3 | Temps | Énergie |
|---|---:|---:|
| Avant | 33,4 s | 2,50 Wh |
| `pas: 3` | 17,0 s | 1,30 Wh |
| `pas: 5` | 14,2 s | 1,09 Wh |

- Soit environ 17 min pour 4 min de match au lieu de 33, et 3 h 10 par mi-temps au lieu de 6 h 20.
  Les 68 min notées plus haut dans la journée venaient d'une carte partagée.
- **Tuiles préparées sur la carte graphique** : aucun gain mesurable dans le pipeline complet
  (34,4 s contre 33,4 s). Retiré.

### Tenir la durée d'un match

Test : C1 répété bout à bout, étape des identités seule (`identites.identifier`), sur le PC (CPU).

| Durée | Détections | Avant | Après |
|---|---:|---:|---:|
| 4 min | 149 319 | 6 s | non refait |
| 12 min | 447 957 | 30 s, dont 13,5 s de regroupement | 19 s, dont 1 s |
| 24 min | 895 914 | échec | 57 s, 3,3 Go |

- Le regroupement recherchait la meilleure paire dans tout le tableau à chaque réunion : son temps
  montait avec le cube du nombre de morceaux. Il garde maintenant le meilleur partenaire de chaque
  groupe. Les comparaisons se font par blocs, pour la mémoire.
- Mêmes groupes qu'avant sur C1 (357 morceaux) et C2 (493 morceaux), avec et sans numéros.
- Répéter un extrait ne remplace pas un vrai match : une mi-temps complète reste à passer.

## 24/12, après-midi — SCRUM-203 : ne pas dépendre d'un seul match

### Arbitre et joueur échangés

Sur un match TeamTrack de 2020, l'arbitre central prenait parfois la place d'un joueur pendant tout
l'extrait. Deux causes, dans `identites.rappeler_joueurs` :

- l'arbitre était choisi parmi les candidats par le temps à l'image seul : un joueur mal vu mais
  présent partout l'emportait. Maintenant, on pèse aussi l'étrangeté (maillot loin des deux équipes,
  avis du détecteur), et le temps compte moins (sa racine) ;
- sa piste est souvent coupée : il compte comme présent dès la moitié du temps, au lieu de 80 %.

Corrige 0540, 0690, 0810 et 0660. Aucun changement sur les 4 matchs SoccerTrack v2 ni sur les autres
extraits. Reste 0300 : l'arbitre et un joueur y échangent leur piste.

### Extraits jamais vus

8 extraits de 30 s, absents de l'entraînement et des réglages (vérité TeamTrack). Le dernier réglage
de l'arbitre a été fait après avoir vu 0660 : sa ligne n'est donc plus neutre.

| Extrait | Rappel | Précision | IDF1 | Changements | Ballon juste / faux |
|---|---:|---:|---:|---:|---:|
| 2020, 0510 | 0,952 | 0,967 | 0,958 | 1 | 77 % / 8 % |
| 2020, 0660 (avant / après) | 0,953 / 0,999 | 0,956 / 0,998 | 0,955 / 0,999 | 0 | 100 % / 0 % |
| 2020, 0780 | 0,984 | 0,991 | 0,988 | 4 | 62 % / 18 % |
| 2020, 0840 | 0,983 | 1,000 | 0,991 | 0 | 99 % / 1 % |
| 2022, 0930 | 0,942 | 1,000 | 0,934 | 12 | 69 % / 5 % |
| 2022, 1050 | 0,991 | 1,000 | 0,995 | 0 | 95 % / 3 % |
| 2022, 1290 | 0,990 | 1,000 | 0,995 | 0 | 98 % / 2 % |
| 2022, 1560 | 0,979 | 0,999 | 0,959 | 4 | 89 % / 8 % |

Les joueurs tiennent sur ces extraits. Le ballon varie de 62 à 100 % : c'est le point faible.

### Ballon trop peu sûr : seuil gardé

Le masquage (`ballon.incertain`) cachait à tort un vrai ballon sur 1500. Seuils de 0 à 20 % comparés
sur 13 vidéos : 84,2 % de justes et 9,6 % de faux sans masquage, 83,5 / 7,8 à 15 %, 82,4 / 7,0 à
20 %. Chaque seuil échange un faux contre un vrai : pas de raison de changer.

### Pourquoi le ballon est raté sur TeamTrack

11 extraits, 8 250 images annotées. Le vrai ballon est parmi les candidats sur 91 % des images (84 %
au-dessus de 0,05 de confiance). Sur les 17,5 % d'images manquées, 12,4 viennent du détecteur et 5 de
la trajectoire. 32 de ces ballons regardés un par un : la plupart ne se voient pas non plus à l'œil
(dans les mains du gardien, derrière un joueur, très haut devant les arbres).

**Morceau de ligne pris pour le ballon** (0300, trois fois au même endroit du rond central) : la
règle du décor ne retirait sur le terrain que les candidats sous 0,05 de confiance. Seuil porté à
0,3 (`ballon.decor.conf_sol`), mesuré sur 21 vidéos de 5 matchs :

| Seuil | 0300 : justes / faux | C1 | Moyenne TeamTrack |
|---|---:|---:|---:|
| 0,05 | 71,2 % / 26,5 % | 91,6 % / 6,0 % | 82,9 % / 6,0 % |
| **0,3** | 69,5 % / 3,1 % | 91,6 % / 4,8 % | 82,9 % / 4,7 % |
| 0,6 | pareil | pareil | pareil |

### Identités de C1 : une partie de l'erreur vient de l'annotation

Morceaux de piste où un joueur porte l'identité d'un autre, pipeline complet du 24/12 :

| | Moins de 1 s | 1 à 3 s | Plus de 3 s | Part des images fausses venant des plus de 3 s |
|---|---:|---:|---:|---:|
| C1 | 128 | 21 | 27 | 85 % |
| C2 | 79 | 12 | 19 | 87 % |

Le plus long de C1 n'est pas à nous : pendant le corner (image 3830), l'annotation échange les
joueurs 5 et 8. Vignettes regardées : le « joueur 5 » porte le 77 avant, le 30 après ; notre piste
garde le bon. En remettant ces deux joueurs à leur place, l'IDF1 de C1 passe de 0,889 à **0,919**.
Le chiffre officiel reste 0,889 : la vérité du dataset n'est pas modifiée. Pas d'erreur de ce genre
trouvée sur C2. Ce qui reste à nous : les mêlées devant le but et les joueurs collés le long de la
touche éloignée (57 et 45 échangés pendant 28 s sur C1).

### Cinq matchs de plus : le ballon ne généralise pas encore

Clips de 4 min de SoccerTrack v2, pipeline complet, mêmes réglages que C1 et C2 :

| Match | Passes vraies / trouvées | F1 | Possession juste | Possession connue |
|---|---:|---:|---:|---:|
| 118575 | 52 / 23 | 0,427 | 0,943 | 43 % |
| 118576 | 47 / 45 | 0,739 | 0,902 | 87 % |
| 118577 | 33 / 22 | 0,291 | 0,939 | 35 % |
| 118578 | 53 / 26 | 0,456 | 0,934 | 62 % |
| 128058 | 51 / 57 | 0,741 | 0,881 | 87 % |

- **Ballon et actions : matchs jamais vus.** Quand la possession est connue, elle est juste à
  88-94 %. Mais sur trois matchs le ballon est perdu une grande partie du temps, et les passes avec.
  Sur 118575, le ballon n'est montré que sur 63 % des images ; sur 24 manques regardés, il se voit
  souvent au pied d'un joueur, sans aucun candidat. Le détecteur n'a appris que 2 des 10 matchs.
- **Joueurs : ces cinq matchs ont servi à entraîner leur détecteur.** Leur suivi (rappel 0,94 à
  0,97, IDF1 0,95 à 0,98) ne prouve rien. Les mesures valables restent C1, C2, 117093 et 132877.
- **Tirs** : non fiables hors de C1 et C2. Sur ces cinq matchs, 8 tirs annotés, 1 seul trouvé au bon
  moment, 2 inventés. Presque toujours, le ballon n'est pas vu à l'instant de la frappe. Essayé, sans
  suite : retrouver la vitesse du ballon en 3D depuis le pied du tireur. Avec une seule caméra, le
  mouvement dans l'axe de vue ne se mesure pas, les vitesses trouvées sont absurdes.

**Début des clips.** Un clip ne commence pas toujours au début de la mi-temps. Il est retrouvé en
comparant le ballon annoté au nôtre, image par image, sur chaque moitié du clip (les deux doivent
donner le même départ à quelques images près). Le score des passes n'est pas utilisé pour ce choix.
Départs : 6 000 (118575), 9 000 (118577 et 132877), 9 000 en 2e mi-temps (118576 et 118578), 5 954
(128058). Une première mesure de 128058 à 6 000 donnait 0,444 au lieu de 0,741.

**Matchs témoins** (117093 et 132877, tenus à l'écart de l'entraînement des joueurs et du ballon),
code du 24/12 après-midi :

| Match | Rappel joueurs | Précision | IDF1 | Changements /min | Passes F1 | Possession juste (connue) |
|---|---:|---:|---:|---:|---:|---:|
| 117093 | 0,963 | 0,996 | 0,943 | 42,4 | 0,720 (0,571 la veille) | 0,926 (74 %) |
| 132877 | 0,991 | 0,999 | 0,950 | 8,3 | 0,809 (0,803) | 0,966 (87 %) |

**Correction** : une première version de ce tableau donnait 0,956 et 0,954 de précision, 27,6 et 4,8
changements par minute. `evaluer_externe.py`, écrit pour TeamTrack où la piste 22 est le ballon,
retirait ici le 22e joueur et appariait à IoU 0,3. L'option `--soccertrack` compte les 22 joueurs à
IoU 0,5 ; elle redonne les chiffres officiels de C1 et C2 (0,889 et 0,916 d'IDF1).

**Étiquettes pour ces matchs** (`entrainement/etiquettes_guidees.py`) : apprendre des ballons que le
pipeline trouve déjà n'aide pas pour ceux qu'il rate. La position annotée, en mètres, dit où regarder ;
on y cherche le ballon de près avec un seuil très bas, et la trajectoire donne les boîtes. Quatre
défauts trouvés en regardant les tuiles, corrigés avant tout entraînement :

- des morceaux de ligne blanche et un joueur entier étiquetés ballon : les candidats allongés ou de
  plus de 40 px sont écartés ;
- les 32 tuiles « sans ballon » regardées contenaient toutes un vrai **ballon de réserve**, posé
  derrière la ligne : le détecteur aurait appris à ignorer des ballons. Un candidat net hors des
  lignes est maintenant étiqueté ballon, et les contre-exemples sont pris sur le terrain (point de
  penalty, ligne, chaussure). `etiquettes_resultat.py`, qui avait le même défaut et n'a servi à
  aucun entraînement, est retiré ;
- 12 tuiles sur 100 montraient un objet fixe (matériel derrière le but, objet rouge sur le banc) :
  le décor est retiré comme dans `run.py` ;
- têtes, genoux et maillots, toujours peu sûrs : tri mesuré sur les images de C1 et C2 vérifiées au
  pixel (étiquettes justes / fausses).

| Tri | C1 | C2 | Ballons gardés sur 118575 |
|---|---:|---:|---:|
| Aucun | 62 / 6 | 52 / 12 | 3 095 |
| Confiance d'au moins 0,25 à l'image | 60 / 0 | 51 / 4 | 1 734 |
| **Pareil, ou sur le trajet entre deux ballons sûrs (12 images, 15 px)** | 62 / 0 | 52 / 7 | 2 344 |

Résultat : 4 207 tuiles avec ballon et 1 743 sans, sur les cinq matchs.

### Ballon inventé pendant les arrêts de jeu

Sur 117093, le ballon sort à l'image 730 et le corner est tiré à 1613 : pendant 35 s, le résultat
montrait un « ballon » sur une chaussure, l'arbitre ou une ombre. Aucune mesure ne le comptait, car
toutes portent sur les images d'événements. `evaluer_actions.py` donne maintenant `ballon_invente` :
part des images d'arrêt (sortie ou but, jusqu'à la reprise, à 1 s près) où un ballon est montré sur
le terrain à plus de 10 m du lieu de la sortie et de celui de la reprise. C'est un maximum : un joueur
peut rapporter le vrai ballon. Sur 87 images regardées, presque toutes sont fausses.

Règle ajoutée (`masquer_arrets`) : un passage où la confiance reste basse pendant 1 s est retiré si le
passage sûr d'avant finit à moins de 3 m d'une ligne, ou si celui d'après y commence. Retirer partout
les passages peu sûrs, sans regarder le bord, faisait perdre des passes (F1 moyen 0,637 à 0,620).

| Match | Ballon inventé avant | après | Passes F1 avant | après |
|---|---:|---:|---:|---:|
| C1 | 23 % | 9 % | 0,774 | 0,796 |
| C2 | 35 % | 15 % | 0,775 | 0,759 |
| 117093 | 48 % | 0 % | 0,720 | 0,687 |
| 132877 | 15 % | 0 % | 0,809 | 0,809 |
| 118575 | 31 % | 31 % | 0,427 | 0,427 |
| 118576 | 49 % | 9 % | 0,739 | 0,764 |
| 118577 | 51 % | 51 % | 0,291 | 0,291 |
| 118578 | 77 % | 0 % | 0,456 | 0,468 |
| 128058 | 21 % | 4 % | 0,741 | 0,748 |
| Moyenne | 39 % | 13 % | 0,637 | 0,639 |

Coût, sur les images vérifiées au pixel : C1 passe de 76 justes et 4 faux à 75 et 2 (sur 83), C2 de
73 et 4 à 71 et 3 (sur 77). Le réglage a été choisi sur ces neuf matchs ; les valeurs voisines (0,45
au lieu de 0,5, 2 m au lieu de 3) donnent le même F1 à 0,003 près. 118575 et 118577 ne changent pas :
le ballon y est trop mal vu pour distinguer un passage sûr.

**Vérification sur l'autre caméra** (11 extraits TeamTrack, ballon annoté à chaque image) : un
extrait perdait 12 points de ballons justes, car le ballon attend la touche au bord, peu visible. Un
ballon peu sûr est donc gardé à moins de 5 m du lieu de la sortie ou de la reprise. C'est la version
retenue ; le tableau ci-dessus est celui de la première.

| Règle | Images de ballon inventé (9 matchs) | Passes F1 | C1, C2 au pixel (justes / faux) | TeamTrack juste / faux |
|---|---:|---:|---:|---:|
| Sans | 3 957 | 0,637 | 76 / 4, 73 / 4 | 77,5 % / 5,5 % |
| Première version | 1 109 | 0,639 | 75 / 2, 71 / 3 | 75,8 % / 4,1 % |
| **Gardé à moins de 5 m** | 1 426 | 0,636 | 76 / 2, 72 / 4 | 77,0 % / 4,1 % |

**Vidéo de moindre qualité** : première minute de 117093 réduite, calibration automatique. Joueurs
trouvés : 93 % en 4096 px, 90 % en 2048, 86 % en 2048 très compressé (IDF1 0,88, 0,85 et 0,72).
Ballon, comparé aux 462 images où la vidéo d'origine le voit bien : 99 %, 52 % et 34 %. En 1280 px,
les lignes ne sont plus reconnues et le programme demande des points. Il faut donc filmer en 4K.

### Second détecteur réentraîné sur cinq matchs de plus

`universel_v8.pt` : YOLO11s, 10 époques, 47 min sur une RTX A4500, 64 158 tuiles (celles d'avant,
les 5 950 des cinq matchs et des copies en couleur). Idée de départ : un seul détecteur pour toutes
les caméras. Comparé avec la règle des arrêts de jeu, sur des vidéos hors de son entraînement :

| Détecteurs | Passes F1 C1 / C2 / 117093 / 132877 | Moyenne | C1, C2 au pixel (justes / faux) | TeamTrack juste / faux |
|---|---:|---:|---:|---:|
| `best` + `universel` (avant) | 0,796 / 0,752 / 0,687 / 0,809 | 0,761 | 76 / 2, 72 / 4 | 77,0 % / 4,1 % |
| v8 seul | 0,769 / 0,752 / 0,696 / 0,842 | 0,765 | 75 / 6, 68 / 7 | 80,3 % / 11,6 % |
| **`best` + v8** | 0,796 / 0,766 / 0,703 / 0,815 | 0,770 | 76 / 3, 72 / 4 | 79,1 % / 3,0 % |

- **v8 seul n'est pas retenu.** Il trouve plus de ballons, mais en invente trois fois plus : drapeau
  rouge et jaune du juge de touche, chasuble jaune. Il a appris des ballons de toutes les couleurs.
- **Le duo est retenu** : au moins aussi bon sur les quatre matchs, meilleur sur l'autre caméra, même
  coût. Le gain est petit (1 point de F1), et il invente plus de ballons à l'arrêt (810 images contre
  525 sur les quatre matchs, surtout 117093).
- **Essayé, sans suite** : écarter les faux par la taille attendue du ballon à cet endroit du terrain.
  Les vrais ballons font 2,1 à 2,7 fois la taille calculée, les drapeaux 1,3 à 2,5 : aucun seuil ne
  les sépare.

**À savoir pour C1 et C2** : leurs 4 minutes sont hors de l'entraînement du ballon, mais d'autres
minutes des deux mêmes matchs y sont. Pour un match vraiment inconnu, lire 117093 et 132877.

### Tirs non vus, déduits de la remise en jeu

Le ballon est rarement vu à la frappe : 4 tirs trouvés sur les 13 des neuf clips. Mais ce qui suit
un tir se voit bien. Sur les 20 mi-temps annotées (229 tirs) :

| Remise en jeu, dernière action de l'attaque à moins de | 25 m du but | 30 m | 40 m |
|---|---:|---:|---:|
| Six mètres qui suit un tir | 77 % (57 sur 74) | 73 % (67 sur 92) | 62 % |
| Corner qui suit un tir | 69 % (27 sur 39) | 67 % (28 sur 42) | 46 % |

`tirs_deduits` ajoute donc un tir à la dernière action de l'attaque avant un six mètres ou un corner,
à moins de 30 m du but. Dans le résultat, il porte `inferred: true`. Au mieux, la règle couvre 95 des
229 tirs : les tirs arrêtés ou contrés restent à voir directement.

**Six mètres ratés** : la règle voulait les adversaires hors de la surface, au centimètre. Ils
attendent juste derrière la ligne, à 15,8 m au lieu de 16,5 avec l'erreur de position. La marge de
2 m déjà utilisée pour le passeur s'applique maintenant à eux.

Résultat sur les neuf clips : 8 tirs trouvés sur 13 (à 2 s près), 6 faux. Sur 117093, 3 sur 3 au lieu
de 0. Deux des faux viennent d'une passe forte vers le but ; aucune règle ajoutée pour deux cas.

### Détection répartie entre plusieurs processus

Un seul programme n'occupe la carte qu'à 60 %. Une image se détecte sans les autres : `run.py
--processus N` découpe la vidéo, détecte en parallèle sur toutes les cartes, puis fait le suivi en une
fois sur l'ensemble. Les identités restent donc continues. `tester.py` choisit 4 processus par carte.

- Vérifié sur 600 images de 132877, avec 1 et 6 processus : 599 images strictement identiques, mêmes
  identités, aucun ballon déplacé de plus de 5 px. L'image restante est à la limite de deux morceaux.
- Énergie sur cet extrait : 6,5 Wh au lieu de 8,4, car la carte attend moins.
- C1 entier (4 min), 10 processus sur deux RTX A4500 : 7 min 46 s et 55 Wh, une seule mesure.
  La RAM notée dans l'essai est celle du programme principal seul, pas la somme des processus.

### Une mi-temps entière, sur des matchs jamais appris

Première mi-temps complète (45 min) de deux matchs tenus à l'écart de tout entraînement et de tout
réglage, analysée en une fois avec 10 processus sur deux RTX A4500.

| Mesure (45 min) | 117093 | 132877 |
|---|---:|---:|
| Passes : F1 | 0,713 | 0,773 |
| Passes : trouvées, vraies | 526, 624 | 601, 651 |
| Possession juste (part du temps connue) | 0,950 (0,80) | 0,966 (0,90) |
| Tirs : justes à 5 s, annoncés, vrais | 11, 17, 17 | 6, 11, 13 |
| Buts : trouvés, vrais | 2, 2 | 2, 2 |
| Identités données, pour des joueurs réels | 47 pour 23 | 40 pour 22 |
| IDF1 en mètres sur 45 min | 0,823 | 0,865 |
| Ballon inventé pendant les arrêts | 0,144 | 0,133 |
| Temps, énergie | 107 min, 882 Wh | 106 min, 781 Wh |

- Un des buts de 132877 est daté 20 s trop tard ; les trois autres à une demi-seconde près.

- L'annotation en pixels ne couvre que 4 minutes. Les identités sur 45 minutes sont donc comparées
  aux positions annotées en mètres (GSR), une image sur 5, à moins de 5 m. Mesure hors protocole,
  à lire comme un ordre de grandeur.
- 117093, 4 minutes annotées prises dans l'analyse de 45 minutes : rappel 0,952, précision 0,996,
  IDF1 0,840 (0,943 quand ces 4 minutes sont analysées seules). La durée coûte donc un peu en
  identités, rien en détection.
- « Ballon inventé » est trop sévère : sur les images, c'est souvent un vrai ballon (ballon de réserve
  posé dans le but de C2, ballons derrière la touche) ou les chaussures blanches du gardien (117093).

### Tirs arrêtés par le gardien

Même idée que pour le six mètres : si la défense garde le ballon au moins 6 s dans sa surface juste
après une action de l'attaque à moins de 30 m du but, on déduit un tir (`tir_garde_s`). Sur 20
mi-temps annotées, c'est vrai dans 73 % des cas. Réglé sur les annotations seules, jugé ensuite sur
les deux matchs ci-dessus :

| Tirs justes à 5 s / annoncés / vrais | Sans la règle | Avec |
|---|---:|---:|
| 117093 | 9 / 15 / 17 | 11 / 17 / 17 |
| 132877 | 3 / 7 / 13 | 6 / 11 / 13 |

Gardée. Sur C1, elle ajoute un faux tir, et le F1 des passes passe de 0,804 à 0,796. Le rapport et le
bilan disent toujours combien de tirs sont déduits.

### Essayé, pas gardé

Retirer un ballon vu au même endroit pendant une demi-minute, même très sûr (ballon de réserve dans
le but de C2) : passes de C2 de 0,766 à 0,789, mais de 0,708 à 0,696 sur 117093, et rien sur les 13
autres vidéos. Trop peu pour une règle de plus.

### Une étape 100 fois trop lente

L'analyse de 45 minutes passait 15 minutes à chercher les gardiens : une somme sur toutes les
détections du match était refaite à chaque image. Calculée une fois : 0,1 s au lieu de 21 s sur 16
minutes de match, mêmes gardiens. Toutes les étapes d'après-détection sont maintenant proportionnelles
à la durée (vérifié en répétant un extrait 8 fois).

### Moins d'erreurs sur le ballon : un second avis sur cinq images

Au départ, un corner de C1 (2:41) où le ballon n'est jamais montré. En regardant une planche des
ballons affichés avec peu de confiance, les faux sont presque tous des chaussures et des shorts
blancs, des gants, des têtes. Le détecteur ne voit qu'une image : il ne peut pas faire la différence.

`verificateur.py` regarde donc chaque candidat une seconde fois, dans une vignette de 64 px prise sur
cinq images (t-4 à t+4). Petit réseau de 1,7 M de paramètres, appris en 6 minutes sur 195 000
vignettes : 4 matchs de SoccerTrack v2 et 31 clips TeamTrack (un match et 5 clips de plus pour le
surveiller), aucun des 15 extraits de jugement. La
confiance finale mélange les deux avis (0,7 et 0,3 sur les cotes).

- Une première version, apprise surtout sur des pieds pris au hasard, montrait trois fois plus de faux
  ballons sur TeamTrack. Apprendre sur les **vraies erreurs du détecteur** a tout changé.
- Une deuxième version avait appris 9 clips TeamTrack réservés à la mesure (dont les 6 du test
  aveugle). Entraînement refait sans eux : mêmes résultats à l'erreur de mesure près. C'est ce modèle
  propre qui est gardé et mesuré ici. `verificateur_ballon.py` refuse désormais ces vidéos (liste
  `reserves` de `videos.yaml`).
- Dosages essayés sur la deuxième version : 0,7 / 0,3 avec et sans décalage de -0,5, et 0,6 / 0,5 avec.
  Le retenu (0,7 / 0,3 sans décalage) est le seul qui faisait monter les passes sur les 4 matchs.

| Extraits de 4 min, mêmes détections | Passes F1 | Ballon inventé aux arrêts | Pixel : juste, faux, absent |
|---|---:|---:|---:|
| 117093, avant -> après | 0,708 -> 0,722 | 0,211 -> 0 | |
| 128057 (C1) | 0,796 -> 0,826 | 0,102 -> 0,037 | 76, 3, 4 -> 77, 0, 6 (sur 83) |
| 132831 (C2) | 0,766 -> 0,750 | 0,232 -> **0,396** | 72, 4, 1 -> 73, 4, 0 (sur 77) |
| 132877 | 0,815 -> 0,833 | 0 -> 0 | |

**Test aveugle** : 6 clips TeamTrack jamais appris ni regardés, analyse complète avant et après :

| Clip | Ballon juste | Ballon faux |
|---|---:|---:|
| 0540_0570 | 0,727 -> 0,809 | 0,035 -> 0,065 |
| 0690_0720 | 0,756 -> 0,860 | 0,068 -> 0,081 |
| 0810_0840 | 0,988 -> 0,980 | 0,012 -> 0,020 |
| 0990_1020 | 0,851 -> 0,875 | 0,049 -> 0,012 |
| 1230_1260 | 0,981 -> 0,989 | 0,019 -> 0,011 |
| 1470_1500 | 0,959 -> 0,960 | 0,009 -> 0,009 |
| **Moyenne** | **0,877 -> 0,912** | 0,032 -> 0,033 |

Les 11 clips de réglage gagnent moins : juste 0,791 -> 0,800, faux 0,030 -> 0,040. En regardant les images :

- ballons justes perdus : dans les bras du gardien (0000, 126 images) et posé tout au bord de l'image, très
  étiré (1500, 92 images). Trop rares dans les vignettes : prochaine piste d'apprentissage ;
- faux restants : de courts sauts sur une chaussure quand le ballon est caché dans un duel. Sur 0780, 35
  des 94 images comptées fausses sont justes : c'est l'annotation qui est décalée ;
- contre l'intuition, les ballons rapides y gagnent (10 à 15 px par image : 0,865 -> 0,960 juste avec la
  deuxième version). Ce sont les ballons presque immobiles qui perdent.

**C2** montre plus de ballons pendant les arrêts. Les 12 plus longs passages, regardés un par un (396
images, deuxième version) : 9 montrent un vrai ballon (345 images), celui du match ramené au centre
après le but, ceux de l'échauffement, celui laissé dans le but ; 1 est faux (le bras d'un joueur, 18
images), 2 au pied d'un joueur (33 images) restent douteux. Au fond à gauche, le contour calibré passe
quelques pixels au-dessus de la vraie ligne : les ballons d'échauffement sont projetés 3 m à l'intérieur
du terrain, donc jamais pénalisés. La calibration automatique ne fait pas mieux ici (accord 0,29) : la
vidéo est un collage de deux caméras. Sur C1 elle marche, à 0,5 m de l'autre (médiane).

La pénalité des ballons lents hors des lignes passe de 1 à 2 (`dehors.malus`) : le second avis
reconnaît aussi bien les ballons des remplaçants qui s'échauffent derrière la touche.

Essayé, pas gardé (15 vidéos) : cacher plus vite un ballon peu sûr (`incertain` : part 0,3 ou trous de 5
images). Les faux de TeamTrack passent de 0,040 à 0,021 au mieux, mais on perd 3 points de ballon juste
et des passes. Relier en ligne droite les trous courts : ballon du gardien retrouvé (0000 : 0,58 ->
0,72), mais plus de faux ailleurs.

### Le ballon au point de corner

Sur les 7 corners annotés des 4 matchs, le ballon posé n'était montré que 13 % du temps dans les 6 s
avant la frappe. Il fait 3 à 5 px, gris sur une ligne blanche : ni le détecteur ni le second avis ne
le voient. Les joueurs, si : l'un d'eux reste au point de corner pendant qu'au moins 8 autres sont
dans la surface. `corners.py` place alors le ballon à cet endroit, de l'arrivée du tireur à la frappe
(son dernier retour au point de corner).

- 98 minutes de 4 matchs : 8 corners sur 8, aucun faux. Frappe trouvée à 1 à 4 s près pour 7 ; 16 s trop
  tôt pour le dernier, à cause d'un faux ballon.
- Une touche près du poteau (0 à 4 joueurs dans la surface) et une célébration ne déclenchent rien.
- Seuils choisis en regardant ces mêmes 8 corners : à confirmer sur d'autres matchs.
- Une image annotée à la main était fausse (C1, 3992) : le point était le fanion du juge de touche. Le
  ballon est au corner, position corrigée dans `verite_ballon/128057.json`.

### Le ballon dans les mains du gardien : pas résolu

Sur C1, juste après ce corner (2:43 à 2:58), le gardien tient le ballon et rien n'est montré. Deux essais,
pas gardés :

- réentraîner en insistant sur les ballons annotés que le réseau refuse : sur 12 055 ballons appris il n'en
  refuse que 15, des erreurs d'annotation. Il ne manque pas d'insistance mais d'exemples ;
- placer le ballon sur le gardien quand le ballon disparaît puis reparaît près de lui : sur 98 minutes, une
  dizaine de cas justes (23 s), presque autant de douteux, et le passage de C1 n'en fait pas partie.

Il faudra des vignettes de ballons tenus, prises dans des mi-temps entières des matchs d'entraînement.

### Résultat

Analyse complète de deux mi-temps de 45 min, jamais apprises et jamais réglées :

| Mesure (45 min) | 117093, avant -> après | 132877, avant -> après |
|---|---:|---:|
| Passes : F1 | 0,713 -> 0,713 | 0,773 -> 0,780 |
| Possession juste | 0,950 -> 0,951 | 0,966 -> 0,962 |
| Ballon inventé aux arrêts | 0,144 -> 0,089 | 0,133 -> 0,114 |
| Tirs : justes à 5 s, annoncés, vrais | 11, 17, 17 -> 10, 14, 17 | 6, 11, 13 -> 6, 12, 13 |
| Buts : trouvés, vrais | 2, 2 -> 2, 2 | 2, 2 -> 2, 2 |

C1 et C2, analyse complète :

| Mesure (4 min) | C1, avant -> après | C2, avant -> après |
|---|---:|---:|
| Ballon au pixel : juste, faux, absent | 76, 3, 4 -> 77, 0, 6 (sur 83) | 72, 4, 1 -> 73, 4, 0 (sur 77) |
| Passes : F1 | 0,796 -> 0,826 | 0,766 -> 0,750 |
| Possession juste | 0,953 -> 0,945 | 0,934 -> 0,929 |
| Ballon inventé aux arrêts | 0,102 -> 0,037 | 0,232 -> 0,396 |
| Tirs : justes, annoncés, vrais | 1, 2, 1 -> 1, 1, 1 | 1, 1, 1 -> 1, 1, 1 |
| Temps, énergie (10 processus, 2 cartes) | 466 s, 55 Wh -> 526 s, 64 Wh | 655 s, 79 Wh -> 706 s, 85 Wh |

- Joueurs inchangés : rappel 0,953 et 0,947, précision 0,998 et 0,986, IDF1 0,889 et 0,916.
- Le gain est net sur les faux ballons et sur les clips jamais vus, **presque nul sur les statistiques de
  45 minutes** : passes et possession bougent de moins d'un point.
- Ce qui recule : passes et ballon aux arrêts sur C2, possession de C1, un tir juste de moins sur 117093.
- Le 2e but de 117093 est maintenant daté 18 s trop tard, comme le 1er de 132877 (21 s).
- Temps et énergie : une seule exécution, serveur occupé par d'autres calculs. Ordre de grandeur.

### SportsMOT

[SportsMOT](https://github.com/MCG-NJU/SportsMOT) (Cui et al., ICCV 2023), licence CC BY-NC 4.0 : usage
non commercial. 45 vidéos de validation, images télé en 720p, caméra qui bouge. **Le ballon n'y est
pas annoté**, seulement les joueurs. Nos poids tels quels, ByteTrack, IoU ≥ 0,5 :

| Sport (15 vidéos chacun) | Détecteur | Rappel | Précision | IDF1 |
|---|---|---:|---:|---:|
| Football | le nôtre, 640 px | 0,859 | 0,839 | 0,536 |
| Football | YOLO11s COCO, 1280 px | 0,913 | 0,826 | 0,550 |
| Basket | le nôtre, 640 px | 0,007 | 0,108 | 0,007 |
| Basket | YOLO11s COCO, 1280 px | 0,905 | 0,342 | 0,229 |
| Volley | le nôtre, 960 px | 0,063 | 0,503 | 0,050 |
| Volley | YOLO11s COCO, 1280 px | 0,848 | 0,491 | 0,406 |

- Sur le foot télé, notre détecteur marche sans avoir jamais vu ce type d'image, un peu moins bien que
  le modèle généraliste. Sur les autres sports il ne trouve rien : il a appris les joueurs de foot vus
  de loin. Le 2e sport demandera son propre entraînement.
- La précision est comptée contre les seuls joueurs annotés : arbitres et public comptent faux.
- Pas de projection sur le terrain ni de statistiques : elles demandent une caméra fixe.
- Des poids appris sur SportsMOT ne pourraient pas servir dans un produit payant. Non fait.

### Regarder un résultat

- `eval/rendu_video.py --zoom` : vue agrandie qui suit le ballon. Sur l'image entière ramenée à
  1 920 px, un joueur fait 15 px de haut : impossible de juger une boîte à l'œil.
- La couleur des équipes (bleu, orange) est arbitraire : sur C1, le bleu entoure l'équipe en blanc.
  La vidéo montre donc la photo d'un joueur de chaque équipe. Essayé d'abord : calculer la couleur
  du maillot (médiane, moyenne, détections les plus colorées, k-means). Un maillot bleu et blanc
  sort gris : non retenu.

### Lecteur de numéros refait avec le script du dépôt

Les poids du matin venaient d'essais. `numeros_maillots.py entrainer` fait maintenant 6 fois plus de
pas. Choix fait sur 117093, tenu à l'écart ; C1 et C2 mesurés une fois :

| Poids | C1 : vignettes nettes, justes | C2 | Joueurs nommés C1 / C2 | Temps avec un numéro |
|---|---:|---:|---:|---:|
| Matin | 5,9 %, 83,9 % | 6,9 %, 83,3 % | 10 / 8 | 44 % / 35 % |
| **Script du dépôt** | 4,6 %, 93,5 % | 8,0 %, 82,6 % | 10 / 10 | 44 % / 45 % |

20 joueurs nommés, 19 confirmés par l'annotation. Le 20e est le joueur annoté 166, dont le maillot
montre 27.

### Une calibration refusée

117092 (match de nuit, collage de deux caméras avec bords noirs) : lignes mal reconnues (accord de
0,11), `run.py` s'arrête et demande des points. Voulu : pas de résultat plutôt qu'un résultat faux.

## 25/12 — SCRUM-203 : le ballon dans les mains du gardien

### Le réseau

Contre le corps du gardien, le détecteur ne propose aucun ballon. `mains.py` regarde le haut du corps des
personnes proches des buts sur cinq images et répond « il le tient ». Personne n'annote ce moment :

- 112 extraits de 5 matchs d'entraînement, choisis là où le ballon reste longtemps près d'un gardien, puis
  notés à l'œil : 2 300 vignettes de ballon tenu ;
- 36 clips TeamTrack, où le ballon annoté reste sur le torse d'un joueur. Rentrées en touche écartées ;
- aucune vidéo de mesure. La liste `reserves` de `videos.yaml` était incomplète : 4 clips ajoutés.

Peu de gardiens différents : maillots et pelouses changent de couleur, et la moitié des ballons sont
dessinés, à moitié à l'ombre ou à contre-jour. Un match gardé à part à chaque fois (5 matchs), aire sous la
courbe entre 0,83 et 0,98.

### Le réseau seul se trompe trop

Gants blancs, numéro blanc dans le dos, bras croisés. Sur deux mi-temps (90 min, 117093 et 132877), avec un
seuil de 0,5 et au moins une demi-seconde, seul un passage sur cinq tombe près du ballon annoté.

Deux remèdes essayés :

- **réapprendre avec les pièges** (13 000 vignettes de personnes sans ballon, 550 passages triés à l'œil) :
  moitié moins de passages, mais autant de faux en proportion. Pas gardé, comme les mélanges de réseaux ;
- **demander au détecteur** (gardé) : il doit avoir vu le ballon à moins de 2 tailles de ce gardien dans les
  4 s avant ou après, et pas ailleurs pendant ce temps. Un ballon vu une ou deux images ne compte pas : c'est
  souvent un gant ou une tête. Le ballon est alors tenu jusqu'à cette vue.

Il reste 28 passages sur 90 min : 23 justes (67 s), 4 faux (18 s), 1 douteux. L'annotation du ballon est
fausse pendant certains passages (elle le place à 50 m) : 11 ont été revus à l'œil. La règle a été réglée sur
ces deux mi-temps et sur C1 : elle reste à confirmer ailleurs.

### Position au sol du ballon

`positions_ballon` gardait la première position venue, puis refusait celles qu'on ne peut pas atteindre : un
faux ballon d'une image faisait refuser le vrai pendant une seconde. On garde maintenant la plus longue suite
de positions qui s'atteignent. Écart moyen au ballon annoté sur 98 min : 5,46 -> 5,16 m aux événements,
6,64 -> 6,19 m en jeu. Un ballon tenu est projeté aux pieds du gardien, pas derrière lui.

### Un bug trouvé en relisant

Une variable locale portait le nom de la fonction `gardiens` : l'analyse complète plantait, et aucun test ne
passait par là. `test_run.py` enchaîne maintenant toute la passe sur une petite vidéo inventée.

### Essayé, pas gardé : la place revue pendant deux minutes

Pendant les arrêts de C2, le ballon montré est souvent un ballon de réserve (dans le filet du but, derrière
la touche). Idée : écarter une place où un ballon est revu longtemps, dans les 60 s avant et après. Calculé
hors ligne sur les ballons montrés : à 30 % des images, la règle n'en retire que 28 sur 5 166 sur C2, et elle
effacerait sur 132877 le vrai ballon, posé 50 s pour un coup franc (vérifié à l'œil). À 40 %, elle ne retire
presque plus rien.

### Buts datés 20 s trop tard : corrigé

Un but est déduit de l'engagement, puis daté par le dernier tir de la minute d'avant. Deux échecs :
l'engagement tarde (2 min sur 132877), ou aucun tir n'est vu (117093) et le but était daté par le joueur qui
rapporte le ballon. La date part maintenant du dernier passage du ballon dans le but avant l'engagement, et du
tir des 10 s d'avant s'il y en a un. Les 5 buts annotés (90 min et C2) :

| But annoté (image) | Avant | Après |
|---|---:|---:|
| 117093, 35312 | 35314 | 35314 |
| 117093, 59377 | 59819 | 59362 |
| 132877, 32579 | 33095 | 32584 |
| 132877, 55349 | 55354 | 55354 |
| C2, 3106 | 3108 | 3108 |

Règle écrite en regardant ces 5 buts, à confirmer sur d'autres matchs. La marge autour des poteaux compte :
à 1,5 m le 2e but de 117093 est mal daté, à 4 m le 1er perd son buteur ; entre 2 et 3 m, tout est juste.

### Résultat

Mêmes 15 vidéos qu'hier, détections en cache :

| Mesure | 24/12 | Avec le ballon tenu et la position corrigée |
|---|---:|---:|
| 11 clips TeamTrack, ballon : juste, faux, absent | 80,0 %, 4,0 %, 16,0 % | **87,7 %, 3,0 %, 9,4 %** |
| C1 au pixel : juste, faux, absent (sur 83) | 77, 0, 6 | **79, 1, 3** |
| C2 au pixel (sur 77) | 73, 4, 0 | 73, 4, 0 |
| C1 : passes F1, possession juste | 0,826, 0,945 | 0,800, 0,956 |
| C2 : passes F1, possession juste | 0,750, 0,929 | 0,768, 0,929 |
| Ballon inventé aux arrêts, C1 et C2 | 0,037 et 0,396 | 0,020 et 0,409 |

Le gain sur TeamTrack vient presque entièrement du ballon tenu : la position corrigée seule donnait 81,4 %.

Six clips TeamTrack jamais regardés : **rien ne change** (ballon juste 91,2 %, faux 3,3 -> 3,1 %). Aucun
gardien n'y garde le ballon. Le gain ci-dessus vient des clips où il le tient, déjà regardés pour corriger
des erreurs : ne pas l'annoncer comme un gain général.

Deux mi-temps de 45 min : passes 0,713 et 0,783 (0,713 et 0,780 avant), possession juste 0,952 et 0,962, ballon
inventé aux arrêts 0,093 et 0,109, tirs justes à 5 s 11 sur 17 et 6 sur 13. Le ballon tenu ne coûte rien, et
n'apporte presque rien aux statistiques.

C1 en 639 s et 85 Wh, serveur chargé par d'autres calculs : temps non comparables aux précédents.
Sur C1, le ballon manque encore de 2:43 à 2:51 : le détecteur ne l'a pas vu arriver dans les mains.

### D'où viennent les passes manquées

Sur les deux mi-temps, 383 passes annotées sont manquées. Dans 301 cas (79 %), le ballon est vu au bon endroit :
ce sont les règles de possession qui échouent, pas la détection. La suite est d'apprendre les actions.

## 25/12 — SCRUM-203 : les touches

À une touche, le ballon est vu mais mal placé : le lanceur le tient à 2 m du sol, donc la
projection le met 5 à 12 m plus loin sur le terrain. Sur 37 touches annotées de deux mi-temps
jamais apprises, il était à moins de 4 m une seule fois.

**Règle** (`vision/modules/ballon/touches.py`) : un joueur derrière la ligne, ballon à hauteur du
haut de sa boîte pendant 0,4 s. Le ballon est placé à ses pieds, et la touche devient une action.

| Mesure | Avant | Après |
|---|---|---|
| Touches justes / trouvées / vraies, 4 matchs (98 min) | 6 / 6 / 45 | 21 / 23 / 45 |
| Passes F1, 117093 (45 min) | 0,713 | 0,728 |
| Passes F1, 132877 (45 min) | 0,783 | 0,784 |
| Passes F1, C1 et C2 (4 min) | 0,800 et 0,768 | 0,800 et 0,761 |
| Ballon inventé pendant les arrêts, 117093 | 0,093 | 0,080 |
| Sorties justes / trouvées / vraies, 4 matchs | 35 / 72 / 88 | 38 / 79 / 88 |

**Lecture.** 24 touches manquent encore, presque toutes du côté loin des caméras : le ballon n'y
est pas détecté dans les mains du lanceur. Sur C2, une fausse touche coûte une passe. Les mesures
sont faites en appliquant la règle aux résultats déjà calculés, sans refaire la détection.

**Réglages.** Regardés sur ces mêmes quatre matchs : à revoir sur les matchs d'entraînement. Le
résultat bouge peu (F1 des touches de 0,55 à 0,57) pour une hauteur de 0,15 à 0,3 taille.

## 25/12 — SCRUM-203 : reconnaître le lanceur, même loin

La règle d'hier ne voit pas les touches du côté loin des caméras : le ballon tenu au-dessus de la tête
n'y est pas détecté. Le réseau du gardien (« il tient le ballon ») apprend donc aussi ce geste.

**Étiquettes** (`entrainement/touches.csv`) : 138 touches annotées de 5 matchs, le lanceur vérifié à
l'œil ; 5 912 autres personnes au bord du terrain et 856 gestes trompeurs (bras levés, dos penché).
Aucun match de mesure. Sur le match 118576 laissé de côté, les gardiens sont reconnus presque
aussi bien qu'avant (avis moyen quand il tient le ballon : 0,48 contre 0,51 ; 0,67 contre 0,78 ; 0,88
contre 0,88).

**Décision** (`lanceurs_reconnus`, `lancers`), réglée sur les matchs d'entraînement :

- le ballon doit être vu près du joueur dans les 4 s qui suivent, sinon il boit ou se recoiffe ;
- si deux joueurs ont le ballon à moins de 10 s d'écart, le premier l'a ramassé pour le second ;
- pas de touche moins de 1,6 s après un autre joueur : c'est un ballon aérien contrôlé. Sur 198
  touches annotées, le plus court délai est de 1,7 s ;
- un geste reconnu se prolonge tant que l'avis reste au-dessus de 65 % du seuil.

L'objet `ball` porte maintenant `held_by` quand un gardien ou un lanceur le tient.

| Mesure | Règle du 25/12 | Avec le réseau |
|---|---|---|
| Touches justes / annoncées / vraies, 2 mi-temps de 45 min jamais apprises | 16 / 17 / 38 | **25 / 28 / 38** |
| Passes F1, 117093 (45 min) | 0,728 | **0,732** |
| Passes F1, 132877 (45 min) | 0,784 | **0,789** |
| Possession connue, 117093 | 0,819 | **0,840** |
| Ballon inventé aux arrêts, 117093 et 132877 | 0,080 et 0,109 | 0,076 et 0,115 |
| Passes F1, C1 et C2 | 0,800 et 0,761 | 0,800 et **0,789** |
| Touches, C1 et C2 | 3/3/3 et 2/3/4 | 3/3/3 et **3/3/4** |
| Ballon au pixel, C1 (83) et C2 (77) : justes, faux, absents | 79, 1, 3 et 73, 4, 0 | inchangé |

Les deux buts de 117093 sont maintenant datés à moins d'une seconde (18 s de retard avant sur l'un).
Sur C1, le gardien qui capte le corner de 2:43 garde le ballon sans trou de 2:46 à 2:59. De 2:43 à
2:46 il est caché dans la mêlée et rien n'est affiché.

**Vitesse.** Le tri des objets immobiles compare maintenant les points avec un arbre, et n'est fait
qu'une fois : l'étape « ballon » passe de 43,5 à 9,8 s sur C1 et de 81 à 11 s sur C2, résultat
identique au bit près. En parallèle, un morceau qui manque de mémoire sur la carte est refait, au lieu
de perdre toute l'analyse (1 h 15 perdue cette nuit).

**Et les passes ?** Un petit réseau (`vision/modules/actions/reseau.py`) apprend qui touche le ballon à
partir des trajectoires. Sans ses poids, les règles servent comme avant. Essai avec 27 minutes de 3
matchs : passes F1 0,80 et 0,85 sur les deux mi-temps témoins. À confirmer avec plus de matchs.

## 25/12 — SCRUM-203 : une équipe de 21 joueurs contre un gardien

**Le défaut.** Sur les 15 premières minutes du match 118576, le k-means a mis 21 joueurs dans une équipe
et un gardien seul dans l'autre. Son maillot fluo est si différent qu'il formait un groupe à lui seul.
Toutes les statistiques d'équipe étaient fausses, sans aucun message d'erreur. C1, C2 et les deux
mi-temps témoins n'avaient pas ce problème, donc nos mesures ne le montraient pas.

**La correction** (`sans_les_extremes`, `etiqueter_equipes`) :

- le joueur le plus à gauche et le plus à droite de chaque image, souvent les gardiens, ne servent plus
  à placer les deux groupes ;
- un groupe de moins d'un quart des joueurs n'est pas une équipe : on l'écarte et on recommence.

| 118576, 0 à 15 min | Avant | Après |
|---|---|---|
| Joueurs par équipe | 21 et 1 | 11 et 11 |
| Possession à la bonne équipe | 0,184 | **0,956** |
| Passes, bonne équipe | 0,197 | **0,880** |

« Après » : équipes refaites sur le résultat déjà calculé, par vote le long de chaque piste.

**Contrôle.** Un joueur de champ repeint dans quatre couleurs vives, sur 8 extraits de 7 matchs : l'accord
avec les équipes finales tombait jusqu'à 0,52 (hasard), il reste au-dessus de 0,77. C1, C2 et 117093
(4 min) : mesures identiques. 132877 (4 min) : passes F1 0,833 -> 0,859.

## 25/12 — SCRUM-203 : un réseau pour les passes

**Le principe** (`vision/modules/actions/reseau.py`, `entrainement/actions_match.py`). Un petit réseau de
4 Mo lit 15 s de trajectoires (boîtes, positions, ballon), jamais l'image. Il dit quand le ballon est
lancé, conduit ou contré, et par qui. Il apprend sur nos propres résultats, avec leurs trous et leurs
erreurs, comparés aux actions annotées de SoccerTrack v2 : 83 min de 5 matchs. Sans le fichier de
poids, les règles servent comme avant.

**Réglé sans les matchs de mesure.** Chacun des 5 matchs est jugé par un réseau qui ne l'a jamais vu
(75 min) : passes F1 0,828, avec le seuil 0,30. Le résultat change peu entre 0,30 et 0,35.

**Jugé sur 4 matchs jamais appris :**

| Mesure | Règles | Réseau |
|---|---|---|
| Passes F1, 117093 (45 min, 624 passes) | 0,734 | **0,840** |
| Passes F1, 132877 (45 min, 651 passes) | 0,788 | **0,884** |
| Passes F1, C1 (4 min, 47 passes) | **0,800** | 0,778 |
| Passes F1, C2 (4 min, 60 passes) | 0,789 | **0,807** |
| Passes données à la bonne équipe, 117093 et 132877 | 0,895 et 0,924 | 0,900 et 0,917 |
| Tirs justes / annoncés / vrais, 117093 | 10 / 14 / 17 | **13** / 18 / 17 |
| Tirs justes / annoncés / vrais, 132877 | 6 / 14 / 13 | **7** / 15 / 13 |
| Touches justes / annoncées / vraies, les deux mi-temps | 25 / 27 / 38 | **27** / 30 / 38 |
| Récupérations, précision, 117093 et 132877 | 0,33 et 0,37 | **0,41 et 0,49** |
| Récupérations, rappel, 117093 et 132877 | **0,49 et 0,56** | 0,32 et 0,40 |

La possession ne change pas : elle se lit toujours avec les règles. Sur C1, l'écart est d'une passe.

**Un défenseur qui « tire » devant son but.** Notre mesure ne regardait pas l'équipe du tir. En
l'ajoutant (tirs, buts, touches), 5 des 8 tirs vus par le réseau étaient donnés à un défenseur, à plus de
87 m du but adverse pour la plupart. Sur 158 tirs annotés des matchs d'entraînement, 157 partent à moins
de 36 m : le tireur est maintenant cherché à moins de 40 m du but qu'il attaque (`tir_max_m`). Bonne équipe
exigée, on passe de 18 justes sur 35 annoncés à 20 sur 33. Buts et touches : inchangés.

**Buts sans tir visible.** Si ni le tir ni le ballon ne sont vus, le but est daté 31 s avant
l'engagement, la durée médiane sur 21 buts annotés des matchs d'entraînement (26 à 44 s). Sur 118576, un
but marqué dans une mêlée invisible était daté 14 s trop tôt, il l'est maintenant à 1,3 s près.

**Le ballon tenu, sur TeamTrack.** Contrôle sur les 11 extraits avec le réseau `mains_v2` et la nouvelle
séparation des équipes, comparé à la version du 24/12 : ballon juste 0,863 -> 0,870, faux 0,033 -> 0,032,
absent 0,105 -> 0,099. L'extrait 1410 perd 6 points de ballon juste, sans faux en plus.

**Essayé, pas gardé :**

- apprendre 1 500 pas au lieu de 600 : F1 0,806 contre 0,828, le réseau apprend par cœur ;
- lire aussi la scène en miroir et faire la moyenne (4 ou 8 versions) : aucun gain ;
- retirer la règle d'enchaînement (`ENCHAINEMENTS`) : mieux avec deux réseaux et 4 matchs, moins bien
  avec un réseau et 5 matchs (bonne équipe 0,894 contre 0,912). Dans le bruit, elle reste ;
- compter comme un tir une passe ratée qui finit sur le gardien adverse : 6 cas sur 45 min, aucun tir ;
- lire les sorties dans les notes du réseau : F1 0,41 au mieux, contre 0,45 pour les règles ;
- entraîner plus longtemps le réseau « ballon tenu » (1 600 et 2 400 pas au lieu de 800) : l'écart entre
  tenu et pas tenu se réduit sur le match gardé à part.

**Limite.** Les récupérations restent indicatives : dans un duel, le premier contact de la nouvelle
équipe est souvent manqué ou donné au mauvais camp.

## 25/12 — SCRUM-203 : des ballons de réserve pris pour le ballon du match

**Le constat.** Sur la première tranche de 128058 (15 min), le ballon montré était un ballon de réserve
posé derrière la touche sur 1 982 images, 9 % du temps. Notre mesure ne le voyait pas : la position en
mètres est lissée entre deux contacts, et ces images tombaient « justes » par hasard. Trouvé en regardant
à l'œil les ballons immobiles et peu sûrs.

**La cause.** `retirer_decor` retire un objet revu au même endroit sur la moitié des 20 s autour. Mais
depuis le 24/12, une seule image sur trois est fouillée en entier (`fouille.pas: 3`) : un ballon de réserve
que les fouilles partielles ne regardent pas n'est vu que sur 33 % des images, jamais 50 %. Les images
sont maintenant comptées par groupes de trois (`groupe`), et `decor.pas` passe de 5 à 6.

**Résultat** sur les 5 matchs d'entraînement (115 000 images, 1 610 actions, mêmes détections) :

| Mesure | Avant | Après |
|---|---|---|
| Images montrant un objet fixe | 4 100 | **1 574** |
| Ballon juste / faux / absent aux actions | 0,886 / 0,035 / 0,079 | 0,886 / 0,034 / 0,081 |
| Images de ballon inventé pendant les arrêts | 2 004 | **1 837** |

« Aux actions » se mesure maintenant avec la position brute, sans lissage. Vu à l'œil, il reste une
centaine d'images de ballon de réserve : le reste des 1 574 est du jeu normal près d'une ligne.

Contrôle sur les matchs de mesure : C1 (79 justes, 1 faux sur 83 images au pixel) et C2 (73 et 4 sur 77)
ne changent pas, les 11 extraits TeamTrack non plus (0,870 juste, 0,032 faux).

**Essayé, pas gardé :**

- agrandir davantage les tuiles du côté éloigné (x3, x4, ou x2 en 960 et 1 280) : sur 294 actions, x3
  gagne 14 ballons et en perd 8, pour 60 % de temps en plus. Sur 54 ballons absents, le détecteur en propose
  6 au lieu de 5 : le manque ne vient pas de la taille ;
- assouplir `masquer_arrets` (22 réglages) : chaque ballon absent récupéré ramène plus de ballons inventés ;
- retirer toute place occupée dans au moins 8 tranches de 20 s sur 10 min : même effet que la correction
  ci-dessus, avec une règle de plus. Ma première comparaison était fausse : la file de calcul ajoutait des
  images pendant le test. Refaite sur une liste figée.

**Référence en mètres : prudence.** En plein jeu, 3,7 % des images ont un ballon à plus de 15 m de la
position fournie. À l'œil, la plupart sont de vrais ballons en l'air : c'est la référence, une ligne droite
entre deux actions, qui est fausse.

## 25/12 — SCRUM-203 : un seul numéro par joueur sur 45 minutes, deux fois moins de faux tirs

### Identités

**Le constat.** Sur les deux mi-temps complètes de mesure, un joueur garde son identité principale 83 à
84 % du temps. Presque jamais il ne prend celle d'un autre (1,5 %) : il reçoit des identités en trop
(11 à 13 %). `regrouper` avance de proche en proche et laisse des morceaux seuls.

**L'idée.** Une équipe a onze joueurs. Un morceau seul est presque toujours celui des onze qu'on ne voit pas
ailleurs à ce moment. `rattacher` le rend au joueur le plus probable parmi ceux-là, après le tri des
arbitres (`intrus`), pour ne jamais donner un arbitre à un joueur.

**Réglage** sur 4 matchs d'entraînement (15 min de 118575, 118576 et 118577, 30 min de 128058), contre les
positions annotées en mètres (GSR). Plafond, si chaque morceau avait son vrai joueur : 0,93 sur les deux
matchs où il est calculé.

| IDF1 en mètres | 118575 | 118576 | 118577 | 128058 | Moyenne |
|---|---|---|---|---|---|
| Avant | 0,939 | 0,939 | 0,896 | 0,894 | 0,917 |
| Après (`memoire_s: 60`, `poids_presence: 2`) | 0,942 | 0,963 | 0,910 | 0,914 | **0,932** |

Les 14 autres réglages essayés donnent 0,898 à 0,909 (sur 2 matchs) et 0,925 à 0,933 (sur 4) : pas de
réglage fragile. Aucune détection perdue ni ajoutée, 2 s de calcul en plus pour 15 min.

**Contrôle** sur les 4 clips de mesure de 4 min, en pixels, jamais utilisés pour régler :

| IDF1 (`diagnostic_suivi.py`) | C1 | C2 | 117093 | 132877 |
|---|---|---|---|---|
| Avant | 0,868 | 0,910 | 0,926 | 0,949 |
| Après | **0,895** | **0,920** | 0,923 | **0,956** |

Puis sur les deux mi-temps complètes de mesure (45 min, en mètres), une seule fois, réglages figés :

| 45 minutes | IDF1 avant | IDF1 après | Identités avant | Identités après | Vrais joueurs |
|---|---|---|---|---|---|
| 117093 | 0,839 | **0,907** | 47 | 31 | 23 |
| 132877 | 0,847 | **0,929** | 41 | 28 | 22 |

**Limite.** Sur 117093, le temps passé sous l'identité d'un autre joueur monte de 1,4 à 4,5 % : quelques
morceaux sont rendus au mauvais joueur. Le bilan reste très positif (bonne identité : 83 → 89 % du temps).

### Tirs

**Le constat.** Sur 8 tranches de 15 min des matchs d'entraînement, 13 des 20 faux tirs étaient des centres :
la règle « ballon rapide vers le but » ne les distingue pas. Le réseau d'actions, lui, les note bien.

**Les changements.**

- un tir vu par les règles est refusé si la note « tir » du réseau est sous 0,03 (`tir_min`) ;
- sauf si un but suit : il y a donc bien eu frappe ;
- un but compte toujours comme un tir, même si la frappe n'a pas été vue.

| Réseau appris sans le match jugé | Tirs justes | Annoncés | Vrais |
|---|---|---|---|
| Avant | 18 | 39 | 37 |
| Après | **21** | **31** | 37 |

### Essayé, pas gardé

- **Plus de matchs pour les actions** (10 extraits au lieu de 7) : F1 des passes 0,831 contre 0,830. Le
  réseau n'est plus limité par la quantité de données de ce type.
- **Moyenne de plusieurs réseaux** : 0,842 avec deux graines, ce qui semblait un gain. Avec deux autres
  graines 0,834, avec quatre 0,836, et un réseau seul 0,831 à 0,837 : c'était du hasard.
- **Apprentissage deux fois plus long** (1 200 pas) : 0,820 et 0,838, et moins de tirs trouvés (12 et 13 au
  lieu de 16 à 18). Il surapprend.
- **Récupérations notées directement par le réseau** (une note « change » en plus) : F1 0,40 contre 0,35 en
  les déduisant des contacts, et 0,45 à partir de l'équipe en possession image par image (avec 3 s de tolérance
  au lieu de 2). Dans un duel, l'information n'est pas dans les positions : la mesure reste indicative.

### Ballons de réserve : contrôle sur les mi-temps complètes

La correction précédente ne casse rien sur 117093 et 132877 : F1 des passes 0,841 et 0,884 (avant 0,840 et
0,884), possession juste 95,3 et 96,1 %, 21 tirs justes au lieu de 20, 4 buts sur 4.

## 25/12 (matin) — SCRUM-203 : corners et coups francs

**Le constat.** Le corner de C1 à 2:41 n'était pas compté : le tireur, au bord de l'image, n'est détecté que
juste après sa frappe. Sur 8 tranches de 15 min des matchs d'entraînement, 4 corners sur 10 étaient
reconnus, et les coups francs ne l'étaient jamais.

**L'idée.** Dans un coup de pied arrêté, le ballon attend, posé, puis part d'un coup. Pas besoin de voir le
tireur : le ballon suffit (`vision/modules/actions/arrets.py`).

- ballon posé 2 s au coin : un corner, tiré par l'attaquant le plus proche à une seconde près ;
- ballon posé 3 s ailleurs, parti à plus de 4 m/s, sans que personne ne l'ait joué depuis 5 s : un coup
  franc, tiré par le joueur le plus proche ;
- ballon reposé au même endroit avant 10 s : seule la dernière pose compte.

| 8 tranches d'entraînement | Justes avant | Justes après | Annoncés | Vrais | Bonne équipe |
|---|---|---|---|---|---|
| Corners | 4 | **8** | 8 | 10 | 8 sur 8 |
| Coups francs | 0 | **7** | 8 | 15 | 7 sur 7 |

Les passes ne changent pas (F1 0,842 puis 0,844). Une première version demandait 5 s de pose : 7 justes sur
8 à l'entraînement, mais 2 sur 16 vrais sur les premières mi-temps de mesure, où le ballon n'attend souvent
que 1 à 4 s. D'où les 3 s, avec la condition sur les 5 s sans toucher : toujours 7 sur 8 à l'entraînement, et
4 sur 16 sur ces mi-temps, 6 annoncés. À 2 s, 9 justes pour 17 annoncés à l'entraînement. Un penalty serait
compté comme un coup franc : aucun n'est annoté pour vérifier.

### Tirs : le filtre d'hier était trop sévère

Sur les deux premières mi-temps complètes (117093 et 132877), `tir_min: 0.03` retirait 7 faux tirs mais
aussi 6 vrais, alors qu'il ne perdait rien à l'entraînement. Il passe à 0,01, choisi avec toutes ces
données. Ces deux mi-temps ne sont donc plus un contrôle neutre pour les tirs.

| Justes / annoncés / vrais | Sans filtre | 0,01 | 0,03 |
|---|---|---|---|
| Entraînement (match jugé non appris) | 20 / 43 / 37 | **20 / 35 / 37** | 20 / 31 / 37 |
| Premières mi-temps de mesure | 22 / 37 / 30 | **21 / 30 / 30** | 16 / 24 / 30 |

### Essayé, pas gardé

- **Touches retrouvées par la place du lanceur** (joueur arrêté derrière la ligne) : 3 à 5 touches de plus
  sur 34 manquées, et au moins autant de fausses.
- **Sorties datées d'après la dernière touche de balle** : 37 à 44 justes au lieu de 40 selon le réglage.
- **Passes hésitantes confirmées par la touche suivante** (note 0,1 à 0,2 au lieu de 0,3) : le rappel monte de
  0,82 à 0,93, mais la précision tombe de 0,87 à 0,71. F1 0,802 à 0,840 contre 0,844.

### Joueurs coupés en deux numéros

Sur une mi-temps, un joueur gardait parfois deux longs numéros. `regrouper` refuse d'unir deux groupes vus
ensemble, même une seconde : un seul petit morceau mal rangé suffit à les séparer. `reunir_blocs` déplace
d'un coup les morceaux compatibles d'un groupe vers l'autre s'ils font au moins 60 % de son temps, puis
`rattacher` replace les autres.

| IDF1 (joueurs) | Avant | Après |
|---|---|---|
| 4 extraits d'entraînement de 15 min | 0,942 / 0,963 / 0,910 / 0,914 | identiques |
| 117093, 1re mi-temps | 0,907 | 0,907 (29 numéros au lieu de 31) |
| 132877, 1re mi-temps | 0,929 | **0,947** |
| C1 (4 min) | 0,897 | **0,903** |
| C2 (4 min) | 0,921 | identique |

Le seuil de 60 % n'a pas été choisi finement : 60 ou 80 % donnent la même chose. Aucun extrait d'entraînement
n'a ce défaut, le gain n'est donc vu que sur les matchs de mesure.

### Terrain : la touche lointaine était posée 3 à 4 m trop loin

**Le constat.** Beaucoup de sorties du côté lointain étaient manquées. La cause n'était pas le ballon : la
calibration automatique posait la touche du fond sur des lettres peintes derrière elle. À cette distance, la
vraie ligne fait un pixel, pâle, et le détecteur de lignes ne la voit pas à côté des lettres. Un ballon sorti
de 2 m semblait encore en jeu.

**Ce qui change** (`terrain/lignes.py`, `terrain/camera.py`) :

1. **Courbure** : un 12e paramètre de caméra. Un panoramique assemblé monte ou descend un peu vers les bords,
   de la même façon sur trois matchs (-0,061, -0,060, -0,060). Sur les points connus de 117093, l'erreur
   verticale passe de 1,46 à 0,82 px (points non vus).
2. **Calage final sur l'image** (`caler_sur_image`) : les touches et les lignes de but sont cherchées en
   partant de l'intérieur du terrain, sur le trait continu le plus proche. Les écarts sont pesés selon la
   distance : un pixel vaut 60 cm au fond et 5 cm devant. 4 secondes par caméra, une seule fois.

| Calibration automatique contre les points connus | Erreur médiane | 90e centile | Touche du fond |
|---|---|---|---|
| 117093 | 1,27 -> **0,64 m** | 4,19 -> **1,32 m** | +3,9 -> **+1,1 m** |
| 128057 | 0,87 -> **0,51 m** | 2,67 -> **1,41 m** | +2,1 -> **+0,5 m** |
| 132877 | 1,09 -> **0,55 m** | 3,48 -> **1,43 m** | +3,2 -> **+0,9 m** |

Les points fournis sont eux-mêmes environ 2 px sous la ligne peinte, soit 1 à 1,5 m au fond : le reste de
l'écart vient surtout d'eux. Vérifié à l'oeil sur deux autres caméras jamais utilisées pour ce réglage :
TeamTrack (la touche du fond et les surfaces tombent sur les lignes, l'ancienne était 4 m trop loin) et
Alfheim (plus proche ou identique). Limite : 132831, aux lignes trop effacées, est toujours refusé sans
points cliqués.

Effet sur les 8 tranches d'entraînement (match jugé non appris) et les 4 clips de mesure :

| | Avant | Après |
|---|---|---|
| Joueurs près de la touche du fond, décalage médian (118575 / 128058, au centre) | +2,6 / +2,7 m | **+0,5 / +0,6 m** |
| Erreur médiane des joueurs contre l'annotation (118575 / 128058) | 2,23 / 2,42 m | **1,95 / 2,12 m** |
| Sorties justes / annoncées / vraies | 40 / 84 / 111 | **43** / 91 / 111 |
| Touches justes / annoncées / vraies | 35 / 41 / 69 | 34 / 41 / 69 |
| Passes (F1) | 0,844 | 0,841 |
| Tirs justes / annoncés / vrais | 20 / 35 / 37 | 20 / 35 / 37 |

Le gain est surtout dans les positions. Les sorties progressent peu : une partie des `OUT` annotés sont des
fautes en plein terrain, et plusieurs « fausses » sont la bonne sortie, annoncée 2 à 3 s trop tard. Les
caméras déjà en cache restent valables ; il faut effacer `donnees/cache/camera_*.json` pour en profiter.

### L'erreur de position officielle monte, et pourquoi

Les caméras ajustées sur les points fournis profitent aussi de la courbure. Sur des points que l'ajustement n'a
pas vus, elles sont meilleures sur les 4 matchs. Mais contre les positions annotées des joueurs, l'erreur
**augmente**, et C1 repasse au-dessus de l'objectif de 1,5 m :

| | Points non vus | Erreur contre les joueurs annotés |
|---|---|---|
| 128057 (C1) | 0,40 -> **0,33 m** | 1,12 -> 1,57 m |
| 132831 (C2) | 1,19 -> **0,83 m** | 1,36 -> 1,84 m |
| 117093 | 0,31 -> **0,22 m** | non refait |
| 132877 | 0,47 -> **0,31 m** | non refait |

Une troisième référence départage : au coup d'envoi, le ballon est au centre exact. Vu à 11 cm du sol, il
doit apparaître à -0,7 m du centre (vers le fond). Sur C1, l'ancienne caméra dit -2,3 m, la nouvelle -1,7 m, et
celle calée sur l'image -1,0 m. Sur 118578 et 128058, la calibration automatique dit -0,6 et -0,7 m. Ce sont
donc les positions annotées des joueurs qui sont décalées d'environ 2 m au milieu du terrain.

**À valider par l'équipe** : juger la projection sur les points du terrain, et plus sur les positions
annotées des joueurs, qui ne sont pas assez justes pour départager deux caméras à 2 m près.

| Clips de mesure (caméras refaites) | C1 | C2 |
|---|---|---|
| Rappel joueurs | 0,943 -> 0,948 | 0,951 -> 0,950 |
| Précision joueurs | 0,998 | 0,983 |
| IDF1 | 0,903 -> 0,908 | 0,921 -> 0,926 |
| Changements d'identifiant | 130 -> 132 | 105 -> 104 |
| Ballon juste / faux (positions relues à l'oeil) | 79 / 1 -> 80 / 0 sur 83 | 73 / 4 -> 72 / 5 sur 77 |
| Passes (F1) | 0,791 -> 0,784 | 0,824 -> 0,821 |

### Passes données au bon joueur, distances

Sur les deux premières mi-temps de mesure, le passeur annoncé est le bon joueur dans **85 %** (117093) et
**89 %** (132877) des passes justes. Distance courue par joueur : erreur médiane 0,8 et 2,2 %, 6 % au pire.
Vitesse de pointe : 0,13 m/s d'écart.

### Essayé, pas gardé

- **Deuxième avis avant de choisir où chercher le ballon**, et candidats immobiles qu'on ne cherche plus : le
  ballon est « détecté » plus souvent (75 -> 80 % sur 128058), mais 3 événements gagnés pour 3 perdus sur 330,
  et passes 0,856 -> 0,842. Sur 118576, 1 gagné et 2 perdus sur 360. C1 et C2 identiques.
- **Réseau d'actions réappris sur les positions recalées** : F1 des passes 0,837 contre 0,841, tirs 14 justes
  sur 27 au lieu de 20 sur 35. L'ancien réseau supporte très bien le décalage.
- **Récupérations** : règles plus strictes ou plus larges, F1 de 0,31 à 0,42 à 2 s près. Aucune ne dépasse
  clairement la règle actuelle.
- **Terrain plus petit que 105 x 68** : hypothèse fausse, l'ajustement libre sur 65 points donne 105,0 x 68,0.

### Touches : après un arrêt, être sur la ligne suffit

Avec les positions corrigées, une cause simple apparaît : la règle demandait un lanceur à 70 cm derrière la
ligne, alors que beaucoup sont à 20 ou 30 cm. Cette marge sert en plein jeu, quand un joueur contrôle le
ballon au ras de la ligne. Après 5 s sans que personne n'ait joué (`pause_s`, déjà utilisé pour les corners),
être sur la ligne ou derrière suffit. Aucun réglage nouveau.

| Touches justes / annoncées / vraies | Avant | Après |
|---|---|---|
| 8 tranches d'entraînement (match jugé non appris) | 34 / 41 / 69 | **40** / 50 / 69 |
| 117093, 1re mi-temps (jamais apprise) | 20 / 23 / 27 | **21** / 24 / 27 |
| 132877, 1re mi-temps (jamais apprise) | 6 / 6 / 11 | 6 / 6 / 11 |
| C1 et C2 | 6 / 7 / 7 | 6 / 8 / 7 |

Les passes, la possession et les tirs ne changent pas. La règle a été choisie sur l'entraînement seul ; un
seuil de 0 à 1 m et une pause de 3 à 8 s donnent la même chose (39 à 41 justes sur 47 à 55).

Il manque surtout des touches du **côté lointain** : sur 18 manquées dans 5 tranches, 11 sont au fond, avec un
ballon jamais vu dans les mains du lanceur.

**Essayé, pas gardé : la touche déduite du lanceur seul.** Un joueur arrêté au ras de la ligne pendant un trou
de jeu de 5 s, ballon presque jamais vu, et un coéquipier qui joue ensuite.

| Annonces ajoutées | Justes | Fausses |
|---|---|---|
| 8 tranches d'entraînement (seuils choisis ici) | 8 | 0 |
| 117093 et 132877, 1res mi-temps (jamais apprises) | 2 | 4 |

À l'entraînement, changer les seuils change peu le résultat ; ce n'était pourtant pas une preuve. Sur les
matchs jamais appris, deux annonces sur trois sont fausses. La règle est retirée.

### Sorties : datées du dernier joueur, pas du ballon revu

Le ballon est souvent perdu de vue quand il sort, puis revu derrière la ligne plusieurs secondes après. La
sortie était datée de ce moment-là, donc trop tard, et comptée fausse (jugement à 1 s près). Elle est
maintenant placée au plus tard 2,5 s après le dernier joueur qui a touché le ballon (`sortie_max_s`).

| Sorties justes / annoncées / vraies | Avant | Après |
|---|---|---|
| 8 tranches d'entraînement (match jugé non appris) | 42 / 92 / 111 | **48** / 92 / 111 |
| 117093, 1re mi-temps (jamais apprise) | 23 / 53 / 48 | 23 / 53 / 48 |
| 132877, 1re mi-temps (jamais apprise) | 14 / 25 / 30 | **15** / 25 / 30 |

Délai choisi à l'entraînement : 33 justes à 1,2 s, 44 à 1,8 s, 47 à 49 de 2,1 à 3,1 s, 45 à 3,5 s. Le gain est petit sur les
matchs jamais appris. Les passes, la possession, les tirs et les buts ne changent pas. Les sorties restent une
information **indicative** : une sur deux est juste à la seconde près.

### Test aveugle refait avec le code final

Les 6 clips TeamTrack jamais appris, caméra recalibrée de zéro. « Avant » est l'analyse du 24/12 au soir.

| Moyenne des 6 clips | Avant | Code final |
|---|---:|---:|
| Joueurs trouvés (rappel) | 0,971 | 0,969 |
| Joueurs annoncés justes (précision) | 0,996 | 0,991 |
| IDF1 | 0,969 | 0,972 |
| Changements d'identifiant par clip de 30 s | 2,5 | 3,2 |
| Ballon juste | 0,912 | 0,915 |
| Ballon faux | 0,031 | 0,033 |
| Ballon absent | 0,057 | 0,052 |

Le ballon ne bouge pas à l'erreur de mesure près. La précision baisse à cause d'un seul clip, 0690_0720 (0,999
à 0,971) : relancé avec l'ancienne puis la nouvelle caméra, seul le changement de caméra explique l'écart. Le
suivi y échange l'arbitre central et un joueur, donc l'arbitre compte comme joueur sur 459 images. Sur ce
même clip, les gens derrière la touche du fond étaient placés 2 à 3 m dans le terrain ; ils sont maintenant
sur la ligne ou dehors. Rien n'est réglé sur ces clips : l'échange est noté, pas corrigé.

### Contrôle à l'aveugle : deux secondes mi-temps jamais apprises ni regardées

Protocole fixé avant de lancer : 117093 et 132877, 2es mi-temps, un seul passage, code figé (`1bf1dd8`), aucun
réglage fait dessus. Chaque mi-temps est analysée en 3 tranches de 15 min, 93 min de vidéo en tout.

| Justes / annoncés / vrais | 117093 | 132877 | Total | Rappel : 1res mi-temps |
|---|---|---|---|---|
| Passes | 504 / 602 / 609 | 503 / 582 / 612 | 1007 / 1184 / 1221 | |
| Passes : précision, rappel | 0,837 / 0,828 | 0,864 / 0,822 | **0,851 / 0,825** | 0,87 / 0,86 |
| Possession à la bonne équipe | 0,959 | 0,959 | **0,959** | 0,95 |
| Buts | 1 / 2 / 3 | 1 / 1 / 1 | 2 / 3 / 4 | 4 / 4 / 4 |
| Touches | 9 / 12 / 12 | 13 / 16 / 20 | 22 / 28 / 32 | 26 / 29 / 38 |
| Sorties | 9 / 34 / 32 | 16 / 36 / 35 | 25 / 70 / 67 | 37 / 78 / 78 |
| Tirs | 3 / 14 / 11 | 4 / 9 / 15 | **7 / 23 / 26** | 21 / 30 / 30 |

- **Passes et possession tiennent** à 2 à 4 points près : c'est utilisable pour comparer deux équipes.
- **Les tirs ne tiennent pas.** Un sur trois est juste, un sur quatre est trouvé. Les chiffres des premières
  mi-temps étaient trop optimistes : elles avaient servi à choisir `tir_min`. Ce sont ceux-ci qu'il faut citer.
- Les buts reposent sur peu de cas (4) : 2 trouvés, 1 inventé.

**Pourquoi les tirs sont manqués** (regardé après la lecture : ces mi-temps ne sont donc plus aveugles pour les
tirs). Souvent la frappe est vue au bon moment mais appelée « passe », puis suivie d'une sortie 2 s après. Des
centres sont pris pour des tirs. À l'entraînement, 17 tirs sur 37 n'ont aucune frappe reconnue à moins d'une
seconde : devant le but, le ballon est peu visible et la note du réseau reste entre 0,15 et 0,30.

**Essayé, pas gardé : un petit modèle qui juge aussi la suite du jeu.** Candidats = pics, même faibles, de la note
de tir (33 tirs sur 37 couverts au lieu de 20), puis régression logistique sur 15 traits : distance au but,
ballon vu, sortie, temps d'arrêt, joueurs dans la surface. Seuil choisi à l'entraînement, match jugé exclu.

| Tirs justes / annoncés / vrais | Règles actuelles | Petit modèle |
|---|---|---|
| Entraînement | 17 / 35 / 37 | 16 / 37 / 37 |
| 1res mi-temps de mesure | 17 / 30 / 30 | 15 / 33 / 30 |
| 2es mi-temps de mesure | 7 / 23 / 26 | 7 / 26 / 26 |

(Ici un tir compté deux fois ne compte qu'une fois, d'où 17 et non 20 ou 21 pour les règles.) Aucun gain : c'est
le nombre d'exemples qui manque, 37 tirs seulement. Les 7 tranches de 15 min restantes des premières mi-temps
d'entraînement sont en cours d'analyse sur gpu1, puis le réseau sera réappris sur 15 tranches au lieu de 8.

### Actions apprises aussi sur 7 matchs publics de Bundesliga (25/12, après-midi)

**Le problème.** 37 tirs et 111 sorties seulement dans nos vidéos d'entraînement. Avant de chercher d'autres
vidéos, on a cherché d'autres *trajectoires* : le réseau d'actions ne voit jamais l'image.

**Les données.** Jeu IDSSE (Bassek et al., Scientific Data 2025, Deutsche Fußball Liga, CC BY 4.0) : 7 matchs
entiers, joueurs et ballon à 25 im/s, ballon en 3D, arrêt du jeu image par image, actions avec leur auteur.
171 tirs dont 142 calés sur les trajectoires. Pas de vidéo. Les dates des actions, saisies à la main, ont environ 1 s
d'erreur : chacune est recalée sur l'image où le ballon change de vitesse près de l'auteur.

**La méthode** (`entrainement/matchs_publics.py`). Des positions parfaites n'apprennent pas à lire nos résultats.
Chaque mi-temps passe donc par une caméra panoramique simulée au bord du terrain : boîtes bruitées, ballon en
l'air projeté trop loin comme dans `run.py`, ballon perdu aussi souvent que chez nous au moment d'une passe
(vu 0,84 du temps chez nous, 0,76 à 0,92 en simulation). Conduites et duels, annotés autrement, ne sont pas appris.

**Réglage**, match jugé toujours exclu, 10 tranches de 15 min (précision moyenne de chaque note, sans seuil) :

| Réseaux | Lancer | Sortie | Tir | Touche | Centre |
|---|---:|---:|---:|---:|---:|
| Actuel (nos matchs seuls, 2 réseaux) | 0,918 | 0,227 | 0,340 | 0,646 | 0,432 |
| Mélange moitié-moitié (2 réseaux) | 0,920 | 0,413 | 0,447 | 0,683 | 0,495 |
| Publics puis nos matchs (1 réseau) | 0,915 | 0,319 | 0,491 | 0,643 | 0,467 |
| **Les deux recettes moyennées** (3 réseaux) | 0,926 | 0,404 | 0,481 | 0,671 | 0,513 |

Retenu : la moyenne, avec deux réseaux par recette. Deux changements de lecture vont avec :

- la note de tir suffit à voir une frappe, même si la note de lancer reste basse (ballon caché dans la surface) ;
- la note de sortie corrige les règles (`revoir_sorties`) : elle date la sortie, retire celles qu'elle ne confirme
  pas, ajoute celles que les règles ratent. Entraînement : 58 / 112 / 140 → 79 / 127 / 140, plateau de 1,5 à 3 s
  d'écart accepté.

**Contrôle sur les matchs jamais appris**, réglages figés avant. Les 2es mi-temps avaient été regardées une fois
pour comprendre les tirs manqués ; aucun réglage n'a été fait dessus.

| Justes / annoncés / vrais | 1res mi-temps, avant | après | 2es mi-temps, avant | après |
|---|---|---|---|---|
| Passes : précision, rappel | 0,867 / 0,867 | 0,867 / 0,871 | 0,851 / 0,825 | **0,869 / 0,857** |
| Tirs | 20 / 30 / 30 | 21 / 37 / 30 | 7 / 23 / 26 | **12 / 26 / 26** |
| Buts | 4 / 4 / 4 | 4 / 4 / 4 | 2 / 3 / 4 | 3 / 3 / 4 |
| Sorties | 38 / 78 / 78 | 46 / 63 / 78 | 27 / 70 / 67 | 29 / 63 / 67 |
| Touches | 27 / 30 / 38 | 27 / 30 / 38 | 22 / 29 / 32 | 22 / 29 / 32 |
| Récupérations : précision, rappel | 0,505 / 0,405 | 0,492 / 0,395 | 0,426 / 0,320 | 0,472 / 0,358 |

- Tirs : mieux là où c'était le plus faible, mais un sur deux est encore faux et un sur deux manque. Sur les 1res
  mi-temps, un juste de plus coûte sept annonces de plus.
- C1 et C2 (107 passes vraies en tout, donc peu de cas) : passes de C1 0,76 / 0,81 → 0,83 / 0,83, de C2 0,84 /
  0,80 → 0,79 / 0,80 ; sorties 3 / 7 / 6 → 4 / 5 / 6 et 2 / 5 / 4 → 0 / 2 / 4 ; tirs et buts inchangés, tous justes.

**À valider par l'équipe** : ces matchs publics sont une source en plus des deux jeux retenus. Ils servent à
l'entraînement seulement, jamais aux mesures.

### Identités et distances sur une mi-temps entière (25/12)

2es mi-temps de 117093 et 132877, 47 et 46 min d'un bloc, jamais apprises, code `407f6d5`.

| | 117093 | 132877 |
|---|---:|---:|
| Bonne identité, part du temps | 90,5 % | 79,5 % |
| Deux joueurs échangés | 4,4 % | 14,7 % |
| Distance parcourue, écart médian par joueur | 1,1 % | 3,2 % |
| Distance parcourue, pire joueur | 3,0 % | 10,2 % |

Sur 132877, 63 échanges de plus de 30 s font 63 % du temps échangé : c'est la prochaine piste pour les
statistiques par joueur.

**Incident.** À 13 h 26, l'expiration du ticket INSA a rendu illisibles des fichiers liés depuis le dossier personnel :
5 tranches et les 2 mi-temps ont échoué. Ces fichiers sont maintenant copiés sur le disque du serveur.

## 25/12 (soir) — SCRUM-203 : longs échanges d'identité, trois idées sans suite

**Le constat.** Sur la 2e mi-temps de 132877, plusieurs joueurs restés sur le terrain prennent l'identité d'un
joueur remplacé et la gardent jusqu'à 25 minutes. Match de mesure : regardé pour comprendre, rien n'est réglé dessus.

Essais sur les matchs d'entraînement, contre les positions annotées (IDF1 en mètres, moyenne) :

| Essai | Extraits | Avant | Après |
|---|---|---:|---:|
| Échanger la fin de parcours de deux coéquipiers, preuves pesées sur toute la mi-temps | 4 de 15 à 30 min | 0,932 | 0,933 |
| Pareil, sur cinq matchs | 5 de 32 à 48 min | 0,9315 | 0,9277 |
| Couper aussi les pistes derrière un adversaire (recouvrement de 0,5) | 5 de 32 à 48 min | 0,9315 | 0,9274 |
| Neuf découpes des pistes (recouvrement, trou, durée) | 4 de 15 à 30 min | 0,932 | 0,930 à 0,933 |

- **Rien n'est gardé.** Les découpes se valent. L'échange de fins de parcours ne change rien sur quatre matchs et fait
  perdre 2 points sur le cinquième (128058 : 0,938 -> 0,919).
- **Six remplacements simulés d'un coup** (joueurs retirés avant ou après un instant tiré au hasard) : 0,924 à
  0,930. Le remplacement seul n'explique donc pas le cas de 132877.
- Dans la plupart des changements de joueur à l'intérieur d'une piste, le joueur est caché par un **adversaire** et
  le suivi repart sur un coéquipier voisin. Couper à cet endroit crée deux fois plus de morceaux, moins bien réunis.

## 26/12 — SCRUM-203 : second avis réappris, et où le ballon échoue vraiment

### Second avis réappris sur ses vraies erreurs : non retenu

Le réseau de second avis n'avait presque jamais vu de faux ballon dont le détecteur est sûr. Réappris avec 100 814
vignettes de plus (12 tranches de 15 min, 5 matchs d'entraînement ; 118576 gardé pour vérifier). Seul, il progresse
nettement sur 118576 : vrais ballons difficiles acceptés 65 -> 95 %, faux les plus sûrs acceptés 44 -> 24 %.
Dans l'analyse complète (code livré), le gain disparaît :

| Second avis | TeamTrack juste / faux | Passes F1 (4 matchs) | C1, C2 au pixel (justes / faux) |
|---|---:|---:|---:|
| **Actuel** | 87,0 % / 3,2 % | 0,859 | 80 / 0, 72 / 5 |
| Réappris | 87,3 % / 3,6 % | 0,858 | 80 / 1, 70 / 6 |
| Moyenne des deux | 87,4 % / 3,2 % | 0,856 | 80 / 0, 71 / 5 |

### Où le ballon échoue, sur 18 tranches de 15 min

Ballon montré contre position annotée (à moins de 4 m, à 10 images près), à 7 042 événements des 5 matchs
d'entraînement : 86,1 % juste, 8,0 % faux, 6,0 % absent.

| Distance à la touche du fond | Événements | Juste | Faux | Absent |
|---|---:|---:|---:|---:|
| 0 à 2 m | 350 | 42,6 % | 22,9 % | 34,6 % |
| 2 à 4 m | 242 | 68,6 % | 12,8 % | 18,6 % |
| 4 à 8 m | 385 | 77,9 % | 14,0 % | 8,1 % |
| Côté caméra (à plus de 45 m) | 2 329 | 95,0 % | 3,7 % | 1,3 % |

- **La bande de 11 m au fond fait 43 % des erreurs.** Le ballon y fait 5 px de haut, contre 8 à 9 ailleurs.
- **Les filtres n'y sont pour rien** : le bon candidat, quand il existe, traverse tous les filtres.
- **Les absents du fond viennent du détecteur** : bon candidat au-dessus de 0,3 dans 18 % des cas seulement.
- **Une partie des « faux » n'en sont pas** : la moitié sont à 4-6 m (précision de l'annotation), et loin du fond, dans
  78 % des faux à plus de 6 m, le ballon est bien trouvé mais en l'air, donc mal placé au sol.
- **Agrandir plus ne sert à rien** : tuiles de 213 ou 160 px au lieu de 320 sur cette bande, même résultat.

### Identités : contrôle sur cinq vraies secondes mi-temps

Les positions annotées des secondes mi-temps des 5 matchs d'entraînement (45 à 49 min chacune, avec les vrais
remplacements) sont maintenant utilisables. IDF1 en mètres du code livré : **0,859** en moyenne (0,81 à 0,90), contre
0,93 en première mi-temps. L'échange de fins de parcours y fait perdre 1 point (0,846) : piste fermée. La seconde
mi-temps est le point faible des statistiques par joueur, et on a maintenant de quoi régler dessus.

### Actions réapprises sur 32 tranches de match : retenu

Les mêmes quatre petits réseaux (`actions_v3.pt`), appris sur les cinq matchs d'entraînement presque entiers (32 tranches,
dont 15 de secondes mi-temps) et toujours les 7 matchs de Bundesliga.

| | 30 tranches, match retiré : avant | après | 4 mi-temps jamais apprises : avant | après |
|---|---:|---:|---:|---:|
| Passes, précision / rappel | 84,2 / 82,1 % | 85,4 / 82,4 % | 86,8 / 86,4 % | **88,3 / 86,5 %** |
| Passes, bonne équipe | 92,6 % | 93,1 % | 93,0 % | 93,7 % |
| Récupérations, précision / rappel | 47,5 / 28,5 % | 52,9 / 29,6 % | 48,2 / 37,7 % | 51,9 / 36,0 % |
| Tirs justes / annoncés / vrais | 90 / 173 / 158 | 93 / 197 / 158 | 33 / 63 / 56 | 38 / 79 / 56 |
| Buts | 13 / 21 / 22 | 12 / 21 / 22 | 7 / 7 / 8 | 7 / 7 / 8 |
| Sorties | 204 / 371 / 390 | 193 / 315 / 390 | 75 / 126 / 145 | **79 / 120 / 145** |
| Touches | 129 / 168 / 198 | 126 / 165 / 198 | 49 / 59 / 70 | 49 / 60 / 70 |

- Seuils réglés sur les 30 tranches seulement : `tir` 0,2 -> 0,24 et `sortie` 0,15 -> 0,2. Moins de sorties inventées.
- **Tirs : le gain n'est pas net.** Plus de tirs trouvés, mais aussi plus d'annonces fausses.
- **Essayé, sans suite** : faire voter ensemble les anciens et les nouveaux réseaux (passes F1 0,836 contre 0,838).

### Identités : chaque morceau comparé au reste du match, retenu

Sur les secondes mi-temps, les échanges longs se font presque tous entre coéquipiers qui se ressemblent (moins de 0,5 % du
temps entre équipes). Le programme comparait les morceaux deux à deux. Une fois les groupes faits, chaque joueur a
pourtant des centaines de vignettes : `ressembler_au_reste` apprend, dans chaque équipe et sans annotation, ce qui le
distingue de ses coéquipiers, puis donne un avis sur chaque morceau. Un morceau n'est jamais jugé sur ses propres cinq
minutes : une erreur ne peut pas se confirmer elle-même. L'avis s'ajoute aux preuves de `rattacher`, trois tours.

| IDF1 en mètres | avant | après |
|---|---:|---:|
| 5 secondes mi-temps d'entraînement | 0,859 | **0,875** (les cinq montent) |
| 5 premières mi-temps d'entraînement | 0,932 | 0,933 |
| À l'aveugle, 117093, 45 min | 0,907 | **0,928** |
| À l'aveugle, 132877, 45 min | 0,947 | **0,952** |

- Réglé sur les secondes mi-temps d'entraînement : plateau de 0,1 à 0,4 pour le poids, de 120 à 600 s pour les blocs.
- Environ 10 s de calcul de plus par mi-temps, sans carte graphique. Aucun effet sur un extrait de moins de 5 minutes.
- **Reste à faire** : en seconde mi-temps, 6 à 12 % du temps de jeu porte encore le nom d'un autre joueur.

### Fins de parcours échangées après un remplacement : cause trouvée, pas encore de remède

En seconde mi-temps, les longues erreurs restantes naissent aux remplacements : un joueur sort, et ceux qui restent
s'échangent leurs fins de parcours en chaîne (sur 118575, une identité porte le sortant jusqu'à la 12e minute, puis un
coéquipier jusqu'au bout). Essai : à chaque minute, comparer l'apparence moyenne avant et après dans toute l'équipe et
remettre les fins dans l'ordre. Au mieux 0,875 -> 0,881, avec deux corrections justes sur deux mi-temps ; mais la
première correction fausse a presque la même note (48 contre 62). **Non retenu** : le seuil ne tiendrait pas ailleurs.

### Tirs : la règle de vitesse écoute davantage le réseau

Un ballon parti vite vers le but comptait comme un tir dès que le réseau lui donnait 0,02. Ce seuil datait de l'ancien
réseau. Avec `tir_min` à 0,15 et `tir` à 0,2, sur les 30 tranches, match retiré : 96 tirs justes sur 170 annoncés, au lieu
de 93 sur 197 (158 vrais) ; buts inchangés. À l'aveugle, presque rien ne bouge : 39 sur 79 au lieu de 38 sur 79 (56 vrais),
sorties 80 sur 120. Un tir annoncé sur deux reste donc faux : à vérifier sur la vidéo.

## 26/12 — SCRUM-203 : un seul détecteur de ballon, appris sur ses propres erreurs : retenu

Le ballon passait par deux détecteurs dont on faisait la moyenne. `fond_v10.pt` les remplace, avec un seul passage par
image. Il part du second (`universel_v8.pt`) et apprend en deux étapes, sans aucune image des vidéos de mesure :

1. **Ballon lointain ou flou.** Les étiquettes viennent de nos propres trajectoires sur quatre matchs d'entraînement :
   un candidat faible posé entre deux ballons très sûrs est un vrai ballon mal vu (`tuiles_ballon_suivi.py`).
2. **Ses propres erreurs.** Regardés à l'œil, ses faux ballons les plus longs étaient le drapeau du juge de touche. Il
   réapprend avec 6 458 tuiles sans ballon où il s'était trompé, prises sur 30 clips TeamTrack d'entraînement.

Sa confiance est ensuite baissée (`avis.decalage: -0.7`) : seul, il est plus sûr de lui que la moyenne de deux avis.

| Ballon juste / faux / absent (%) | deux détecteurs | un seul |
|---|---:|---:|
| 11 clips TeamTrack de réglage | 87,0 / 3,2 / 9,9 | **89,0** / 3,2 / **7,8** |
| 118576, 16 min, 403 actions | 88,6 / **7,2** / 4,2 | **89,8** / 7,7 / **2,5** |
| À l'aveugle : 117093 et 132877, 2es mi-temps, 24 min, 622 actions | 94,9 / 3,4 / 1,8 | **95,7 / 2,7 / 1,6** |
| À l'aveugle : 6 clips TeamTrack | **91,5 / 3,3** / 5,2 | 91,4 / 5,8 / **2,8** |

- **Le gain est petit et pas uniforme.** Sur les 622 actions, 8 ballons gagnés pour 3 perdus. Sur les 6 clips TeamTrack, il
  invente plus de ballons, presque tout sur deux clips (0540 et 0690). Rien n'a été réglé sur ces clips.
- **118576 n'est pas un match inconnu** : le modèle de départ avait appris sur ses quatre premières minutes. Les 16
  minutes mesurées sont d'autres moments du match.
- C1 au pixel (83 images) : 79 justes, 3 fausses, 1 absente (80 / 0 / 3 avant). C2 (77 images) : 72 / 5 / 0, inchangé.
- **Passes** : F1 0,864 -> 0,887 sur 118576, 0,872 -> 0,895 sur les 24 min à l'aveugle. **Récupérations** : moins bonnes,
  57 vraies seulement sur 118576 (précision 58 -> 39 %, rappel 40 -> 32 %), et 46 / 37 -> 41 / 31 % à l'aveugle. Les réseaux
  d'actions ont appris sur les trajectoires de l'ancien duo : à réapprendre sur les nouvelles.
- **Essayé, non retenu** : le détecteur de l'étape 1 seul (6,0 % de faux sur TeamTrack, le drapeau) ; le duo
  `universel_v8.pt` + étape 1 (87,8 / 5,4 / 6,8 sur TeamTrack, deux fois plus de calcul) ; une baisse de -1,4 (77 % juste).

### Gardiens rangés dans l'équipe adverse sur un extrait court : corrigé

Trouvé en vérifiant le ballon : sur 4 minutes de 117093 (2e mi-temps, 30000 à 36000), les deux gardiens portaient l'équipe
adverse. Le sens du jeu était alors inversé et l'analyse attribuait les actions à la mauvaise équipe.

- **Cause** : la couleur seule confondait les deux maillots (40 000 détections d'un côté, 85 000 de l'autre). L'étape
  suivante corrige les joueurs par l'apparence, mais les gardiens gardaient l'équipe donnée par la couleur.
- **Correction** : le côté de chaque équipe est relu après cette étape, et chaque gardien prend l'équipe qui défend son but.
- La règle du côté regarde aussi la position moyenne de l'équipe au lieu du seul joueur le plus reculé : 6 erreurs sur
  1131 extraits de 30 s au lieu de 18. Seule, elle ne corrigeait pas cet extrait : ma première explication était fausse.

| 6 extraits de 4 min, jamais appris | avant | après |
|---|---:|---:|
| Possession juste | 82,6 % | **97,2 %** |
| Passes, bonne équipe | 78,6 % | **92,0 %** |
| Passes, F1 | 0,895 | 0,890 |

### Buts : plus aucun daté une minute trop tôt

Un but est déduit de l'engagement qui le suit, puis daté par le dernier passage du ballon devant le but. Sur les 24
tranches d'entraînement refaites avec le nouveau ballon, les 13 buts sont trouvés et aucun n'est inventé, mais deux étaient
datés plus d'une minute trop tôt : on cherchait jusqu'à 3 minutes avant l'engagement, et une ancienne action devant le but
passait pour le but. Or l'engagement suit le but de 26 à 45 s. La recherche est ramenée à 60 s (`attente_s`), plus les 15 s
de `retour_s`.

| Écart entre la date trouvée et la vraie | avant (180 s) | après (60 s) |
|---|---:|---:|
| 13 buts, nouveau ballon : à 2 s près | 8 | **9** |
| 13 buts, nouveau ballon : plus grand écart | 84 s | **6 s** |
| 21 buts, ancien ballon : à 2 s près | 12 | **13** |
| 21 buts, ancien ballon : à plus de 10 s | 5 | **1** (14 s) |

- Même résultat à 30, 45 ou 60 s : le réglage n'est pas fragile. Ces deux séries partagent des buts, elles ne s'ajoutent pas.
- Le but de C2, seul but des 4 vidéos de mesure, est inchangé (daté juste).
- **Limite** : si l'engagement tarde plus de 75 s (blessé, longue célébration), le but est daté 31 s avant lui, donc trop
  tard. Les écarts de 2 à 6 s qui restent viennent de frappes non vues.

### Temps et énergie du détecteur unique, serveur calme

V1 (30 s, 750 images), une RTX A4500, 4 processus, sans cache, trois passages de chaque en alternance ; médiane.

| | deux détecteurs | un seul |
|---|---:|---:|
| Temps total | 124,6 s | **88,7 s** (-29 %) |
| dont détection (joueurs et ballon) | 111,7 s | **77,3 s** |
| Énergie | 9,4 Wh | **6,5 Wh** (-31 %) |
| RAM maximale | 2,34 Go | 2,30 Go |

Les trois passages diffèrent de moins de 2 %. Objectif de 10 min pour V1 : tenu, avec un GPU.

### Actions réapprises avec le nouveau ballon : seulement les tirs sont retenus

Les quatre réseaux d'actions avaient appris sur les trajectoires de l'ancien duo. Je refais 24 tranches de 15 à 19 min des
cinq matchs d'entraînement avec le détecteur unique, complète par 8 anciennes, et réapprends avec la même recette
(`actions_v4.pt`). Seuils choisis sur l'entraînement, match retiré : `tir` à 0,24. Règle fixée avant de juger : livrer si,
sur 18 extraits de matchs non appris, ni les passes ni les tirs ne reculent.

| | livré (v3) | réappris (v4) | v3, tirs jugés par v4 (**v5, retenu**) |
|---|---:|---:|---:|
| Entraînement, match retiré, 24 tranches : passes F1 | 0,851 | **0,856** | 0,852 |
| idem : tirs justes / annoncés (111 vrais) | 70 / 144 | 69 / 114 | 67 / **112** |
| 14 extraits de 117093 et 132877, 67 min : passes F1 | 0,880 | 0,881 | 0,881 |
| idem : tirs justes / annoncés (17 vrais) | 14 / 30 | 13 / 20 | 13 / **19** |
| C1, C2, 117093, 132877 (4 min chacun) : passes F1 | **0,890** | 0,877 | **0,890** |

- **v4 seul est écarté** : sur les 18 extraits, les passes font 0,880 contre 0,882. Il ne gagne nettement que sur les tirs.
- **v5** garde donc v3 pour tout et prend la note de tir de v4, dans un seul fichier. Un vrai tir perdu, 11 faux tirs de
  moins. Les 4 vidéos de 4 min sont inchangées.
- **À lire avec prudence** : v5 est un second essai jugé sur les mêmes extraits, avec 17 tirs seulement. L'entraînement va
  dans le même sens. À confirmer sur d'autres extraits.
- **Récupérations** : aucun progrès, environ 3 sur 10 trouvées. Les anciennes trajectoires n'expliquaient donc pas leur
  baisse avec le nouveau ballon.
- **Essayé, non retenu** : la moyenne des huit réseaux (0,856, comme v4 seul).

### Récupérations : la règle d'enchaînement effaçait les vrais changements d'équipe

Pour choisir qui touche le ballon, le programme mêle la note du réseau et une habitude du jeu : après une passe, c'est un
équipier 4 fois sur 5 (`ENCHAINEMENTS`). Suivie à la lettre, l'habitude l'emportait souvent sur ce que voyait le réseau : 688
récupérations annoncées pour 1 187 vraies sur les 24 tranches d'entraînement. Elle ne compte plus que pour 0,4
(`FORCE_ENCHAINEMENTS`), valeur choisie sur l'entraînement, match retiré.

| Récupérations justes / trouvées, à 2 s près | avant | après |
|---|---:|---:|
| Entraînement, 24 tranches, match retiré | 51 / 30 % | 50 / **37 %** |
| 14 extraits de 117093 et 132877, jamais appris, 67 min | 47 / 38 % | **50 / 44 %** |
| Mêmes extraits : passes données à la bonne équipe | 91,9 % | **92,7 %** |

- Le rappel monte sur chacun des 5 matchs d'entraînement et ne baisse sur aucun des 14 extraits, ni sur C1, C2 et les deux
  autres vidéos de 4 min (132877 : 36 -> 64 %). Passes, possession, tirs, buts et sorties ne bougent pas.
- **La mesure est sévère.** Nous datons la récupération au premier contact, l'annotation à la première action qui suit : à 5 s
  près, 71 % des récupérations annoncées sur l'entraînement étaient justes, avant ce réglage. Et 38 % des récupérations annotées
  sont reperdues ou sorties aussitôt (contre, tête, dégagement) : ce sont les plus ratées, 18 % trouvées contre 38 % pour les autres.
- **Essayé, non retenu** : une habitude qui dépend du temps écoulé (rien de plus) ; aucune habitude (44 % trouvées, mais 45 %
  justes et bonne équipe à 90,6 %) ; ne compter que les changements où l'équipe garde le ballon (F1 0,33 contre 0,36).

### Confirmation sur 80 minutes nouvelles : récupérations confirmées, tirs en partie, un but mal daté

Les 1res mi-temps de 117093 et 132877 (8 tranches de 10 min, à partir de la 4e minute), jamais apprises ni regardées jusqu'ici.

| | avant (v3, but cherché à 180 s) | v5, but cherché à 60 s | + enchaînement à 0,4 (**livré**) |
|---|---:|---:|---:|
| Passes F1 | 0,875 | 0,874 | 0,874 |
| Passes données à la bonne équipe | 93,9 % | 94,3 % | **94,4 %** |
| Récupérations justes / trouvées | 54 / 37 % | 54 / 37 % | 51 / **47 %** |
| Tirs justes / annoncés (26 vrais) | 20 / 35 | 20 / 32 | 20 / **31** |
| Buts justes / annoncés (4 vrais) | **4 / 4** | 3 / 4 | 3 / 4 |

- **Récupérations : confirmé.** Dix points de plus trouvés, trois points de précision en moins.
- **Tirs : le gain est réel mais plus petit qu'annoncé.** Ici 15 -> 11 faux tirs. Avec les 67 min précédentes : 31 -> 17, donc
  presque moitié moins, et non trois fois moins comme l'écrit le titre du commit `8114018`. Un vrai tir sur 34 est perdu.
- **Un but recule.** Sur 132877, l'engagement vient 122 s après le but : la limite notée plus haut. Le but est trouvé, mais daté
  1 min 31 trop tard. Chercher plus loin seulement si rien n'est trouvé dans les 60 s le rattraperait, mais ramène 1 à 2
  buts sur 13 datés plus d'une minute trop tôt sur l'entraînement. Non retenu : 60 s reste le meilleur choix connu.

### Faux tirs : une touche lancée vers le but n'en est plus un

Sur les 24 tranches d'entraînement (match retiré), 44 tirs annoncés sont faux : surtout des centres (13) et des
passes (11), et 3 touches. Pour ces touches, la note de tir du réseau est presque nulle, mais son refus ne s'appliquait pas : les touches sont ajoutées après lui.
On ne marque pas directement sur une touche : elle ne peut donc plus être un tir. Tirs justes / annoncés : 68 / 112 -> 68 /
**110**, le reste ne bouge pas.

- **Essayé, non retenu** : exiger une note plus forte quand le but est vu sous un angle fermé, d'où partent les centres. Sur 20
  réglages, le F1 des tirs va de 0,595 à 0,633 contre 0,615 sans la règle, et le sens change d'un match à l'autre.
- **Essayé, non retenu** : écarter un tir quand la note « centre » du réseau domine. Sur 18 réglages, F1 de 0,579 à 0,632 : même
  plafond. Les règles n'apportent plus rien aux tirs, la limite est dans ce que le réseau a appris.
- Sur les 43 tirs manqués, le ballon est peu ou mal vu à la frappe 23 fois (moins des trois quarts des images à 1 s près).

### Ballon effacé pendant les arrêts : correction essayée, non retenue

Sur les matchs d'entraînement, 28 % des passes manquées (674) viennent de 211 contacts où le
ballon n'est presque pas montré. Pourtant, dans 91 % de ces cas, le détecteur propose un ballon à
moins de 4 m du vrai. Sur 196 contacts suivis étape par étape, la règle des arrêts de jeu en efface
57, dont 53 avec une confiance d'au moins 0,3.

Correction essayée : dans un passage retiré, garder les images où le ballon est bien vu
(confiance relative d'au moins 0,5).

| | Sans | Avec |
|---|---:|---:|
| Entraînement (24 tranches), F1 des passes | 0,852 | 0,853 |
| Entraînement, récupérations trouvées | 37,6 % | 38,5 % |
| Entraînement, ballon juste / faux aux événements | 88,0 / 8,1 % | 88,9 / 8,5 % |
| Jamais appris (22 extraits), F1 des passes | 0,877 | 0,877 |
| Jamais appris, tirs justes / annoncés (43 vrais) | 33 / 50 | 32 / 49 |
| Jamais appris, ballon juste / faux aux événements | 93,1 / 4,6 % | 93,4 / 5,1 % |

Lecture : sur les matchs jamais appris, le ballon est un peu plus souvent montré, mais plus souvent
faux aussi, et les actions n'y gagnent rien. C1 et C2 au pixel ne changent pas. Sur TeamTrack, un
clip passe de 3,3 à 4,1 % de faux ballons. La priorité est de ne pas se tromper de ballon : la règle
reste telle quelle.

Autres essais, non retenus :

- Desserrer le filtre des ballons incertains ou le coût d'une trajectoire (13 réglages,
  entraînement) : au plus 95,8 % de ballons justes au lieu de 94,4 %, mais 1,8 % de faux au lieu de
  1,2 % et 27 % d'images avec un ballon inventé pendant les arrêts au lieu de 21 %.
- Accepter plus facilement une passe quand le ballon est caché : au mieux +0,002 de F1.
- Réseaux d'actions spécialisés dans les tirs (tirs pesés 4 fois plus, fenêtres centrées sur les
  tirs, autres graines) : F1 des tirs de 0,612 à 0,630 contre 0,615, dans l'écart entre graines.
  Un vote de 8 réseaux donne 32 tirs justes sur 50 sur les 22 extraits jamais appris, contre 33
  sur 50.

### Le ballon jugé dans l'image : la mesure en mètres exagérait les faux

Le tableau ci-dessus juge le ballon en mètres (faux à plus de 4 m de l'annotation). Dans l'image,
sur les 669 faux de l'entraînement, 532 sont pourtant tout près du vrai ballon. La caméra est
rasante : au fond du terrain, quelques pixels de hauteur font plusieurs mètres.

Nouvelle mesure : l'écart dans l'image, ramené à l'échelle du lieu. Juste à moins de 2 m, à ± 10
images de l'événement. Hors sorties et touches, où le ballon est en main ou hors du terrain.

| Ballon pendant le jeu | Juste | Faux | Absent |
|---|---:|---:|---:|
| Entraînement (7 731 événements) | 94,9 % | 2,4 % | 2,7 % |
| Jamais appris (3 407 événements) | 96,7 % | 2,0 % | 1,3 % |

Le seuil compte : sur les matchs jamais appris, 9,0 % des ballons sont à plus de 1 m et 0,6 % à
plus de 4 m. Points faibles, avec peu d'exemples : les têtes (3 faux sur 5), les contres (6 sur 52)
et les tirs (4 sur 36). Aux sorties, 48 % des ballons sont à plus de 2 m de l'annotation.

La correction des arrêts reste écartée : dans l'image aussi, les faux augmentent un peu (4,2 à
4,6 % sur tous les événements jamais appris) et les actions n'y gagnent rien.

**Position en mètres.** Le bas de notre boîte tombe au niveau des pieds du joueur qui conduit le
ballon (écart médian de 0 à 0,4 m en profondeur). L'annotation place le ballon plus loin que ces
pieds : 0,6 à 2,6 m sur l'entraînement, 0,5 à 1,3 m sur les matchs jamais appris. Projeter le
centre de la boîte rapprocherait de l'annotation, mais écarterait le ballon des pieds : non retenu.

### Récupérations : d'où viennent les manquées, et seuils de contact non retenus

Sur l'entraînement (24 tranches, match retiré), 745 récupérations sur 1 187 sont manquées. En regardant les deux
contacts qui entourent chacune :

| Cause | Nombre |
|---|---:|
| Au moins un contact non vu | 410 |
| Contact donné à la mauvaise équipe, l'autre étant vu | 292 |
| Deux contacts bons, récupération ratée quand même | 43 |

- **La date n'est pas la cause.** Jugées entre la dernière action d'une équipe et la première de l'autre (± 1 s, bonne
  équipe exigée), elles ne sont pas meilleures : 45 % justes et 34 % trouvées, contre 50 et 37 % à 2 s près.
- **Seuils plus bas.** Les seuils `conduite` et `defense` avaient été choisis pour les passes. Grille de 29 réglages sur
  l'entraînement ; retenu pour le contrôle : 0,2 et 0,1, qui annonce autant de récupérations qu'il y en a de vraies.

| | Livré (0,3 et 0,35) | Essai (0,2 et 0,1) |
|---|---:|---:|
| Entraînement : justes / trouvées, F1 | 50 / 37 %, 0,427 | 47 / 49 %, 0,481 |
| Jamais appris (22 extraits) : justes / trouvées, F1 | 50 / 45 %, 0,474 | 44 / 53 %, 0,480 |
| dont 117093, F1 | 0,445 | 0,416 |
| dont 132877, F1 | 0,503 | 0,547 |
| Jamais appris : conduites justes / annoncées (1 406 vraies) | 871 / 952 | 1 066 / 1 269 |
| Jamais appris : passes, F1 et bonne équipe | 0,877 et 93,7 % | 0,879 et 93,2 % |

Lecture : le gain de l'entraînement ne se retrouve pas. On échange des récupérations justes contre des fausses, et un
match sur deux recule. **Non retenu.** Les conduites, elles, y gagnent : piste à part, si on les veut plus complètes, avec
des seuils bas pour elles seules. Pour les récupérations, il faut mieux voir les contacts dans les duels.

### Conduites de balle : 71 % trouvées au lieu de 60 %

Deux nombres de la configuration étaient trop prudents : la note à partir de laquelle un contact compte comme une conduite
(`actions.reseau.conduite`, 0,3 -> 0,22) et la durée minimale (`actions.conduite_s`, 0,6 -> 0,3 s). Choix fait sur
l'entraînement, gain sur chacun des 5 matchs quand il est retiré (réglages voisins : 0,698 -> 0,734). Une conduite est juste
si son début est à moins de 1 s de l'annotation, avec la bonne équipe ; au hasard, le F1 serait de 0,13.

| 22 extraits jamais appris | avant | après (**livré**) |
|---|---:|---:|
| Conduites justes / trouvées (1 406 vraies) | 89 / 60 % | 81 / **71 %** |
| Conduites, F1 | 0,717 | **0,756** |
| dont 117093 / 132877, F1 | 0,689 / 0,744 | 0,734 / 0,778 |
| Passes, F1 | 0,877 | 0,878 |
| Passes données à la bonne équipe | 93,7 % | 93,2 % |
| Récupérations justes / trouvées | 51 / 46 % | 49 / 48 % |
| Tirs justes / annoncés (43 vrais) | 33 / 50 | 33 / 50 |

- Mieux sur 17 extraits, moins bien sur 5. Buts et touches identiques.
- **Le prix** : un demi-point de passes données à la mauvaise équipe, et les récupérations de 117093 reculent (F1 0,462 ->
  0,429) quand celles de 132877 montent (0,498 -> 0,535).
- **À lire avec prudence** : ces extraits avaient déjà servi à juger un réglage voisin (conduite 0,2, défense 0,1).

### Contacts donnés à la mauvaise équipe : la distance au ballon n'aide pas

Sur l'entraînement, 594 contacts trouvés sur 6 760 sont donnés à la mauvaise équipe (8,8 %). Dans 58 % de ces cas, le joueur
le plus proche du ballon est pourtant de la bonne équipe. Essai : multiplier la note de chaque joueur par exp(-d), où d est
sa distance au ballon en plus du plus proche, en tailles de joueur (24 réglages).

| Avant -> après | Passes à la bonne équipe | Récupérations, F1 |
|---|---:|---:|
| Entraînement (24 tranches) | 92,1 -> 92,5 % | 0,449 -> 0,457 |
| Jamais appris (22 extraits) | 93,2 -> 93,2 % | 0,483 -> 0,485 |
| C1 | 81,0 -> 78,6 % | 0,452 -> 0,424 |
| C2 | 89,8 -> 87,8 % | 0,593 -> 0,480 |

**Non retenu** : 4 extraits mieux, 4 moins bien, 14 égaux. Trois essais sur les contacts sont faits (seuils, conduites,
distance) : seul celui des conduites tient. Les réglages autour du réseau sont au bout ; la suite demande un réseau qui voie
mieux les duels.

## 30-31/12 - La caméra de 132831 bouge avec le vent (SCRUM-203)

Point de départ : le banc d'essai de Thibault (branche SCRUM-198) trouve 27,6 joueurs par image sur la 2e mi-temps de
132831, contre 19 à 22 partout ailleurs. Cause : ce n'est pas la détection. Le mât de la caméra oscille dans le vent, de
plusieurs dizaines de pixels en quelques secondes. Notre calibration le suppose immobile : au fond du terrain, les
remplaçants qui s'échauffent derrière la ligne sont projetés sur le terrain.

Mesure sur 9 matchs : 8 restent sous 2 px, 132831 va jusqu'à 90 px dans les rafales.

### Ce qui est ajouté

1. **Suivi du décor** (`terrain/stabilite.py`) : 24 images de contrôle ; sous 3 px, rien ne change. Au-delà, le décor est
   suivi cinq fois par seconde et les boîtes sont ramenées dans une image de référence avant la projection. Les boîtes du
   résultat restent à leur place dans la vidéo. Chaque image est cherchée à partir de la précédente : depuis la référence
   seule, 1 % des images décrochaient dans les rafales (saut de 193 px, 88 px en vrai). Erreur restante sur des points mis de côté : 0,8 px (16 px de mouvement).
2. **Recalage de la caméra** (`lignes.tourner_sur_image`) sur le terrain vide stabilisé. Partie de trois images prises à
   des moments différents, la calibration retombe sur la même erreur (1,4 m), contre 2,0, 4,9 et 6,7 m sans recalage.
3. **Une caméra par moitié d'image** (`lignes.raccorder`) : ce panoramique est l'assemblage de deux caméras, et les lignes
   sautent de 9 px au milieu, soit 4 m au fond du terrain. Gardée seulement si les lignes collent nettement mieux.
   Erreur moyenne sur 8 repères du terrain : 2,0 m, puis 1,2 m avec une seule caméra recalée, puis **0,7 m** avec deux
   (au pire : 5,6 -> 1,4 m).

La vérité du dataset (GSR) a elle aussi été calculée caméra immobile : elle se trompe de 3,4 m (médiane) pendant ce passage.
`eval/stabiliser_gsr.py` la corrige du même mouvement. **Limite** : cette vérité corrigée utilise notre suivi de caméra ;
elle juge bien qui est un joueur, moins bien la précision en mètres. Les repères du terrain, eux, sont indépendants.

### Résultats sur 132831

| | C2 (4 min) | fin de 1re mi-temps (4 min) | début de 2e mi-temps (5 min) |
|---|---:|---:|---:|
| Mouvement de la caméra | 16 px | 88 px | 92 px |
| Joueurs trouvés par image (22 vrais) | | 28,0 -> **20,5** | 27,1 -> **21,7** |
| Joueurs à moins de 4 m : justes / trouvés | | 39 / 50 -> **91 / 84 %** | 48 / 59 -> **91 / 90 %** |
| Erreur de position médiane | 1,84 -> **1,12 m** | 3,2 -> 1,3 m | 3,1 -> 1,4 m |
| IDF1 en pixels, sans / avec arbitres | 92,6 / 84,6 -> **95,6 / 88,6 %** | | |
| Passes, F1 | 0,845 -> 0,833 | 0,797 -> 0,826 | 0,822 -> **0,872** |
| Passes à la bonne équipe | 89,8 -> 94,0 % | 89,4 -> 86,0 % | 95,0 -> 98,5 % |
| Passes au bon joueur | 81,6 -> 90,0 % | | |
| Possession juste | 94,1 -> 95,4 % | 86,5 -> 90,7 % | 92,6 -> 91,8 % |
| Sorties justes / annoncées / vraies | 0 / 3 / 4 -> 2 / 6 / 4 | | 4 / 4 / 6 -> 4 / 9 / 6 |
| Ballon inventé pendant les arrêts | 28 -> 31 % | | 41 -> **14 %** |
| Tirs et buts justes | aucun | 0 tir sur 4, but annoncé au mauvais moment | 0 -> **1 tir et 1 but**, tous justes |

- Les trois extraits réunis (196 passes) : F1 **0,82 -> 0,85**. Sur C2 seul, une passe juste de plus et trois fausses de plus.
- **Moins bien** : ballon montré sur 87 % des images de C2 au lieu de 91 %, cinq sorties annoncées en trop en 2e mi-temps, et
  un joueur de C2 dont la distance est fausse de 27 % (6,8 % au pire avant ; médiane inchangée, 1,8 %).

### Les autres vidéos ne changent pas

C1, 4 min de 117093 et un clip TeamTrack : résultats identiques au chiffre près. Calibration automatique : identique.

### Essayé et écarté

- Rotation seule pour décrire le mouvement : 1,9 px d'erreur au lieu de 0,6 à 0,8 (l'image est assemblée et déformée).
- Une seule caméra recalée sur tout le terrain : fausses sorties de balle au fond (9 annoncées pour 4 vraies sur C2).
- Deux moitiés réglées sans rappel : jusqu'à 32 px de glissement là où aucune ligne ne retient la caméra.

**Reste à faire** : une caméra qui pivote ou zoome pour suivre le jeu n'est toujours pas prise en charge.

### Caler toutes les caméras sur les lignes : non retenu

Les autres panoramiques ont la même couture au milieu. Recaler chaque caméra sur les lignes, puis une caméra par moitié,
fait passer l'écart aux lignes blanches de 2,1-2,5 px à 0,8 px (117093, 128057, 132877). Sur les 22 extraits jamais appris,
rien ne bouge : passes F1 0,878 -> 0,877, récupérations identiques, sorties justes / annoncées 68 / 102 -> 67 / 96, tirs
33 / 50 -> 31 / 51. **Non retenu** : la calibration fournie suffit quand la caméra ne bouge pas.

### L'écart de 27 % en distance sur C2 vient de la vérité

Pour ce joueur, la vérité du dataset compte 247 m et nous 180. Elle est calculée caméra immobile : le balancement y devient
des pas. Contre la vérité corrigée du mouvement, l'écart maximal passe de 16 à 14 % avec la caméra suivie.

## 31/12 - Un réseau regarde l'image autour du ballon (SCRUM-203)

Dans un duel, les trajectoires ne disent pas qui a touché le ballon : les récupérations restaient justes une fois sur deux.
Un second réseau (`actions/regard.py`) regarde l'image autour du ballon, 12,5 fois par seconde, agrandie à la taille des
joueurs, avec les boîtes de chaque équipe dessinées. ResNet-18 pré-entraîné, relié dans le temps, 12,7 M de paramètres,
4 000 pas, 20 min sur une A4500. Il apprend sur 5 matchs (30 tranches, 7 h 56), jamais sur ceux de mesure.

### Jugé sur des matchs retirés un par un (24 tranches, 5 matchs)

| | Trajectoires | Image seule | Les deux (30 % d'image) |
|---|---:|---:|---:|
| Passe, F1 du contact | 0,841 | 0,838 | **0,861** |
| Conduite | 0,763 | 0,751 | 0,777 |
| Touche | 0,714 | 0,738 | 0,766 |
| Centre | 0,593 | 0,575 | 0,658 |
| Tir | 0,523 | 0,368 | 0,565 |
| Sortie | 0,319 | 0,292 | 0,355 |
| Équipe qui touche le ballon | 87,0 % | 90,5 % | 90,8 % |

Mélange simple : 40 % d'image dans les notes, et l'équipe vue dans l'image multiplie la chance de chaque joueur. Large
plateau (30 à 50 %, poids de l'équipe dès 1,5). Les seuils des contacts restent au mieux à leur valeur d'avant.

La possession des équipes se lit maintenant dans les contacts, et non plus dans la distance au ballon : 94,4 -> 96,3 %
sans l'image, 97,8 % avec. On la connaît sur 88 % du temps de jeu au lieu de 84 %.

### Contrôle sur les matchs jamais appris (117093 et 132877, 22 extraits, 2 h 27)

| | Avant | Avec l'image |
|---|---:|---:|
| Passes, F1 | 0,878 | **0,891** |
| Passes à la bonne équipe | 93,2 % | **95,6 %** |
| Possession juste | 95,6 % | **98,2 %** |
| Récupérations annoncées justes / vraies trouvées | 48,7 / 47,9 % | **56,9** / 48,7 % |
| Tirs justes / annoncés / vrais | 33 / 50 / 43 | 33 / 47 / 43 |
| Buts | 6 / 7 / 7 | 6 / 7 / 7 |
| Sorties | 68 / 102 / 115 | 67 / 98 / 115 |
| Touches | 39 / 50 / 54 | 39 / 51 / 54 |

C1 (47 passes) : F1 0,848 -> 0,863, bonne équipe 81 -> 88 %, mais possession 94,9 -> 93,7 % et connue sur 69 % du temps au
lieu de 83. C2 (60 passes) : F1 0,833 -> 0,838, possession 95,4 -> 98,3 %, bon joueur 90 -> 86 %, récupérations justes
64 -> 50 % (une dizaine de cas). Sur 4 min, un écart de quelques points tient à deux ou trois actions.

**Coût** : 9 s et 0,9 Wh pour 4 min de vidéo sur une A4500 (2 réseaux) ; sans GPU, 43 s pour 30 s de vidéo (4 cœurs).

### Essayé et écarté

- **Fusion apprise** : le réseau des trajectoires relit les notes de l'image. Moins bon que le mélange simple (passes F1 0,864
  contre 0,869, récupérations 0,42-0,45 contre 0,48, 188 tirs annoncés pour 111 vrais). Trop peu de matchs pour l'apprendre.
- **Seuil des conduites plus bas** (0,17) : récupérations 0,48 -> 0,50, mais 59 % des conduites annoncées justes au lieu de 75.

**Ce qui reste faible** : sur 510 récupérations manquées, 306 n'ont aucun contact annoncé (contres, ballons à peine touchés).
Une passe manquée sur quatre a lieu quand le ballon n'est pas vu du tout. Le bon joueur : 75 à 86 %.

## 31/12 - Match de nuit 117092 : la caméra se recalait 20 m à côté (SCRUM-203)

117092 est le dernier match d'entraînement jamais utilisé, le seul de nuit. Sur ses 4 minutes annotées, les joueurs sont
trouvés comme en plein jour (rappel 98,6 %, précision 99,9 %), mais tout était faux sur le terrain.

**Cause** : la nuit, le suivi du décor voit 5 px de mouvement. La caméra était donc jugée mobile, puis recalée sur les
« lignes » de l'image, en fait des reflets : 160 px d'écart. L'écart aux lignes ne le montre pas (4,3 px, mieux que la bonne
caméra). La part des lignes en commun, si : 0,40 sur 132831 où le recalage est juste, 0,02 ici.

**Corrections** :
- sous 0,2 de lignes en commun, `tourner_sur_image` renonce et la calibration fournie est gardée ;
- pour ce match, seuls 29 des 65 points fournis servent : ceux où deux lignes se croisent. Les autres, le long des
  touches, ne correspondent à aucune marque et sont mal espacés.

| 4 min de nuit | Avant | Après |
|---|---:|---:|
| Ballon, écart médian à la vérité | 21,0 m | **2,0 m** |
| Passes, F1 | 0,553 | **0,693** |
| Ballon inventé pendant les arrêts | 75 % | **12 %** |

Les autres matchs ne changent pas. **Reste** : le ballon n'est bien placé qu'à 63 % des actions, bien moins que de jour. Des
lumières derrière le terrain sont prises pour lui, et aucun match de nuit n'a servi à l'apprentissage.

### Une faute n'est pas une sortie : mesure corrigée

SoccerTrack v2 note OUT quand le ballon sort, mais aussi quand l'arbitre arrête le jeu : quand un coup franc suit, le ballon est
à 16 m des lignes (médiane, 104 cas). Ces arrêts comptaient comme des sorties manquées. Les coups francs sont maintenant
comptés à part. Sur les 22 extraits jamais appris : sorties 64 justes sur 98 annoncées et 91 vraies (70 % trouvées, et non 58),
coups francs 8 sur 13 et 25 vrais.

### Le bon joueur : 91 %, et non 75 à 86 %

Les anciens chiffres venaient de C1 et C2 (quelques dizaines de passes). Sur les 22 extraits, chaque piste reçoit le nom du
joueur annoté le plus souvent près du ballon quand elle est la plus proche : 91,3 % des actions sont au bon joueur (89,8 % sur les
5 matchs d'entraînement, retirés un par un). La moitié des erreurs sont des erreurs d'équipe.

### Essayé et écarté (réseau d'images, matchs retirés un par un)

| Essai | Résultat |
|---|---|
| Image deux fois plus large autour du ballon | passes F1 0,869 seule, 0,878 avec l'autre, contre 0,882 |
| Deuxième lecture en miroir | passes F1 0,872 contre 0,871, pour deux fois plus de calcul |
| Fautes apprises à part des sorties | sorties 77 / 114 contre 77 / 121 ; 30 fautes, presque aucune reconnue |
| Sorties imposées par la remise en jeu qui suit | 11 justes de plus, mais 28 fausses de plus |

**Plus de matchs aide encore** : en apprenant sur 2 matchs au lieu de 4, les passes ne bougent pas (0,881), mais les tirs justes
tombent de 46 à 36 (71 vrais) et les sorties de 113 à 84 (162 vraies).

**Autres caméras** : sur 6 clips TeamTrack jamais regardés, 35 contacts jugés à l'œil, la bonne équipe presque à chaque fois.

## 31/12 - Le ballon de nuit, et tout réappris avec six matchs (SCRUM-203)

Le détecteur, le vérificateur et les réseaux d'actions n'avaient jamais vu de match sous les projecteurs. Ils apprennent
sur la 1re mi-temps de 117092 et sont jugés sur la 2e, jamais apprise : trois fenêtres de 4 minutes, 310 actions, 169 passes.

### D'où venaient les erreurs

- **Le vérificateur** : de nuit, il acceptait 67 à 87 % des faux ballons nets, contre 0,5 à 2 % de jour. Réappris, il en
  accepte 6 % sur une fenêtre laissée de côté, mais garde 91 % des vrais au lieu de 96.
- **Le détecteur** : sur 4 minutes de la 1re mi-temps, aucun candidat près du vrai ballon dans 29 % des actions.

### Le ballon, aux 310 actions de nuit

| | À moins de 4 m | Faux | Absent | Passes, F1 |
|---|---:|---:|---:|---:|
| `fond_v10` + ancien vérificateur (avant) | 71,6 % | 20,0 % | 8,4 % | 0,664 |
| `fond_v10` + `verificateur_v2` | 75,5 % | 6,5 % | 18,1 % | 0,774 |
| `fond_v11` + ancien vérificateur | 81,3 % | 16,1 % | 2,6 % | 0,768 |
| `fond_v11` + `verificateur_v2` | 81,9 % | 14,2 % | 3,9 % | 0,822 |
| **`fond_v12` + `verificateur_v2`** | **81,0 %** | **11,6 %** | **7,4 %** | **0,820** |

`fond_v11` = `fond_v10` + 4 201 ballons de nuit, 4 époques. `fond_v12` = pareil, avec les images de TeamTrack en double et
un pas de 2e-4 au lieu de 5e-4, pour ne rien oublier. 37 min et 289 Wh sur une A4500. Les deux se valent de nuit et sur
TeamTrack ; v12 est retenu parce qu'il perd moins sur C2 (passes F1 0,820 contre 0,776, et 0,838 avant).

### Avec les réseaux d'actions réappris (`actions_v7`, `regard_v2`)

| | Jour, avant | Jour, après | Nuit, avant | Nuit, après |
|---|---:|---:|---:|---:|
| Passes, F1 | 0,891 | 0,893 | 0,664 | **0,847** |
| Passes annoncées justes / vraies trouvées | 90 / 88 % | 90 / 89 % | 76 / 59 % | **88 / 82 %** |
| Passes à la bonne équipe | 95,6 % | 95,9 % | 93,8 % | 94,8 % |
| Possession juste | 98,2 % | 98,5 % | 95,9 % | **99,1 %** |
| Récupérations justes / trouvées | 57 / 49 % | 58 / 51 % | 63 / 43 % | 62 / 50 % |
| Tirs justes / annoncés / vrais | 33 / 47 / 43 | 32 / 50 / 43 | 0 / 1 / 5 | **3 / 5 / 5** |
| Buts | 6 / 7 / 7 | 6 / 7 / 7 | 0 / 0 / 1 | 0 / 0 / 1 |
| Sorties | 64 / 98 / 91 | 59 / 97 / 91 | 1 / 12 / 5 | 2 / 3 / 5 |
| Touches | 39 / 51 / 54 | 40 / 51 / 54 | 0 / 0 / 3 | 1 / 1 / 3 |

Jour : les 22 extraits jamais appris de 117093 et 132877, 2 h 27. **De jour, rien ne change vraiment** : +0,001 sur les
passes (entre -0,003 et +0,005 en retirant les extraits au hasard), 5 sorties justes de moins. Tout le gain est de nuit.
Bon joueur : 91,1 % (91,3 avant).

Quatre combinaisons de réseaux ont été comparées sur ces mêmes extraits ; elles se tiennent à 0,005 près de jour. La
dernière est gardée parce que tous ses réseaux ont appris les six matchs, pas pour cet écart.

C1 (47 passes) : F1 0,863 -> 0,854, possession 93,7 -> 95,3 %, récupérations justes 64 -> 39 %. C2 (60 passes) : F1
0,838 -> 0,817, possession inchangée. Sur 4 minutes, un point tient à une action ; la baisse des récupérations de C1 ne se
retrouve pas sur les 22 extraits.

### Autres caméras : 17 clips TeamTrack

| Ballon juste / faux / absent (%) | v10 | v12 + `verificateur_v2` |
|---|---:|---:|
| 6 clips jamais regardés | 91,4 / 5,8 / 2,8 | 90,8 / 4,8 / 4,3 |
| 11 clips de réglage | 89,0 / 3,2 / 7,8 | 88,4 / 3,7 / 7,9 |

Deux clips de réglage perdent 4 points chacun, les autres bougent peu. Sur l'un, le modèle suit pendant une seconde un ballon
de réserve posé près d'un corner. Même erreur sur C2, avec les ballons des remplaçants derrière la ligne.

### Essayé et écarté

- **Moyenne des poids v10 et v11** : 84 % de ballon juste sur trois clips TeamTrack, contre 89.
- **Éclaircir, débruiter ou renforcer le contraste** des images de nuit sans réapprendre : +4 points de ballons bien notés
  au mieux.
- **Autre dosage entre détecteur et vérificateur** (`avis.decalage`), réglé en décembre pour l'ancien couple. Rejoué sur
  7 clips TeamTrack de réglage et 8 minutes de 118576 (178 actions) :

  | `decalage` | TeamTrack, juste / faux / absent (%) | 118576, juste / faux / absent (%) | Récupérations justes |
  |---|---:|---:|---:|
  | **-0,7 (gardé)** | 84,3 / 4,5 / 11,2 | 76,4 / 17,4 / 6,2 | 66 % |
  | -0,2 | 84,8 / 5,0 / 10,2 | 77,5 / 17,4 / 5,1 | 62 % |
  | 0,3 | 85,8 / 6,5 / 7,7 | 77,0 / 18,5 / 4,5 | 45 % |

  Le ballon est un peu plus souvent là, mais plus souvent faux : sur un clip, les faux passent de 2 à 15 %. Pas essayé sur
  les extraits de mesure. Plus bas (-1,2 et -1,7), le ballon juste chute dès les premiers clips.

### Ce qui reste

- **Tirs** : sur les matchs d'entraînement retirés un par un, 55 tirs sur 111 manquent. Dans 29 cas, le ballon n'est plus vu
  après la frappe : sur les images regardées, la foule devant le but le cache même à l'œil.
- **Un seul match de nuit** dans nos données : apprentissage et mesure viennent du même stade et de la même caméra, à une
  mi-temps d'écart. Un autre stade éclairé peut donner moins bien.

## 31/12 (soir) - Ballon en l'air et sauts du ballon (SCRUM-203)

### Le ballon sautait sur un ballon de réserve : corrigé

En regardant les 38 passages où le ballon affiché bondit au loin puis revient (167 min de résultats) : ballon de réserve
derrière la ligne, gant du gardien, chaussure blanche, main de l'arbitre, drapeau du juge de touche. Leur point commun : le
ballon y reste sur place moins de 3 s, puis revient d'un bond impossible (plus de 300 px).
`ballon.sans_allers_retours` retire ces candidats et refait la trajectoire. 43 passages changent (1 065 images) ; à l'œil,
le vrai ballon est retrouvé partout sauf un doute (132877, image 20 660, gardien en rose).

| | Avant | Après |
|---|---:|---:|
| Passes, F1, 11 extraits de jour touchés | 0,877 | 0,880 (entre +0,001 et +0,007) |
| Passes, F1, 2 extraits de nuit touchés | 0,865 | 0,870 |
| C2 : passes F1 / possession juste | 0,817 / 98,4 % | 0,826 / 97,0 % |
| 6 clips TeamTrack jamais regardés, juste / faux / absent (%) | 90,8 / 4,8 / 4,3 | 91,0 / 4,7 / 4,4 |

### Ballon en l'air : la pesanteur le remet à sa place

Aux actions annotées, la plupart des grosses erreurs qui restent (plus de 10 m) sont de vrais ballons bien vus, mais en
l'air : vus par la caméra, ils se projettent bien plus loin au sol.

`trajectoires/vol.py` : entre deux joueurs qui touchent le ballon, sa place au sol est une ligne droite. L'écart entre
cette ligne et le regard de la caméra donne la hauteur du ballon. Si cette hauteur suit la pesanteur (à 35 cm près, un
rebond permis), c'était bien un vol, et la ligne droite remplace la projection. La place de la caméra se lit dans la
calibration (les colonnes de l'image se croisent au sol sous elle, à 3 cm près) et sa hauteur dans la taille des joueurs :
7,8 à 8,0 m sur sept matchs de jour, 8,5 m sur le match de nuit.

Sur 4 matchs d'entraînement, 268 vols, 7 254 images, contre la position fournie :

| | Avant | Après |
|---|---:|---:|
| Écart médian | 4,9 m | **2,0 m** |
| À plus de 10 m | 25,4 % | **6,1 %** |
| À moins de 4 m | 43 % | **76 %** |

La position fournie est elle-même décalée d'environ 1,4 m sur ces matchs, et droite entre deux actions : elle ne juge pas
la hauteur, seulement les deux bouts du vol.

Essayé et écarté :

| Essai | Résultat |
|---|---|
| Vol calculé en 3D entre deux cassures, sans les contacts | un ballon qui roule passe pour un vol ; écart médian 6,4 m après, contre 2,5 avant |
| Pareil, en exigeant la courbure d'une chute | 5,3 m après, contre 3,6 avant |
| Cassures près d'un joueur en plus des contacts du réseau | 4 fois plus de vols, mais 4,1 m après, contre 3,8 avant |
| Freinage de l'air | 1,91 à 1,96 m après, contre 1,98 sans : une constante de plus pour rien |
| Vol qui ignore un ou plusieurs contacts | un vol de moins, rien de gagné |

Contrôle sur les 22 extraits de jour et 3 de nuit jamais appris (152 vols avec C1 et C2), images changées seulement :

| | Jour, avant | Jour, après | Nuit, avant | Nuit, après |
|---|---:|---:|---:|---:|
| Images | 3 199 | | 394 | |
| Écart médian | 5,5 m | **1,8 m** | 2,3 m | 1,5 m |
| À plus de 10 m | 30,6 % | **5,8 %** | 0 % | 3,8 % |
| À moins de 4 m | 40,5 % | **78,9 %** | 71,6 % | 80,5 % |

Actions, avec les deux corrections du ballon, contre la version poussée ce midi :

| | Avant | Après |
|---|---:|---:|
| Passes, F1, 22 extraits de jour | 0,893 | **0,896** (entre +0,001 et +0,006) |
| Passes, F1, 3 extraits de nuit | 0,847 | 0,851 |
| Récupérations, précision / rappel (jour) | 0,576 / 0,505 | 0,585 / 0,500 |
| Tirs justes / annoncés / annotés (jour) | 32 / 50 / 43 | 33 / 50 / 43 |

Le ballon est donc mieux placé pour les distances, les cartes et la relecture 2D ; les actions bougent peu, leur réseau
lisait déjà la trajectoire brute.

### Sorties : la mesure est plus sévère que la réalité

94 sorties annoncées à tort sur les matchs d'entraînement, regardées une à une ou par échantillon : 25 sont de vraies
sorties mal datées de 2 à 6 s, 5 des fautes notées OUT, et sur 30 des 69 restantes, 16 sont de vraies sorties jamais
annotées. La vraie précision est donc de 80 à 88 %, et non 66 %.


## 31/12 (nuit) - Réseaux d'actions appris plus longtemps, numéros de maillot (SCRUM-203)

### 20 matchs publics SkillCorner, et trois durées d'apprentissage

`entrainement/skillcorner.py` lit les positions et les possessions de 20 matchs de la ligue australienne (licence MIT) et
les fait passer par la même caméra simulée que les 7 matchs de Bundesliga : 16 400 passes et 530 tirs de plus. Avec ces 27
matchs, le réseau peut apprendre dix fois plus longtemps sans réciter. `actions_v8.pt` réunit des réseaux de 1 500, 5 000 et
15 000 pas.

Les seuils ont été revus sur les cinq matchs d'apprentissage, chacun jugé par des réseaux qui ne l'ont pas vu : `conduite`
0,15, `tir` 0,18, `sortie` 0,16, `image_equipe` 3, `FORCE_ENCHAINEMENTS` 0,2.

Contrôle à l'aveugle, même ballon des deux côtés (`actions_v7.pt` contre `actions_v8.pt`) :

| | Jour, avant | Jour, après | Nuit, avant | Nuit, après |
|---|---:|---:|---:|---:|
| Passes, F1 | 0,896 | **0,912** | 0,851 | **0,876** |
| Récupérations, annoncées justes / vraies trouvées | 58 / 50 % | 57 / **59 %** | | 52 / 60 % |
| Tirs justes / annoncés / vrais | 33 / 50 / 43 | 35 / 54 / 43 | | 1 / 3 / 5 |
| Buts | 6 / 7 / 7 | 6 / 7 / 7 | | |
| Sorties | 58 / 96 / 91 | 61 / 89 / 91 | | 2 / 7 / 5 |

Jour : 22 extraits de 117093 et 132877, mieux sur 20 des 22, gain de 0,011 à 0,020 (95 %). Nuit : 2e mi-temps de 117092.
Sur les deux clips courts : C1 0,845 -> 0,863, mais C2 0,817 -> 0,784 (60 passes, soit deux actions d'écart).

### Numéros de maillot : un piège, puis un vrai lecteur

**Le piège.** Un ResNet18 appris sur 878 000 vignettes de nos cinq matchs semblait bien meilleur que le petit réseau du 24/12 :
76 % des joueurs nommés au lieu de 59 %, chaque match lu par un réseau qui ne l'avait pas appris. Sur les 22 extraits de 117093 et
132877, c'est le contraire : 83 % de numéros justes contre 96 %. Nos cinq matchs se partagent les mêmes équipes : le réseau avait
déjà vu ces maillots, et récitait. Un 35 devenait 55, un 65 devenait 55, un 75 devenait 15.

**Le remède**, en trois parties :

- *d'autres équipes* : SJN-210k (Li et al., 2018 ; Zenodo 14247819, CC BY-SA 4.0), 20 466 numéros portés dans d'autres clubs, et 40 000 numéros
  dessinés sur de vrais dos ;
- *une lecture chiffre par chiffre* : un seul lecteur de chiffres balaie la vignette et ne voit que 33 pixels à la fois. Le
  reste du réseau dit seulement où sont la dizaine et l'unité ;
- *une mesure honnête* : les numéros qu'aucun autre match d'apprentissage ne contient sont comptés à part (« neufs »).

Cinq matchs, chacun lu par un réseau qui ne l'a pas appris, joueurs suivis pendant 4 minutes :

| Lecteur | Joueurs nommés | Numéros justes | « Neufs » justes |
|---|---:|---:|---:|
| ResNet18, nos matchs seuls | 69 % | 96 % | 50 sur 84 |
| Chiffre par chiffre, avec les autres clubs | **77 %** | **99,6 %** | **118 sur 119** |

Contrôle à l'aveugle, 22 extraits de 117093 et 132877, joueurs vus au moins 30 s :

| Lecteur | Joueurs nommés | Numéros justes selon la fiche |
|---|---:|---:|
| Petit réseau du 24/12 | 62 % | 95,6 % (302 sur 316) |
| ResNet18, nos matchs seuls | 69 % | 83,1 % (294 sur 354) |
| `numeros_v3.pt`, `accord` 0,5 | 90 % | 93,7 % (429 sur 458) |
| `numeros_v3.pt`, `accord` 0,6 (retenu) | **82 %** | **96,6 %** (403 sur 417) |

Neuf des 14 derniers faux viennent des fiches, vérifiés à l'œil : le joueur noté 99 dans 117093 porte le 31, le gardien noté 100
dans 132877 porte le 1. Il reste cinq vraies erreurs (80 lu 10, 45 lu 55, 9 lu 8). `accord` 0,6 a été choisi en voyant ce
tableau, car un numéro faux coûte plus cher qu'un numéro absent : à confirmer sur un autre match. Sur C1 et C2, 31 joueurs nommés
sur 44 et 28 justes, contre 20 et 19 avant.

Effet sur le reste : IDF1 en mètres 0,935 au lieu de 0,933, passes F1 0,914 au lieu de 0,912 de jour, 0,874 au lieu de 0,876 de
nuit.

Dans la preuve que deux morceaux sont le même joueur, `redite_numero` passe de 0,3 à 0,15 : IDF1 0,909 au lieu de 0,904 sur dix
mi-temps. Changer aussi `poids_numero` (0,6 à 2,5) ne donne rien de stable.

### Où en sont les identités

Sur cinq secondes mi-temps, 5 à 11 % du temps d'un joueur est compté sous le nom d'un autre. La moitié vient de passages de moins
de 2 s, quand deux joueurs se croisent. Les vrais échanges, de plus de 30 s, ne prennent que 0 à 1,6 % du temps, sauf sur 118577
(4,4 %).

### Réseau d'images centré sur les duels : écarté

Les récupérations restent le point faible, et l'erreur vient des duels : quand le ballon change de camp, la bonne équipe n'est
trouvée que 7 fois sur 10. Un réseau d'images a donc appris avec la moitié de ses fenêtres sur des duels et une perte double sur
l'équipe. Deux matchs retirés (10 extraits) : F1 des passes 0,888 contre 0,893, récupérations 0,522 contre 0,526. Les deux réseaux
ensemble : 0,895 et 0,523. Rien à gagner, `regard_v2.pt` est gardé et les trois autres matchs n'ont pas été appris.

### Essayé et écarté

Réseau des trajectoires, F1 des passes sur les cinq matchs retirés un par un (0,888 aujourd'hui) :

| Essai | F1 | Verdict |
|---|---:|---|
| Notes moyennées sur les 8 symétries du terrain | 0,889 | 8 fois plus lent pour rien |
| Extraits accélérés ou ralentis de 20 % | 0,888 | pareil |
| Réseau deux fois plus large | 0,888 | pareil, tirs moins bons (52 trouvés contre 66) |
| Tous ensemble | 0,888 | pareil |

Ce réseau a atteint son plafond. D'autres matchs annotés aideraient-ils ? Même réseau (5 000 pas, une graine) avec 1, 2 ou 4 de nos
matchs en plus des 27 matchs publics, jugé sur 118575, 118576 et 118578, chacun retiré à son tour. Précision moyenne par action :

| Matchs annotés | Passes, F1 | Tirs | Sorties | Ballons défendus |
|---|---:|---:|---:|---:|
| 1 | 0,867 | 0,39 | 0,35 | 0,10 |
| 2 | 0,879 | 0,46 | 0,38 | 0,13 |
| 4 | 0,878 | 0,47 | 0,43 | 0,17 |

Pour les passes, non : deux matchs suffisent déjà. Pour les actions rares (sorties, interventions défensives), oui : la note monte
encore à chaque match. Le réseau d'images, lui, avait appris sur quatre matchs dans les trois cas : l'effet est donc sous-estimé.

- **Reconnaître un arrêt de jeu** (100 passes fausses sur 460 y tombent) : la note est juste à 76 %, mais là où le réseau voit
  un arrêt il n'annonçait déjà presque aucune passe. Aucun effet, quel que soit le seuil.
- **Sortie déduite de la remise qui suit**, datée par la note et le délai habituel : 8 sorties justes de plus, 16 à 24 fausses de
  plus. Même équilibre qu'avant.
- **Récupérations « durables »** (l'équipe garde le ballon 2, 3 ou 5 s) : F1 0,508, 0,484 et 0,464, contre 0,483 avec la
  définition actuelle. Pas de vrai gain, définition gardée.
- **Place du joueur dans son équipe** pour relier deux morceaux de piste : IDF1 0,872 à 0,878 contre 0,875 sur cinq
  secondes mi-temps, un seul match y gagne.
- **Ballon perdu un instant et revu à moins de 3 m** : comblé en ligne droite, il est juste 79 fois sur 100 sur les matchs
  d'apprentissage. À l'aveugle : 88,3 % des actions avec le ballon à moins de 4 m au lieu de 88,0 %, mais 10,0 % de ballon inventé au
  lieu de 9,4 %, et des passes inchangées (F1 0,912 contre 0,913). Retiré.

### C1 et C2 refaits en entier

Vidéo d'origine, sans cache, une RTX A4500 par clip sur un serveur partagé (lignes du 31/12 au soir dans `synthese.csv`) :

| | Rappel | Précision | IDF1 | Changements d'identifiant | Temps pour 4 min | Énergie |
|---|---:|---:|---:|---:|---:|---:|
| C1 | 0,949 | 0,998 | 0,918 | 32 par min | 10 min | 46 Wh |
| C2 | 0,950 | 0,985 | 0,962 | 24 par min | 12 min | 56 Wh |

Reste à faire : obtenir d'autres matchs annotés (tirs, sorties et duels y gagneraient), confirmer `accord` sur un autre match.

## 31/12 (nuit) - SoccerNet : à quoi serviraient 51 matchs sans ballon ? (SCRUM-203)

L'accès au jeu FOOTPASS de SoccerNet (SN-PCBAS-2026) est demandé, pas encore accordé. Il contient 51 matchs aux actions publiées :
place de chaque joueur 25 fois par seconde, et chaque action avec son auteur (environ 1 100 tirs, 1 270 contres, 285 tacles).
**Pas de ballon, pas de sorties.** Or nos réseaux d'actions lisent la trajectoire du ballon.

`entrainement/soccernet.py` le reconstitue : au pied de l'auteur à chaque action, puis conduit, roulé ou en l'air jusqu'à la
suivante. Essai sur nos propres matchs, dont on n'a gardé que les joueurs et les actions : 1,1 m d'écart médian avec le ballon
suivi dans la vidéo, 63 à 83 % des images à moins de 4 m selon l'extrait.

**Est-ce assez pour apprendre ?** Un match annoté, plus trois autres au ballon reconstitué, comparés aux mêmes trois avec leur
vrai ballon. 27 matchs publics dans tous les cas, 5 000 pas, moyenne de 2 graines, jugé sur 118575, 118576 et 118578, chacun
retiré à son tour (15 extraits). Précision moyenne par action, F1 pour les deux dernières colonnes :

| Appris sur | Tirs | Défense | Centres | Touches | Récupérations | Passes |
|---|---:|---:|---:|---:|---:|---:|
| 1 match annoté | 0,373 | 0,103 | 0,625 | 0,799 | 0,481 | 0,868 |
| + 3 reconstitués, parmi les matchs publics | 0,395 | 0,105 | 0,659 | 0,823 | 0,488 | 0,874 |
| + 3 reconstitués, parmi nos matchs | 0,445 | 0,151 | 0,661 | 0,837 | 0,518 | 0,868 |
| pareil, par `soccernet.py` et avec ses 8 actions | 0,425 | 0,171 | 0,680 | 0,826 | 0,521 | 0,868 |
| + 3 matchs annotés, vrai ballon | 0,469 | 0,176 | 0,731 | 0,851 | 0,513 | 0,878 |

Selon l'essai, ces matchs apportent donc 54 à 75 % du gain de vrais matchs annotés pour les tirs, 66 à 93 % pour la défense. Pour les passes,
rien à attendre : elles plafonnent déjà.

**Limites** : 74 tirs jugés et deux graines, un écart de 0,03 ne veut rien dire. L'essai part d'un seul match annoté, le modèle
actuel en a six : le gain sera plus petit. Les positions de FOOTPASS viennent de la télévision, les joueurs hors champ y sont
devinés. Le module n'a jamais lu les vrais fichiers. Licence : usage non commercial, aucun partage, donc des poids à part.

À l'arrivée des données : `tactical_data_*.zip` seulement (2,8 Go), les vidéos ne servent pas. Régler la part de ces matchs
face aux nôtres : 51 contre 6, ils les noieraient.

## 31/12 (nuit) - 51 matchs SoccerNet : aucun gain, piste écartée (SCRUM-203)

L'accès a été accordé le soir même. Les fichiers réels ont le format attendu, et `soccernet.py` les lit sans changement : 102
mi-temps, 84,6 h de jeu, contre 8 h pour nos matchs annotés et 55 h pour les matchs publics. Le joueur est hors de l'image télé,
donc à une place devinée, dans 51 à 69 % des lignes des six mi-temps regardées.

Même protocole que l'entrée précédente, mais en partant cette fois de **quatre** matchs annotés : 118575, 118576 et 118578
retirés à leur tour, 15 extraits, une graine (deux pour la première ligne). F1 pour les passes et les récupérations, précision
moyenne pour le reste :

| Réseau seul | Passes | Récupérations | Tirs | Défense | Centres |
|---|---:|---:|---:|---:|---:|
| 5 000 pas, sans SoccerNet | 0,878 | 0,513 | 0,469 | 0,176 | 0,731 |
| avec, 36 % des exemples | 0,879 | 0,503 | 0,452 | 0,192 | 0,755 |
| avec, 48 % | 0,878 | 0,523 | 0,461 | 0,173 | 0,761 |
| avec, 60 % | 0,873 | 0,515 | 0,466 | 0,206 | 0,731 |
| avec, 36 %, sans les actions dont l'auteur est hors de l'image | 0,881 | 0,526 | 0,479 | 0,166 | 0,737 |
| 15 000 pas, sans SoccerNet | 0,886 | 0,515 | 0,415 | 0,155 | 0,721 |
| 15 000 pas, avec (36 %, actions vues) | 0,883 | 0,521 | 0,426 | 0,147 | 0,716 |
| Matchs publics d'abord, puis les nôtres, sans SoccerNet | 0,878 | 0,523 | 0,491 | 0,185 | 0,746 |
| pareil, avec (actions vues) | 0,878 | 0,535 | 0,491 | 0,208 | 0,764 |

| Ensemble complet, recette de `actions_v8.pt` | Passes | Récupérations | Tirs | Défense | Centres |
|---|---:|---:|---:|---:|---:|
| Actuel | 0,889 | 0,527 | 0,500 | 0,190 | 0,768 |
| + 2 réseaux à 36 et 48 % | 0,885 | 0,507 | 0,499 | 0,200 | 0,778 |
| + 15 000 pas et apprentissage en deux temps | 0,890 | 0,520 | 0,510 | 0,208 | 0,772 |

**Lecture** : tous les écarts tiennent dans le bruit (la 2e graine déplace à elle seule les tirs de 0,01 à 0,05). Les 0,02 de la
défense reviennent souvent, mais ne se voient pas dans les récupérations. L'essai préparatoire disait vrai pour un seul match
annoté ; avec quatre, ces matchs n'apprennent plus rien au réseau. **`actions_v8.pt` est gardé.** Aucun candidat n'étant meilleur,
les 22 extraits de contrôle n'ont pas été rejoués.

La courbe d'apprentissage laissait espérer que « d'autres matchs annotés » aideraient les actions rares. À préciser : des matchs
filmés comme les nôtres, avec leur vrai ballon. Des positions télé au ballon reconstitué ne les remplacent pas.

`soccernet.py` et son test sont retirés du dépôt (dernier état : commit 31691de). Les copies de travail et les réseaux appris
sont effacés du serveur partagé, par respect de l'accord de confidentialité. Énergie non mesurée pour ces essais.

## 01/01 - Les joueurs disent où est le ballon, et à quelle hauteur (SCRUM-203)

Demande : chercher d'autres données et d'autres méthodes jusqu'à un modèle impeccable, le ballon d'abord.

### Données et modèles regardés

| Source | Contenu | Décision |
|---|---|---|
| [Metrica](https://github.com/metrica-sports/sample-data) | 3 matchs anonymes, joueurs et ballon | Sert au réseau ci-dessous |
| PFF, Coupe du monde 2022 (formulaire) | 64 matchs suivis depuis la télévision, 110 h, actions détaillées | Écarté |
| OpenSportsBall (Hugging Face, accès demandé) | Foot amateur en plan large, ballon annoté | En attente |
| OSNet appris sur SportsMOT, publié avec [Deep-EIoU](https://github.com/hsiangwei0903/Deep-EIoU) | Reconnaître un joueur | Écarté |

**PFF, deux essais.** Pour les actions : sur deux matchs regardés, le ballon n'est vu que dans 29 et 52 % des tirs, et il est placé à
4 et 6 m du tireur (médiane). Y apprendre nos actions reviendrait à apprendre des erreurs. Pour le réseau ci-dessous : 30 % des exemples
tirés de PFF font un peu moins bien que sans, sur les matchs publics retirés (79,6 contre 81,4 % à moins de 4 m) comme sur les nôtres
(75,9 contre 76,7 %). Seuls 7 à 11 joueurs sont à l'image, et le ballon est vu 42 % du temps.

**Modèle SportsMOT contre le nôtre**, même mesure que `apparence_joueurs.py mesurer` avec une vignette par seconde : le bon joueur
est-il le plus ressemblant, 20 s plus tard, sur des matchs qu'aucun des deux n'a vus ?

| Match | Le nôtre | OSNet SportsMOT | Les deux réunis |
|---|---:|---:|---:|
| 117093 | **0,640** | 0,309 | 0,641 |
| 132877 | **0,666** | 0,388 | 0,662 |

Ses joueurs sont filmés de près par la télévision, les nôtres font 30 pixels de large. Ses poids n'affichent aucune licence.

### L'avis des joueurs

Le détecteur prend encore une chaussure, un reflet ou un ballon de réserve pour le ballon. Les 22 joueurs, eux, courent vers le vrai.
`vision/modules/ballon/avis_joueurs.py` apprend à placer le ballon d'après leurs seuls déplacements, sur 30 matchs publics et aucune de
nos vidéos. Sortie : une densité de probabilité, lue à l'endroit de chaque candidat du détecteur et ajoutée à sa confiance.

Ce que vaut l'avis seul, aux 7 906 actions annotées de 24 extraits de nos 5 matchs d'entraînement : ballon deviné à 2,6 m près
(médiane), à moins de 8 m dans 94 % des cas. Il sépare les ballons justes des faux à plus de 8 m avec une aire sous la courbe de 0,966.

**Un défaut vu à l'œil, pas dans les chiffres.** La première version montait à 81 % de ballons justes, mais effaçait aussi 243 s de ballon
sur 75 min. Sur les 20 plus longs passages où le détecteur était sûr de lui, 8 montrent clairement le vrai ballon (posé pour un corner, ou en
l'air), 4 un ballon de réserve, et 8 restent indécis sur une image fixe. Deux causes, deux corrections :

- **La hauteur.** Un ballon à 2 m du sol, sur une tête, se projette 10 m derrière le joueur, là où il n'y a personne. L'avis est donc lu à
  13 hauteurs, de 0 à 17 m, sous chaque candidat, le sol restant le plus probable. La meilleure hauteur donne aussi la vraie place au sol :
  `position_m` est corrigée pour 7 % des images.
- **L'arrêt de jeu.** Quand on prépare un corner, les joueurs ne disent plus rien du ballon. Un candidat net (confiance > 0,3) ne perd donc
  rien, sauf s'il est immobile hors du terrain : c'est alors un ballon de réserve.

Réglage cherché sur les 15 premières minutes des 5 matchs d'entraînement (1 621 actions, une quarantaine de réglages), en rejouant le seul choix du ballon :

| | Juste (< 4 m) | Faux > 8 m | Absent | Ballon effacé |
|---|---:|---:|---:|---:|
| Sans l'avis | 0,764 | 0,040 | 0,070 | |
| Avis, ballon supposé au sol | 0,811 | 0,014 | 0,046 | 243 s |
| + ballon net ménagé | 0,807 | 0,030 | 0,025 | 73 s |
| + hauteur, sans ménager | 0,830 | 0,011 | 0,036 | 185 s |
| **Les deux** (essai) | **0,838** | **0,011** | **0,027** | **59 s** |
| **Les deux** (code du dépôt) | **0,835** | **0,014** | **0,027** | |

L'essai et le dépôt diffèrent par la caméra : déduite de la table de projection dans l'essai, caméra calée dans le dépôt. La seconde est
la plus juste (elle donne aux joueurs une taille presque constante, de 1,68 à 1,74 m selon la distance sur 118575, contre 1,59 à 1,79 m), et l'écart
tient à 5 actions. Coût : 18 s d'un cœur de processeur pour 15 minutes de match.

**Essayé et pas retenu** : un troisième réseau qui voit aussi le ballon avant et après un trou. Sur les matchs publics, il retrouve un ballon
perdu dans 85 % des cas, contre 44 % pour la ligne droite. Sur les nôtres, il ne tombe juste que pour 23 des 44 absences restantes, se trompe de
plus de 8 m pour 11, et ne sait pas dire quand il doute. Il remplirait aussi les arrêts de jeu.

### Le jeu est-il arrêté ? Les joueurs le disent aussi

L'avis des joueurs a d'abord aggravé un défaut, vu au premier contrôle sur les matchs jamais appris : pendant les arrêts, le ballon montré
loin de la sortie et de la reprise passait de 9,4 à 13,7 % des images. À l'œil, sur dix passages : neuf chaussures blanches ou pieds de
joueurs regroupés, alors que le vrai ballon est dehors ou dans des mains, et un vrai ballon posé au corner.

Les matchs IDSSE disent à chaque image si le ballon est en jeu. `jeu_en_cours.py` l'apprend d'après les joueurs seuls, à partir du réseau
précédent (2 000 pas, 5 minutes).

| Contrôle du réseau seul | Aire sous la courbe | Instants justes |
|---|---:|---:|
| Match de Bundesliga retiré (J03WR9) | 0,996 | 97 % |
| Metrica 1 et 2, jamais appris | 0,941 et 0,978 | 90 et 94 % |
| 5 extraits de nos matchs (908 s d'arrêt, 2 638 s de jeu) | 0,991 | arrêt vu 86 à 96 %, jeu vu 97 à 99 % |

Pendant un arrêt, l'avis n'ajoute plus rien à un candidat et lui retire de la confiance ; le ballon est remontré 2 s avant la reprise.
Le même signal baisse les notes d'action en plein arrêt. Premiers réglages, sur les matchs d'entraînement :

| Ballon, 1 621 actions et 890 s d'arrêt | Juste (< 4 m) | Faux > 8 m | Absent | Inventé à l'arrêt |
|---|---:|---:|---:|---:|
| 31/12 | 0,764 | 0,040 | 0,070 | 0,103 |
| Avis des joueurs | 0,835 | 0,014 | 0,027 | 0,109 |
| + moins de bonus à l'arrêt | 0,829 | 0,014 | 0,033 | 0,099 |
| + 3 de retrait, sans retour avant la reprise | 0,832 | 0,012 | 0,032 | 0,045 |
| **+ 4 de retrait, ballon remontré 2 s avant la reprise** | **0,832** | **0,015** | **0,029** | **0,013** |

**Ce réglage effaçait de vrais ballons.** Sur une autre caméra (TeamTrack, ballon annoté à chaque image), il faisait tomber deux clips de
61 à 21 % et de 79 à 55 % de ballons justes : le ballon posé pour un coup de pied arrêté disparaissait, parfois au profit d'une chaussure.
La mesure « inventé » compte tout ballon loin de la sortie et de la reprise, donc aussi celui qu'on ramène. Vérifié à l'œil sur nos
matchs, pour les 15 passages concernés : 13 vrais ballons, posés, roulants ou portés, 1 marquage de corner, 1 douteux.

Règle finale : à l'arrêt, seul perd un candidat situé dans la moitié basse d'un joueur, ou presque invisible (confiance sous 0,1). Loin des
joueurs, il garde la confiance du détecteur.

| | Nos 5 matchs, juste | Ballon sur un pied, part de l'arrêt | TeamTrack, 10 clips de réglage, juste | faux |
|---|---:|---:|---:|---:|
| 31/12 | 0,764 | | 0,879 | 0,036 |
| Avis des joueurs, sans réseau d'arrêt | 0,835 | 0,024 | 0,903 | 0,042 |
| Retrait pour tous | 0,832 | 0,002 | 0,808 | 0,106 |
| **Retrait aux pieds des joueurs** | **0,832** | **0,008** | **0,870** | **0,040** |

Le réseau d'arrêt coûte donc 3 points sur TeamTrack, tous sur les deux mêmes clips, et évite deux chaussures sur trois chez nous. Retirer
moins (1 à 3), exiger plus de certitude (4 ou 6), garder aussi un ballon très net aux pieds (0,3 à 0,8) : même compromis, rien de mieux.
Sur les 7 clips TeamTrack réservés : 0,914 -> 0,915 de ballons justes, 0,045 -> 0,048 de faux. Ils ne contiennent aucun arrêt reconnu : ils disent
seulement que le reste ne bouge pas.

| Actions, 24 tranches, chaque match jugé par des réseaux qui ne l'ont pas appris | Passes F1 | Tranches mieux / moins bien | Récupérations F1 |
|---|---:|---:|---:|
| Sans | 0,888 | | 0,523 |
| **Notes baissées à l'arrêt (1)** | **0,891** | **15 / 2** | **0,527** |
| Deux fois plus | 0,891 | 16 / 5 | 0,531 |

Essayé et pas retenu : dater les sorties par le passage du jeu à l'arrêt (précision moyenne de la sortie 0,42 -> 0,34). Une faute arrête aussi
le jeu, et le changement d'allure des joueurs n'est pas net à la seconde près.

**Nouvelle statistique : le temps de jeu effectif** (`playing_time_s` dans l'analyse, et dans le rapport). Sur les deux mi-temps du match
retiré : 29,0 minutes pour 29,5 annotées, puis 26,9 pour 27,4.

### Réseaux vidéo plus grands pour les actions

Le réseau qui regarde l'image autour du ballon (`regard_v2.pt`) voit de petites vignettes image par image. Deux réseaux vidéo préentraînés,
bien plus gros, ont été appris à sa place sur nos matchs, chacun jugé sur des matchs retirés.

| Mélange jugé | Matchs retirés | Passes F1 | Récupérations F1 | Tirs (justes / annoncés / vrais) | Apprentissage |
|---|---|---:|---:|---|---|
| Actuel | 118576 | 0,897 | 0,532 | 21 justes | |
| + ConvNeXt | 118576 | 0,898 | 0,515 | 19 justes | arrêté après un match |
| Actuel | 118576, 118578 | 0,893 | 0,526 | 32 / 48 / 53 | |
| Swin vidéo à la place | 118576, 118578 | 0,892 | 0,530 | 30 / 54 / 53 | 2 h 55 par réseau |
| Swin vidéo en plus | 118576, 118578 | 0,895 | 0,524 | 32 / 53 / 53 | 2 h 55 par réseau |

**Écartés** : tout tient dans le bruit, pour un réseau de 7,3 Go en mémoire à l'apprentissage.

### Contrôle sur les matchs jamais appris

27 extraits de 5 matchs de mesure, aucun réglage fait dessus. Ballon jugé au moment de 3 771 actions (117092 de nuit, 117093, 132877).

| | 31/12 | Retrait pour tous à l'arrêt | **Code final** |
|---|---:|---:|---:|
| Ballon juste (< 4 m) | 0,895 | 0,934 | **0,936** |
| Ballon faux à plus de 8 m | 0,030 | 0,015 | **0,015** |
| Ballon absent | 0,033 | 0,013 | **0,011** |
| Ballon juste de nuit (117092) | 0,813 | 0,903 | **0,903** |
| Actions gagnées / perdues | | 191 / 45 | **191 / 38** |
| Passes F1, 22 extraits de jour | 0,914 | 0,921 | **0,919** |
| Passes données à la bonne équipe | 0,965 | 0,965 | **0,965** |
| Possession à la bonne équipe | 0,983 | 0,983 | **0,983** |
| Récupérations, précision / rappel | 0,571 / 0,569 | 0,566 / 0,574 | **0,571 / 0,570** |
| Tirs : justes / annoncés / vrais | 33 / 48 / 43 | 30 / 43 / 43 | **31 / 45 / 43** |
| Buts | 6 / 7 / 7 | 6 / 7 / 7 | **6 / 7 / 7** |
| Sorties | 61 / 85 / 91 | 62 / 77 / 91 | **60 / 79 / 91** |
| Touches | 40 / 50 / 54 | 40 / 45 / 54 | **40 / 51 / 54** |
| Passes F1, 3 extraits de nuit | 0,874 | 0,880 | **0,877** |

**Lecture** : deux tiers des ballons absents et la moitié des gros écarts ont disparu, et la nuit rattrape presque le jour. Les actions bougent peu : l'écart
des passes (+0,004, intervalle de -0,002 à +0,011) n'est pas certain. Le code final remontre 472 s de ballon à l'arrêt que le retrait pour
tous effaçait ; sur 24 passages tirés au hasard, 18 montrent clairement un ballon, 2 sont faux, 4 restent indécis. Rien ne dit en revanche si c'est le
ballon du match ou un ballon de réserve.

Joueurs, C1 et C2 en entier : rappel 0,949 et 0,950, précision 0,998 et 0,985, IDF1 0,918 et 0,962, 32 et 24 changements d'identité par minute,
comme au 31/12 : rien n'a changé de ce côté. Les mesures en pixels sont dans `synthese.csv` (étiquette `avis-joueurs`).

**Coût** : 105 s et 6,1 Wh pour les 4 minutes de C1, 117 s et 6,6 Wh pour C2, détections déjà en cache, une seule répétition sur un
serveur partagé. Apprentissage du
réseau d'arrêt : 5 minutes ; réseaux vidéo écartés : 2 h 55 chacun. Énergie non mesurée pour les apprentissages.

**À suivre** : sur TeamTrack, un clip d'arrêt garde 9 points de moins et un autre 23 que sans le réseau d'arrêt. OpenSportsBall, si l'accès est accordé,
donnera une troisième caméra pour trancher.
