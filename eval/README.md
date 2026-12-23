# eval

Chargeurs de vérité terrain, calcul des mesures et résultats des essais.

## Formats de vérité terrain

### SoccerTrack v2

Source : Hugging Face `atomscott/soccertrack-v2` (accès restreint, jeton requis).
Doc : dépôt GitHub `AtomScott/SoccerTrack-v2`, dossier `docs/` (`format-mot.md`, `format-gsr.md`).
Licence des données : `cc-by-4.0`, confirmée sur la fiche Hugging Face (release v1.2).
Fiche et journaux de version téléchargés dans `donnees/soccertrack_v2/fiche/`.

Fichiers téléchargés pour le match 128057 (~310 Mo, dans `donnees/soccertrack_v2/`) :

| Fichier | Contenu vérifié |
|---|---|
| `mot/clips/128057.mp4` | Clip de 239 s, 4096×1080, 25 im/s, 5 976 images |
| `mot/128057.txt` | MOTChallenge, sans en-tête, 10 colonnes : `frame,id,x,y,w,h,conf,class,vis,unused`. Boîtes en **pixels** (coin haut gauche). Ici `conf,class,vis` valent `-1`. **Images numérotées à partir de 0** (la doc dit 1 : divergence). 22 identifiants, uniquement les joueurs : **arbitres non annotés**. |
| `ball/128057_1st_ball.npz` | Clés `frame` (1 à 67 625, soit la 1re mi-temps entière), `x`, `y` (mètres, origine au centre du terrain, x ∈ [-57,75 ; 57,75]), `status` (-1 = pas de donnée ; 0 à 3 : sens **non documenté**, ni sur GitHub, ni sur la fiche, ni dans le code du chargeur), `y_flipped` (False). **Ce n'est pas une mesure image par image** : la fiche précise que c'est une reconstruction ancrée aux événements annotés et interpolée en lignes droites à vitesse constante entre eux. On ne l'utilise donc qu'aux images des événements. |
| `bas/128057/128057_12_class_events.json` | `{"actions": [...]}`, 1 932 événements. Chacun a `gameTime` (`"1 - m:ss"`), `label` (PASS, DRIVE, HIGH PASS, OUT, THROW IN, CROSS, SHOT, FREE KICK, GOAL, HEADER, PLAYER SUCCESSFUL TACKLE, BALL PLAYER BLOCK), `position` (ms depuis la 1re image de la mi-temps), `frame` (image **1-indexée**, à utiliser plutôt que de la recalculer), `team`, `player_id`. 942 en 1re mi-temps. |
| `raw/128057/128057_homography.npy` | Matrice 3×3, **terrain (repère coin) → image corrigée de la distorsion**. Vérifié : son inverse, appliqué après la carte `mapx`, donne 1,6 m d'erreur médiane sur les 65 points. |
| `raw/128057/*_mapx.npy`, `*_mapy.npy`, `*_camera_intrinsics.npz` | Cartes de correction de la distorsion de la caméra. |
| `raw/128057/128057_player_nodes.csv` | Événements (passes…) avec `x,y` normalisés dans [0, 1]. Pas une trajectoire continue. |

`gsr/128057/128057_1st.json` (2,7 Go, **supprimé** après compactage, décision 8 ; il se retélécharge) : c'est le seul fichier avec les positions des joueurs
**en mètres**, image par image. Trop gros pour la RAM de WSL : on le lit en flux (`ijson`) et on
garde une copie compacte dans `donnees/cache/` (`eval/compacter_gsr.py`). Format réel (différent de la doc) :

- objet COCO SoccerNet `info / images / annotations / categories`, 67 625 images (25 im/s) ;
- `image_id` est une chaîne `"3913" + image sur 6 chiffres numérotée à partir de 1` ;
- `supercategory: "pitch"` : lignes du terrain normalisées, une par image ;
- `supercategory: "object"` : `track_id`, `attributes.role` (`player` / `goalkeeper` uniquement,
  **pas d'arbitre**), `attributes.team` (`left` / `right`), `attributes.jersey` (chaîne),
  `bbox_pitch.x_bottom_middle / y_bottom_middle` (mètres, origine au centre) ;
- 22 objets par image (20 joueurs + 2 gardiens), 23 pistes au total ;
- `bbox_image` **n'est pas une vraie boîte** (la fiche v1.2 confirme, au moins pour le match 132877, qu'elle est recalculée à partir de la position terrain) (hauteur presque fixe ~41 px) : on ne s'en sert que
  pour l'alignement. Pour les boîtes en pixels, on utilise le MOT.

Repère du terrain : mètres, origine au centre, terrain de 105 × 68 m, coins en (±52,5 ; ±34).
D'après la fiche, x croît vers la moitié droite vue de la caméra, et y vers la touche **proche** de la
caméra. Vérifié : repère GSR = repère coin des points de calibration − (52,5 ; 34), sans retournement.
Attention, `raw/128057/128057_keypoints.json` utilise un autre repère : origine dans un coin,
x ∈ [0, 105], y ∈ [0, 68]. Il contient 65 correspondances pixel ↔ mètre.

**Alignement** : l'image k du clip MOT est l'image k de la 1re mi-temps du GSR (décalage 0,
vérifié sur 12 images réparties dans le clip et à l'œil).

**Homographie fournie** : `inv(128057_homography.npy)` envoie l'image **corrigée de la
distorsion** (cartes `mapx`, au format OpenCV int16) vers le terrain, dans le repère avec
l'origine au coin. Elle ne marche pas sur l'image brute.

### TeamTrack

Pas encore étudié.

## Protocole de mesure (depuis le 24/11, SCRUM-122)

- **Détection et suivi : en pixels.** py-motmetrics, une prédiction est correcte si sa boîte
  recouvre une boîte MOT avec une IoU ≥ 0,5. Rappel, précision, IDF1, changements
  d'identifiant, fragmentations, MOTA. Les arbitres prédits sont exclus (le MOT n'en a pas) ;
  les colonnes `*_avec_arbitres` les gardent.
- **Projection : en mètres**, sur toutes les paires appariées (sans seuil de distance) :
  position prédite contre position GSR. Les identifiants MOT et GSR étant différents, chaque
  joueur MOT est relié à un joueur GSR par appariement hongrois des pieds projetés, image par
  image, puis vote (`mesures.correspondance_identifiants`). Sur V1 et V2 : 22 joueurs MOT,
  22 joueurs GSR distincts. L'accord des équipes passe par la même correspondance.
- Vitesses, points hors terrain, ballon : en mètres, comme avant.
- Colonne `protocole` de `synthese.csv` : `pixels_iou05`, ou `metres_2m` pour les lignes
  d'avant (appariement à moins de 2 m en mètres).
- Décalage temporel GSR / vidéo : aucun (`eval/decalage_gsr.py`, minimum plat entre 0 et +1
  image, 1,339 m contre 1,331 m). Résultat dans `resultats/decalage_gsr_20261124.txt`.
- Lissage des trajectoires (depuis le 24/11, SCRUM-125) : Savitzky-Golay sur 0,5 s par piste
  (`trajectoires.lissage_s`). Colonne `lissage_s` de `synthese.csv` (vide = sans lissage).
  `eval/lisser_resultat.py` lisse un result.json existant pour mesurer sans relancer YOLO.
- Cache des détections (depuis le 24/11, SCRUM-123) : `run.py --cache-detections` garde les
  détections YOLO dans `donnees/cache/detections/` et les relit aux essais suivants (seuls le
  suivi, les équipes et la projection tournent). Colonne `detections_en_cache` : le temps de
  ces essais ne compte pas YOLO. Réglages du tracker : `suivi.reglages` dans la config, ou
  `--reglage-suivi cle=valeur` (colonne `reglages_suivi`). Essais : `eval/essais_suivi.sh`.

## Plusieurs matchs (depuis le 04/12, SCRUM-124)

- `configs/matchs/<match>.yaml` : ce qui change d'un match à l'autre (chemins de calibration,
  couleur de l'arbitre telle que la caméra la voit). `configs/football.yaml` garde les réglages
  communs et le match par défaut (`match: "128057"`). Autre match : `run.py --match 132831`.
- `eval/videos.yaml` : vérité terrain rangée par match (`matchs`), et chaque extrait (`videos`)
  indique son match. `chargeurs.infos_extrait` rassemble les deux.
- `eval/essai.sh` : clip de 128057 par défaut, autre clip avec `CLIP=... bash eval/essai.sh`.

### Match 132831 (M9)

Fichiers téléchargés (634 Mo, plus le GSR de 2,76 Go compacté en 65 Mo puis supprimé) :
`mot/132831.txt`, `mot/clips/132831.mp4`, `raw/132831/132831_{mapx.npy,homography.npy,keypoints.json}`,
`ball/132831_1st_ball.npz`, `bas/132831/132831_12_class_events.json`. Formats vérifiés :

- clip **3840 × 1504** (autre caméra que 128057), 25 im/s, 5 976 images ; `mapx` (1504, 3840, 2) int16 ;
- MOT : même format, images numérotées à partir de 0, 22 joueurs, arbitres non annotés ;
- GSR : `image_id` = `"3917"` + image sur 6 chiffres ; 67 774 images, 22 objets par image
  (20 joueurs, 2 gardiens). Positions exactement dans [-52,5 ; 52,5] × [-34 ; 34] : ramenées
  dans le terrain, comme le ballon (fiche) ;
- ballon : `status` vaut -1 ou **4** (0 à 3 sur 128057, sens toujours non documenté), et des
  positions vides (NaN) : `evaluer.ballon_aux_evenements` les exclut ;
- 1 249 événements en 1re mi-temps ;
- décalage temporel GSR / vidéo : aucun (`decalage_gsr_132831_20261204.txt`, 1,517 m à 0).

### Clips MOT des 8 autres matchs (17/12, SCRUM-203)

Pour affiner le détecteur de joueurs, on a téléchargé seulement `mot/<match>.txt` et
`mot/clips/<match>.mp4` des 8 autres matchs (2,9 Go). Split du SoccerTrack Challenge 2025 :
entraînement 117092, 118575, 118576, 118577, 118578, 128058 ; validation 117093, 132877 ; test
128057 (C1) et 132831 (C2). Même format MOT que 128057 (images à partir de 0, 22 joueurs,
arbitres non annotés). Vérifié :

| Match | Clip | Images | Hauteur médiane d'une boîte |
|---|---|---|---|
| 117092 | 3840 × 1906 (fisheye, match de nuit) | 6 000 | 41 px |
| 117093 | 4096 × 1080 | 5 976 | 46 px |
| 118575 | 4096 × 1080 | 6 000 | 44 px |
| 118576 | 4096 × 1080 | 5 975 | 45 px |
| 118577 | 4096 × 1080 | 6 000 | 50 px |
| 118578 | 4096 × 1080 | 6 000 | 46 px |
| 128058 | 4096 × 1080 | 5 981 | 47 px |
| 132877 | 4096 × 1084 | 5 958 | 50 px |
