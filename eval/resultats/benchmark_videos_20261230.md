# Benchmark

## Indicateurs (toutes les vidéos)

| Vidéo | Durée (s) | Jamais vue | Vérité | Calcul (s) | Énergie (Wh) | Joueurs / image | Identités | Ballon montré | Passes | Possession bleus | Tirs | Buts |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 128057_2 | 599.0 | oui : 2e mi-temps jamais apprise (1re vue par le ballon) | positions GSR, actions | 1354.98 | 105.086 | 21.5 | 23 | 80 % | 122 | 54 % | 2 | 1 |
| 132831_2 | 599.0 | oui : 2e mi-temps jamais apprise (1re vue par le ballon) | positions GSR, actions | 1838.86 | 143.779 | 27.6 | 36 | 96 % | 130 | 48 % | 3 | 1 |
| alfheim_anzhi_1 | 600.0 | oui : caméra et match jamais vus | positions au sol | 1880.26 | 147.21 | 20.2 | 26 | 64 % | 93 | 25 % | 2 | 0 |
| alfheim_stromsgodset_1 | 600.0 | oui : caméra et match jamais vus | positions au sol | 1807.68 | 142.079 | 19.8 | 25 | 78 % | 105 | 54 % | 1 | 0 |
| issia_cam1 | 119.9 | oui : caméra et match jamais vus | ballon (image x y) | 81.62 | 5.711 | 4.2 | 15 | 31 % | 6 | 62 % | 0 | 0 |
| issia_cam2 | 119.9 | oui : caméra et match jamais vus | ballon (image x y) | 91.75 | 6.599 | 5.2 | 18 | 19 % | 6 | 0 % | 0 | 0 |
| issia_cam3 | 120.0 | oui : caméra et match jamais vus | ballon (image x y) | 106.57 | 7.425 | 11.1 | 18 | 47 % | 12 | 10 % | 0 | 0 |
| issia_cam4 | 120.0 | oui : caméra et match jamais vus | ballon (image x y) | 120.08 | 8.346 | 13.5 | 21 | 50 % | 17 | 58 % | 0 | 0 |
| issia_cam5 | 120.0 | oui : caméra et match jamais vus | ballon (image x y) | 88.77 | 6.433 | 4.5 | 16 | 9 % | 4 | 39 % | 0 | 0 |
| issia_cam6 | 120.0 | oui : caméra et match jamais vus | ballon (image x y) | 95.23 | 6.824 | 3.5 | 12 | 10 % | 4 | 0 % | 0 | 0 |

## Comparaison à la vérité (vidéos annotées)

| Vidéo | Joueurs rappel | Joueurs précision | IDF1 | Chgts d'ID / min | Accord équipes | Joueurs à < 2 m | Précision à 2 m | Erreur sol (m) | Recalage sol | Images ballon | Ballon juste | Ballon faux | Ballon absent | Ballon précision | Passes F1 | Possession juste | Tirs | Touches | Remarques |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 128057_2 | – | – | – | – | – | 76 % | 77 % | 1.14 | sens aucune, +0.00 s | – | – | – | – | – | 86 % | 94 % | 2 justes, 2 trouvés, 3 vrais | 2 justes, 2 trouvés, 2 vrais | – |
| 132831_2 | – | – | – | – | – | 67 % | 53 % | 1.44 | sens aucune, +0.00 s | – | – | – | – | – | 82 % | 96 % | 2 justes, 3 trouvés, 4 vrais | 3 justes, 3 trouvés, 9 vrais | – |
| alfheim_anzhi_1 | – | – | – | – | – | 25 % | – | 1.36 | sens y, -2.00 s | – | – | – | – | – | – | – | – | – | – |
| alfheim_stromsgodset_1 | – | – | – | – | – | 25 % | – | 1.37 | sens y, -2.00 s | – | – | – | – | – | – | – | – | – | – |
| issia_cam1 | – | – | – | – | – | – | – | – | – | 509 | 86 % | 11 % | 4 % | 89 % | – | – | – | – | – |
| issia_cam2 | – | – | – | – | – | – | – | – | – | 515 | 53 % | 7 % | 40 % | 88 % | – | – | – | – | – |
| issia_cam3 | – | – | – | – | – | – | – | – | – | 1350 | 76 % | 1 % | 24 % | 99 % | – | – | – | – | – |
| issia_cam4 | – | – | – | – | – | – | – | – | – | 1273 | 95 % | 2 % | 2 % | 98 % | – | – | – | – | – |
| issia_cam5 | – | – | – | – | – | – | – | – | – | 327 | 78 % | 6 % | 16 % | 93 % | – | – | – | – | – |
| issia_cam6 | – | – | – | – | – | – | – | – | – | 253 | 97 % | 2 % | 1 % | 98 % | – | – | – | – | – |

Ballon : parts des images annotées. Juste = à moins de 12 px (vérité au pixel) ou 20 px
(MOT, image x y) ; faux = ballon montré ailleurs ; absent = pas de ballon montré.
