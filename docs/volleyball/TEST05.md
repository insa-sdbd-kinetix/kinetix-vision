# D62 — Essai comparatif de calibration

La piste D autorise la comparaison des fonds (A), de l'affinement sous-pixel (B) et de la perte robuste (C). L'essai E explore séparément un terrain orange ou rouge à lignes blanches. Aucune variante n'est activée en production.

## Exécution

Après les tests 03 et 04, exécuter `python scripts/volleyball/essai05.py --clicks chemin_du_controle.json` depuis le dépôt. Utiliser les vidéos originales sans recadrage. Les options --root et --assets désignent respectivement la racine des expériences et le dossier des MP4 de Stage I. Avec --fonds, passer le dossier des fonds du test 02 pour ignorer le décodage de VolliQ. Les médias et les modèles restent hors du dépôt. Les sorties sont dans calibration/test05.

## Protocole

- VolliQ, vues obliques. Échantillonner de 10 à 90 % de chaque vidéo, comparer 3, 9 et 15 images. Sur chaque fond, la référence est le calcul du test 03. B interpole une parabole sur les minima locaux de luminance et ajuste les droites. BC utilise les mêmes observations avec une perte robuste soft_l1. Les temps de B et BC sont des surcoûts alternatifs à ajouter séparément à la référence. Le nouveau calcul sur le fond brut peut différer du calcul sur JPEG ou WebP.
- Les clics du contrôle 04 servent uniquement au calcul des erreurs après estimation. Examiner le nombre de points, la moyenne, le maximum et les échecs par caméra. Ne pas supprimer une vue difficile du bilan. Ces clics déjà examinés constituent un outil de comparaison, pas un jeu de validation inédit.
- VolleyVision, [Stage I](https://github.com/shukkkur/VolleyVision/tree/main/Stage%20I%20-%20Volleyball). L'orientation est indiquée par le scénario. La couleur et les bords déterminent les coins, sans coordonnées prédéfinies. back_view et single_rally sont des vues de fond. Pour rally_women, le zoom limite la projection à la première des trois images échantillonnées. Voir zoom.jpg. volleyball_15 ne présente pas le terrain complet.
- Le diagnostic sonde trois instants. Une valeur nulle dans ecart_sondes_px signifie que le contour n'a pas pu être déterminé. Un écart numérique mesure le déplacement maximal des coins relativement au contour proposé. Occlusion et mouvement peuvent tous deux l'affecter.
- Pour chaque ligne interne, offset_cm est la position du pic de contraste clair selon la profondeur dans une fenêtre de ±55 cm. Sous 25 % d'appui, la valeur est inconnue. Ce critère ne mesure pas une erreur de position 2D et ne suffit pas à vérifier la cible de 25 cm.
- Ouvrir controle05.html pour contrôler les deux fonds à 9 images disponibles avec la méthode du test 04. Cliquer sur les lignes blanches au sol et ignorer les intersections incertaines. Exporter controle05.json avant fermeture.
- rapport05.json distingue temps écoulé et temps CPU du processus, en millisecondes. OpenCV utilise un thread pour le traitement. Le décodeur peut en employer plusieurs. Le coût des exports est exclu. Les temps dépendent du cache et de la charge. Ils ne mesurent pas les Wh. Avant toute conclusion énergétique, répéter sur le matériel cible à charge comparable avec instrumentation énergétique.

Les trois tailles de fond réutilisent un seul décodage. lecture_commune est comptabilisée sur la première variante de chaque vidéo, à considérer séparément du calcul de la médiane. Les trois sondes sont des diagnostics répétés pour les comparaisons.

## Résultats exploratoires

Sur quatre fonds WebP VolliQ fournis et les 36 clics conservés, erreur moyenne de 21,80 cm pour la référence recalculée, 22,37 cm pour B et 22,85 cm pour BC. Le test 04 sur les matrices locales donnait 21,64 cm. Conserver cette distinction lors de la comparaison des formats. La comparaison des tailles de fond VolliQ nécessite les MP4 locaux.

Sur les extraits VolleyVision de Stage I, back_view donne trois pics proches de la position attendue avec 3, 9 et 15 images. Pour single_rally, la ligne d'attaque éloignée reste incertaine dans les trois essais. Aucun de ces diagnostics automatiques ne valide une précision métrique pour un nouveau match. La caméra latérale fixe reste à tester.
