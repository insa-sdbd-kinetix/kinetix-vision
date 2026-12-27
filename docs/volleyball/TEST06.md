# D63 B — Raffinement des marquages

Essai isolé de calibration, sans effet sur le pipeline de production. Le test 05 expose sa fonction de contour pour réutiliser la géométrie avec un autre masque. Ses règles de couleur restent dans la référence.

Depuis la racine, exécuter `python scripts/volleyball/essai06.py "chemin/controle04 (1).json" chemin/controle05.json`. Les options --fonds, --assets et --out remplacent les dossiers par défaut. Les vues VolliQ réutilisent les fonds du test 02. Les deux vidéos VolleyVision sont lues une fois pour extraire les fonds de neuf images.

La teinte de référence est estimée dans une bande centrale basse en YCrCb. Des seuils de distance, de contraste, de cadrage 1920 × 1080 et de taille restent fixes. La zone doit contenir suffisamment de sol. Le scénario donne l'orientation. Aucun classement automatique des angles de caméra.

- Oblique. Rechercher des bandes sombres et claires puis ajuster les sept lignes. Pondérer les hypothèses géométriques par la largeur du fond proche. Signaler les tracés concurrents proches en score mais éloignés en pixels.
- Fond centré. Estimer les contours par chrominance, chercher des crêtes locales dans les trois canaux autour de chaque bord puis intersecter les droites ajustées. Signaler les appuis faibles. Pas d'hypothèse de ligne parfaitement horizontale.
- Contrôles. Projeter les mêmes clics après estimation. Les alertes sont exploratoires. Les points inconnus sont exclus. Les 54 clics ont servi à comparer les prototypes, donc vérifier sur des données inédites avant toute généralisation.

Avec les fonds WebP reçus et les MP4 de Stage I, erreur moyenne pondérée de 22,24 à 17,57 cm, 38 puis 42 points sur 54 à 25 cm ou moins. V03 et single_rally sont à vérifier. Les JPEG locaux peuvent modifier le résultat. Essais complémentaires sur les deux vues de fond avec inversion des intensités et permutation rouge/bleu. Ils ne remplacent pas un autre gymnase.

Le rapport consigne le temps CPU et le temps écoulé de la calibration seule, hors préparation des fonds, contrôle manuel et exports. Le pic mémoire Linux couvre le processus complet. Une seule passe ne permet pas de conclure sur l'énergie. Pour le prochain essai, mesurer sur le même matériel et évaluer une recherche du second contraste seulement en cas de doute.
