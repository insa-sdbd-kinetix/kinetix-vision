# D61 — Calibration et contrôle des vues fixes

Priorité à la géométrie OpenCV, avec comparaison aux modèles préentraînés. Une calibration par cadrage fixe. En cas de déplacement ou de zoom, la revoir. Envisager une correction manuelle si les mesures le justifient. Tester ultérieurement les vues latérales, les vues centrées et les autres revêtements, notamment les lignes blanches. Le test 03 cible encore des vues obliques sur parquet clair.

## Contrôle 04

Exécuter `python scripts/volleyball/controle04.py` après le test 03, sans changer les fonds ou les vidéos. Ouvrir le fichier HTML local. Le script ne modifie aucune matrice. Si les vidéos sont présentes, les images 135, 405 et 765 complètent le fond médian. Ces images ne faisaient pas partie des neuf échantillons de construction du fond.

Pointer les intersections au sol en suivant chaque ligne de côté du fond proche vers le fond éloigné. Utiliser la molette, puis dézoomer pour changer de zone. Privilégier les images brutes. Passer les repères invisibles ou ambigus. Terminer les quatre vues avant de révéler les écarts. Exporter le JSON avant de fermer ou recharger la page. Les clics restent en mémoire uniquement.

Chaque clic (u, w) en pixels est projeté par la matrice du test 03 puis comparé au repère théorique par distance euclidienne en centimètres. La moyenne et le maximum par vue excluent les points non mesurés. Examiner aussi leur répartition et les zones absentes. Cible indicative de 25 cm en moyenne par vue.

Les clics indépendants du calcul mesurent la concordance avec une lecture humaine. Les lignes ont servi à ajuster le modèle et les quatre vues proviennent du même gymnase. Des erreurs de pointage et de perspective peuvent affecter les résultats. Prévoir un autre match et des repères de position connue pour une validation indépendante.
