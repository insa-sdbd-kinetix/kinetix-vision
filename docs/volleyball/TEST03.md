# Test 03 — Projection du terrain par géométrie

Depuis la racine du dépôt, lancer `python scripts/volleyball/terrain.py` après le test 02. Les options `--input` et `--out` permettent de changer les dossiers de fonds et de résultats. Aucun poids de modèle requis.

## Domaine de l'essai

Les quatre angles VolliQ proviennent du même gymnase. Hypothèses du prototype ajustées sur ces vues : caméra fixe oblique depuis le fond, 1920 × 1080, parquet clair, tracé foncé, ligne de fond proche et portions des deux côtés visibles. Un angle de profil, un marquage blanc ou un cadrage différent demandent un autre test. Les coordonnées des coins ne sont pas fournies au script.

## Méthode et limites

Le détecteur cherche des bandes sombres, ajuste des droites par transformée de Hough et régression, puis utilise la perspective pour proposer des terrains de 9 × 18 m. Il classe et ajuste les hypothèses avec les côtés et les transversales à 0, 6, 9, 12 et 18 m. Le centre correspond au sol sous le filet.

Sur chaque ligne, le script cherche une réponse sombre dans un rayon de deux pixels autour de 200 points. Le vert indique au moins 50 % de réponses, l'orange moins de 50 %. Ce seuil exploratoire permet de repérer des zones à contrôler. Les mêmes lignes participent au calcul et au diagnostic. Un marquage étranger peut donner une réponse positive.

## Lecture des sorties

- `comparaison03.jpg` regroupe les vues recadrées et les projections. Le fond proche apparaît à gauche du plan.
- `*_lignes.jpg` conserve le cadrage complet. `*_sol.jpg` montre le sol sans surimpression, avec une marge visuelle de 1 m et 50 pixels par mètre. Les objets en hauteur apparaissent étirés.
- `hypotheses.json` contient le statut, les scores internes et, si disponible, la matrice image vers sol. Après multiplication par (u, v, 1), diviser les deux premières composantes par la troisième. Le premier axe va du coin proche gauche au coin proche droit et le second vers le fond opposé. Le temps inclut la production des vues et exclut le calcul du fond du test 02.

Toutes les propositions restent non validées. Avant toute statistique, mesurer les écarts en mètres sur des repères indépendants connus et tester un autre match. Utiliser uniquement des points au sol. Aucune modification du pipeline partagé.
