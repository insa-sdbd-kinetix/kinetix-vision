# D64 · Calibration du terrain de volleyball

**Décision adoptée le 27 décembre 2026 pour le MVP.** Le prototype du [test 06](TEST06.md) sert de référence pour l’intégration. Le service partagé ne l’exécute pas encore.

## Choix

Constituer un fond médian de neuf images et utiliser OpenCV pour estimer la projection du terrain de 9 × 18 m. Calculer une transformation par cadrage fixe. La sélection du scénario de caméra reste explicite dans les essais. Les traitements de calibration n’emploient aucun modèle d’IA. Cette décision concerne uniquement le terrain.

- Vue oblique sur parquet. Estimer la teinte dominante du sol, rechercher les lignes claires et foncées puis départager les tracés par leur géométrie.
- Vue centrée depuis le fond. Estimer le contour par différence de couleur et affiner les quatre bords par contraste local avant de calculer les intersections.
- Les seuils de contraste, le cadrage 1920 × 1080 et la zone utilisée pour estimer la couleur restent des hypothèses du prototype. Une vue latérale fixe reste à évaluer.

Le modèle de repères testé en premier produisait des positions incohérentes, y compris sur fond médian accentué. Sur VolliQ, le [test 05](TEST05.md) donnait 22,59 cm, 21,51 cm et 22,18 cm de moyenne avec les fonds respectifs de 3, 9 et 15 images pour la méthode de référence. Les variantes sous-pixel et robuste n’ont pas amélioré la meilleure moyenne. Ces observations motivent le choix de neuf images. La comparaison des trois tailles reste à refaire avec la méthode adaptative.

## Mesures locales du test 06

Chaque ligne compare deux projections sur les mêmes clics. Les erreurs sont en centimètres. La dernière colonne indique la couverture de la méthode adaptative.

| Vue | Moyenne initiale | Moyenne adaptative | Maximum adaptatif | Points à 25 cm ou moins |
|---|---:|---:|---:|---:|
| V01 | 17,69 | 18,25 | 33,59 | 7/9 |
| V02 | 18,25 | 18,28 | 40,89 | 7/9 |
| V03 | 24,22 | 16,22 | 36,57 | 7/9 |
| V04 | 26,41 | 24,23 | 54,34 | 5/9 |
| back_view | 12,48 | 11,05 | 13,87 | 8/8 |
| single_rally | 31,61 | 15,32 | 29,33 | 9/10 |
| Ensemble pondéré par point | 22,13 | 17,30 | 54,34 | 43/54 |

Les valeurs proviennent du rapport local rapport06.json sur les fonds JPEG de VolliQ et les extraits de VolleyVision. Le [premier essai du test 06](TEST06.md) utilisait des copies WebP des fonds et donne des valeurs légèrement différentes. Le test 05 reconstruisait ses fonds en mémoire.

La cible moyenne de 25 cm est atteinte sur les six vues contre quatre auparavant. Le maximum passe de 111,34 à 54,34 cm. Les dix intersections théoriques par vue donnent 54 clics exploitables sur 60. Les six autres sont incertaines. Les quatre vues VolliQ proviennent du même match. Les deux contrôles VolleyVision portent sur l’image de début. Les clics ont servi aux comparaisons successives. Ces résultats ne démontrent ni la généralisation ni la stabilité temporelle.

## Qualité et écoconception

Le prototype signale V03 pour des tracés concurrents et single_rally pour un faible contraste sur un bord. V04 présente le plus grand écart local sans alerte. Améliorer ce contrôle avant toute décision automatique fondée sur sa sortie. Reporter la correction manuelle. Ne pas employer ces projections seules pour arbitrer une balle sur la ligne.

Les temps CPU cumulés de calibration passent de 1,949 à 4,202 s sur six vues, hors décodage, fond et exports. Les quatre vues obliques passent de 1,871 à 4,127 s et les deux vues de fond de 0,078 à 0,075 s. Le surcoût moyen de 375 ms par vue est accepté provisoirement pour le gain observé sur V03 et single_rally. La consommation en Wh reste inconnue.

Lors des tests de performance, répéter les mesures sur le matériel cible, instrumenter l’énergie avec CodeCarbon si exploitable et comparer une seconde recherche de contraste conditionnelle. Conserver les mêmes entrées et publier les échecs. Vérifier la détection des joueurs séparément.

## Reproduire la comparaison

Après les essais 01 à 05, depuis la racine du dépôt sous WSL, activer l’environnement Python commun. Fournir les exports des contrôles manuels et conserver les fonds et vidéos d’origine.

```bash
python scripts/volleyball/essai06.py \
  "/mnt/c/Users/mambe/Downloads/controle04 (1).json" \
  "/mnt/c/Users/mambe/Downloads/controle05.json"
```

Le script écrit le rapport et les vues dans `~/kinetix-experiments/volleyball/calibration/test06/`. Les fichiers vidéo, poids et exports locaux restent hors du dépôt. Voir la [progression](PROGRESSION.md) pour la suite.
