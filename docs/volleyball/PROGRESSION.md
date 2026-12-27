# Volleyball — reprise manuelle

## Reprise après le 27 décembre 2026

La [décision D64](D64-calibration.md) clôt les essais de calibration de la journée. Le prototype reste isolé dans `scripts/volleyball/`. Les [tests 03](TEST03.md), [04](TEST04.md), [05](TEST05.md) et [06](TEST06.md) décrivent les méthodes et les limites.

**Prochaine séance · détection des joueurs.** Évaluer les modèles préentraînés disponibles sur les mêmes extraits. Vérifier les occultations au filet et les confusions avec arbitres et spectateurs. Ne pas imposer douze détections. Conserver les jeux de validation séparés et mesurer le coût CPU.

## Historique du premier essai

La préparation du 25 décembre a donné quatre vidéos VolliQ de 900 images
et autant de fichiers d’annotations par vidéo. Elles proviennent du même
match. Le modèle VOLLEY-REF AI est disponible localement. Les points du modèle se sont révélés mal placés sur les vues étudiées, même après le prétraitement du test 02.

Depuis la racine de kinetix-vision dans Ubuntu, lancer

```bash
source ~/.venvs/kinetix-vision/bin/activate
python scripts/volleyball/reperes.py
```

Le script utilise le CPU, les images brutes 90, 450 et 810 de chaque vidéo
et une taille d’inférence de 640. Les résultats se trouvent dans
`~/kinetix-experiments/volleyball/calibration/test01/`. L’option `--out`
permet de choisir un autre dossier pour conserver un essai précédent.

- Ouvrir comparaison.jpg puis les images individuelles pour voir les détails.
- Vert à partir de 0,70, orange de 0,30 à moins de 0,70, blanc si score absent.
- reperes.json contient les coordonnées en pixels des points affichés et
  les temps par appel en millisecondes. Le premier appel inclut le démarrage.
- Vérifier que les mêmes numéros restent sur les mêmes intersections,
  y compris lorsque des joueurs passent devant. Signaler les confusions
  avec les lignes des autres sports. Une confiance élevée ne prouve pas
  la justesse géométrique.
