# Plan qualité et tests · Volleyball

Version 0.2 · Références : [SRS](SRS.md) et [décisions D01 à D60](arc42.md). Aucun test volley n’est déclaré réussi dans cette version.

## 1. Campagne de référence

Choisir des extraits de 30 secondes avec un jeu visible et une caméra fixe. Vérifier la disponibilité de repères géométriques suffisants selon D60, les droits, la fréquence et les annotations avant de télécharger des volumes importants. Une seule vue alimente chaque analyse.

| Scénario | Choix du clip | Ce que l’on vérifie |
|---|---|---|
| V1 | Bonne visibilité, échanges simples | Cas de référence, de la calibration aux résultats |
| V2 | Jeu rapide et bloc au filet | Occultations, contacts, ballon flou et changements d’identité |
| V3 | Angle différent, éventuellement même échange | Sensibilité au point de vue |
| V4 | Autre gymnase et autre éclairage | Transfert à des lignes et conditions différentes |
| V5 | Match universitaire indépendant autorisé | Validation finale avec configuration figée |

Aucun extrait n’est encore affecté. Utiliser les candidats D03 à D07 selon leur adéquation. Séparer les matchs entre réglage et validation, y compris les angles synchronisés. Garder V5 hors des réglages. Si V5 manque, annoncer la validation indépendante comme incomplète.

Annoter seulement les données de référence manquantes sur les séquences évaluées. Pour le ballon, commencer par environ 100 images réparties entre vol, contact, occultation et absence. Distinguer « absent », « invisible » et « non annoté ». Écarter les images non annotées du score concerné. Pour IDF1, disposer de pistes de référence avec identifiants persistants. De simples boîtes indépendantes ne suffisent pas.

## 2. Matrice de vérification

**Bilan exploratoire du 27 décembre · [D64](D64-calibration.md).** Sur chaque vue, comparer les repères identifiables aux positions théoriques au sol. Rapporter le nombre de points, la moyenne, le maximum, la couverture à 25 cm et les alertes. Documenter les points masqués. La cible de D23 s’applique à la moyenne par vue. Les six vues de développement ne suffisent pas à prononcer la recette.

Pour la validation, réserver un match inédit, une vue latérale fixe et d’autres revêtements. Refaire les contrôles au début, au milieu et à la fin. Vérifier les alertes sur des échecs connus. Mesurer séparément le coût de préparation, de calibration et de traitement global sur le matériel cible.

| Test | Exigences | Procédure et résultat attendu |
|---|---|---|
| T01 · Import | EX01, EX02 | Importer V1 puis un média illisible. Le premier fournit dimensions, FPS et durée. Le second s’arrête avec une explication. Répéter sur une séquence longue et relever les limites. |
| T02 · Calibration | EX03 | Comparer les repères réservés à leur position connue. Simuler des points dégénérés ou une confiance insuffisante. Vérifier une seule calibration, un motif d’arrêt en cas d’échec et zéro appel au suivi après rejet. |
| T03 · Zone de jeu | EX04 | Placer des pieds sur le terrain, derrière chaque ligne de fond dans la marge puis au-delà, et hors des côtés. Accepter les deux zones de service et rejeter les positions hors zone. Masquer un joueur sans créer de piste fictive. |
| T04 · Équipes | EX05 | Suivre un libéro, deux joueurs qui se croisent et un bloc au filet. Comparer identités et équipes à la référence. Vérifier la conservation de l’équipe pour une piste temporairement ambiguë. |
| T05 · Joueurs | EX06 | Simuler des lacunes de 0,4 s, 0,5 s et 0,6 s à plusieurs FPS. Avec le seuil initial, interpoler au plus 0,5 s si l’identité est fiable. Refuser toute interpolation ambiguë. Vérifier l’effet du lissage sur un saut et un déplacement réel. |
| T06 · Ballon | EX07, EX08 | Masquer un segment de vol puis un contact modifiant la direction. Mesurer l’erreur des estimations séparément. Vérifier le signalement des lacunes et le caractère approximatif de la vue 2D. |
| T07 · Événements | EX09 | Comparer chronologie, classes et attributions aux annotations. Conserver un événement sans auteur fiable. Ne pas attribuer arbitrairement un joueur. |
| T08 · Sélection | EX10, EX15 | Vérifier la sélection totale initiale. Filtrer sans modifier les totaux, exclure puis réintégrer un service. Les indicateurs concernés reviennent à leur valeur initiale, sans nouvelle inférence. Vérifier l’absence de création et d’édition. |
| T09 · Statistiques | EX11 | Vérifier les 31 indicateurs du SRS par calcul indépendant. Inclure dénominateur nul, événement sans auteur, double étiquette de contact, couverture faible et échange tronqué. |
| T10 · Interface | EX12 | Naviguer vers un événement, mettre en pause et masquer les annotations. Vérifier la concordance des horodatages du plan, de la vidéo et de la liste. |
| T11 · Exports | EX13 | Pour chaque format disponible, comparer unités, valeurs absentes et sélection au tableau affiché. Marquer « différé » si non implémenté. |
| T12 · Routage et contrat | EX14 | Exécuter un appel historique football et un appel volley via le registre. Vérifier le seul pipeline chargé, le sport retourné et la lecture du JSON par le consommateur. Tester aussi un sport inconnu. |
| T13 · Ressources | EX15 | Compter les appels aux modèles, les lectures et les fichiers temporaires avant et après succès puis erreur. Vérifier la purge des copies et la conservation de l’original. |

### Exemple de référence pour T09

Sur 30 s, placer deux échanges complets aux intervalles [2, 8] et [12, 21] secondes, avec 4 et 6 contacts distincts et 1 et 3 passages du filet. Attendre G01 à G09 dans l’ordre suivant : 30 s, 15 s, 2, 7,5 s, 9 s, 5 contacts, 2 passages, 4 s et 50 %. L’exclusion d’un contact isolé doit ramener G06 à 4,5 sans changer G02.

## 3. Objectifs provisoires D23 et D55

| Indicateur | Cible initiale |
|---|---:|
| Erreur moyenne sur repères indépendants | ≤ 0,25 m |
| Précision joueurs | ≥ 90 % |
| Rappel joueurs | ≥ 85 % |
| IDF1 joueurs | ≥ 75 % |
| Attribution correcte des équipes | ≥ 95 % |
| Précision ballon | ≥ 80 % |
| Rappel ballon | ≥ 75 % |
| F1 par catégorie d’événement | ≥ 70 % |

- Calibration : calculer en mètres la distance entre chaque repère projeté et sa référence, puis moyenne et maximum. Réserver par exemple les intersections des lignes d’attaque. Ne pas réutiliser les contrôles pour l’ajustement. Sans contrôle exploitable, aucune erreur vérifiée ne peut être annoncée. Le minimum de contrôles, le seuil de confiance et les critères de rejet restent à fixer.
- Détections : apparier prédictions et références une à une. Précision = VP / (VP + FP), rappel = VP / (VP + FN), F1 = 2VP / (2VP + FP + FN). VP, FP et FN désignent les vrais positifs, faux positifs et faux négatifs. Signaler les dénominateurs nuls. Séparer détection brute et trajectoire complétée.
- Définir avant comparaison le seuil de recouvrement des boîtes joueurs, la tolérance spatiale du ballon et la tolérance temporelle par événement. Appliquer les mêmes règles à tous les candidats. Mesurer les événements avant correction utilisateur.
- Équipes : rapporter les attributions correctes aux joueurs de référence appariés dont l’équipe est connue. Compter les abstentions séparément et conserver ces cas au dénominateur.
- Publier les scores et effectifs par scénario. Conserver les échecs de calibration dans le bilan. Définir la couverture par statistique avant d’afficher un pourcentage. Une piste courte ne prouve pas une absence du joueur.

## 4. Automatisation et critères de livraison

- À chaque changement, exécuter les tests unitaires et d’intégration légers avec données synthétiques. Vérifier les deux sports si du code partagé change.
- Aux changements de modèle, calibration ou paramètres, exécuter les évaluations vidéo concernées. Après une modification partagée, comparer à la référence football du même environnement sans optimiser ses algorithmes.
- Avant intégration, vérifier le parcours de bout en bout T01 à T12 selon les fonctions livrées, puis T13. Relier chaque constat à un commit, une configuration et un résultat reproductible. Étiqueter les contrôles non exécutés et les fonctionnalités différées.
- Consigner les écarts aux objectifs, leur impact et la décision de correction ou de révision. Ne pas réviser un seuil sur V5 pour déclarer cet essai réussi.

## 5. Éco-conception et choix des méthodes

1. Écarter tôt une méthode manifestement inadaptée après quelques essais représentatifs. Conserver une preuve courte du motif.
2. Pour les finalistes, fixer vidéo, machine, versions, FPS, résolution et état du cache. Faire trois répétitions comparables, relever la médiane et l’étendue. Modifier un seul paramètre à la fois pour attribuer les gains.
3. Relever durée, CPU, GPU éventuel, RAM maximale, volumes lus, transférés et stockés, Wh et gCO₂eq estimés avec CodeCarbon. Documenter le périmètre, le facteur carbone et les limites des compteurs en VM. Séparer entraînement et inférence.
4. Tester la résolution et la fréquence par module. Contrôler particulièrement la perte de contacts rapides pour le ballon et la continuité des identifiants pour les joueurs. Mesurer le réemploi des résultats et les suppressions de copies.
5. Parmi les méthodes satisfaisant les objectifs, retenir la moins énergivore sauf gain de qualité documenté justifiant le surcoût. Si aucune ne satisfait les critères, consigner le blocage.
6. Rattacher les preuves à la [grille RGESN de l’équipe](https://insa-toulouse-team-xdtk1v8g.atlassian.net/wiki/spaces/SVAAT/pages/7929858). Pour Boavizta e-footprint, décrire une analyse suivie d’une consultation, incluant infrastructure, stockage et réseau. Ne pas ajouter deux fois l’énergie déjà modélisée. Ne pas extrapoler automatiquement les résultats d’un extrait à un match.

### Fiche de résultat à remplir par essai

| Version et scénario | Méthode et réglages | Qualité et couverture | Durée, RAM, CPU, volumes | Wh et gCO₂eq | Limites et décision |
|---|---|---|---|---|---|
| À relever | À relever | À mesurer | À mesurer | À estimer | À décider |

## 6. Corpus expérimental du 25 décembre 2026

### VolliQ

Un match, quatre caméras fixes synchronisées, 99 608 images,
1920 × 1080 pixels, 30 FPS et annotations YOLO.

| Extrait | Caméra | Début | Fin | Images |
|---|---|---:|---:|---:|
| V01 | AN02 | 169,3 s | 199,3 s | 900 |
| V02 | AN01 | 328,5 s | 358,5 s | 900 |
| V03 | AN03 | 666,4 s | 696,4 s | 900 |
| V04 | AN04 | 270,5 s | 300,5 s | 900 |

Les identifiants V01 à V04 désignent les fichiers expérimentaux.
Ils sont distincts des scénarios de validation V1 à V5 de la section 1.

Les quatre MP4 ont été reconstruits à partir des images JPEG en H.264,
CRF 16. Les annotations originales ont été conservées séparément.
Les contrôles locaux confirment l’ouverture des quatre vidéos,
leur résolution, leur fréquence et 900 fichiers d’annotations par extrait.
La correspondance sémantique des annotations reste à contrôler.

### Observations visuelles

- Caméras fixes et échanges réels.
- Trois coins généralement visibles, avec occultations occasionnelles.
- Plusieurs marquages sportifs superposés.
- Ballon parfois difficile à distinguer ou hors cadre pendant le service.
- Couleurs similaires entre les deux équipes.

### Résultats publiés par VolliQ

| Classe | Précision | Rappel | mAP50 |
|---|---:|---:|---:|
| Ballon | 100 % | 24 % | 33,4 % |
| Joueur A | 83,6 % | 93,9 % | 95,3 % |
| Arbitre | 98 % | 100 % | 99,5 % |
| Joueur B | 86,3 % | 91 % | 95 % |

Ces résultats proviennent du benchmark des auteurs avec YOLOv8n.
Ils ne constituent pas une validation des performances de Kinetix.

### Risques et limites

- Ballon annoté sur 9,04 % à 12,14 % des images selon la caméra.
- Jusqu’à 21 annotations de joueurs sur une même image.
- Absence d’identifiants individuels persistants dans les fichiers YOLO inspectés.
- Risque de dépendance aux couleurs des maillots.
- Risque de recouvrement avec les données d’entraînement.
- Sélection des extraits favorisant les séquences avec ballon annoté.

Vérifier manuellement la qualité des annotations avant les mesures.
Ne pas assimiler systématiquement une annotation absente à un objet absent.
Compléter les évaluations avec des extraits sélectionnés indépendamment
de la présence du ballon.

### Validation complémentaire

Utiliser VolleyVision pour les essais complémentaires selon les angles
et les conditions compatibles. Réserver un match indépendant autorisé
pour la validation finale si disponible.

Mesurer les performances sur CPU, le temps de traitement et la consommation
énergétique. Comparer les solutions à conditions expérimentales identiques.
