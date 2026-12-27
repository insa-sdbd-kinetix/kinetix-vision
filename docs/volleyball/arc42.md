# arc42 · Architecture de la branche volleyball

Version 0.2 · Cible de conception. Les observations du socle concernent le commit `8460bbd`. Les décisions décrivent le travail à réaliser.

## 1. Introduction et objectifs

Livrer les [cas d’utilisation](SRS.md) sur CPU, préserver le football et rendre les estimations contrôlables. Les analystes valident les événements. L’équipe Vision compare les traitements. Les responsables backend et frontend valident le contrat commun.

## 2. Contraintes

Python 3.12, environnement Ubuntu WSL 2, dépendances communes autant que possible, Dockerfile et chaîne d’intégration de l’équipe. Les poids et vidéos restent hors des images Docker et de Git. La caméra est fixe sur toute la séquence.

## 3. Contexte et interfaces

Le backend soumet une analyse asynchrone avec le sport et une référence au média. La plateforme décrite par l’équipe utilise FastAPI, Redis, PostgreSQL et un stockage compatible S3. Vérifier les messages et chemins réellement utilisés avant d’intégrer le volley.

Le résultat actuel de Vision contient `metadata`, `calibration` et `frames`. Le code observé projette le bas de la boîte du ballon au sol et utilise des repères SoccerTrack. Ces hypothèses ne conviennent pas directement au ballon en vol ni au terrain de volley.

## 4. Stratégie

Un registre associe chaque sport à son point d’entrée. Résoudre le sport avant de charger le modèle et la configuration. Conserver l’appel historique du football. Prévoir une erreur explicite pour un sport inconnu ou une configuration incohérente. Le contrat définitif reste à vérifier avec les consommateurs.

## 5. Blocs de construction envisagés

| Emplacement | Responsabilité |
|---|---|
| `run.py` | Routage, arguments communs, compatibilité de l’appel existant |
| `configs/volleyball.yaml` | Dimensions, chemins, paramètres et seuils versionnés |
| `vision/volleyball/terrain/` | Image de référence, repères, homographie et contrôle |
| `vision/volleyball/joueurs/`, `suivi/`, `equipes/` | Détections, identités temporelles et affiliation |
| `vision/volleyball/ballon/`, `trajectoires/` | Positions vidéo, estimations, filtrage et projection |
| `tests/volleyball/`, `eval/volleyball/` | Vérification du comportement et comparaison des candidats |
| Événements et statistiques | Emplacement à décider après inventaire du backend pour éviter une double implémentation |

## 6. Exécution

1. Lire le média et les horodatages. Construire une médiane couleur sur des images initiales et accentuer la netteté.
2. Estimer les repères, ajuster la transformation du plan du sol et vérifier des repères réservés. Si le contrôle échoue, renvoyer le motif et interrompre.
3. Détecter joueurs et ballon. Associer les observations dans le temps, attribuer les équipes et calculer les trajectoires exploitables.
4. Produire les observations, puis les événements et les agrégats selon la répartition des responsabilités validée.
5. Pour une exclusion, conserver la détection initiale, modifier la sélection et recalculer les indicateurs dépendants. Le filtre de consultation reste indépendant.

## 7. Déploiement

Exécuter les essais locaux sous WSL puis reproduire les mesures pertinentes sur la VM Vision si disponible. Les quatre rôles OpenStack documentés sont passerelle, données, vision et traitement. Relever les ressources effectives au moment des mesures. Vérifier que l’image commune embarque les modules et configurations volley avant une démonstration intégrée.

## 8. Concepts transversaux

- Séparer pixels de la vidéo, mètres au sol et estimation de hauteur. L’homographie seule ne détermine pas la position métrique du ballon en vol.
- Aligner les observations par horodatage, même lorsque les modules utilisent des fréquences différentes. Conserver les indices d’origine.
- Distinguer estimation et observation dans les données. Ne pas traiter un score de confiance comme une probabilité calibrée.
- Conserver les résultats intermédiaires réutilisables le temps nécessaire. Définir leur durée de conservation avec la plateforme. Supprimer les copies temporaires après usage, y compris en cas d’erreur.

## 9. Registre des décisions

### Complément du 27 décembre 2026

| ID | Choix et justification |
|---|---|
| D61 | Privilégier la géométrie OpenCV pour une caméra fixe. Conserver les essais IA pour comparaison. Tester d’autres angles et revêtements. |
| D62 | Comparer les fonds de 3, 9 et 15 images, l’affinement sous-pixel et l’ajustement robuste. Explorer aussi les terrains colorés. |
| D63 | Affiner automatiquement les marquages réels après l’écart observé sur le fond éloigné de single_rally. |
| [D64](D64-calibration.md) | Retenir neuf images et la géométrie adaptative du test 06 pour le MVP. Calculer une homographie par cadrage fixe et réutiliser cette transformation. Reporter la correction manuelle et les optimisations énergétiques. |

### Registre initial

Les choix sont révisables sur preuve. « Provisoire » indique un paramètre à mesurer. « Ouvert » indique un arbitrage restant. Consigner toute révision avec sa date, sa raison et le résultat d’essai associé.

| ID | Choix et justification |
|---|---|
| D01 | Volleyball intérieur 6 contre 6 uniquement pour limiter les variantes. |
| D02 | Vue fixe. La condition initiale des quatre coins visibles est remplacée par D60. Valider progressivement les angles selon les données. |
| D03 | [VolliQ](https://www.kaggle.com/datasets/nhwanigasingha/volliq-multiangle-volleyball-dataset) comme premier candidat pour les détections. Tester une vue à la fois. |
| D04 | [VolleyVision](https://github.com/shukkkur/VolleyVision) pour les modèles et essais complémentaires. Vérifier séparément droits et poids. |
| D05 | [Graz VB14](https://www.tugraz.at/institute/icg/research/team-bischof/learning-recognition-surveillance/downloads/vb14) pour d’autres matchs si le cadrage convient. |
| D06 | [VNL-STES](https://hoangqnguyen.github.io/stes/) pour les événements dont la définition correspond aux classes visées. |
| D07 | Réserver un match universitaire indépendant à la validation finale, sous réserve d’accès autorisé. |
| D08 | Préserver l’architecture multisport de l’équipe pour intégrer le volley au parcours existant. |
| D09 | Un service Vision et un point d’entrée communs pour les deux sports. |
| D10 | Utiliser les mêmes dépendances lorsque compatibles. Tester les deux sports avant tout changement partagé. |
| D11 | Reconcevoir les algorithmes volley sans modifier les algorithmes football. |
| D12 | Comparer modèles préentraînés, géométrie et méthodes hybrides selon les difficultés observées. |
| D13 | Développer sous Ubuntu WSL 2 pour rester proche de la cible Linux. |
| D14 | Évaluer qualité et impact environnemental ensemble. |
| D15 | Commencer sur 30 s, puis plusieurs échanges et séquences longues. Limite finale ouverte. |
| D16 | Tester en premier un détecteur de repères préentraîné, puis la géométrie classique. Comparer les erreurs et coûts. |
| D17 | Automatique sans correction au départ. Envisager la correction des quatre coins seulement si nécessaire. Cette décision précise D16. |
| D18 | Médiane temporelle couleur puis netteté pour réduire les joueurs mobiles et renforcer les lignes. |
| D19 | Une calibration initiale réutilisée sans contrôle périodique ni recalibration. Un déplacement de caméra invalide l’hypothèse. |
| D20 | Arrêter en cas d’échec de calibration pour éviter les résultats géométriques trompeurs. |
| D21 | Définir 18 × 9 m dans la configuration pour éviter la saisie manuelle. |
| D22 | Contrôler confiance du modèle, géométrie et erreur indépendante. Pour la méthode classique, définir le contrôle correspondant sans fournir de faux score IA. |
| D23 | Objectif provisoire de 0,25 m d’erreur moyenne. Relever aussi le maximum. |
| D24 | Nombre minimal de contrôles ouvert. Évaluer la couverture spatiale et les rejets avant de le fixer. |
| D25 | Joueurs : modèle volley, généraliste léger, approches classiques. Ajouter une règle ciblée à tout moment si elle suffit. |
| D26 | Marge fixe derrière les deux fonds pour les services, aucune marge latérale. Profondeur à tester. |
| D27 | Viser six joueurs par équipe en tenant compte des occultations, des positions et de la continuité. |
| D28 | Côté du filet et continuité de la piste pour gérer le libéro sans calcul de couleur. |
| D29 | Tester ByteTrack, puis méthodes mathématiques, BoT-SORT et combinaisons utiles. Réidentification visuelle en dernier recours. |
| D30 | Prédiction pour associer les pistes et interpolation fiable pour les résultats différés. |
| D31 | Limite initiale de 0,5 s pour interpoler un joueur, configurable et indépendante des FPS. |
| D32 | Identifiants numériques automatiques sans lecture de maillot ni identification nominative. |
| D33 | Lisser les trajectoires des joueurs. Ajouter une détection géométrique des sauts si les erreurs le justifient. |
| D34 | Ballon : détecteur spécialisé, modèle temporel, algorithmes classiques. Hybride possible dès le premier essai. |
| D35 | Progresser de la détection indépendante vers Kalman, paraboles et modèles temporels selon les échecs. Abandonner tôt les impasses. |
| D36 | Pour les lacunes du ballon, tester interpolation linéaire, parabolique puis Kalman. Laisser inconnues les estimations trop incertaines. |
| D37 | Points fixes au départ, position du ballon explicitement approximative. Variation de taille du ballon ensuite si validée. |
| D38 | Explorer une hauteur relative par géométrie et physique avant toute IA dédiée. Mètres uniquement après validation. |
| D39 | Deux niveaux d’événements définis dans le SRS, section 4. |
| D40 | Privilégier les modèles d’actions préentraînés et hybrides. Exploiter les règles seules pour les événements simples si fiables. |
| D41 | Attribuer séparément équipe et joueur selon la confiance pour éviter les fausses attributions. |
| D42 | Conserver ou exclure uniquement, sans éditer les événements ni relancer la vision. |
| D43 | Tout sélectionner initialement. Filtrer la liste sans modifier la sélection. |
| D44 | Onze indicateurs individuels, J01 à J11. |
| D45 | Onze indicateurs collectifs, E01 à E11. |
| D46 | Neuf indicateurs d’extrait, G01 à G09. |
| D47 | Signaler les données insuffisantes, la couverture mesurable et les valeurs indisponibles. |
| D48 | Synchroniser vidéo, annotations activables, plan et chronologie si le frontend le permet. Dessiner depuis les données pour éviter une seconde vidéo. |
| D49 | Réutiliser les composants communs. Tableaux en priorité, autres vues selon compatibilité. |
| D50 | Exports utilisateur conditionnels, CSV puis JSON. |
| D51 | Isoler les modules volley et ne partager que les fonctions réellement communes. |
| D52 | Registre des pipelines pour éviter le chargement de modèles inutilisés. |
| D53 | Contrat JSON ouvert après audit backend. Préserver la structure commune et autoriser des données propres à chaque sport. |
| D54 | Tests unitaires, intégration, bout en bout, régression et évaluation IA. CI légère et essais vidéo ciblés. |
| D55 | Seuils volley provisoires consignés dans le plan qualité. Justifier chaque révision. |
| D56 | Cinq scénarios V1 à V5 pour séparer réglage et validation indépendante. |
| D57 | CodeCarbon pour l’exécution, RGESN pour les pratiques et contribution à Boavizta e-footprint pour le scénario global. |
| D58 | Préférer la solution admissible la moins énergivore. Justifier un surcoût par un gain de qualité significatif. |
| D59 | Ajuster résolution et fréquence par module, réutiliser les calculs, limiter les copies et purger les fichiers temporaires. Vérifier chaque gain. |
| D60 | Accepter une caméra fixe sans imposer la visibilité des quatre coins. Utiliser au moins quatre correspondances géométriques non dégénérées pour l’homographie. Exploiter plusieurs images en cas d’occultation temporaire. Vérifier la précision sur des repères indépendants et interrompre l’analyse si la calibration est insuffisante. Précise D02 et complète D23. |

## 10. Scénarios de qualité

Le [plan qualité](Plan-qualite-et-tests.md) définit les mesures. Les critères critiques portent sur l’arrêt après échec de calibration, les lacunes de suivi, la stabilité des identifiants, les sélections réversibles et le coût par analyse.

## 11. Risques et dette technique

- Contrat JSON, gestion des absences et responsabilité des statistiques à examiner avec le backend.
- Caméra déplacée, lignes multisports et angles inconnus susceptibles d’invalider une calibration unique.
- Inversion des côtés entre sets, joueurs masqués ou sortant latéralement et changements d’identité susceptibles de biaiser les cumuls.
- Modèles annoncés à vérifier sur CPU pour disponibilité des poids, licence et transfert aux prises de vue retenues.
- Un seul match filmé sous plusieurs angles ne suffit pas pour conclure à la généralisation.

## 12. Glossaire et références

**Homographie** : transformation entre deux plans. **IDF1** : mesure de cohérence des identités suivies. **ReID** : réidentification visuelle. **Wh** : énergie consommée. **gCO₂eq** : émissions de gaz à effet de serre exprimées en équivalent CO₂.

Références équipe : [avancement V2](https://insa-toulouse-team-xdtk1v8g.atlassian.net/wiki/spaces/SVAAT/pages/12451845), [chaîne de traitement](https://insa-toulouse-team-xdtk1v8g.atlassian.net/wiki/spaces/SVAAT/pages/4227105), [jalon 2](https://insa-toulouse-team-xdtk1v8g.atlassian.net/wiki/spaces/SVAAT/pages/11206666).

## Annexe A — Solutions existantes étudiées le 25 décembre 2026

### Stratégie de réutilisation

Rechercher les solutions existantes avant tout développement spécifique.
Vérifier leurs poids, leurs licences, leurs dépendances et leur compatibilité
avec l’architecture commune. Comparer les résultats et le coût énergétique.
Adapter uniquement les fonctionnalités insuffisantes.

| Composant | Candidat | État |
|---|---|---|
| Terrain | VOLLEY-REF AI, YOLO11n-pose | Poids téléchargés |
| Joueurs | VolliQ, YOLOv8n | Poids téléchargés |
| Équipes | VolliQ ou position et suivi | À comparer |
| Arbitre | VolliQ | Poids téléchargés |
| Joueurs alternatif | VolleyVision, YOLOv8m | Poids disponibles |
| Ballon | VolleyVision, YOLOv7-tiny | Poids disponibles |
| Ballon alternatif | VOLLEY-REF AI, YOLO11s | Disponibilité locale à vérifier |
| Actions | VolleyVision, YOLOv8m | Poids disponibles |
| Suivi | ByteTrack et BoT-SORT | À comparer |
| Suivi alternatif | DaSiamRPN | Poids ONNX disponibles |
| Projection | Homographie OpenCV | À évaluer |

Le modèle VolliQ regroupe les classes Ball, Player_A, Judge et Player_B.
Les poids GitHub et Kaggle best.pt ont une empreinte SHA-256 identique.

Le modèle d’actions VolleyVision contient les classes block, defense,
serve, set et spike. La reconnaissance temporelle des événements
reste à vérifier.

VOLLEY-REF AI propose 14 repères et un calcul d’homographie existant.
Le modèle annonce un mAP50 de 29 % pour les repères. Sa précision
géométrique doit être mesurée avant toute adoption.

### Traçabilité des poids

| Modèle | SHA-256 |
|---|---|
| VolliQ | `b6ad70122747f1fdf03698ecc6cc4e4cf51252733decfe7590de24d7524bd95c` |
| VOLLEY-REF AI terrain | `d94d5c4e5c9344e5b8ef89c41f76c2912751f38ed8ae281dc8f380928329ec88` |

### Sources

- [VolliQ](https://github.com/Hirusha99/volliq)
- [VolleyVision](https://github.com/shukkkur/VolleyVision)
- [VOLLEY-REF AI](https://github.com/David-dsv/volley-ref-ai)
- [Poids VOLLEY-REF AI](https://huggingface.co/Davidsv/volley-ref-ai)

Les conditions de réutilisation et de redistribution restent à vérifier
avant intégration. Aucun modèle n’est définitivement retenu.
