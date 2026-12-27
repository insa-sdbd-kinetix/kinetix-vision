# SRS · Analyse de volleyball intérieur

Version 0.2 · Exigences de la branche volley. Les identifiants renvoient au [plan de vérification](Plan-qualite-et-tests.md). Les choix techniques figurent dans [arc42](arc42.md).

## 1. Périmètre et vocabulaire

L’utilisateur est la personne qui analyse une vidéo. Le service Vision fournit les observations au système Kinetix. L’affichage, la sélection des événements et les exports dépendent des interfaces de l’équipe.

Une **piste** regroupe les observations attribuées à un même joueur. Une **détection** vient d’une image, une **interpolation** estime une observation manquante. Une **exclusion** retire un événement des calculs utilisateur tout en conservant la détection initiale.

| Niveau | Portée |
|---|---|
| P1 | Cible initiale sur extrait court, événements de base et statistiques correspondantes |
| P2 | Extension progressive après validation des données nécessaires |
| Conditionnel | Faisabilité, précision ou intégration à confirmer avant engagement |

## 2. Cas d’utilisation

| Cas | Précondition | Parcours nominal | Variante ou échec |
|---|---|---|---|
| CU01 · Lancer une analyse | Vidéo locale disponible | Choisir le volleyball, importer, lancer. Le système vérifie le média et calibre le terrain. | Média illisible ou calibration invalide, afficher la cause et arrêter. |
| CU02 · Revoir un échange | Analyse disponible | Sélectionner un événement, synchroniser vidéo et plan, activer les identifiants. | Signaler les données manquantes et masquer les positions inconnues. |
| CU03 · Valider les événements | Liste des détections disponible | Filtrer par confiance, revoir, exclure ou réintégrer, valider la sélection. | Un filtre seul laisse les compteurs inchangés. Une sélection vide reste valide. |
| CU04 · Consulter les résultats | Analyse disponible | Consulter les tableaux par joueur, équipe et extrait avec couverture. | Si la mesure est impossible, afficher « Indisponible ». |
| CU05 · Exporter | Export pris en charge | Télécharger les résultats de la sélection courante en CSV, puis éventuellement en JSON. | Tant que le format est indisponible, ne pas proposer l’action. |

## 3. Exigences vérifiables

**Calibration retenue pour le MVP · [D64](D64-calibration.md).** Pour un cadrage fixe pris en charge, estimer automatiquement la projection au sol sans clic obligatoire. Réutiliser la calibration tant que le cadrage reste identique. Un zoom ou un déplacement impose de réexaminer la projection. La correction manuelle est reportée. Les clics des essais servent uniquement à mesurer les écarts. La précision au sol ne couvre ni les objets en vol ni les décisions de faute sur une ligne.

| ID | Comportement attendu |
|---|---|
| EX01 | Traiter le volleyball intérieur 6 contre 6 avec une caméra fixe, sans zoom ni changement de plan. Aucun nombre minimal de coins visibles n’est imposé. Au moins quatre correspondances géométriques exploitables et correctement réparties sont nécessaires pour une homographie. La précision doit être vérifiée indépendamment. Accepter différents angles selon validation. |
| EX02 | Utiliser le parcours d’import commun. Commencer les essais sur 30 s et augmenter la durée progressivement. Aucune durée maximale garantie avant mesure. |
| EX03 | Calibrer automatiquement une seule fois au début sur un terrain de 18 × 9 m. Vérifier confiance, cohérence géométrique et erreur sur repères indépendants. En cas d’échec, expliquer la cause et interrompre avant le suivi. Aucune correction manuelle initiale. |
| EX04 | Détecter les joueurs en fonction de la position de leurs pieds, avec une marge fixe derrière les deux lignes de fond uniquement. Viser six joueurs par équipe en tenant compte de la confiance, de la position et de la continuité. Accepter les occultations sans inventer de joueur. |
| EX05 | Donner à chaque piste un identifiant numérique unique dans l’analyse. Afficher l’équipe séparément ou comme préfixe. Attribuer par côté du filet et continuité, y compris pour le libéro. Ne pas exiger de numéro de maillot. |
| EX06 | Distinguer positions détectées, interpolées et inconnues. Maintenir les pistes brièvement par prédiction, interpoler seulement si l’identité est fiable, limiter l’effet des sauts sur les déplacements. |
| EX07 | Suivre le ballon dans la vidéo. Estimer les absences brèves si la trajectoire est suffisamment contrainte. En cas de contact ambigu ou d’incertitude excessive, conserver une lacune. |
| EX08 | Afficher joueurs et ballon sous forme de points de taille fixe. Signaler le caractère approximatif de la position 2D du ballon en vol. Conditionnellement, varier sa taille selon une hauteur relative validée. |
| EX09 | Horodater chaque événement, indiquer son type et son score de confiance. Ajouter équipe et joueur séparément lorsque fiables. Conserver un événement même si son auteur est inconnu. |
| EX10 | Sélectionner tous les événements initialement. Autoriser uniquement leur exclusion et réintégration. Recalculer les statistiques concernées sans relancer la vision. Interdire ajout et modification. |
| EX11 | Calculer les indicateurs de la section 5 selon leur niveau de disponibilité. Afficher la couverture mesurable et avertir si elle est insuffisante. Distinguer zéro mesuré et valeur indisponible. |
| EX12 | Synchroniser lecture, plan 2D et chronologie interactive. Permettre le masquage des annotations et identifiants. Réutiliser les composants communs et privilégier les tableaux. Compatibilité frontend à vérifier. |
| EX13 | Si réalisables, proposer successivement les exports CSV puis JSON en respectant les exclusions. Aucun PDF prévu. |
| EX14 | Le choix du sport déclenche uniquement le traitement correspondant. Préserver le fonctionnement du football et vérifier le contrat de sortie commun avant intégration. |
| EX15 | Mesurer ressources et qualité sur le même extrait. Éviter la duplication des analyses, des vidéos annotées et des traitements à chaque modification de sélection. |

## 4. Événements

- **P1** — Début et fin d’échange, service, passage du filet, contact joueur-ballon, point de chute.
- **P2** — Réception, passe, attaque, bloc et défense.
- **Exclus** — Ace, décision intérieur ou extérieur, attribution de points et fautes.

Un passage du filet, un contact ou un point de chute ne suffit pas à attribuer un point. Une action spécialisée peut décrire le même contact. Le calcul du total des contacts doit éviter les doublons.

## 5. Catalogue des 31 statistiques

| Portée | P1 | P2 |
|---|---|---|
| Joueur · 11 | J01 distance parcourue (m), J02 vitesse moyenne (m/s), J03 vitesse maximale (m/s), J04 temps de présence détectée sur le terrain (s), J05 contacts, J06 services | J07 réceptions, J08 passes, J09 attaques, J10 blocs, J11 défenses |
| Équipe · 11 | E01 distance totale (m), E02 distance moyenne par joueur suivi (m), E03 contacts, E04 services, E05 passages du filet attribués à l’équipe | E06 réceptions, E07 passes, E08 attaques, E09 blocs, E10 défenses, E11 contacts moyens avant renvoi |
| Extrait · 9 | G01 durée vidéo (s), G02 temps de jeu effectif (s), G03 échanges, G04 durée moyenne des échanges (s), G05 échange le plus long (s), G06 contacts moyens par échange, G07 passages du filet moyens par échange | G08 durée moyenne entre échanges (s), G09 part de temps de jeu effectif (%) |

### Règles de calcul et limites

- Cumuler les déplacements sur les segments exploitables, sans relier artificiellement deux positions séparées par une lacune non résolue. Distinguer le temps réellement détecté des intervalles estimés.
- Un événement sans joueur peut contribuer au total d’équipe si celle-ci est connue. Un événement sans équipe peut contribuer au total général.
- G09 vaut 100 × G02 / G01. Une moyenne sans dénominateur valide est indisponible. Une exclusion de début ou de fin d’échange ne doit pas fusionner deux échanges distincts.
- Avant validation statistique, préciser le traitement des échanges tronqués, la fenêtre de vitesse maximale, le dénominateur de couverture et les changements de côté. Documenter les limites des pistes fragmentées et des récupérations hors des lignes latérales.
- Hors périmètre statistique : vitesse du ballon, nombre et hauteur des sauts, taux de réussite, répartition des attaques par zone et points remportés.
