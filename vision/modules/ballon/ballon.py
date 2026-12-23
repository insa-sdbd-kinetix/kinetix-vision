"""Ballon : choix du ballon parmi les détections, image par image ou sur tout l'extrait.

Deux méthodes (`ballon.methode` dans la config) :

- "coco" (baseline) : la détection COCO `sports ball` la plus confiante de chaque image,
  voir `choisir_ballon` ;
- "soccana" : un détecteur dédié au foot (YOLO11n entraîné en 1280 px, classe Ball) donne
  des candidats avec un seuil très bas. On retire les candidats sur le haut d'un joueur et les
  candidats immobiles (ballon posé hors jeu, point de penalty), puis on garde la trajectoire la
  plus cohérente sur tout l'extrait, et on comble ses trous. Voir `trajectoire_ballon`.
  Repris des essais du 06/12 (`soccana_detection_trajectoire_v2.py`), sans la compensation
  du mouvement de caméra : la caméra est fixe (règle de tournage du projet).

Toutes les boîtes sont au format du pipeline : x, y (coin haut gauche), largeur, hauteur,
confiance, en pixels.
"""

import numpy as np

# Réglages par défaut de la trajectoire (repris de l'essai du 06/12, vidéo à 60 im/s).
# `v_max_px` dépend de la vidéo (résolution, images par seconde) : il se règle dans la config.
REGLAGES_TRAJECTOIRE = {
    "v_max_px": 25.0,  # déplacement maximal du ballon entre deux images, en pixels
    "trou_max": 6,  # nombre maximal d'images sans candidat au sein d'une trajectoire
    "poids_distance": 0.3,  # poids du déplacement dans le coût d'une transition
    "penalite_trou": 0.1,  # pénalité par image manquante
    "score_min": 1.2,  # score minimal pour garder une trajectoire
    "chaines_max": 20,  # nombre maximal de trajectoires sur l'extrait
    "interpoler": True,  # comble les trous d'une trajectoire en ligne droite
}

REGLAGES_IMMOBILES = {
    "fenetre": 15,  # images regardées avant et après chaque candidat
    "rayon_px": 4.0,  # « au même endroit » = à moins de 4 pixels
    "part": 0.5,  # retiré s'il est au même endroit dans au moins 50 % de la fenêtre
    "voisins_min": 8,  # en dessous (bords de l'extrait), on ne décide pas
}


def choisir_ballon(ballons):
    """Choisit le ballon le plus confiant de l'image.

    Parameters
    ----------
    ballons : np.ndarray
        Détections de ballon (m, 5) : x, y, largeur, hauteur, confiance.

    Returns
    -------
    np.ndarray or None
        Le ballon choisi (5,), ou None s'il n'y a aucune détection.
    """
    if len(ballons) == 0:
        return None
    meilleur = int(np.argmax(ballons[:, 4]))
    return ballons[meilleur]


def centres(boites):
    """Centre de chaque boîte.

    Parameters
    ----------
    boites : array_like
        Boîtes (n, 4 ou plus) : x, y, largeur, hauteur, ...

    Returns
    -------
    np.ndarray
        Points (n, 2) en pixels.
    """
    points = np.zeros((len(boites), 2))
    if len(boites) == 0:
        return points
    boites = np.asarray(boites, dtype=np.float64).reshape(len(boites), -1)
    points[:, 0] = boites[:, 0] + boites[:, 2] / 2
    points[:, 1] = boites[:, 1] + boites[:, 3] / 2
    return points


def sur_un_joueur(ballons, joueurs, part_haute=0.7, conf_min=0.3):
    """Indique les candidats posés sur le haut d'un joueur (tête, maillot, short).

    Le détecteur y voit souvent un ballon. Les pieds (le bas de la boîte) restent autorisés :
    c'est là qu'est le ballon pendant une passe ou une conduite.

    Parameters
    ----------
    ballons : np.ndarray
        Candidats (m, 5).
    joueurs : np.ndarray
        Personnes détectées (n, 5).
    part_haute : float, optional
        Part haute de la boîte du joueur où un candidat est rejeté (0,7 = 70 %).
    conf_min : float, optional
        Seuls les joueurs au moins aussi confiants comptent.

    Returns
    -------
    np.ndarray
        Booléens (m,).
    """
    rejete = np.zeros(len(ballons), dtype=bool)
    if len(ballons) == 0 or len(joueurs) == 0:
        return rejete
    joueurs = joueurs[joueurs[:, 4] >= conf_min]
    points = centres(ballons)
    for k in range(len(ballons)):
        cx, cy = points[k]
        for x, y, w, h, _ in joueurs:
            if x <= cx <= x + w and y <= cy <= y + part_haute * h:
                rejete[k] = True
                break
    return rejete


def retirer_immobiles(candidats, fenetre=15, rayon_px=4.0, part=0.5, voisins_min=8):
    """Retire les candidats qui restent au même endroit de l'image d'une image à l'autre.

    Un ballon posé au bord de la touche, un point de penalty ou une tache sur la pelouse sont
    détectés à la même place sur presque toutes les images ; le ballon en jeu, non. La caméra
    étant fixe, « au même endroit » se mesure directement en pixels.

    Parameters
    ----------
    candidats : list of np.ndarray
        Candidats (m_t, 5) de chaque image de l'extrait, dans l'ordre.
    fenetre : int, optional
        Nombre d'images regardées avant et après.
    rayon_px : float, optional
        Distance en dessous de laquelle deux candidats sont au même endroit.
    part : float, optional
        Part des images voisines au-delà de laquelle le candidat est immobile.
    voisins_min : int, optional
        Nombre minimal d'images voisines pour décider (bords de l'extrait).

    Returns
    -------
    gardes : list of np.ndarray
        Candidats gardés, image par image.
    immobiles : list of np.ndarray
        Candidats retirés, image par image.
    """
    points = [centres(c) for c in candidats]
    gardes = []
    immobiles = []
    n_images = len(candidats)
    for t in range(n_images):
        c = candidats[t]
        if len(c) == 0:
            gardes.append(c)
            immobiles.append(c)
            continue
        compte = np.zeros(len(c))
        n_voisins = 0
        for s in range(max(0, t - fenetre), min(n_images, t + fenetre + 1)):
            if s == t:
                continue
            n_voisins += 1
            if len(points[s]) == 0:
                continue
            ecarts = points[t][:, None, :] - points[s][None, :, :]
            distances = np.hypot(ecarts[..., 0], ecarts[..., 1])
            compte += distances.min(axis=1) < rayon_px
        if n_voisins >= voisins_min:
            immobile = compte / n_voisins >= part
        else:
            immobile = np.zeros(len(c), dtype=bool)
        gardes.append(c[~immobile])
        immobiles.append(c[immobile])
    return gardes, immobiles


def meilleure_chaine(images, points, confiances, actif, reglages):
    """Trouve la suite de candidats de meilleur score (programmation dynamique).

    Le score d'une chaîne est la somme des confiances de ses candidats, moins un coût par
    transition : déplacement (rapporté au déplacement maximal) et images manquantes. Une
    transition plus rapide que `v_max_px` par image est interdite.

    Parameters
    ----------
    images : list of int
        Numéro de chaque image.
    points : list of np.ndarray
        Centres (m_t, 2) des candidats de chaque image.
    confiances : list of np.ndarray
        Confiances (m_t,) des candidats de chaque image.
    actif : np.ndarray
        Booléens (T,) : images encore libres (pas prises par une chaîne précédente).
    reglages : dict
        Voir `REGLAGES_TRAJECTOIRE`.

    Returns
    -------
    chaine : list of tuple or None
        [(indice de l'image, indice du candidat), ...] dans l'ordre, ou None.
    score : float
    """
    n_images = len(points)
    meilleur = [np.zeros(len(p)) for p in points]
    precedent = [[(-1, -1)] * len(p) for p in points]
    for t in range(n_images):
        if not actif[t] or len(points[t]) == 0:
            continue
        for j in range(len(points[t])):
            score, avant = confiances[t][j], (-1, -1)
            for s in range(max(0, t - reglages["trou_max"]), t):
                if not actif[s] or len(points[s]) == 0:
                    continue
                dt = max(1, images[t] - images[s])
                distances = np.hypot(
                    points[s][:, 0] - points[t][j, 0], points[s][:, 1] - points[t][j, 1]
                )
                possible = distances <= reglages["v_max_px"] * dt
                if not possible.any():
                    continue
                cout = reglages["poids_distance"] * distances / (reglages["v_max_px"] * dt)
                cout = cout + reglages["penalite_trou"] * (t - s - 1)
                valeurs = np.where(possible, meilleur[s] - cout, -np.inf)
                k = int(np.argmax(valeurs))
                if confiances[t][j] + valeurs[k] > score:
                    score, avant = confiances[t][j] + valeurs[k], (s, k)
            meilleur[t][j] = score
            precedent[t][j] = avant

    fin, score_fin = None, -np.inf
    for t in range(n_images):
        if not actif[t] or len(points[t]) == 0:
            continue
        j = int(np.argmax(meilleur[t]))
        if meilleur[t][j] > score_fin:
            score_fin, fin = meilleur[t][j], (t, j)
    if fin is None:
        return None, 0.0

    chaine = []
    courant = fin
    while courant != (-1, -1):
        chaine.append(courant)
        courant = precedent[courant[0]][courant[1]]
    return chaine[::-1], float(score_fin)


def trajectoire_ballon(images, candidats, reglages=None):
    """Position du ballon sur tout l'extrait, à partir des candidats de chaque image.

    On cherche la meilleure chaîne de candidats, on la garde si son score dépasse
    `score_min`, on bloque ses images, et on recommence (au plus `chaines_max` fois). Entre
    deux candidats d'une chaîne, les images manquantes sont comblées en ligne droite.

    Parameters
    ----------
    images : list of int
        Numéro de chaque image de l'extrait, dans l'ordre.
    candidats : list of np.ndarray
        Candidats (m_t, 5) de chaque image, déjà filtrés.
    reglages : dict or None, optional
        Remplace une partie de `REGLAGES_TRAJECTOIRE`.

    Returns
    -------
    dict
        {numéro d'image: (boîte (5,), interpolé)}. La boîte d'une image interpolée a une
        confiance de 0.
    """
    tout = dict(REGLAGES_TRAJECTOIRE)
    if reglages:
        tout.update(reglages)
    points = [centres(c) for c in candidats]
    confiances = []
    for c in candidats:
        if len(c) == 0:
            confiances.append(np.zeros(0))
        else:
            confiances.append(np.asarray(c, dtype=np.float64)[:, 4])

    actif = np.ones(len(candidats), dtype=bool)
    resultat = {}
    for _ in range(tout["chaines_max"]):
        chaine, score = meilleure_chaine(images, points, confiances, actif, tout)
        if chaine is None or score < tout["score_min"]:
            break
        boites = []
        for t, j in chaine:
            boite = np.asarray(candidats[t][j], dtype=np.float32)
            resultat[images[t]] = (boite, False)
            boites.append((images[t], boite))
        if tout["interpoler"]:
            for (image_a, a), (image_b, b) in zip(boites[:-1], boites[1:], strict=True):
                for image in range(image_a + 1, image_b):
                    if image in resultat:
                        continue
                    alpha = (image - image_a) / (image_b - image_a)
                    boite = a.copy()
                    boite[:4] = a[:4] + alpha * (b[:4] - a[:4])
                    boite[4] = 0.0
                    resultat[image] = (boite, True)
        actif[chaine[0][0] : chaine[-1][0] + 1] = False
    return resultat
