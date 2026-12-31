"""Ballon : choix du ballon parmi les détections, image par image ou sur tout l'extrait.

Méthodes (`ballon.methode` dans la config) :

- "coco" (baseline) : la détection COCO `sports ball` la plus confiante de chaque image,
  voir `choisir_ballon` ;
- "soccana" et "kinetix" (retenue) : un détecteur dédié au foot donne des candidats avec un
  seuil très bas, puis `choisir_ballons` décide sur tout l'extrait : candidats immobiles
  retirés (ballon posé hors jeu, point de penalty), trajectoires de meilleur score total
  (`trajectoire_ballon`), puis ponts entre deux détections parmi les candidats faibles, ballon
  en l'air ou flou (`relier_trous`). La caméra est fixe (règle de tournage du projet) : pas de
  compensation de son mouvement.

Toutes les boîtes sont au format du pipeline : x, y (coin haut gauche), largeur, hauteur,
confiance, en pixels.
"""

import cv2
import numpy as np
from scipy.spatial import cKDTree

# Réglages par défaut de la trajectoire (vidéo 4096 px de large, 25 images par seconde).
# `v_max_px` dépend de la vidéo : `run.adapter_reglages` l'adapte.
REGLAGES_TRAJECTOIRE = {
    "conf_neutre": 0.15,  # confiance qui ne rapporte ni ne coûte rien ; plus bas = pénalité
    "cout_depart": 8.0,  # prix d'une nouvelle trajectoire : il faut plusieurs bonnes détections
    "cout_vitesse": 5.0,  # prix d'un déplacement à `v_max_px` par image (au carré)
    "cout_trou": 0.2,  # prix d'une image sans candidat
    "v_max_px": 60.0,  # déplacement maximal du ballon entre deux images, en pixels
    "trou_max": 25,  # images sans candidat tolérées dans une trajectoire
    "candidats_max": 8,  # candidats regardés par image, les plus sûrs
    "gain_immobile": 0.0005,  # gain d'un candidat immobile : gardé seulement s'il est relié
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


def fusionner_candidats(a, b, rayon_px=8.0):
    """Réunit les candidats de deux détecteurs : confiance = moyenne des deux avis.

    Un candidat vu par un seul détecteur garde la moitié de sa confiance. Une chaussure ou un
    drapeau trompe rarement les deux détecteurs, le ballon est souvent vu par les deux.

    Parameters
    ----------
    a, b : np.ndarray
        Candidats (n, 5) et (m, 5) : x, y, largeur, hauteur, confiance.
    rayon_px : float, optional
        Distance entre centres en dessous de laquelle c'est le même objet.

    Returns
    -------
    np.ndarray
        Candidats (k, 5), boîtes moyennées pour les objets vus deux fois.
    """
    a, b = (np.asarray(x, dtype=np.float32).reshape(-1, 5) for x in (a, b))
    reste = np.ones(len(b), dtype=bool)
    fusion = []
    for candidat in a[np.argsort(-a[:, 4])]:
        ecarts = np.hypot(*(centres(b) - centres(candidat[None])).T)
        ecarts[~reste] = np.inf
        if len(b) and ecarts.min() < rayon_px:
            k = ecarts.argmin()
            reste[k] = False
            fusion.append((candidat + b[k]) / 2)
        else:
            fusion.append(candidat * [1, 1, 1, 1, 0.5])
    fusion += [candidat * [1, 1, 1, 1, 0.5] for candidat in b[reste]]
    return np.array(fusion, dtype=np.float32).reshape(-1, 5)


def dans_zone(boites, zone):
    """Boîtes (n, 4 ou plus) dont le centre est dans la zone (h, w) : booléens (n,)."""
    colonnes = (boites[:, 0] + boites[:, 2] / 2).astype(int).clip(0, zone.shape[1] - 1)
    lignes = (boites[:, 1] + boites[:, 3] / 2).astype(int).clip(0, zone.shape[0] - 1)
    return zone[lignes, colonnes]


def retirer_immobiles(
    candidats, fenetre=15, rayon_px=4.0, part=0.5, voisins_min=8, pas=1, groupe=1
):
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
    pas : int, optional
        Une image voisine regardée sur `pas`, pour une longue fenêtre.
    groupe : int, optional
        Images comptées ensemble. Quand une image sur trois est fouillée en entier
        (`fouille.pas`), un objet fixe peut n'être vu que sur celle-là : il faut 3.

    Returns
    -------
    gardes : list of np.ndarray
        Candidats gardés, image par image.
    immobiles : list of np.ndarray
        Candidats retirés, image par image.
    """
    n = len(candidats)
    fins = np.cumsum([len(c) for c in candidats])
    if n == 0 or fins[-1] == 0:
        return list(candidats), list(candidats)
    points = np.concatenate([np.reshape(centres(c), (-1, 2)) for c in candidats])
    rangs = np.repeat(np.arange(n), np.diff(np.r_[0, fins])) // groupe
    n, fenetre = -(-n // groupe), max(fenetre // groupe, 1)
    pas, voisins_min = max(pas // groupe, 1), max(voisins_min // groupe, 1)
    compte = np.zeros(len(points))
    for reste in range(pas):  # les images t, comparées aux images t - fenetre + k * pas
        ici = np.flatnonzero(rangs % pas == reste)
        voisins = np.flatnonzero((rangs + fenetre) % pas == reste)
        for debut in range(0, n, 2 * fenetre):
            bornes = [debut, debut + 2 * fenetre]
            a = ici[slice(*np.searchsorted(rangs[ici], bornes))]
            bornes = [debut - fenetre, debut + 3 * fenetre]
            b = voisins[slice(*np.searchsorted(rangs[voisins], bornes))]
            if len(a) == 0 or len(b) == 0:
                continue
            arbre = cKDTree(points[a])
            paires = arbre.sparse_distance_matrix(
                cKDTree(points[b]), rayon_px, output_type="ndarray"
            )
            i, t = a[paires["i"]], rangs[b[paires["j"]]]
            ecart = np.abs(t - rangs[i])
            proches = (paires["v"] < rayon_px) & (ecart > 0) & (ecart <= fenetre)
            revus = np.unique(i[proches] * n + t[proches]) // n  # une fois par image voisine
            compte += np.bincount(revus, minlength=len(points))
    decalages = np.arange(-fenetre, fenetre + 1, pas)
    decalages = decalages[decalages != 0]
    n_voisins = np.searchsorted(decalages, n - rangs) - np.searchsorted(decalages, -rangs)
    immobile = (n_voisins >= voisins_min) & (compte >= part * n_voisins)
    par_image = np.split(immobile, fins[:-1])
    gardes = [c[~m] for c, m in zip(candidats, par_image, strict=True)]
    return gardes, [c[m] for c, m in zip(candidats, par_image, strict=True)]


def meilleur_chemin(images, points, gains, reglages):
    """Trajectoires du ballon de meilleur score total sur tout l'extrait.

    Programmation dynamique : à chaque image, le ballon est absent ou sur un candidat. Prendre un
    candidat rapporte son gain ; passer d'un candidat au suivant coûte selon la vitesse et les
    images sautées ; repartir d'un autre endroit coûte `cout_depart`. Le ballon n'est donc jamais
    forcé : une suite de candidats faibles ne paie pas son départ et reste vide.

    Parameters
    ----------
    images : list of int
        Numéro de chaque image.
    points : list of np.ndarray
        Centres (m_t, 2) des candidats de chaque image.
    gains : list of np.ndarray
        Gain (m_t,) de chaque candidat, négatif s'il est peu crédible.
    reglages : dict
        Voir `REGLAGES_TRAJECTOIRE`.

    Returns
    -------
    list of list of tuple
        Trajectoires dans l'ordre du temps, chacune [(indice de l'image, indice du candidat), ...].
    """
    n_max = max((len(p) for p in points), default=0)
    if n_max == 0:
        return []
    numeros = np.asarray(images, dtype=np.float64)
    scores = np.full((len(points), n_max), -np.inf)
    positions = np.zeros((len(points), n_max, 2))
    precedents = {}
    # Meilleur score de tout ce qui finit avant l'image courante, et son dernier candidat
    fini, dernier = 0.0, None
    for t, (points_t, gains_t) in enumerate(zip(points, gains, strict=True)):
        n = len(points_t)
        if n == 0:
            continue
        positions[t, :n] = points_t
        valeurs = np.full(n, fini - reglages["cout_depart"])
        avant = [(dernier, True)] * n
        debut = max(0, t - reglages["trou_max"] - 1)
        if t > debut:
            duree = (numeros[t] - numeros[debut:t])[:, None, None]
            distance = np.linalg.norm(positions[debut:t, :, None] - points_t[None, None], axis=3)
            vitesse = distance / duree / reglages["v_max_px"]
            cout = reglages["cout_vitesse"] * vitesse**2 + reglages["cout_trou"] * (duree - 1)
            suite = np.where(vitesse <= 1, scores[debut:t, :, None] - cout, -np.inf)
            suite = suite.reshape(-1, n)
            for j, k in enumerate(suite.argmax(axis=0)):
                if suite[k, j] > valeurs[j]:
                    valeurs[j] = suite[k, j]
                    avant[j] = ((debut + int(k) // n_max, int(k) % n_max), False)
        scores[t, :n] = valeurs + gains_t
        for j in range(n):
            precedents[t, j] = avant[j]
        j = int(scores[t, :n].argmax())
        if scores[t, j] > fini:
            fini, dernier = scores[t, j], (t, j)

    chaines, courant = [], dernier
    while courant is not None:
        chaine, depart = [], False
        while not depart:
            chaine.append(courant)
            courant, depart = precedents[courant]
        chaines.append(chaine[::-1])
    return chaines[::-1]


def trajectoire_ballon(images, candidats, reglages=None, immobiles=None):
    """Position du ballon sur tout l'extrait, à partir des candidats de chaque image.

    Le gain d'un candidat est le logarithme de sa cote (confiance / (1 - confiance)) moins celui
    de `conf_neutre` : voir `meilleur_chemin`. Entre deux candidats d'une trajectoire, les images
    manquantes sont comblées en ligne droite.

    Un objet immobile peut être un ballon posé pour un corner, ou un point de penalty. Son gain
    est presque nul : seul, il ne paie jamais le prix d'une trajectoire ; il n'est gardé que
    si un ballon en mouvement y arrive ou en part.

    Parameters
    ----------
    images : list of int
        Numéro de chaque image de l'extrait, dans l'ordre.
    candidats : list of np.ndarray
        Candidats (m_t, 5) de chaque image, déjà filtrés.
    reglages : dict or None, optional
        Remplace une partie de `REGLAGES_TRAJECTOIRE`.
    immobiles : list of np.ndarray or None, optional
        Candidats immobiles (k_t, 5) de chaque image, voir `retirer_immobiles`.

    Returns
    -------
    dict
        {numéro d'image: (boîte (5,), interpolé)}. La boîte d'une image interpolée a une
        confiance de 0.
    """
    tout = {**REGLAGES_TRAJECTOIRE, **(reglages or {})}
    retenus, gains = [], []
    neutre = np.log(tout["conf_neutre"] / (1 - tout["conf_neutre"]))
    for c in candidats:
        c = np.asarray(c, dtype=np.float32).reshape(-1, 5)
        c = c[np.argsort(-c[:, 4])[: tout["candidats_max"]]]
        confiance = c[:, 4].astype(np.float64).clip(0.005, 0.97)
        retenus.append(c)
        gains.append((np.log(confiance / (1 - confiance)) - neutre).clip(-2, 4))
    for t, c in enumerate(immobiles or []):
        c = np.asarray(c, dtype=np.float32).reshape(-1, 5)
        c = c[np.argsort(-c[:, 4])[: tout["candidats_max"]]]
        retenus[t] = np.concatenate([retenus[t], c])
        gains[t] = np.concatenate([gains[t], np.full(len(c), tout["gain_immobile"])])

    resultat = {}
    for chaine in meilleur_chemin(images, [centres(c) for c in retenus], gains, tout):
        boites = [(images[t], retenus[t][j]) for t, j in chaine]
        resultat.update({image: (boite, False) for image, boite in boites})
        if not tout["interpoler"]:
            continue
        for (image_a, a), (image_b, b) in zip(boites[:-1], boites[1:], strict=True):
            for image in range(image_a + 1, image_b):
                boite = a + (image - image_a) / (image_b - image_a) * (b - a)
                boite[4] = 0.0
                resultat[image] = (boite, True)
    return resultat


def combler_avec_joueurs(images, trajectoire, joueurs, trou_max=50, rayon_px=40.0):
    """Comble les trous de la trajectoire : ballon caché = au pied du joueur le plus proche.

    Entre deux positions connues séparées d'au plus `trou_max` images, on interpole en ligne
    droite. Si les pieds d'un joueur sont à moins de `rayon_px` du point interpolé, le ballon
    est placé à ses pieds (il est caché par le joueur ou collé à son pied).

    Parameters
    ----------
    images : list of int
        Numéro de chaque image, dans l'ordre.
    trajectoire : dict
        {numéro: (boîte (5,), interpolé)}, sortie de `trajectoire_ballon`.
    joueurs : list of np.ndarray
        Boîtes (n_t, ≥4) des joueurs de chaque image : x, y, largeur, hauteur.
    trou_max : int, optional
    rayon_px : float, optional

    Returns
    -------
    dict
        La trajectoire complétée ; les images ajoutées sont marquées interpolées.
    """
    resultat = dict(trajectoire)
    connues = [k for k, n in enumerate(images) if n in trajectoire]
    for a, b in zip(connues[:-1], connues[1:], strict=True):
        if b - a < 2 or images[b] - images[a] > trou_max:
            continue
        boite_a = np.asarray(trajectoire[images[a]][0], dtype=np.float32)
        boite_b = np.asarray(trajectoire[images[b]][0], dtype=np.float32)
        for k in range(a + 1, b):
            alpha = (images[k] - images[a]) / (images[b] - images[a])
            boite = boite_a.copy()
            boite[:4] = boite_a[:4] + alpha * (boite_b[:4] - boite_a[:4])
            boite[4] = 0.0
            boites = np.asarray(joueurs[k], dtype=np.float32)
            if len(boites):
                pieds_x = boites[:, 0] + boites[:, 2] / 2
                pieds_y = boites[:, 1] + boites[:, 3]
                centre = boite[:2] + boite[2:4] / 2
                ecarts = np.hypot(pieds_x - centre[0], pieds_y - centre[1])
                j = int(np.argmin(ecarts))
                if ecarts[j] < rayon_px:
                    boite[0] = pieds_x[j] - boite[2] / 2
                    boite[1] = pieds_y[j] - boite[3]
            resultat[images[k]] = (boite, True)
    return resultat


def pont(depart, arrivee, points, confiances, reglages):
    """Meilleur chemin du ballon entre deux positions sûres, parmi des candidats faibles.

    Programmation dynamique ancrée : le chemin part de `depart`, finit à `arrivee` et ne
    dépasse jamais `v_max_px` par image. Chaque candidat pris rapporte sa confiance plus
    `bonus` ; chaque transition coûte son déplacement (rapporté au maximum) et ses images
    manquantes. Le lien direct (aucun candidat pris) est aussi un chemin possible.

    Parameters
    ----------
    depart, arrivee : tuple
        (indice de l'image, x, y) des deux positions sûres ; indices = position dans le trou.
    points : list of np.ndarray
        Centres (m_k, 2) des candidats des images du trou, `points[k]` pour l'indice k.
    confiances : list of np.ndarray
    reglages : dict
        v_max_px, poids_distance, penalite_trou, bonus.

    Returns
    -------
    list of tuple or None
        [(indice, j), ...] candidats retenus dans l'ordre ([] = lien direct), ou None si
        aucun chemin n'est physiquement possible (les deux positions sont incompatibles).
    """
    v_max = reglages["v_max_px"]

    def cout(dt, d):
        return reglages["poids_distance"] * d / (v_max * dt) + reglages["penalite_trou"] * (dt - 1)

    # États : candidats déjà atteignables (le départ compris), en tableaux pour numpy.
    temps = [depart[0]]
    positions = [np.array(depart[1:], dtype=np.float64)]
    valeurs = [0.0]
    origines = [-1]
    cles = [None]
    for k in range(depart[0] + 1, arrivee[0]):
        if len(points[k]) == 0:
            continue
        t = np.asarray(temps, dtype=np.float64)
        q = np.asarray(positions)
        d = np.hypot(points[k][:, None, 0] - q[None, :, 0], points[k][:, None, 1] - q[None, :, 1])
        dt = k - t
        v = np.where(d <= v_max * dt, np.asarray(valeurs) - cout(dt, d), -np.inf)
        meilleurs = np.argmax(v, axis=1)
        for j, i in enumerate(meilleurs):
            if np.isfinite(v[j, i]):
                temps.append(k)
                positions.append(points[k][j].astype(np.float64))
                valeurs.append(v[j, i] + confiances[k][j] + reglages["bonus"])
                origines.append(int(i))
                cles.append((k, j))
    q = np.asarray(positions)
    dt = arrivee[0] - np.asarray(temps, dtype=np.float64)
    d = np.hypot(arrivee[1] - q[:, 0], arrivee[2] - q[:, 1])
    v = np.where(d <= v_max * dt, np.asarray(valeurs) - cout(dt, d), -np.inf)
    i = int(np.argmax(v))
    if not np.isfinite(v[i]):
        return None
    chemin = []
    while i > 0:
        chemin.append(cles[i])
        i = origines[i]
    return chemin[::-1]


def boite_centree(x, y, taille, confiance=0.0):
    """Boîte (5,) float32 de côté `taille` centrée sur (x, y)."""
    return np.array([x - taille / 2, y - taille / 2, taille, taille, confiance], dtype=np.float32)


def relier_trous(images, trajectoire, candidats, joueurs, reglages):
    """Comble les trous entre deux positions détectées du ballon.

    Pour chaque trou d'au plus `trou_max` images entre deux détections retenues :

    1. on cherche parmi les candidats faibles (ballon en l'air, flou de bougé, en partie
       caché) le chemin le plus cohérent entre les deux positions, voir `pont` ;
    2. les images restantes sont interpolées en ligne droite entre les points du chemin
       (le ballon d'une passe ou d'un tir va droit en l'absence de rebond) ;
    3. si le ballon va lentement (moins de `v_lente_px` par image), un point interpolé à
       moins de `rayon_px` des pieds d'un joueur est placé à ses pieds (conduite de balle).

    Si les deux positions sont incompatibles (trop loin pour le temps écoulé), le trou reste
    vide : l'une des deux est fausse, et une ligne entre elles traverserait le terrain.

    Parameters
    ----------
    images : list of int
        Numéro de chaque image, dans l'ordre.
    trajectoire : dict
        {numéro: (boîte (5,), interpolé)} : seules les images détectées servent d'ancres.
    candidats : list of np.ndarray
        Candidats (m_t, 5) de chaque image, seuil bas compris.
    joueurs : list of np.ndarray
        Boîtes (n_t, ≥4) des joueurs de chaque image.
    reglages : dict
        trou_max, v_max_px, poids_distance, penalite_trou, bonus, v_lente_px, rayon_px.

    Returns
    -------
    dict
        Nouvelle trajectoire : ancres, candidats du pont (détectés) et images interpolées.
    """
    ancres = [k for k, n in enumerate(images) if n in trajectoire and not trajectoire[n][1]]
    resultat = {images[k]: trajectoire[images[k]] for k in ancres}
    for a, b in zip(ancres[:-1], ancres[1:], strict=True):
        if b - a < 2 or images[b] - images[a] > reglages["trou_max"]:
            continue
        boite_a = np.asarray(trajectoire[images[a]][0], dtype=np.float32)
        boite_b = np.asarray(trajectoire[images[b]][0], dtype=np.float32)
        ca, cb = centres(boite_a[None, :])[0], centres(boite_b[None, :])[0]
        points = {k - a: centres(candidats[k]) for k in range(a + 1, b)}
        confiances = {k - a: np.asarray(candidats[k], np.float64)[:, 4] for k in range(a + 1, b)}
        chemin = pont((0, *ca), (b - a, *cb), points, confiances, reglages)
        if chemin is None:
            continue
        jalons = [(a, ca, boite_a)]
        for i, j in chemin:
            boite = np.asarray(candidats[a + i][j], dtype=np.float32)
            resultat[images[a + i]] = (boite, False)
            jalons.append((a + i, points[i][j], boite))
        jalons.append((b, cb, boite_b))
        for (k0, p0, b0), (k1, p1, b1) in zip(jalons[:-1], jalons[1:], strict=True):
            vitesse = float(np.hypot(*(p1 - p0))) / max(1, images[k1] - images[k0])
            taille = float((b0[2] + b1[2] + b0[3] + b1[3]) / 4)
            for k in range(k0 + 1, k1):
                alpha = (images[k] - images[k0]) / (images[k1] - images[k0])
                x, y = p0 + alpha * (p1 - p0)
                pieds = np.asarray(joueurs[k], dtype=np.float32)
                if vitesse < reglages["v_lente_px"] and len(pieds):
                    px = pieds[:, 0] + pieds[:, 2] / 2
                    py = pieds[:, 1] + pieds[:, 3] - taille / 2
                    ecarts = np.hypot(px - x, py - y)
                    j = int(np.argmin(ecarts))
                    if ecarts[j] < reglages["rayon_px"]:
                        x, y = px[j], py[j]
                resultat[images[k]] = (boite_centree(x, y, taille), True)
    return resultat


def retirer_decor(
    candidats,
    zones,
    fenetre=250,
    rayon_px=4.0,
    part=0.5,
    pas=5,
    conf_sol=0.0,
    fenetre_loin=50,
    part_loin=0.2,
    groupe=1,
):
    """Retire les objets fixes là où un ballon en jeu ne peut pas être posé longtemps.

    La zone de recherche comprend l'air au-dessus du terrain, donc aussi ce qui est derrière :
    parabole, projecteur, ballon de réserve au pied du but. Un candidat qui ne bouge pas est jugé
    selon l'endroit :

    - loin des lignes, un ballon en jeu est forcément en l'air : 2 s presque sur place suffisent
      pour le retirer ;
    - au bord, un ballon à remettre en jeu attend quelques secondes ; le décor, lui, reste : il
      faut le revoir au même endroit sur la moitié des 20 s autour ;
    - sur le terrain, même règle, mais pour les candidats faibles seulement : un morceau de ligne
      blanche est vu avec peu de confiance, un vrai ballon arrêté est bien vu.

    Parameters
    ----------
    candidats : list of np.ndarray
        Candidats (m_t, 5) de chaque image.
    zones : np.ndarray
        Entiers (h, w) : 2 où un ballon en jeu peut être posé, 1 au bord des lignes, 0 plus loin.
    fenetre, rayon_px, part, pas
        Voir `retirer_immobiles`.
    conf_sol : float, optional
        Confiance sous laquelle un candidat posé sur le terrain est faible.
    fenetre_loin, part_loin
        `fenetre` et `part` loin des lignes.
    groupe : int, optional
        Images comptées ensemble, voir `retirer_immobiles`.

    Returns
    -------
    list of np.ndarray
        Candidats gardés.
    """

    def retirer(candidats, surs, *reglages):
        douteux = [c[~s] for c, s in zip(candidats, surs, strict=True)]
        mobiles, _ = retirer_immobiles(douteux, *reglages, groupe=groupe)
        return [np.vstack([c[s], m]) for c, s, m in zip(candidats, surs, mobiles, strict=True)]

    pres = [dans_zone(c, zones >= 1) for c in candidats]
    candidats = retirer(candidats, pres, fenetre_loin, rayon_px, part_loin, 8, 1)
    surs = [dans_zone(c, zones == 2) & (c[:, 4] >= conf_sol) for c in candidats]
    return retirer(candidats, surs, fenetre, rayon_px, part, 8, pas)


def defavoriser_dehors(candidats, zones, malus=1.0, fenetre=12, rayon_px=4.0, part=0.5):
    """Baisse la confiance des candidats lents hors des lignes : souvent un ballon de réserve.

    Un ballon en l'air va vite, il n'est pas touché. Un ballon qui attend la remise en jeu reste
    choisi s'il est seul ; s'il y en a un autre sur le terrain, c'est l'autre qui est en jeu.

    Parameters
    ----------
    candidats : list of np.ndarray
        Candidats (m_t, 5) de chaque image.
    zones : np.ndarray
        Voir `retirer_decor`.
    malus : float, optional
        Baisse du logarithme de la cote (confiance / (1 - confiance)).
    fenetre, rayon_px, part
        Un candidat lent est un candidat immobile sur cette courte durée, voir
        `retirer_immobiles`.

    Returns
    -------
    list of np.ndarray
        Tous les candidats, confiance corrigée.
    """
    dedans = [dans_zone(c, zones == 2) for c in candidats]
    dehors = [c[~d] for c, d in zip(candidats, dedans, strict=True)]
    rapides, lents = retirer_immobiles(dehors, fenetre, rayon_px, part)
    corriges = []
    for c, d, rapide, lent in zip(candidats, dedans, rapides, lents, strict=True):
        lent = lent.copy()
        cote = lent[:, 4] / (1 - lent[:, 4]).clip(1e-6) * np.exp(-malus)
        lent[:, 4] = cote / (1 + cote)
        corriges.append(np.vstack([c[d], rapide, lent]))
    return corriges


def allers_retours(images, trajectoire, v_max_px=60.0, loin_px=300.0, duree=75, fixe_px=60.0):
    """Passages où le ballon saute sur un objet lointain, y reste immobile, puis revient.

    Un ballon ne peut pas partir et revenir plus vite que `v_max_px` par image. Pendant ces
    quelques secondes, la trajectoire suit un ballon de réserve, un gant ou une chaussure blanche.

    Parameters
    ----------
    images : list of int
        Numéro de chaque image, dans l'ordre.
    trajectoire : dict
        {numéro: (boîte (5,), interpolé)}, sortie de `trajectoire_ballon`.
    v_max_px : float, optional
        Déplacement maximal du ballon entre deux images, en pixels.
    loin_px : float, optional
        Longueur minimale des deux sauts, en pixels.
    duree : int, optional
        Images au plus dans le passage : au-delà, on ne sait plus lequel des deux est le ballon.
    fixe_px : float, optional
        Écart maximal à la position médiane du passage, en pixels.

    Returns
    -------
    list of tuple
        (première image, dernière image, centre (2,) en pixels) de chaque passage.
    """
    vues = np.array([t for t in images if t in trajectoire and not trajectoire[t][1]])
    if len(vues) < 3:
        return []
    points = centres(np.array([trajectoire[t][0] for t in vues]))
    sauts = np.linalg.norm(np.diff(points, axis=0), axis=1)
    impossibles = np.flatnonzero((sauts > v_max_px * np.diff(vues)) & (sauts >= loin_px))
    passages, libre = [], 0
    for k, a in enumerate(impossibles):
        if a < libre:
            continue
        for b in impossibles[k + 1 :]:
            if vues[b] - vues[a + 1] >= duree:
                break
            la_bas = points[a + 1 : b + 1]
            centre = np.median(la_bas, axis=0)
            retour = np.linalg.norm(points[b + 1] - points[a])
            possible = retour <= min(sauts[a], sauts[b], v_max_px * (vues[b + 1] - vues[a]))
            if possible and np.linalg.norm(la_bas - centre, axis=1).max() <= fixe_px:
                passages.append((int(vues[a + 1]), int(vues[b]), centre))
                libre = b + 1
                break
    return passages


def sans_allers_retours(images, trajectoire, candidats, immobiles, trajet, fixe_px=60.0, **regles):
    """Trajectoire refaite sans les objets de `allers_retours`, 3 fois au plus.

    Parameters
    ----------
    images : list of int
        Numéro de chaque image, dans l'ordre.
    trajectoire : dict
        Sortie de `trajectoire_ballon`.
    candidats, immobiles : list of np.ndarray
        Ceux qui ont donné cette trajectoire ; `immobiles` peut être None.
    trajet : dict
        Réglages de `trajectoire_ballon`.
    fixe_px : float, optional
        Voir `allers_retours`. Les candidats aussi près de l'objet sont retirés du passage.
    **regles
        Autres réglages de `allers_retours`.

    Returns
    -------
    dict
        Même forme que `trajectoire`.
    """
    v_max_px = {**REGLAGES_TRAJECTOIRE, **trajet}["v_max_px"]
    rangs = {image: k for k, image in enumerate(images)}
    groupes = [list(g) for g in (candidats, immobiles) if g is not None]
    for _ in range(3):
        passages = allers_retours(images, trajectoire, v_max_px, fixe_px=fixe_px, **regles)
        if not passages:
            break
        for debut, fin, centre in passages:
            for k in (rangs[t] for t in range(debut, fin + 1) if t in rangs):
                for groupe in groupes:
                    boites = np.reshape(groupe[k], (-1, 5))
                    loin = np.linalg.norm(centres(boites) - centre, axis=1) > fixe_px
                    groupe[k] = boites[loin]
        trajectoire = trajectoire_ballon(images, groupes[0], trajet, *groupes[1:])
    return trajectoire


def suites(marque):
    """Suites d'images marquées : liste de (début, fin exclue)."""
    bords = np.flatnonzero(np.diff(np.r_[False, marque, False].astype(int)))
    return list(zip(bords[::2], bords[1::2], strict=True))


def confiances_relatives(images, trajectoire):
    """Confiance du ballon à chaque image, 1 = comme les images les mieux vues (90e centile).

    Relative, elle vaut aussi pour une caméra où le détecteur est moins sûr de lui. Une image
    interpolée prend la confiance des détections qui l'encadrent.

    Parameters
    ----------
    images : list of int
        Numéro de chaque image, dans l'ordre.
    trajectoire : dict
        {numéro: (boîte (5,), interpolé)}.

    Returns
    -------
    present : np.ndarray
        Booléen (n,) : un ballon est donné sur l'image.
    confiances : np.ndarray
        Confiance (n,), 0 sans ballon.
    """
    present = np.array([t in trajectoire for t in images], dtype=bool)
    detecte = np.array([t in trajectoire and not trajectoire[t][1] for t in images], dtype=bool)
    if not detecte.any():
        return present, np.zeros(len(images))
    rangs = np.arange(len(images))
    vues = np.array([trajectoire[images[k]][0][4] for k in rangs[detecte]], dtype=float)
    confiances = np.interp(rangs, rangs[detecte], vues) / np.percentile(vues, 90)
    return present, np.where(present, confiances, 0.0)


def masquer_arrets(
    images,
    trajectoire,
    positions,
    dimensions,
    part=0.5,
    bord_m=3.0,
    pres_m=5.0,
    demi_fenetre=25,
    contact=13,
):
    """Retire le faux ballon suivi pendant un arrêt de jeu.

    Ballon sorti, la trajectoire suit une chaussure, l'arbitre ou un poteau de corner jusqu'à la
    remise en jeu. Un passage peu sûr est retiré si le passage sûr d'avant finit au bord du
    terrain, ou si celui d'après y commence. En plein jeu, un ballon mal vu est gardé, et aussi
    près de l'endroit de la sortie ou de la reprise : il y attend souvent la touche.

    Parameters
    ----------
    images : list of int
        Numéro de chaque image, dans l'ordre.
    trajectoire : dict
        {numéro: (boîte (5,), interpolé)}.
    positions : np.ndarray
        Position (n, 2) du ballon de chaque image, en mètres, origine au coin, NaN sans ballon.
    dimensions : array_like
        Longueur et largeur du terrain, en mètres.
    part : float, optional
        Confiance relative moyenne d'un passage sûr (voir `confiances_relatives`).
    bord_m : float, optional
        Distance à une ligne de sortie, en mètres, sous laquelle le ballon est au bord.
    pres_m : float, optional
        Distance au lieu de la sortie ou de la reprise où un ballon peu sûr est gardé.
    demi_fenetre : int, optional
        Images de la moyenne, avant ou après l'image : la meilleure des deux compte, pour
        garder le début et la fin d'un passage sûr.
    contact : int, optional
        Images du passage sûr voisin où l'on cherche le bord.

    Returns
    -------
    dict
        Même forme que `trajectoire`.
    """
    present, confiances = confiances_relatives(images, trajectoire)
    n = len(images)
    cumul = np.r_[0.0, np.cumsum(confiances)]
    rangs = np.arange(n)
    bas, haut = np.maximum(rangs - demi_fenetre, 0), np.minimum(rangs + demi_fenetre + 1, n)
    avant = (cumul[rangs + 1] - cumul[bas]) / (rangs + 1 - bas)
    apres = (cumul[haut] - cumul[rangs]) / (haut - rangs)
    sur = present & (np.maximum(avant, apres) >= part)
    # Un passage douteux commence et finit aux premières images faibles, pas au bout de la moyenne
    faible = ~present | (confiances < part)
    au_bord = np.minimum(positions, np.asarray(dimensions) - positions).min(axis=1) <= bord_m
    retires = set()
    for debut, fin in suites(~sur):
        while debut > 0 and faible[debut - 1]:
            debut -= 1
        while fin < n and faible[fin]:
            fin += 1
        sortie = np.flatnonzero(au_bord[:debut] & (rangs[:debut] >= debut - contact))[-1:]
        reprise = fin + np.flatnonzero(au_bord[fin : fin + contact])[:1]
        lieux = positions[np.r_[sortie, reprise]]
        if len(lieux) == 0:
            continue
        distances = np.linalg.norm(positions[debut:fin, None] - lieux, axis=2).min(axis=1)
        retires.update(np.asarray(images)[debut:fin][~(distances <= pres_m)].tolist())
    return {t: valeur for t, valeur in trajectoire.items() if t not in retires}


def masquer_incertains(images, trajectoire, part=0.2, demi_fenetre=3, court=12):
    """Retire le ballon là où il est trop peu sûr pour être montré.

    Quand le vrai ballon est caché, la trajectoire suit de faibles fausses détections. La
    confiance moyenne autour de l'image les distingue. Une image comblée par un pont prend la
    confiance des détections qui l'encadrent : un tir relié entre deux détections sûres reste.

    Parameters
    ----------
    images : list of int
        Numéro de chaque image, dans l'ordre.
    trajectoire : dict
        {numéro: (boîte (5,), interpolé)}.
    part : float, optional
        Confiance relative minimale, voir `confiances_relatives`.
    demi_fenetre : int, optional
        Images de chaque côté dans la moyenne.
    court : int, optional
        Une baisse au plus aussi longue, entre deux images sûres, est gardée.

    Returns
    -------
    dict
        Même forme que `trajectoire`.
    """
    present, confiances = confiances_relatives(images, trajectoire)
    noyau = np.ones(2 * demi_fenetre + 1)
    lissees = np.convolve(confiances, noyau)[demi_fenetre : demi_fenetre + len(images)]
    lissees /= np.convolve(np.ones(len(images)), noyau)[demi_fenetre : demi_fenetre + len(images)]
    sur = present & (lissees >= part)

    masque = np.zeros(len(images), dtype=bool)
    for debut, fin in suites(present & ~sur):
        encadre = debut > 0 and fin < len(images) and sur[debut - 1] and sur[fin]
        masque[debut:fin] = not (encadre and fin - debut <= court)
    return {
        t: trajectoire[t] for t, m in zip(images, masque, strict=True) if t in trajectoire and not m
    }


def trier_candidats(candidats, reglages, zones=None):
    """Étapes 1 et 2 de `choisir_ballons` : candidats gardés et candidats immobiles."""
    if zones is not None:
        groupe = (reglages.get("fouille") or {}).get("pas", 1)
        candidats = retirer_decor(candidats, zones, groupe=groupe, **reglages.get("decor", {}))
        candidats = defavoriser_dehors(candidats, zones, **reglages.get("dehors", {}))
    return retirer_immobiles(candidats, **reglages.get("immobiles", {}))


def choisir_ballons(images, candidats, joueurs, reglages, zones=None, tenus=None, tries=None):
    """Ballon de chaque image de l'extrait, à partir des candidats de toutes les images.

    Étapes, chacune réglée par sa clé de `reglages` (section `ballon` de la config) :

    1. objets du décor retirés (`decor`), ballons de réserve défavorisés (`dehors`) ;
    2. candidats immobiles mis à part (`immobiles`) ;
    3. trajectoires de meilleur score total (`trajectoire`), refaites sans les objets sur lesquels
       elles sautent puis reviennent (`allers_retours`) ;
    4. trous comblés par des ponts entre détections (`ponts`) ou, à défaut, en ligne droite avec
       repli au pied d'un joueur (`repli_joueur`) ;
    5. ballon non montré là où il est trop peu sûr (`incertain`).

    Parameters
    ----------
    images : list of int
        Numéro de chaque image, dans l'ordre.
    candidats : list of np.ndarray
        Candidats (m_t, 5) de chaque image, déjà filtrés hors terrain.
    joueurs : list of np.ndarray
        Boîtes (n_t, ≥4) des joueurs de chaque image.
    reglages : dict
    zones : np.ndarray or None, optional
        Où un ballon peut être posé, voir `retirer_decor`. None = étape sautée.
    tenus : dict or None, optional
        {numéro: boîte (5,)} du ballon dans les mains du gardien (`mains.ballons_tenus`). Ajouté
        après les étapes 1 et 2 : un gardien peut rester immobile.
    tries : tuple or None, optional
        Sortie de `trier_candidats`, pour ne pas refaire les étapes 1 et 2.

    Returns
    -------
    dict
        {numéro: (boîte (5,), interpolé)}.
    """
    gardes, immobiles = tries or trier_candidats(candidats, reglages, zones)
    if tenus:
        gardes = [
            np.concatenate([np.reshape(c, (-1, 5)), tenus[t][None]]) if t in tenus else c
            for t, c in zip(images, gardes, strict=True)
        ]
    trajet = dict(reglages.get("trajectoire") or {})
    ponts = reglages.get("ponts")
    if ponts:
        trajet["interpoler"] = False
    if trajet.get("gain_immobile", 0) is None:
        immobiles = None
    trajectoire = trajectoire_ballon(images, gardes, trajet, immobiles)
    if reglages.get("allers_retours"):
        trajectoire = sans_allers_retours(
            images, trajectoire, gardes, immobiles, trajet, **reglages["allers_retours"]
        )
    if ponts:
        trajectoire = relier_trous(images, trajectoire, gardes, joueurs, ponts)
    elif reglages.get("repli_joueur"):
        trajectoire = combler_avec_joueurs(images, trajectoire, joueurs, **reglages["repli_joueur"])
    if reglages.get("incertain"):
        trajectoire = masquer_incertains(images, trajectoire, **reglages["incertain"])
    return trajectoire


def pretraiter(image, methode=None):
    """Prétraitement de l'image avant la détection du ballon.

    Parameters
    ----------
    image : np.ndarray
        Image BGR (h, w, 3).
    methode : str or None
        None : rien. "clahe" : contraste local (CLAHE sur la luminance). "nettete" : masque
        flou (le ballon, petit et flou au loin, ressort mieux). "clahe+nettete" : les deux.

    Returns
    -------
    np.ndarray
        Image BGR de même taille.
    """
    if not methode:
        return image
    if "clahe" in methode:
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(16, 16))
        lab[:, :, 0] = clahe.apply(lab[:, :, 0])
        image = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    if "nettete" in methode:
        flou = cv2.GaussianBlur(image, (0, 0), 2.0)
        image = cv2.addWeighted(image, 1.6, flou, -0.6, 0)
    return image


def empiler_temps(avant, image, apres):
    """Image à 3 canaux pour un détecteur de ballon temporel.

    Chaque canal contient les niveaux de gris d'une image : celle d'avant, l'image courante,
    celle d'après (principe de TrackNet). Avec une caméra fixe, un objet immobile (point blanc
    du gazon, ballon de réserve) reste gris ; un ballon qui bouge laisse une trace colorée.

    Parameters
    ----------
    avant, image, apres : np.ndarray
        Images BGR (h, w, 3) de même taille, ou déjà en niveaux de gris (h, w).

    Returns
    -------
    np.ndarray
        Image (h, w, 3) uint8 : canal 0 = avant, 1 = image courante, 2 = après.
    """

    def gris(im):
        return im if im.ndim == 2 else cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)

    return np.dstack([gris(avant), gris(image), gris(apres)])


def zone_a_fouiller(avant, apres, forme, conf=0.05, rayon_px=60, saut_px=400, nombre=6):
    """Où chercher le ballon entre deux images fouillées en entier.

    Autour des meilleurs candidats des deux images, et sur le trajet de l'un à l'autre : un tir
    peut faire 200 px en 0,2 s, et n'être près d'aucun des deux bouts.

    Parameters
    ----------
    avant, apres : np.ndarray
        Candidats (n, 5) des deux images voisines fouillées : x, y, largeur, hauteur, confiance.
    forme : tuple of int
        (hauteur, largeur) de l'image.
    conf : float, optional
        Candidats plus faibles ignorés.
    rayon_px : float, optional
        Marge autour d'un candidat ou d'un trajet.
    saut_px : float, optional
        Deux candidats plus éloignés ne peuvent pas être le même ballon.
    nombre : int, optional
        Candidats gardés dans chaque image, les plus sûrs.

    Returns
    -------
    np.ndarray or None
        Masque (h, w), pour `detecter_tuiles`. None si une des images n'a pas de candidat : il
        faut alors chercher partout.
    """
    centres = []
    for candidats in (avant, apres):
        sur = candidats[candidats[:, 4] >= conf]
        sur = sur[np.argsort(-sur[:, 4])[:nombre]]
        if len(sur) == 0:
            return None
        centres.append(sur[:, :2] + sur[:, 2:4] / 2)
    masque = np.zeros(forme, dtype=bool)
    trajets = [(p, p) for p in np.concatenate(centres)]
    trajets += [(a, b) for a in centres[0] for b in centres[1] if np.hypot(*(a - b)) < saut_px]
    for a, b in trajets:
        x0, y0 = np.maximum(np.minimum(a, b) - rayon_px, 0).astype(int)
        x1, y1 = (np.maximum(a, b) + rayon_px).astype(int) + 1
        masque[y0:y1, x0:x1] = True
    return masque
