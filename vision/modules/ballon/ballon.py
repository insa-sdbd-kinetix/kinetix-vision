"""Ballon : choix du ballon parmi les détections, image par image ou sur tout l'extrait.

Méthodes (`ballon.methode` dans la config) :

- "coco" (baseline) : la détection COCO `sports ball` la plus confiante de chaque image,
  voir `choisir_ballon` ;
- "soccana" et "kinetix" (retenue) : un détecteur dédié au foot donne des candidats avec un
  seuil très bas, puis `choisir_ballons` décide sur tout l'extrait : candidats immobiles
  retirés (ballon posé hors jeu, point de penalty), trajectoire la plus cohérente sur les
  candidats assez confiants (`trajectoire_ballon`), puis ponts entre deux détections parmi
  les candidats faibles, ballon en l'air ou flou (`relier_trous`). Repris des essais du 06/12
  (`soccana_detection_trajectoire_v2.py`), sans la compensation du mouvement de caméra : la
  caméra est fixe (règle de tournage du projet).

Toutes les boîtes sont au format du pipeline : x, y (coin haut gauche), largeur, hauteur,
confiance, en pixels.
"""

import cv2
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


def trajectoire_par_fenetres(images, candidats, reglages=None, fenetre=250):
    """`trajectoire_ballon` sur des fenêtres successives de `fenetre` images.

    Sur un long extrait, le nombre de trajectoires gardées (`chaines_max`) s'applique alors
    à chaque fenêtre (10 s à 25 im/s) et non à tout l'extrait.

    Returns
    -------
    dict
        Comme `trajectoire_ballon`.
    """
    resultat = {}
    for debut in range(0, len(images), fenetre):
        fin = debut + fenetre
        resultat.update(trajectoire_ballon(images[debut:fin], candidats[debut:fin], reglages))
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


def choisir_ballons(images, candidats, joueurs, reglages):
    """Ballon de chaque image de l'extrait, à partir des candidats de toutes les images.

    Étapes, chacune réglée par sa clé de `reglages` (section `ballon` de la config) :
    candidats immobiles retirés (`immobiles`), trajectoire la plus cohérente sur les
    candidats assez confiants (`trajectoire`, `conf_trajectoire`, `fenetre_images`), puis
    trous comblés : par des ponts entre
    détections (`ponts`) ou, à défaut, en ligne droite avec repli au pied d'un joueur
    (`repli_joueur`).

    Parameters
    ----------
    images : list of int
        Numéro de chaque image, dans l'ordre.
    candidats : list of np.ndarray
        Candidats (m_t, 5) de chaque image, déjà filtrés hors terrain.
    joueurs : list of np.ndarray
        Boîtes (n_t, ≥4) des joueurs de chaque image.
    reglages : dict

    Returns
    -------
    dict
        {numéro: (boîte (5,), interpolé)}.
    """
    gardes, _ = retirer_immobiles(candidats, **reglages.get("immobiles", {}))
    conf = reglages.get("conf_trajectoire", 0.0)
    surs = [c[np.asarray(c)[:, 4] >= conf] if len(c) else c for c in gardes]
    trajet = dict(reglages.get("trajectoire") or {})
    ponts = reglages.get("ponts")
    if ponts:
        trajet["interpoler"] = False
    fenetre = reglages.get("fenetre_images")
    if fenetre:
        trajectoire = trajectoire_par_fenetres(images, surs, trajet, fenetre)
    else:
        trajectoire = trajectoire_ballon(images, surs, trajet)
    if ponts:
        return relier_trous(images, trajectoire, gardes, joueurs, ponts)
    if reglages.get("repli_joueur"):
        trajectoire = combler_avec_joueurs(images, trajectoire, joueurs, **reglages["repli_joueur"])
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
