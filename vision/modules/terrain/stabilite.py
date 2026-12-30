"""Suivi d'une caméra qui bouge un peu : mât dans le vent, trépied touché entre deux mi-temps.

La calibration vaut pour une image de référence. On suit le décor fixe (arbres, tribunes, lignes)
de cette image à celles de la vidéo, et on ramène les boîtes dans l'image de référence avant de
les convertir en mètres. Au fond du terrain, 10 pixels font plusieurs mètres.

Le déplacement est un polynôme de degré 3 de la place dans l'image : pas besoin de connaître la
caméra, et un panoramique assemblé de deux objectifs passe aussi.
"""

from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from vision.modules.terrain.camera import redresser_image
from vision.modules.terrain.lignes import mediane_images
from vision.modules.trajectoires.trajectoires import pieds

DEGRE = 3
# Du mouvement d'ensemble au détail : (fenêtre, niveaux de réduction, degré, écarts tolérés en px).
# Des poteaux tous pareils se confondent si on cherche tout de suite le détail.
ETAPES = ((31, 4, 1, (20.0, 8.0)), (31, 2, 2, (8.0, 4.0)), (21, 1, 3, (8.0, 4.0, 3.0)))
# Depuis une image voisine : tout le polynôme d'emblée, à 80 px le degré 2 perd déjà un côté
ETAPES_PROCHES = ((31, 2, 3, (8.0, 4.0)), (21, 1, 3, (8.0, 4.0, 3.0)))
ECHELLE = 0.5  # images suivies à demi-taille : quatre fois plus vite, 0,2 px de perdu au plus
SUIVIS_SURS = 0.6  # part des points à moins de 3 px du déplacement trouvé : au-dessus, il est bon
SUIVIS_MIN = 0.3  # en dessous, une moitié de l'image a décroché


def preparer_image(image):
    """Image (h, w) en gris, réduite, telle que `points_fixes` et `deplacement` l'attendent."""
    gris = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    return cv2.resize(gris, None, fx=ECHELLE, fy=ECHELLE, interpolation=cv2.INTER_AREA)


def points_fixes(reference, cote=16, par_case=16, retrait=20):
    """Points faciles à suivre (n, 1, 2), répartis sur toute l'image de référence réduite.

    Sans répartition, les arbres et les tribunes prendraient tout et le terrain n'aurait rien. Le
    bord noir d'un panoramique ne suit pas la caméra : rien à moins de `retrait` pixels de lui.
    """
    noir = cv2.morphologyEx((reference < 8).astype(np.uint8), cv2.MORPH_OPEN, np.ones((9, 9)))
    utile = 1 - cv2.dilate(noir, np.ones((2 * retrait + 1, 2 * retrait + 1)))
    points = cv2.goodFeaturesToTrack(reference, 20000, 0.002, 6, mask=utile)
    if points is None:
        return np.zeros((0, 1, 2), dtype=np.float32)
    cases = (points[:, 0] // (reference.shape[1] / cote)).astype(int)
    _, cases = np.unique(cases[:, 0] * 1000 + cases[:, 1], return_inverse=True)
    rang = np.zeros(len(points), dtype=int)  # rang de chaque point dans sa case, le meilleur à 0
    for case in range(cases.max() + 1):
        ici = np.flatnonzero(cases == case)
        rang[ici] = np.arange(len(ici))
    return points[rang < par_case]


def _termes(points, taille):
    """Termes (n, 10) du polynôme, coordonnées ramenées entre -1 et 1."""
    x, y = (np.asarray(points, dtype=float) / np.asarray(taille) * 2 - 1).T
    return np.column_stack([x**i * y ** (d - i) for d in range(DEGRE + 1) for i in range(d + 1)])


def _ajuster(departs, ecarts, taille, degre, tolerances, tours=8):
    """Polynôme (10, 2) robuste, termes au-dessus de `degre` à zéro."""
    n = (degre + 1) * (degre + 2) // 2
    termes = _termes(departs, taille)[:, :n]
    # Un peu de rappel vers zéro des termes courbes : ils ne s'emballent pas là où rien n'est suivi
    rappel = np.diag((np.arange(n) > 2).astype(float))
    poids = np.ones(len(termes))
    for tolerance in tolerances:
        for _ in range(tours):
            gauche = np.vstack([termes * poids[:, None], rappel])
            droite = np.vstack([ecarts * poids[:, None], np.zeros((n, 2))])
            trouves = np.linalg.lstsq(gauche, droite, rcond=None)[0]
            reste = np.linalg.norm(ecarts - termes @ trouves, axis=1) / tolerance
            poids = 1 / (1 + reste**2)  # un point mal suivi, à 100 px de là, ne compte plus
    coefficients = np.zeros(((DEGRE + 1) * (DEGRE + 2) // 2, 2))
    coefficients[:n] = trouves
    return coefficients


def _suivre(reference, points, image, coefficients, etapes):
    """Coefficients trouvés en partant de `coefficients`, et part des points qui les suivent."""
    taille = np.array(image.shape[::-1]) / ECHELLE
    part = 0.0
    for fenetre, niveaux, degre, tolerances in etapes:
        reglages = {"winSize": (fenetre, fenetre), "maxLevel": niveaux}
        reglages["flags"] = cv2.OPTFLOW_USE_INITIAL_FLOW
        attendus = depuis_reference(points[:, 0] / ECHELLE, coefficients, taille) * ECHELLE
        attendus = attendus.astype(np.float32).reshape(-1, 1, 2)
        suivis, vus, _ = cv2.calcOpticalFlowPyrLK(
            reference, image, points, attendus.copy(), **reglages
        )
        retour, revus, _ = cv2.calcOpticalFlowPyrLK(
            image, reference, suivis, suivis + points - attendus, **reglages
        )
        bons = (vus[:, 0] == 1) & (revus[:, 0] == 1)
        bons &= np.linalg.norm(points - retour, axis=2)[:, 0] < 0.5
        if bons.sum() < 0.1 * len(points):
            return None, 0.0
        departs = suivis[bons, 0] / ECHELLE
        ecarts = points[bons, 0] / ECHELLE - departs
        coefficients = _ajuster(departs, ecarts, taille, degre, tolerances)
        restes = np.linalg.norm(ecarts - _termes(departs, taille) @ coefficients, axis=1)
        part = (restes < 3).sum() / len(points)
    return coefficients, part


def deplacement(reference, points, image, depart=None):
    """Déplacement de `image` vers la référence.

    Parameters
    ----------
    reference, image : np.ndarray
        Images de `preparer_image`.
    points : np.ndarray
        Sortie de `points_fixes` sur la référence.
    depart : np.ndarray or None, optional
        Coefficients d'une image voisine. Dans une rafale, 70 px sont trop loin pour chercher
        depuis la référence : une moitié de l'image décroche.

    Returns
    -------
    np.ndarray or None
        Coefficients (10, 2) pour `vers_reference`, en pixels de la vidéo. None si trop peu de
        points sont retrouvés (caméra tournée, image noire).
    """
    if len(points) == 0:
        return None
    coefficients, part = None, 0.0
    if depart is not None:  # déjà proche : sans l'étape grossière, qui se perd
        coefficients, part = _suivre(reference, points, image, depart, ETAPES_PROCHES)
    if part < SUIVIS_SURS:
        autres, autre_part = _suivre(reference, points, image, None, ETAPES)
        if autre_part > part:
            coefficients, part = autres, autre_part
    return coefficients if part >= SUIVIS_MIN else None


def vers_reference(points, coefficients, taille):
    """Points (n, 2) de l'image ramenés dans l'image de référence.

    Parameters
    ----------
    points : array_like
        Pixels (n, 2) de la vidéo.
    coefficients : np.ndarray or None
        Sortie de `deplacement`. None = caméra immobile, points inchangés.
    taille : tuple of int
        (largeur, hauteur) de la vidéo.
    """
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    if coefficients is None or len(points) == 0:
        return points
    return points + _termes(np.clip(points, 0, taille), taille) @ coefficients


def depuis_reference(points, coefficients, taille):
    """Inverse de `vers_reference`, par point fixe."""
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    if coefficients is None or len(points) == 0:
        return points
    image = points
    for _ in range(4):
        image = points - _termes(np.clip(image, 0, taille), taille) @ coefficients
    return image


def suivre_camera(chemin, numeros, reference, carte=None, fils=8):
    """Déplacement de plusieurs images d'une vidéo vers la référence.

    Parameters
    ----------
    chemin : str or Path
        Vidéo.
    numeros : sequence of int
        Images à regarder, dans l'ordre. Entre deux, `coefficients_a` interpole.
    reference : np.ndarray
        Image (h, w, 3) pour laquelle vaut la calibration.
    carte : np.ndarray or None, optional
        Voir `camera.redresser_camera` : images et référence sont redressées avant le suivi.
    fils : int, optional
        Morceaux de vidéo lus en même temps.

    Returns
    -------
    dict
        `images` (n,), `coefficients` (n, 10, 2) des images bien suivies, `taille` de l'image.
    """
    reduite = preparer_image(redresser_image(reference, carte))
    points = points_fixes(reduite)

    def suivre_morceau(morceau):
        video = cv2.VideoCapture(str(chemin))
        trouves, prochaine, dernier = [], None, None
        for numero in map(int, morceau):
            if prochaine is None or not 0 <= numero - prochaine < 50:
                video.set(cv2.CAP_PROP_POS_FRAMES, numero)
                prochaine, dernier = numero, None
            while prochaine < numero:
                video.grab()
                prochaine += 1
            lue, image = video.read()
            prochaine += 1
            if not lue:
                break
            image = preparer_image(redresser_image(image, carte))
            trouve = deplacement(reduite, points, image, dernier)
            trouves.append((numero, trouve))
            dernier = dernier if trouve is None else trouve
        video.release()
        return trouves

    morceaux = [m for m in np.array_split(np.asarray(numeros), fils) if len(m)]
    with ThreadPoolExecutor(fils) as executeur:
        suivis = [s for trouves in executeur.map(suivre_morceau, morceaux) for s in trouves]
    suivis = [(numero, c) for numero, c in suivis if c is not None]
    hauteur, largeur = (reference if carte is None else carte).shape[:2]
    return {
        "images": np.array([numero for numero, _ in suivis], dtype=int),
        "coefficients": np.array([c for _, c in suivis]).reshape(-1, 10, 2),
        "taille": (largeur, hauteur),
    }


def amplitude(mouvement):
    """Plus grand déplacement (n,) de chaque image suivie, en pixels, loin des bords."""
    largeur, hauteur = mouvement["taille"]
    x, y = np.meshgrid(np.linspace(0.1, 0.9, 9) * largeur, np.linspace(0.2, 0.8, 4) * hauteur)
    termes = _termes(np.column_stack([x.ravel(), y.ravel()]), mouvement["taille"])
    ecarts = np.einsum("pt,ntd->npd", termes, mouvement["coefficients"])
    return np.linalg.norm(ecarts, axis=2).max(axis=1)


def coefficients_a(mouvement, numero):
    """Coefficients de l'image `numero`, interpolés. None = caméra immobile (`mouvement` None)."""
    if mouvement is None:
        return None
    images, coefficients = mouvement["images"], mouvement["coefficients"]
    k = int(np.clip(np.searchsorted(images, numero), 1, len(images) - 1))
    part = np.clip((numero - images[k - 1]) / (images[k] - images[k - 1]), 0, 1)
    return (1 - part) * coefficients[k - 1] + part * coefficients[k]


def boites_vers_reference(boites, mouvement, numero):
    """Boîtes (n, 4 et plus) déplacées comme leurs pieds, vers l'image de référence."""
    return _deplacer(boites, mouvement, numero, vers_reference)


def boites_vers_image(boites, mouvement, numero):
    """Inverse de `boites_vers_reference` : boîtes à leur place dans la vidéo."""
    return _deplacer(boites, mouvement, numero, depuis_reference)


def _deplacer(boites, mouvement, numero, fonction):
    if mouvement is None or len(boites) == 0:
        return boites
    boites = np.array(boites)
    appuis = pieds(boites[:, :4])
    boites[:, :2] += fonction(appuis, coefficients_a(mouvement, numero), mouvement["taille"])
    boites[:, :2] -= appuis
    return boites


def fond_stable(chemin, mouvement, n_images=25):
    """Terrain vide, net malgré les mouvements : médiane d'images ramenées à la référence."""
    largeur, hauteur = mouvement["taille"]
    x, y = np.meshgrid(np.linspace(0, largeur - 1, 97), np.linspace(0, hauteur - 1, 49))
    grille = np.column_stack([x.ravel(), y.ravel()])
    vers_grille = np.float32([[96 / (largeur - 1), 0, 0], [0, 48 / (hauteur - 1), 0]])
    video = cv2.VideoCapture(str(chemin))
    images = []
    for k in np.unique(np.linspace(0, len(mouvement["images"]) - 1, n_images).astype(int)):
        video.set(cv2.CAP_PROP_POS_FRAMES, int(mouvement["images"][k]))
        lue, image = video.read()
        if not lue:
            continue
        origine = depuis_reference(grille, mouvement["coefficients"][k], mouvement["taille"])
        carte = cv2.warpAffine(
            origine.reshape(49, 97, 2).astype(np.float32),
            vers_grille,
            (largeur, hauteur),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REPLICATE,
        )
        images.append(cv2.remap(image, carte, None, cv2.INTER_LINEAR))
    video.release()
    return mediane_images(images)
