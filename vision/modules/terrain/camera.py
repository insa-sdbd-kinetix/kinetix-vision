"""Calibration d'une caméra fixe à partir de quelques points du terrain.

Pour une vidéo sans calibration fournie : on ajuste une caméra (position, orientation, focale)
et la forme de son image. Une caméra ordinaire garde les lignes droites, un panoramique les
courbe : on essaie plusieurs projections et on garde celle qui prédit le mieux les points
laissés de côté.

Repère : mètres, origine au coin du terrain, x le long de la touche, y vers la caméra,
z vers le bas (repère direct).
"""

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

PROJECTIONS = ("perspective", "cylindre", "sphere", "fisheye")
POINTS_MIN = 6  # points nécessaires pour ajuster les 12 paramètres (6 ont un a priori)


def projeter_rayon(rayons, projection):
    """Coordonnées normalisées dans l'image de directions données dans le repère caméra."""
    x, y, z = rayons[:, 0], rayons[:, 1], rayons[:, 2]
    if projection == "perspective":
        z = np.maximum(z, 1e-3)
        return np.column_stack([x / z, y / z])
    horizontal = np.maximum(np.hypot(x, z), 1e-9)
    if projection == "cylindre":
        return np.column_stack([np.arctan2(x, z), y / horizontal])
    if projection == "sphere":
        return np.column_stack([np.arctan2(x, z), np.arctan2(y, horizontal)])
    rayon = np.maximum(np.hypot(x, y), 1e-9)
    angle = np.arctan2(rayon, z)
    return np.column_stack([x * angle / rayon, y * angle / rayon])


def rayon_image(normalises, projection):
    """Inverse de `projeter_rayon` : direction dans le repère caméra."""
    x, y = normalises[:, 0], normalises[:, 1]
    if projection == "perspective":
        return np.column_stack([x, y, np.ones_like(x)])
    if projection == "cylindre":
        return np.column_stack([np.sin(x), y, np.cos(x)])
    if projection == "sphere":
        return np.column_stack([np.cos(y) * np.sin(x), np.sin(y), np.cos(y) * np.cos(x)])
    angle = np.maximum(np.hypot(x, y), 1e-9)
    return np.column_stack([np.sin(angle) * x / angle, np.sin(angle) * y / angle, np.cos(angle)])


def _repere(parametres, taille):
    """Paramètres bruts -> centre, focale, étirement, (distorsion, courbure), rotation, position."""
    largeur, hauteur = taille
    courbure = parametres[11] if len(parametres) > 11 else 0.0  # caméra d'avant le 25/12
    focale = np.exp(parametres[0]) * largeur
    # Le centre de l'image n'est pas toujours l'axe de la caméra : image recadrée
    centre = np.array(
        [largeur / 2 + parametres[10] * largeur, hauteur / 2 + parametres[1] * hauteur]
    )
    rotation = Rotation.from_rotvec(parametres[2:5]).as_matrix()
    formes = (parametres[9], courbure)
    return centre, focale, np.exp(parametres[8]), formes, rotation, parametres[5:8]


def deformer(normalises, k, courbure):
    """Distorsion radiale, puis courbure verticale : un panoramique assemblé monte ou descend un
    peu vers les bords (SoccerTrack v2 : -0,06, soit 2 m au fond du terrain si on l'oublie)."""
    deformes = normalises * (1 + k * (normalises**2).sum(axis=-1, keepdims=True))
    deformes[..., 1] += np.squeeze(courbure * normalises[..., :1] ** 2, axis=-1)
    return deformes


def sans_deformation(deformes, k, courbure):
    """Inverse de `deformer`, par point fixe."""
    normalises = deformes.copy()
    for _ in range(12):
        droits = deformes.copy()
        droits[..., 1] -= np.squeeze(courbure * normalises[..., :1] ** 2, axis=-1)
        normalises = droits / (1 + k * (normalises**2).sum(axis=-1, keepdims=True))
    return normalises


def moities(camera):
    """Caméras de gauche et de droite d'un panoramique assemblé (`raccord`)."""
    gauche = {cle: valeur for cle, valeur in camera.items() if cle != "raccord"}
    return gauche, {**gauche, "parametres": camera["raccord"]["parametres"]}


def terrain_vers_image(points_m, camera, hauteur=0.0):
    """Projette des points du terrain (n, 2) dans l'image.

    Parameters
    ----------
    points_m : array_like
        Points (n, 2) au sol, en mètres.
    camera : dict
        Caméra de `ajuster_camera`, en deux moitiés si elle a un `raccord` (`lignes.raccorder`).
    hauteur : float, optional
        Hauteur des points au-dessus du sol, en mètres (ballon en l'air).

    Returns
    -------
    np.ndarray
        Pixels (n, 2).
    """
    if "raccord" in camera:
        gauche, droite = moities(camera)
        pixels = terrain_vers_image(points_m, gauche, hauteur)
        autres = terrain_vers_image(points_m, droite, hauteur)
        a_droite = autres[:, 0] >= camera["raccord"]["colonne"]
        return np.where(a_droite[:, None], autres, pixels)
    centre, focale, etirement, formes, rotation, position = _repere(
        np.asarray(camera["parametres"]), camera["taille"]
    )
    points = np.column_stack(
        [np.asarray(points_m, dtype=float), np.full(len(points_m), -float(hauteur))]
    )
    normalises = projeter_rayon((points - position) @ rotation.T, camera["projection"])
    return centre + focale * deformer(normalises, *formes) * [1, etirement]


def image_vers_terrain(points_px, camera):
    """Position au sol (n, 2), en mètres, de points de l'image. NaN au-dessus de l'horizon."""
    if "raccord" in camera:
        points_px = np.asarray(points_px, dtype=float)
        a_droite = points_px[:, 0] >= camera["raccord"]["colonne"]
        gauche, droite = (image_vers_terrain(points_px, moitie) for moitie in moities(camera))
        return np.where(a_droite[:, None], droite, gauche)
    centre, focale, etirement, formes, rotation, position = _repere(
        np.asarray(camera["parametres"]), camera["taille"]
    )
    deformes = (np.asarray(points_px, dtype=float) - centre) / (focale * np.array([1, etirement]))
    rayons = rayon_image(sans_deformation(deformes, *formes), camera["projection"]) @ rotation
    with np.errstate(divide="ignore", invalid="ignore"):
        distance = -position[2] / rayons[:, 2]
    distance[~(distance > 0)] = np.nan
    return (position + rayons * distance[:, None])[:, :2]


def taille_personnes(boites, camera, dimensions=(105.0, 68.0), reference=1.75):
    """Taille médiane (m) des personnes sur le terrain, d'après la caméra.

    Contrôle indépendant des lignes blanches : avec une bonne caméra, les joueurs font 1,7 à 2 m.

    Parameters
    ----------
    boites : np.ndarray
        Boîtes (n, >=4) : x, y, largeur, hauteur.
    camera : dict
        Caméra de `ajuster_camera`.
    dimensions : tuple of float, optional
        Longueur et largeur du terrain, en mètres.
    reference : float, optional
        Hauteur projetée pour lire l'échelle à l'endroit de chaque personne, en mètres.
    """
    bas = np.column_stack([boites[:, 0] + boites[:, 2] / 2, boites[:, 1] + boites[:, 3]])
    pieds = image_vers_terrain(bas, camera)
    dedans = ((pieds > 0) & (pieds < np.asarray(dimensions))).all(axis=1)
    if not dedans.any():
        return 0.0
    tetes = terrain_vers_image(pieds[dedans], camera, reference)
    hauteurs = reference * boites[dedans, 3] / (bas[dedans, 1] - tetes[:, 1])
    return float(np.nanmedian(hauteurs))


def _depart(taille, dimensions, distance, hauteur, focale):
    """Caméra de départ : face à la ligne médiane, tournée vers le milieu du terrain."""
    longueur, largeur = dimensions
    position = np.array([longueur / 2, largeur + distance, -hauteur])
    avant = np.array([longueur / 2, largeur / 2, 0.0]) - position
    avant /= np.linalg.norm(avant)
    droite = np.array([1.0, 0.0, 0.0])
    bas = np.cross(avant, droite)
    rotation = Rotation.from_matrix(np.stack([droite, bas, avant])).as_rotvec()
    return np.concatenate([[np.log(focale), 0.0], rotation, position, [0.0, 0.0, 0.0, 0.0]])


def _ajuster(points_px, points_m, taille, dimensions, projection, departs):
    """Meilleur ajustement pour une projection : (coût, paramètres)."""
    largeur_image = taille[0]
    # A priori faibles : centre vertical, étirement et distorsion proches de zéro, sinon les
    # points au bord du terrain ne suffisent pas à les fixer.
    poids = np.array([0.0, 4.0, 0, 0, 0, 0, 0, 0, 15.0, 8.0, 30.0, 3.0])

    def residus(parametres):
        camera = {"parametres": parametres, "taille": taille, "projection": projection}
        ecarts = terrain_vers_image(points_m, camera) - points_px
        return np.concatenate([(ecarts / largeur_image * 1000).ravel(), poids * parametres])

    meilleur = None
    for depart in departs:
        try:
            ajustement = least_squares(residus, depart, loss="soft_l1", f_scale=3.0, max_nfev=200)
        except ValueError:  # paramètres partis à l'infini
            continue
        if ajustement.x[7] < 0 and (meilleur is None or ajustement.cost < meilleur[0]):
            meilleur = (ajustement.cost, ajustement.x)
    return meilleur


def ajuster_camera(points_px, points_m, taille, dimensions=(105.0, 68.0), projections=PROJECTIONS):
    """Ajuste une caméra fixe sur des points du terrain repérés dans l'image.

    Parameters
    ----------
    points_px : array_like
        Points (n, 2) dans l'image, en pixels ; 6 au moins, 10 ou plus conseillés, avec des
        points à l'intérieur du terrain (rond central, surfaces) et pas seulement les coins.
    points_m : array_like
        Les mêmes points sur le terrain, en mètres.
    taille : tuple of int
        (largeur, hauteur) de l'image.
    dimensions : tuple of float, optional
        Longueur et largeur du terrain, en mètres.
    projections : sequence of str, optional
        Formes d'image à essayer.

    Returns
    -------
    dict
        `projection`, `taille`, `parametres`, `erreur_px` (médiane sur les points),
        `erreur_croisee_m` (médiane, chaque point prédit sans lui).
    """
    points_px = np.asarray(points_px, dtype=float).reshape(-1, 2)
    points_m = np.asarray(points_m, dtype=float).reshape(-1, 2)
    if len(points_px) < POINTS_MIN:
        raise ValueError(f"{POINTS_MIN} points au moins pour calibrer, {len(points_px)} donnés")
    departs = [
        _depart(taille, dimensions, distance, hauteur, focale)
        for distance in (5.0, 25.0)
        for hauteur in (6.0, 18.0)
        for focale in (0.3, 0.6)
    ]
    meilleure = None
    for projection in projections:
        ajustement = _ajuster(points_px, points_m, taille, dimensions, projection, departs)
        if ajustement is None:
            continue
        ecarts = []
        for i in range(len(points_px)):
            reste = np.arange(len(points_px)) != i
            sans_lui = _ajuster(
                points_px[reste], points_m[reste], taille, dimensions, projection, [ajustement[1]]
            )
            if sans_lui is None:
                continue
            camera = {"parametres": sans_lui[1], "taille": taille, "projection": projection}
            ecarts.append(
                np.linalg.norm(image_vers_terrain(points_px[i : i + 1], camera)[0] - points_m[i])
            )
        erreur = float(np.median(np.nan_to_num(ecarts, nan=100.0))) if ecarts else np.inf
        if meilleure is None or erreur < meilleure["erreur_croisee_m"]:
            camera = {
                "projection": projection,
                "taille": [int(taille[0]), int(taille[1])],
                "parametres": [float(p) for p in ajustement[1]],
                "erreur_croisee_m": erreur,
            }
            pixels = terrain_vers_image(points_m, camera)
            camera["erreur_px"] = float(np.median(np.linalg.norm(pixels - points_px, axis=1)))
            meilleure = camera
    if meilleure is None:
        raise ValueError("aucune caméra ne passe par ces points")
    return meilleure


def position_camera(camera):
    """Point du sol sous la caméra (2,) et hauteur de la caméra, en mètres."""
    position = _repere(np.array(camera["parametres"]), camera["taille"])[5]
    return position[:2], -float(position[2])


def table_camera(camera):
    """Table (h, w, 2) de la position au sol de chaque pixel, comme `terrain.table_projection`.

    Les pixels au-dessus de l'horizon valent un point très loin du terrain (1e4 m).
    """
    largeur, hauteur = camera["taille"]
    table = np.empty((hauteur, largeur, 2), dtype=np.float32)
    colonnes = np.arange(largeur, dtype=float)
    for ligne in range(hauteur):
        pixels = np.column_stack([colonnes, np.full(largeur, float(ligne))])
        table[ligne] = np.nan_to_num(image_vers_terrain(pixels, camera), nan=1e4).clip(-1e4, 1e4)
    return table


def redresser_camera(camera, etirement_max=1.5, agrandissement=1.0):
    """Vue sans étirement d'une vidéo « à plat » très large.

    Une image à plat (lignes droites partout) étire les gens vers ses bords : à 75 degrés de
    l'axe, un joueur paraît 4 fois plus large qu'au centre et le ballon devient un trait. Le
    détecteur n'a jamais vu ça. Enroulée sur un cylindre, l'image garde les proportions partout,
    avec bien moins de pixels à échelle égale au centre.

    Parameters
    ----------
    camera : dict
        Caméra de `ajuster_camera`.
    etirement_max : float, optional
        Étirement accepté au bord (largeur sur hauteur, 1 = aucun) : en dessous, rien à faire.
    agrandissement : float, optional
        Échelle de la vue au centre de l'image (2 = deux fois plus grande que la vidéo).

    Returns
    -------
    vue : dict
        Caméra de la vue redressée, ou `camera` elle-même.
    carte : np.ndarray or None
        Pixel (h, w, 2) de l'image d'origine pour chaque pixel de la vue. None = pas de vue.
    """
    largeur, hauteur = camera["taille"]
    parametres = np.array(camera["parametres"], dtype=float)
    centre, focale, etirement, formes, _, _ = _repere(parametres, camera["taille"])
    bords = (np.array([[0.0, centre[1]], [largeur, centre[1]]]) - centre) / focale
    angles = np.arctan(sans_deformation(bords, *formes)[:, 0])
    if camera["projection"] != "perspective" or 1 / np.cos(angles).min() < etirement_max:
        return camera, None

    focale_vue = focale * agrandissement
    largeur_vue = int(np.ceil(np.ptp(angles) * focale_vue))
    hauteur_vue = int(np.ceil(hauteur * agrandissement))
    centre_vue = np.array([-angles[0] * focale_vue, centre[1] / hauteur * hauteur_vue])
    parametres[0] = np.log(focale_vue / largeur_vue)
    parametres[9] = 0.0
    parametres[11:] = 0.0
    parametres[10] = centre_vue[0] / largeur_vue - 0.5
    vue = {
        "projection": "cylindre",
        "taille": [largeur_vue, hauteur_vue],
        "parametres": parametres.tolist(),
    }
    carte = np.empty((hauteur_vue, largeur_vue, 2), dtype=np.float32)
    colonnes = np.arange(largeur_vue, dtype=float)
    echelles = focale * np.array([1, etirement])
    for ligne in range(hauteur_vue):
        pixels = np.column_stack([colonnes, np.full(largeur_vue, float(ligne))])
        rayons = rayon_image((pixels - centre_vue) / (echelles * agrandissement), "cylindre")
        normalises = projeter_rayon(rayons, "perspective")
        carte[ligne] = centre + echelles * deformer(normalises, *formes)
    return vue, carte


def redresser_image(image, carte):
    """Image de la vue redressée (`carte` de `redresser_camera`), ou l'image si `carte` = None.

    Interpolation cubique : la linéaire efface un ballon de 5 pixels (essai du 24/12).
    """
    return image if carte is None else cv2.remap(image, carte, None, cv2.INTER_CUBIC)


def boites_origine(boites, carte):
    """Boîtes (n, 4 et plus) de la vue redressée, dans les pixels de la vidéo d'origine."""
    boites = np.array(boites, dtype=float)
    if carte is None or len(boites) == 0:
        return boites

    def lire(x, y):
        x, y = np.float32(x).reshape(-1, 1), np.float32(y).reshape(-1, 1)
        points = cv2.remap(carte, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return points.reshape(-1, 2)

    x, y, w, h = boites[:, :4].T
    gauche, droite = lire(x, y + h / 2)[:, 0], lire(x + w, y + h / 2)[:, 0]
    haut, bas = lire(x + w / 2, y)[:, 1], lire(x + w / 2, y + h)[:, 1]
    boites[:, :4] = np.column_stack([gauche, haut, droite - gauche, bas - haut])
    return boites


def zone_ballon(camera, dimensions=(105.0, 68.0), hauteur_max=15.0, marge=2.0):
    """Pixels où le ballon peut se trouver : le terrain et l'air au-dessus.

    Un ballon en l'air se projette au sol loin derrière la touche : le filtre des joueurs (pieds
    dans le terrain) le perdrait à chaque tir et à chaque longue passe.

    Parameters
    ----------
    camera : dict
        Caméra de `ajuster_camera`.
    dimensions : tuple of float, optional
        Longueur et largeur du terrain, en mètres.
    hauteur_max : float, optional
        Hauteur du ballon acceptée, en mètres.
    marge : float, optional
        Distance acceptée hors des lignes, en mètres.

    Returns
    -------
    np.ndarray
        Booléens (h, w).
    """
    longueur, largeur = dimensions
    x = np.linspace(-marge, longueur + marge, 110)
    y = np.linspace(-marge, largeur + marge, 72)
    contour = np.concatenate(
        [
            np.column_stack([x, np.full(len(x), -marge)]),
            np.column_stack([np.full(len(y), longueur + marge), y]),
            np.column_stack([x[::-1], np.full(len(x), largeur + marge)]),
            np.column_stack([np.full(len(y), -marge), y[::-1]]),
        ]
    )
    largeur_image, hauteur_image = camera["taille"]
    masque = np.zeros((hauteur_image, largeur_image), dtype=np.uint8)
    for hauteur in np.arange(0.0, hauteur_max + 0.25, 0.5):
        pixels = terrain_vers_image(contour, camera, hauteur)
        pixels = np.nan_to_num(pixels).clip(-1e5, 1e5)
        cv2.fillPoly(masque, [np.round(pixels).astype(np.int32)], 1)
    return masque.astype(bool)
