"""Pixels -> mètres : pieds des boîtes, projection sur le terrain, filtre hors terrain, lissage."""

import numpy as np
from scipy.signal import savgol_filter


def pieds(boites):
    """Calcule le milieu du bas de chaque boîte (là où sont les pieds).

    Parameters
    ----------
    boites : array_like
        Boîtes (n, 4) : x, y, largeur, hauteur, en pixels.

    Returns
    -------
    np.ndarray
        Points (n, 2) en pixels.
    """
    boites = np.asarray(boites, dtype=np.float32).reshape(-1, 4)
    points = np.zeros((len(boites), 2), dtype=np.float32)
    points[:, 0] = boites[:, 0] + boites[:, 2] / 2
    points[:, 1] = boites[:, 1] + boites[:, 3]
    return points


def projeter(points_px, table):
    """Donne la position terrain de chaque point, par interpolation bilinéaire dans la table.

    Parameters
    ----------
    points_px : array_like
        Points (n, 2) dans l'image brute, en pixels.
    table : np.ndarray
        Table (h, w, 2) pixel -> mètres, voir `terrain.table_projection`.

    Returns
    -------
    np.ndarray
        Positions (n, 2) en mètres. Les points hors de l'image valent NaN.
    """
    points = np.asarray(points_px, dtype=np.float32).reshape(-1, 2)
    hauteur, largeur = table.shape[:2]
    positions = np.full((len(points), 2), np.nan, dtype=np.float32)

    dedans = (
        (points[:, 0] >= 0)
        & (points[:, 0] <= largeur - 1)
        & (points[:, 1] >= 0)
        & (points[:, 1] <= hauteur - 1)
    )
    x = points[dedans, 0]
    y = points[dedans, 1]

    # Pixel en haut à gauche du point, et position du point dans ce pixel (entre 0 et 1)
    x0 = np.minimum(np.floor(x).astype(int), largeur - 2)
    y0 = np.minimum(np.floor(y).astype(int), hauteur - 2)
    fx = (x - x0)[:, None]
    fy = (y - y0)[:, None]

    # Moyenne des 4 pixels voisins, pondérée par la distance
    positions[dedans] = (
        table[y0, x0] * (1 - fx) * (1 - fy)
        + table[y0, x0 + 1] * fx * (1 - fy)
        + table[y0 + 1, x0] * (1 - fx) * fy
        + table[y0 + 1, x0 + 1] * fx * fy
    )
    return positions


def dans_terrain(positions_m, longueur, largeur, marge):
    """Indique quelles positions sont sur le terrain, à une marge près.

    Parameters
    ----------
    positions_m : array_like
        Positions (n, 2) en mètres, origine au coin du terrain.
    longueur, largeur : float
        Dimensions du terrain, en mètres.
    marge : float
        Distance autorisée hors des lignes, en mètres.

    Returns
    -------
    np.ndarray
        Booléens (n,). Les positions NaN valent False.
    """
    positions = np.asarray(positions_m, dtype=np.float32).reshape(-1, 2)
    x = positions[:, 0]
    y = positions[:, 1]
    with np.errstate(invalid="ignore"):
        dans_x = (x >= -marge) & (x <= longueur + marge)
        dans_y = (y >= -marge) & (y <= largeur + marge)
    return dans_x & dans_y


def taille_fenetre(fps, duree_s):
    """Nombre d'images de la fenêtre de lissage : impair, au moins 3.

    Parameters
    ----------
    fps : float
        Images par seconde.
    duree_s : float
        Durée voulue de la fenêtre, en secondes.

    Returns
    -------
    int
        Par exemple 13 pour 0,5 s à 25 images par seconde.
    """
    fenetre = int(round(duree_s * fps))
    if fenetre % 2 == 0:
        fenetre += 1
    return max(fenetre, 3)


def lisser_piste(images, positions, fps, duree_s=0.5, ordre=2):
    """Lisse la trajectoire d'un joueur avec un filtre de Savitzky-Golay.

    Le filtre ajuste un polynôme (ici de degré 2) sur une fenêtre glissante d'environ
    `duree_s` secondes : il enlève le tremblement des boîtes sans trop arrondir les
    changements de direction. Une piste peut avoir des trous (joueur perdu quelques images) :
    on lisse chaque morceau continu à part. Un morceau plus court que la fenêtre reste tel quel.

    Parameters
    ----------
    images : array_like
        Numéros d'image de la piste (n,), dans l'ordre croissant.
    positions : array_like
        Positions (n, 2) en mètres.
    fps : float
        Images par seconde.
    duree_s : float, optional
        Durée de la fenêtre de lissage, en secondes. 0 = pas de lissage.
    ordre : int, optional
        Degré du polynôme.

    Returns
    -------
    np.ndarray
        Positions lissées (n, 2).
    """
    images = np.asarray(images)
    lissees = np.array(positions, dtype=float).reshape(-1, 2)
    if duree_s <= 0:
        return lissees
    fenetre = taille_fenetre(fps, duree_s)

    # Début de chaque morceau continu : là où l'image suivante n'est pas la précédente + 1
    coupures = np.flatnonzero(np.diff(images) != 1) + 1
    debuts = [0] + list(coupures)
    fins = list(coupures) + [len(images)]
    for debut, fin in zip(debuts, fins, strict=True):
        morceau = lissees[debut:fin]
        if len(morceau) < fenetre or np.isnan(morceau).any():
            continue
        lissees[debut:fin] = savgol_filter(morceau, fenetre, ordre, axis=0)
    return lissees


def positions_ballon(images, positions, fps, longueur, largeur, marge=2.0, v_max=40.0):
    """Position au sol du ballon, corrigée quand il est en l'air.

    Un ballon en l'air se projette plus loin de la caméra qu'il n'est : hors du terrain, ou avec
    un bond impossible. Ces images prennent la position en ligne droite entre la dernière et la
    prochaine position plausible.

    Parameters
    ----------
    images : array_like
        Numéros d'image (n,), dans l'ordre croissant.
    positions : array_like
        Projections au sol (n, 2), en mètres, NaN acceptés.
    fps : float
        Images par seconde.
    longueur, largeur : float
        Dimensions du terrain, en mètres.
    marge : float, optional
        Distance acceptée hors des lignes, en mètres.
    v_max : float, optional
        Vitesse maximale au sol, en m/s (un tir atteint 35 m/s).

    Returns
    -------
    np.ndarray
        Positions (n, 2) en mètres, toujours sur le terrain à la marge près.
    """
    images = np.asarray(images, dtype=float)
    positions = np.asarray(positions, dtype=float).reshape(-1, 2)
    bornes = np.array([longueur, largeur])
    if len(images) == 0:
        return positions
    plausible = dans_terrain(positions, longueur, largeur, marge)
    # Une position est gardée si on peut l'atteindre depuis la dernière gardée
    derniere = None
    for i in np.flatnonzero(plausible):
        if derniere is not None:
            duree = (images[i] - images[derniere]) / fps
            distance = np.linalg.norm(positions[i] - positions[derniere])
            if distance > v_max * duree + 1.0 and duree < 1.0:
                plausible[i] = False
                continue
        derniere = i
    if not plausible.any():
        return np.nan_to_num(positions, nan=0.0).clip(-marge, bornes + marge)
    corrigees = np.column_stack(
        [np.interp(images, images[plausible], positions[plausible, axe]) for axe in (0, 1)]
    )
    return corrigees
