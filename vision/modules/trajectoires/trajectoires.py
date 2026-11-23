"""Pixels -> mètres : pieds des boîtes, projection sur le terrain, filtre hors terrain."""

import numpy as np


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
