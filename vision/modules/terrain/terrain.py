"""Calibration du terrain : homographie et table pixel -> mètres.

Repère du terrain (format de sortie de l'équipe) : mètres, origine dans le coin du terrain,
x le long de la ligne de touche (0 à 105), y vers la touche proche de la caméra (0 à 68).
"""

import cv2
import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.spatial import cKDTree

# Nombre de pixels traités à la fois dans `table_projection`, pour limiter la RAM
TAILLE_MORCEAU = 1_000_000


def homographie_4_points(points_video_px, points_terrain_m):
    """Calcule l'homographie image -> terrain à partir de 4 points cliqués à la main.

    Parameters
    ----------
    points_video_px : array_like
        4 points (4, 2) dans l'image, en pixels.
    points_terrain_m : array_like
        Les 4 mêmes points sur le terrain, en mètres.

    Returns
    -------
    np.ndarray
        Matrice 3 x 3.
    """
    source = np.asarray(points_video_px, dtype=np.float32).reshape(4, 2)
    destination = np.asarray(points_terrain_m, dtype=np.float32).reshape(4, 2)
    return cv2.getPerspectiveTransform(source, destination)


def appliquer_homographie(points_px, homographie):
    """Applique une homographie à des points.

    Parameters
    ----------
    points_px : array_like
        Points (n, 2).
    homographie : array_like
        Matrice 3 x 3.

    Returns
    -------
    np.ndarray
        Points transformés (n, 2).
    """
    points = np.asarray(points_px, dtype=np.float64).reshape(-1, 1, 2)
    matrice = np.asarray(homographie, dtype=np.float64)
    return cv2.perspectiveTransform(points, matrice).reshape(-1, 2)


def table_projection(carte_distorsion, homographie):
    """Construit une table qui donne la position terrain de chaque pixel de l'image brute.

    La caméra panoramique déforme l'image : une homographie seule ne suffit pas. Le dataset
    fournit une carte de correction et une homographie qui marche sur l'image corrigée.
    On projette chaque pixel corrigé sur le terrain, puis on inverse la carte : pour chaque
    pixel de l'image brute, on cherche le pixel corrigé le plus proche (arbre k-d).

    Parameters
    ----------
    carte_distorsion : np.ndarray
        Carte (h, w, 2) au format `cv2.remap` : pour chaque pixel de l'image corrigée,
        le pixel source dans l'image brute.
    homographie : np.ndarray
        Matrice 3 x 3, image corrigée -> terrain.

    Returns
    -------
    np.ndarray
        Table (h, w, 2) : position (x, y) en mètres de chaque pixel de l'image brute.
    """
    hauteur, largeur = carte_distorsion.shape[:2]
    n_pixels = hauteur * largeur

    # Pixel de l'image brute d'où vient chaque pixel corrigé
    source = carte_distorsion.reshape(-1, 2).astype(np.float32)
    valide = (
        (source[:, 0] >= 0)
        & (source[:, 0] < largeur)
        & (source[:, 1] >= 0)
        & (source[:, 1] < hauteur)
    )

    # Coordonnées de chaque pixel de l'image corrigée, projetées sur le terrain
    lignes, colonnes = np.divmod(np.arange(n_pixels), largeur)
    corriges = np.column_stack([colonnes, lignes])[valide].astype(np.float64)
    positions_terrain = appliquer_homographie(corriges, homographie).astype(np.float32)

    # Pour chaque pixel brut, le pixel corrigé le plus proche
    arbre = cKDTree(source[valide])
    xx, yy = np.meshgrid(np.arange(largeur), np.arange(hauteur))
    pixels_bruts = np.column_stack([xx.ravel(), yy.ravel()])
    table = np.empty((n_pixels, 2), dtype=np.float32)
    for debut in range(0, n_pixels, TAILLE_MORCEAU):
        fin = debut + TAILLE_MORCEAU
        _, plus_proche = arbre.query(pixels_bruts[debut:fin])
        table[debut:fin] = positions_terrain[plus_proche]
    return table.reshape(hauteur, largeur, 2)


def plaque_mince(points_video_px, points_terrain_m):
    """Prépare une interpolation en plaque mince image -> terrain.

    Piste étudiée le 19/11 pour calibrer nos propres vidéos. Pas utilisée par le pipeline.

    Parameters
    ----------
    points_video_px : array_like
        Points (n, 2) dans l'image, en pixels.
    points_terrain_m : array_like
        Les mêmes points sur le terrain, en mètres.

    Returns
    -------
    scipy.interpolate.RBFInterpolator
        Interpolateur : `f(points_px)` rend les positions (n, 2) en mètres.
    """
    return RBFInterpolator(
        np.asarray(points_video_px, dtype=float),
        np.asarray(points_terrain_m, dtype=float),
        kernel="thin_plate_spline",
    )


def table_projection_manuelle(homographie, largeur, hauteur):
    """Construit une table pixel -> mètres sans correction de distorsion.

    Parameters
    ----------
    homographie : np.ndarray
        Matrice 3 x 3, image -> terrain.
    largeur : int
        Largeur de l'image en pixels.
    hauteur : int
        Hauteur de l'image en pixels.

    Returns
    -------
    np.ndarray
        Table (h, w, 2) des positions en mètres.
    """
    table = np.empty((hauteur * largeur, 2), dtype=np.float32)

    for debut in range(0, hauteur * largeur, TAILLE_MORCEAU):
        fin = min(debut + TAILLE_MORCEAU, hauteur * largeur)
        lignes, colonnes = np.divmod(np.arange(debut, fin), largeur)
        pixels = np.column_stack([colonnes, lignes])
        table[debut:fin] = appliquer_homographie(pixels, homographie)

    return table.reshape(hauteur, largeur, 2)
