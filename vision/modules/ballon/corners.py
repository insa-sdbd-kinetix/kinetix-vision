"""Ballon posé au point de corner, retrouvé d'après le placement des joueurs.

Au corner, le ballon est petit, sur une ligne blanche, souvent caché par le tireur : le détecteur
ne le voit presque jamais. Les joueurs, eux, ne trompent pas : l'un d'eux va au point de corner et
y reste, pendant que les autres se serrent dans la surface. Le ballon est alors au point de corner
jusqu'à la frappe.
"""

import numpy as np

from vision.modules.ballon.ballon import suites
from vision.modules.trajectoires.trajectoires import pieds, projeter


def chercher_corners(
    joueurs,
    ballon,
    dimensions,
    fps,
    surface_m=(16.5, 40.3),
    surface_min=8,
    rayon_m=2.5,
    duree_s=1.5,
    pause_s=2.0,
    retour_s=22.0,
):
    """Corners de l'extrait, de l'arrivée du tireur à la frappe.

    Parameters
    ----------
    joueurs : list of np.ndarray
        Positions (n_t, 2) des joueurs de chaque image, en mètres, sans les arbitres : le juge de
        touche se tient souvent au poteau de corner.
    ballon : np.ndarray
        Position (n, 2) du ballon bien vu de chaque image, en mètres, NaN sinon.
    dimensions : tuple of float
        Longueur et largeur du terrain, en mètres.
    fps : float
    surface_m : tuple of float, optional
        Profondeur et largeur de la surface de réparation.
    surface_min : int, optional
        Joueurs dans la surface, gardien compris, pendant que le tireur est au point de corner.
    rayon_m : float, optional
        Distance au point de corner où un joueur est le tireur.
    duree_s : float, optional
        Temps minimal passé au point de corner.
    pause_s : float, optional
        Une absence plus courte ne coupe pas le passage du tireur.
    retour_s : float, optional
        Temps maximal entre le départ du tireur (il prend son élan) et la frappe.

    Returns
    -------
    list of tuple
        (rang de la première image, rang de la frappe, (x, y) du point de corner).
    """
    longueur, largeur = dimensions
    n = len(joueurs)
    trouves = []
    for x in (0.0, longueur):
        dans_surface = np.array(
            [
                np.sum(
                    (np.abs(p[:, 0] - x) < surface_m[0])
                    & (np.abs(p[:, 1] - largeur / 2) < surface_m[1] / 2)
                )
                for p in joueurs
            ]
        )
        for y in (0.0, largeur):
            coin = np.array([x, y])
            present = np.array(
                [len(p) > 0 and np.linalg.norm(p - coin, axis=1).min() < rayon_m for p in joueurs],
                dtype=bool,
            )
            ailleurs = np.linalg.norm(ballon - coin, axis=1) > 2 * rayon_m  # NaN : faux
            passages = []
            for debut, fin in suites(present):
                if passages and debut - passages[-1][1] <= pause_s * fps:
                    passages[-1][1] = fin
                else:
                    passages.append([debut, fin])
            libre = 0
            for k, (debut, fin) in enumerate(passages):
                long = present[debut:fin].sum() >= duree_s * fps
                serres = np.median(dans_surface[debut:fin]) >= surface_min
                if debut < libre or not long or not serres or ailleurs[debut:fin].mean() > 0.5:
                    continue
                # Le tireur recule, puis revient frapper : la frappe est à son dernier retour
                frappe = None
                for retour, depart in passages[k + 1 :]:
                    if retour - fin > retour_s * fps or ailleurs[fin:retour].mean() > 0.2:
                        break
                    frappe, fin = retour, depart
                if frappe is None:
                    # Pas de retour vu : jusqu'au ballon suivant, moins le temps du centre
                    limite = min(fin + int(retour_s * fps), n)
                    revu = np.flatnonzero(ailleurs[fin:limite])
                    frappe = max(fin + revu[0] - int(fps), debut) if len(revu) else limite
                trouves.append((debut, int(frappe), (x, y)))
                libre = max(fin, frappe)
    return sorted(trouves)


def place_du_ballon(candidats, table, coin, dimensions, rayon_m=2.5, case_px=5, vues=10):
    """Où le ballon est posé, en pixels, pendant un corner.

    Même mal vu, un ballon posé donne plusieurs candidats au même endroit : celui qui totalise le
    plus de confiance est gardé. Sinon, un point au milieu de l'arc de cercle.

    Parameters
    ----------
    candidats : list of np.ndarray
        Candidats ballon (m_t, 5) de chaque image du corner, même très faibles.
    table : np.ndarray
        Table pixel -> mètres (h, w, 2).
    coin : tuple of float
        Point de corner, en mètres.
    dimensions : tuple of float
        Longueur et largeur du terrain, en mètres.
    rayon_m : float, optional
        Distance maximale au point de corner.
    case_px, vues : int, optional
        Un endroit est retenu s'il a été vu sur au moins `vues` images, à `case_px` près.

    Returns
    -------
    np.ndarray
        Centre (x, y) du ballon.
    """
    coin = np.asarray(coin, dtype=float)
    tous = np.concatenate([np.zeros((0, 5)), *candidats])
    proches = np.linalg.norm(projeter(pieds(tous[:, :4]), table) - coin, axis=1) < rayon_m
    tous = tous[proches]
    centres = tous[:, :2] + tous[:, 2:4] / 2
    meilleur, total = None, 0.0
    for case in np.unique(centres // case_px, axis=0):
        voisins = np.abs(centres // case_px - case).max(axis=1) <= 1
        if voisins.sum() >= vues and tous[voisins, 4].sum() > total:
            total = tous[voisins, 4].sum()
            meilleur = np.median(centres[voisins], axis=0)
    if meilleur is not None:
        return meilleur
    arc = coin + 0.6 * np.sign(np.asarray(dimensions) / 2 - coin)
    distances = np.nan_to_num(np.linalg.norm(table - arc, axis=2), nan=np.inf)
    y, x = np.unravel_index(distances.argmin(), distances.shape)
    return np.array([x, y], dtype=float)
