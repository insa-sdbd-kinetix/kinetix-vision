"""Ballon en l'air : le remettre à sa place au-dessus du sol.

Vu par la caméra, un ballon en l'air se projette sur le terrain bien plus loin qu'il n'est : 13 m
trop loin en médiane au plus haut d'une passe longue. Entre deux joueurs qui le touchent, sa place
au sol suit une ligne droite. L'écart entre cette ligne et ce que voit la caméra donne sa hauteur.
Si cette hauteur suit la pesanteur, le ballon volait vraiment, et la ligne droite est la bonne.
"""

import numpy as np

from vision.modules.trajectoires.trajectoires import projeter

PESANTEUR = 9.81
TAILLE_JOUEUR = 1.75  # mètres, tête comprise


def place_camera(table, dimensions, pas=60, marge=8.0):
    """Point du sol sous la caméra d'un panoramique aux verticales droites.

    Une colonne de l'image est un plan vertical qui passe par la caméra : elle dessine au sol une
    droite. Toutes ces droites se croisent sous la caméra.

    Parameters
    ----------
    table : np.ndarray
        Table (h, w, 2) pixel -> mètres.
    dimensions : tuple of float
        (longueur, largeur) du terrain.
    pas : int, optional
        Une colonne sur `pas`.
    marge : float, optional
        Points gardés autour du terrain, en mètres.

    Returns
    -------
    np.ndarray
        Position (2,) en mètres.
    """
    normales, distances = [], []
    for x in range(0, table.shape[1], pas):
        points = table[::8, x]
        connus = np.isfinite(points).all(axis=1)
        points = points[connus]
        points = points[((points > -marge) & (points < np.array(dimensions) + marge)).all(axis=1)]
        if len(points) < 15 or np.ptp(points, axis=0).max() < 15:
            continue
        centre = points.mean(axis=0)
        droite = np.linalg.svd(points - centre)[2][0]
        normales.append([-droite[1], droite[0]])
        distances.append(np.dot(normales[-1], centre))
    if len(normales) < 2:
        return np.full(2, np.nan)
    return np.linalg.lstsq(np.array(normales), np.array(distances), rcond=None)[0]


def viser(points_px, table, camera, dimensions):
    """Direction au sol et pente du regard vers des points de l'image.

    Parameters
    ----------
    points_px : np.ndarray
        Points (n, 2), dans l'image de la table.
    table : np.ndarray
        Table (h, w, 2) pixel -> mètres.
    camera : np.ndarray
        Position (2,) au sol, voir `place_camera`.
    dimensions : tuple of float
        (longueur, largeur) du terrain.

    Returns
    -------
    directions : np.ndarray
        Vecteurs unitaires (n, 2), de la caméra vers le point.
    pentes : np.ndarray
        Inverse (n,) de la distance où le regard touche le sol ; négatif au-dessus de l'horizon.
    """
    ecarts = projeter(points_px, table).astype(float) - camera
    distances = np.linalg.norm(ecarts, axis=1)
    # Au-dessus de l'horizon, l'homographie rend un point derrière la caméra
    devant = np.where(ecarts @ (np.array(dimensions) / 2 - camera) < 0, -1.0, 1.0)
    return ecarts / distances[:, None] * devant[:, None], devant / distances


def hauteur_camera(boites, table, camera, dimensions):
    """Hauteur de la caméra en mètres, d'après la taille apparente des joueurs."""
    milieu = boites[:, 0] + boites[:, 2] / 2
    pieds = viser(np.c_[milieu, boites[:, 1] + boites[:, 3]], table, camera, dimensions)[1]
    tetes = viser(np.c_[milieu, boites[:, 1]], table, camera, dimensions)[1]
    hauteurs = TAILLE_JOUEUR / (1 - tetes / pieds)
    return float(np.median(hauteurs[np.isfinite(hauteurs) & (hauteurs > TAILLE_JOUEUR)]))


def chute(instants, hauteurs, sol=None):
    """Meilleure trajectoire sous la pesanteur : hauteurs (n,) prédites.

    `sol` : instant où le ballon touche le sol, None si on ne sait pas.
    """
    libre = hauteurs + PESANTEUR / 2 * instants**2
    if sol is None:
        base = np.c_[np.ones_like(instants), instants]
        decalage = 0.0
    else:
        base = (instants - sol)[:, None]
        decalage = PESANTEUR / 2 * sol**2
    pente = np.linalg.lstsq(base, libre - decalage, rcond=None)[0]
    return base @ pente + decalage - PESANTEUR / 2 * instants**2


def ecart_chute(instants, hauteurs, rebond_min=4, cout_rebond=0.08):
    """Écart moyen en mètres avec la meilleure trajectoire, sans rebond ou avec un seul."""
    ecart = np.sqrt(np.mean((chute(instants, hauteurs) - hauteurs) ** 2))
    for k in range(rebond_min, len(instants) - rebond_min, 2):
        avant, apres = slice(0, k), slice(k, None)
        predites = np.concatenate(
            [chute(instants[m], hauteurs[m], instants[k]) for m in (avant, apres)]
        )
        ecart = min(ecart, np.sqrt(np.mean((predites - hauteurs) ** 2)) + cout_rebond)
    return float(ecart)


def vols(ballon_m, directions, pentes, contacts, positions, camera, hauteur, fps, reglages):
    """Passages où le ballon volait d'un joueur à un autre.

    Parameters
    ----------
    ballon_m : np.ndarray
        Projection au sol (n, 2) du ballon, NaN s'il est absent.
    directions, pentes : np.ndarray
        Regard (n, 2) et (n,) vers le ballon, voir `viser`.
    contacts : list of tuple
        (première image, dernière image, joueur) : qui touche le ballon.
    positions : np.ndarray
        Positions (n, m, 2) des joueurs.
    camera, hauteur : np.ndarray, float
        Voir `place_camera` et `hauteur_camera`.
    fps : float
        Images par seconde.
    reglages : dict
        `ecart_max_m` : écart accepté avec la pesanteur ; `cote_max_m` : écart sur le côté ;
        `hauteur_min_m` : en dessous, le ballon roule ou rebondit à peine ; `duree_max_s` ;
        `pieds_m` : au-delà, un ballon touché est en l'air, il prend la place du joueur.

    Returns
    -------
    list of dict
        `debut`, `fin` (images des deux contacts), `depart` et `arrivee` (2,) en mètres.
    """
    trouves = []
    contacts = sorted(contacts)
    for (_, debut, a), (fin, _, b) in zip(contacts, contacts[1:], strict=False):
        if not 0.3 * fps <= fin - debut <= reglages["duree_max_s"] * fps:
            continue
        bouts = []
        for t, joueur in ((debut, a), (fin, b)):
            pres = np.linalg.norm(ballon_m[t] - positions[t, joueur]) <= reglages["pieds_m"]
            bouts.append(ballon_m[t] if pres else positions[t, joueur])
        images = np.arange(debut + 1, fin)
        images = images[np.isfinite(pentes[images])]
        if len(images) < 6 or not np.isfinite(bouts).all():
            continue
        part = (images - debut) / (fin - debut)
        ligne = bouts[0] + (bouts[1] - bouts[0]) * part[:, None]
        ecarts = ligne - camera
        vers = directions[images]
        cote = np.abs(vers[:, 0] * ecarts[:, 1] - vers[:, 1] * ecarts[:, 0])
        hauteurs = hauteur * (1 - np.linalg.norm(ecarts, axis=1) * pentes[images])
        if np.median(cote) > reglages["cote_max_m"]:
            continue
        if np.percentile(hauteurs, 90) < reglages["hauteur_min_m"]:
            continue
        if ecart_chute((images - debut) / fps, hauteurs) <= reglages["ecart_max_m"]:
            trouves.append(
                {
                    "debut": debut,
                    "fin": fin,
                    "depart": bouts[0],
                    "arrivee": bouts[1],
                }
            )
    return trouves


def poser_au_sol(ballon_m, trouves):
    """Positions (n, 2) du ballon, ramenées sur la ligne droite pendant les vols."""
    posees = ballon_m.copy()
    for vol in trouves:
        images = np.arange(vol["debut"], vol["fin"] + 1)
        part = (images - vol["debut"]) / (vol["fin"] - vol["debut"])
        ligne = vol["depart"] + (vol["arrivee"] - vol["depart"]) * part[:, None]
        connues = np.isfinite(posees[images, 0])
        posees[images[connues]] = ligne[connues]
    return posees
