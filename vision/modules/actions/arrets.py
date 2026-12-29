"""Coups de pied arrêtés : le ballon attend, posé, puis part d'un coup.

Sur 8 tranches de 15 min de matchs annotés, 8 corners sur 10 et 7 coups francs sur 15 sont trouvés,
avec un faux coup franc et aucun faux corner. L'équipe est toujours la bonne.
"""

import numpy as np

from vision.modules.actions.actions import vitesse_apres


def ballons_poses(ballon_m, fps, rayon_m, duree_s, trou_s=1.0):
    """Moments où le ballon ne bouge plus.

    Parameters
    ----------
    ballon_m : np.ndarray
        Positions (n, 2) du ballon en mètres, NaN quand il n'est pas connu.
    fps : float
        Images par seconde.
    rayon_m : float
        Écart accepté autour de la place médiane des deux dernières secondes.
    duree_s : float
        Durée minimale.
    trou_s : float
        Absence du ballon acceptée.

    Returns
    -------
    list of tuple
        (début, fin, place (2,)) dans l'ordre du temps.
    """
    connues = np.flatnonzero(np.isfinite(ballon_m[:, 0]))
    poses, k = [], 0
    while k < len(connues):
        j, place = k, ballon_m[connues[k]]
        while (
            j + 1 < len(connues)
            and connues[j + 1] - connues[j] <= trou_s * fps
            and np.linalg.norm(ballon_m[connues[j + 1]] - place) < rayon_m
        ):
            j += 1
            if (j - k) % 5 == 0:
                place = np.median(ballon_m[connues[max(k, j - round(2 * fps)) : j + 1]], axis=0)
        if connues[j] - connues[k] >= duree_s * fps:
            poses.append((int(connues[k]), int(connues[j]), place))
            k = j + 1
        else:
            k += 1
    return poses


def genre_arret(place, dimensions, reglages):
    """Corner, coup franc, ou None là où le jeu reprend autrement (6 mètres, engagement, touche)."""
    longueur, largeur = dimensions
    x, y = min(place[0], longueur - place[0]), min(place[1], largeur - place[1])
    if np.hypot(x, y) < reglages["corner_m"]:
        return "corner"
    if np.hypot(x, y) < reglages["corner_m"] + 2.0:  # corner mal situé : voir `remise_en_jeu`
        return None
    surface_de_but = x < 8.0 and abs(place[1] - largeur / 2) < 12.0
    centre = np.hypot(longueur / 2 - x, largeur / 2 - y) < 3.0
    return None if y < 0 or surface_de_but or centre else "coup_franc"


def coups_arretes(liste, ballon_m, positions, equipes, sens, dimensions, fps, reglages):
    """Corners et coups francs : ballon posé, puis frappé par le joueur le plus proche.

    Parameters
    ----------
    liste : list of tuple
        Possessions. Un coup franc suit un arrêt : personne n'a joué le ballon depuis un moment.
        Sinon, c'est une passe d'un joueur qui avait arrêté le ballon.
    ballon_m : np.ndarray
        Positions (n, 2) du ballon en mètres, NaN quand il n'est pas connu.
    positions, equipes, sens, dimensions, fps
        Voir `actions.actions`.
    reglages : dict
        `remises` dans la section `actions` de la config.

    Returns
    -------
    list of tuple
        (début, frappe, joueur, "corner" ou "coup_franc").
    """
    connu = np.isfinite(ballon_m[:, 0])
    poses = ballons_poses(ballon_m, fps, reglages["pose_m"], reglages["corner_pose_s"])
    trouves = []
    for k, (pose, depart, place) in enumerate(poses):
        genre = genre_arret(place, dimensions, reglages)
        if genre is None or depart + fps >= len(ballon_m):
            continue
        # Ballon replacé au même endroit : seule la dernière pose compte
        if any(
            debut - depart < reglages["replace_s"] * fps
            and np.linalg.norm(suivante - place) < reglages["corner_m"]
            for debut, _, suivante in poses[k + 1 :]
        ):
            continue
        possibles = np.arange(len(equipes))
        if genre == "corner":  # tiré par l'équipe qui attaque de ce côté
            cote = 1 if place[0] > dimensions[0] / 2 else -1
            possibles = np.flatnonzero([sens[int(e)] == cote for e in equipes])
        else:
            vitesse = np.linalg.norm(vitesse_apres(ballon_m, connu, depart, fps))
            # Lent : ramassé ou poussé du pied. Vitesse inconnue : gardé
            if depart - pose < reglages["franc_pose_s"] * fps or vitesse < reglages["franc_ms"]:
                continue
        # Le tireur arrive en courant, parfois vu seulement juste après sa frappe
        debut = max(depart - round(fps), 0)
        autour = positions[debut : depart + round(fps) + 1, possibles]
        distances = np.linalg.norm(autour - place, axis=2)
        distances[~np.isfinite(distances)] = np.inf
        if not distances.size or distances.min() > reglages["corner_m"]:
            continue
        tireur = int(distances.min(axis=0).argmin())
        # La possession commencée juste avant le départ est la frappe elle-même
        avant = [min(fin, depart) for debut, fin, _ in liste if debut < depart - fps / 2]
        if genre == "coup_franc" and avant and depart - max(avant) < reglages["pause_s"] * fps:
            continue
        vues = np.flatnonzero(np.isfinite(distances[:, tireur])) + debut
        frappe = int(vues[np.abs(vues - depart).argmin()])
        trouves.append((pose, frappe, int(possibles[tireur]), genre))
    return trouves


def avec_arrets(liste, arretes, fps):
    """Possessions, avec chaque frappe à la place de celles du ballon posé."""
    libres = [
        (debut, fin, joueur)
        for debut, fin, joueur in liste
        if not any(
            pose <= debut <= frappe or (joueur == tireur and abs(fin - frappe) <= fps)
            for pose, frappe, tireur, _ in arretes
        )
    ]
    return sorted(libres + [(frappe, frappe, tireur) for _, frappe, tireur, _ in arretes])
