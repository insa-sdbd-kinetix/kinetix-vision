"""Statistiques de match : physique des joueurs, jeu avec le ballon, forme des équipes.

Entrées : trajectoires en mètres et actions (`vision/modules/actions`). Mesurées contre les
positions GSR de SoccerTrack v2 : `eval/evaluer_actions.py`.
"""

import numpy as np

from vision.modules.actions.actions import PERSONNE

# Adversaire à moins de 3 m du passeur : passe sous pression
PRESSION_M = 3.0


def morceaux(positions, fps, trou_s=0.5, vitesse_max=12.0):
    """Suites d'images où un joueur est suivi sans long trou ni saut.

    Un saut plus rapide que `vitesse_max` (m/s) n'est pas une course : l'identité est passée d'un
    joueur à un autre. Le trajet est coupé là, la distance du saut n'est pas comptée.

    Parameters
    ----------
    positions : np.ndarray
        (n, 2) en mètres, NaN si absent.

    Returns
    -------
    list of np.ndarray
        Indices des images vues de chaque morceau.
    """
    vues = np.flatnonzero(np.isfinite(positions[:, 0]))
    if len(vues) < 2:
        return []
    # Vitesse sur 0,4 s : sur une seule image, le tremblement des boîtes dépasse déjà 12 m/s
    demi = max(1, round(0.2 * fps))
    rang = np.arange(len(vues))
    avant, apres = np.maximum(rang - demi, 0), np.minimum(rang + demi, len(vues) - 1)
    ecart = np.linalg.norm(positions[vues[apres]] - positions[vues[avant]], axis=1)
    saut = ecart / (vues[apres] - vues[avant]) * fps > vitesse_max
    gardees = vues[~saut]
    if len(gardees) == 0:
        return []
    numero = np.cumsum(saut)[~saut]
    coupures = (np.diff(gardees) > trou_s * fps) | (np.diff(numero) > 0)
    return np.split(gardees, np.flatnonzero(coupures) + 1)


def lisser(positions, fps, duree_s=1.0):
    """Moyenne glissante des positions, trous courts comblés en ligne droite.

    Une seconde : à 0,5 s, le tremblement des boîtes ajoute 10 % de distance et 1 à 3 m/s à la
    vitesse maximale (journal du 24/12).

    Parameters
    ----------
    positions : np.ndarray
        (n, m, 2) en mètres, NaN si absent.

    Returns
    -------
    np.ndarray
        (n, m, 2), NaN hors des morceaux d'au moins `duree_s` et à moins d'une demi-fenêtre de leurs
        bords, où la moyenne serait faite sur trop peu d'images.
    """
    fenetre = max(3, round(duree_s * fps) | 1)
    demi = fenetre // 2
    resultat = np.full(positions.shape, np.nan)
    for joueur in range(positions.shape[1]):
        for morceau in morceaux(positions[:, joueur], fps):
            images = np.arange(morceau[0], morceau[-1] + 1)
            if len(images) < fenetre:
                continue
            for axe in (0, 1):
                valeurs = np.interp(images, morceau, positions[morceau, joueur, axe])
                moyennes = np.convolve(valeurs, np.ones(fenetre) / fenetre, "valid")
                resultat[images[demi:-demi], joueur, axe] = moyennes
    return resultat


def vitesses(lissees, fps):
    """Vitesse (n, m) en m/s de chaque joueur, NaN à la première image d'un morceau."""
    resultat = np.full(lissees.shape[:2], np.nan)
    resultat[1:] = np.linalg.norm(np.diff(lissees, axis=0), axis=2) * fps
    return resultat


def carte_presence(lissees, dimensions, fps, cases=(21, 14)):
    """Secondes passées par un joueur dans chaque case du terrain.

    Parameters
    ----------
    lissees : np.ndarray
        Positions (n, 2) en mètres, NaN si absent.
    cases : tuple of int
        Nombre de cases en longueur et en largeur (5 m de côté environ).

    Returns
    -------
    list of list of float
        Une ligne par bande de largeur, de la touche lointaine (y = 0) à la plus proche.
    """
    vues = lissees[np.isfinite(lissees[:, 0])]
    comptes, _, _ = np.histogram2d(
        np.clip(vues[:, 1], 0, dimensions[1]),
        np.clip(vues[:, 0], 0, dimensions[0]),
        bins=(cases[1], cases[0]),
        range=((0, dimensions[1]), (0, dimensions[0])),
    )
    return [[round(float(v), 1) for v in ligne] for ligne in comptes / fps]


def compter_courses(vitesse, seuil, fps, duree_min_s=0.6):
    """Nombre de courses au-dessus de `seuil` m/s pendant au moins `duree_min_s`."""
    au_dessus = np.r_[False, np.nan_to_num(vitesse, nan=0.0) > seuil, False]
    bords = np.flatnonzero(np.diff(au_dessus.astype(int)))
    return int(((bords[1::2] - bords[::2]) >= duree_min_s * fps).sum())


def physique(lissees, vitesse, fps, reglages):
    """Bilan physique d'un joueur.

    Parameters
    ----------
    lissees : np.ndarray
        Positions (n, 2) lissées, NaN si absent.
    vitesse : np.ndarray
        (n,) en m/s.
    reglages : dict
        `course_ms` et `sprint_ms` : seuils de vitesse.

    Returns
    -------
    dict
    """
    connues = vitesse[np.isfinite(vitesse)]
    vues = lissees[np.isfinite(lissees[:, 0])]
    if len(connues) == 0:
        return None
    duree_s = len(connues) / fps
    distance = connues.sum() / fps
    rapide = connues[connues > reglages["course_ms"]].sum() / fps
    # Vitesse tenue : la plus haute atteinte pendant au moins 0,2 s
    tenue = np.sort(connues)[-max(1, round(0.2 * fps)) :].min()
    return {
        "time_tracked_s": round(duree_s, 1),
        "distance_m": round(float(distance), 1),
        "distance_per_min_m": round(float(distance / duree_s * 60), 1),
        "high_speed_distance_m": round(float(rapide), 1),
        "sprints": compter_courses(vitesse, reglages["sprint_ms"], fps),
        "top_speed_ms": round(float(tenue), 2),
        "average_position_m": [round(float(v), 1) for v in vues.mean(axis=0)],
    }


def avec_ballon(joueur, liste, actions, equipes, fps):
    """Jeu avec le ballon d'un joueur (colonne `joueur`).

    Un ballon récupéré vient d'un adversaire, un ballon perdu va à un adversaire, par une passe
    ratée ou dans un duel.
    """
    recuperes = perdus = 0
    for (_, _, avant), (_, _, apres) in zip(liste, liste[1:], strict=False):
        if equipes[avant] != equipes[apres]:
            recuperes += apres == joueur
            perdus += avant == joueur
    siennes = [(debut, fin) for debut, fin, j in liste if j == joueur]
    passes = [a for a in actions if a["type"] == "passe" and a["joueur"] == joueur]
    recues = [a for a in actions if a["type"] == "passe" and a.get("receveur") == joueur]
    conduites = [a for a in actions if a["type"] == "conduite" and a["joueur"] == joueur]
    return {
        "touches": len(siennes),
        "time_on_ball_s": round(sum(fin - debut + 1 for debut, fin in siennes) / fps, 1),
        **resumer_passes(passes),
        "passes_received": sum(a["reussie"] for a in recues),
        "balls_recovered": recuperes,
        "balls_lost": perdus,
        "carry_distance_m": round(sum(a["longueur_m"] for a in conduites), 1),
        "goals": sum(a["type"] == "but" and a["joueur"] == joueur for a in actions),
        "shots": sum(a["type"] == "tir" and a["joueur"] == joueur for a in actions),
    }


def resumer_passes(passes):
    """Nombre de passes, réussite, longueur moyenne, progression, pression subie."""
    reussies = sum(a["reussie"] for a in passes)
    longueurs = [a["longueur_m"] for a in passes if np.isfinite(a["longueur_m"])]
    return {
        "passes": len(passes),
        "passes_completed": reussies,
        "pass_accuracy": round(reussies / len(passes), 3) if passes else None,
        "average_pass_length_m": round(float(np.mean(longueurs)), 1) if longueurs else None,
        "crosses": sum(a["centre"] for a in passes),
        "progressive_passes": sum(a["progressive"] and a["reussie"] for a in passes),
        "opponents_bypassed": sum(a["elimines"] for a in passes if a["reussie"]),
        "passes_under_pressure": sum((a["pression_m"] or np.inf) < PRESSION_M for a in passes),
    }


def forme(lissees, colonnes, sens, longueur, images):
    """Forme moyenne d'une équipe sans son gardien : largeur, profondeur, hauteur de la défense.

    Parameters
    ----------
    lissees : np.ndarray
        Positions (n, m, 2).
    colonnes : list of int
        Joueurs de champ de l'équipe.
    sens : int
        1 si elle attaque vers x = longueur, -1 sinon.
    images : np.ndarray
        Booléens (n,) : images à compter, par exemple celles où l'équipe a le ballon.

    Returns
    -------
    dict or None
        `defensive_line_m` : distance moyenne à son but des 4 joueurs les plus reculés.
    """
    bloc = lissees[images][:, colonnes]
    bloc = bloc[np.isfinite(bloc[..., 0]).sum(axis=1) >= min(8, max(len(colonnes), 1))]
    if len(bloc) == 0:
        return None
    centre = np.nanmean(bloc, axis=1)
    etendue = np.nanmax(bloc, axis=1) - np.nanmin(bloc, axis=1)
    hauteurs = bloc[..., 0] if sens > 0 else longueur - bloc[..., 0]
    reculs = np.sort(hauteurs, axis=1)[:, :4]  # les absents (NaN) sont rangés à la fin
    return {
        "average_centre_m": [round(float(v), 1) for v in centre.mean(axis=0)],
        "average_width_m": round(float(etendue[:, 1].mean()), 1),
        "average_depth_m": round(float(etendue[:, 0].mean()), 1),
        "defensive_line_m": round(float(np.nanmean(reculs)), 1),
    }


def trouver_gardien(positions, colonnes, sens, longueur):
    """Joueur de l'équipe le plus près de son but en moyenne, parmi les plus présents."""
    x = positions[:, colonnes, 0]
    presence = np.isfinite(x).mean(axis=0)
    if not presence.any():
        return None
    moyennes = np.full(len(colonnes), np.nan)
    for k in np.flatnonzero(presence >= 0.5 * presence.max()):
        moyennes[k] = np.nanmean(x[:, k])
    recul = moyennes if sens > 0 else longueur - moyennes
    return int(colonnes[int(np.nanargmin(recul))])


def territoire(ballon_m, vu, sens, longueur):
    """Part du temps où le ballon est dans chaque tiers, vu de l'équipe qui attaque vers `sens`."""
    x = ballon_m[vu, 0]
    if len(x) == 0:
        return None
    x = x if sens > 0 else longueur - x
    tiers = np.clip((x / longueur * 3).astype(int), 0, 2)
    parts = np.bincount(tiers, minlength=3) / len(tiers)
    cles = ("defensive_third", "middle_third", "attacking_third")
    return {cle: round(float(part), 3) for cle, part in zip(cles, parts, strict=True)}


def reseau_de_passes(actions, colonnes):
    """Nombre de passes réussies entre deux joueurs : [(de, vers, nombre), ...].

    Une passe réussie dont le receveur n'a pas été vu n'y est pas.
    """
    comptes = {}
    for action in actions:
        if action["type"] != "passe" or not action["reussie"] or action["receveur"] is None:
            continue
        if action["joueur"] in colonnes:
            cle = (action["joueur"], action["receveur"])
            comptes[cle] = comptes.get(cle, 0) + 1
    return sorted(((a, b, n) for (a, b), n in comptes.items()), key=lambda ligne: -ligne[2])


def part_possession(equipe_au_ballon):
    """Part de la possession de chaque équipe, sur les images où on sait qui a le ballon."""
    connues = equipe_au_ballon[equipe_au_ballon != PERSONNE]
    if len(connues) == 0:
        return {0: None, 1: None}
    return {equipe: round(float((connues == equipe).mean()), 3) for equipe in (0, 1)}
