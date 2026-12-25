"""Position au sol du ballon tenu au-dessus de la tête pendant une touche.

Le détecteur voit bien ce ballon, mais il est à 2 m du sol : projeté tel quel, il tombe 5 à 12 m
plus loin sur le terrain. On prend les pieds du lanceur.
"""

import numpy as np


def ballons_en_touche(
    images,
    ids,
    boites,
    hors_ligne,
    ballons,
    fps,
    duree_s=0.4,
    trou_s=0.24,
    part=0.6,
    marge_m=0.3,
    dehors_m=4.0,
    cote=0.5,
    haut=0.3,
    bas=0.15,
):
    """Lanceur de chaque image où un joueur au bord de la touche tient le ballon en l'air.

    Parameters
    ----------
    images : np.ndarray
        Numéro d'image (n,) de chaque ligne ; une ligne par joueur et par image, sans les arbitres.
    ids : np.ndarray
        Identifiant (n,) du joueur.
    boites : np.ndarray
        Boîtes (n, 4) `x, y, largeur, hauteur`.
    hors_ligne : np.ndarray
        Distance (n,) en mètres derrière la ligne de touche, négative dans le terrain.
    ballons : dict
        {numéro d'image: boîte (≥4,)} du ballon.
    fps : float
    duree_s, trou_s, part : float, optional
        Durée minimale du geste, coupure acceptée, part des images où le ballon est bien placé.
    marge_m, dehors_m : float, optional
        Le lanceur est au plus à `marge_m` dans le terrain et à `dehors_m` derrière la ligne.
    cote, haut, bas : float, optional
        Ballon par rapport au haut de la boîte, en tailles de joueur : sur le côté, au-dessus,
        en dessous.

    Returns
    -------
    dict
        {numéro d'image: rang de la ligne du lanceur}.
    """
    if not ballons or not len(images):
        return {}
    instants = np.array(sorted(ballons))
    centres = np.array([ballons[t][:2] + np.asarray(ballons[t][2:4]) / 2 for t in instants])
    rang = np.minimum(np.searchsorted(instants, images), len(instants) - 1)
    x, y = centres[rang].T
    taille = boites[:, 3]
    ecart = np.abs(x - boites[:, 0] - boites[:, 2] / 2) / taille
    hauteur = (y - boites[:, 1]) / taille
    tenu = (instants[rang] == images) & (ecart < cote) & (hauteur > -haut) & (hauteur < bas)
    tenu &= (hors_ligne > -marge_m) & (hors_ligne < dehors_m)
    lanceurs = {}
    for joueur in np.unique(ids[tenu]):
        lignes = np.flatnonzero(ids == joueur)
        geste = np.sort(images[tenu & (ids == joueur)])
        for passage in np.split(geste, np.flatnonzero(np.diff(geste) > trou_s * fps) + 1):
            debut, fin = passage[0], passage[-1]
            if len(passage) < max(duree_s * fps, part * (fin - debut + 1)):
                continue
            dedans = lignes[(images[lignes] >= debut) & (images[lignes] <= fin)]
            lanceurs.update((int(images[k]), int(k)) for k in dedans if images[k] in ballons)
    return lanceurs


def lancers(images, ids, lanceurs, fps, pause_s=3.0):
    """Touches (début, fin, joueur) d'après `ballons_en_touche` ; la fin est le lâcher du ballon.

    Le même joueur qui tient le ballon deux fois en moins de `pause_s` fait une seule touche.
    """
    touches = []
    for k in sorted(lanceurs.values(), key=lambda k: images[k]):
        t, joueur = int(images[k]), ids[k]
        if touches and touches[-1][2] == joueur and t - touches[-1][1] <= pause_s * fps:
            touches[-1][1] = t
        else:
            touches.append([t, t, joueur])
    return [tuple(touche) for touche in touches]
