"""Position au sol du ballon tenu au-dessus de la tête pendant une touche.

Près de la caméra, le détecteur voit bien ce ballon, mais il est à 2 m du sol : projeté tel quel, il
tombe 5 à 12 m plus loin sur le terrain. On prend les pieds du lanceur. Côté loin, le détecteur ne
le voit pas : le réseau de `mains.py` reconnaît le geste.
"""

import numpy as np

from vision.modules.ballon.mains import ballon_dans_les_mains, passages_surs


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


def lanceurs_reconnus(
    images,
    ids,
    boites,
    hors_ligne,
    avis,
    vus,
    fps,
    seuil=0.7,
    lissage_s=0.8,
    duree_s=0.4,
    part_ailleurs=0.5,
    loin=2.0,
    conf=0.5,
    dedans_m=3.5,
    apres_s=4.0,
    apres=8.0,
):
    """Joueurs au bord de la touche qui tiennent le ballon, d'après le réseau de `mains.py`.

    Parameters
    ----------
    images, ids, boites, hors_ligne : np.ndarray
        Voir `ballons_en_touche`.
    avis : np.ndarray
        Sortie (n,) de `mains.avis_mains`, NaN si la personne n'a pas été regardée.
    vus : dict
        {numéro d'image: boîte (≥4,)} du ballon bien vu par le détecteur.
    fps : float
    seuil, lissage_s, duree_s : float, optional
        Voir `mains.passages_surs`.
    part_ailleurs, loin : float, optional
        Passage refusé si le ballon est bien vu à plus de `loin` tailles de joueur sur cette part
        des images.
    conf : float, optional
        Confiance donnée à ce ballon : un ballon bien vu ailleurs l'emporte.
    dedans_m : float, optional
        Le lanceur est au plus à cette distance dans le terrain.
    apres_s, apres : float, optional
        Le ballon lancé doit être bien vu à moins de `apres` tailles de joueur, dans les
        `apres_s` secondes qui suivent. Sinon le joueur boit, lève les bras ou se recoiffe.

    Returns
    -------
    dict
        {numéro d'image: (boîte du ballon (5,), boîte du lanceur (4,))}.
    """

    def distance(k, image):
        """En tailles de joueur, jusqu'au ballon bien vu à cette image (NaN sinon)."""
        x, y, w, h = boites[k][:4]
        ballon = vus.get(image)
        if ballon is None:
            return np.nan
        ecart = (ballon[0] + ballon[2] / 2 - x - w / 2, ballon[1] + ballon[3] / 2 - y - h / 2)
        return np.hypot(*ecart) / h

    tenus = {}
    regardes = ~np.isnan(avis) & (hors_ligne > -dedans_m)
    for joueur in np.unique(ids[regardes]):
        lignes = np.flatnonzero(regardes & (ids == joueur))
        lignes = lignes[np.argsort(images[lignes], kind="stable")]
        toutes = np.flatnonzero(ids == joueur)  # l'avis n'est donné qu'une image sur deux
        for rangs in passages_surs(images[lignes], avis[lignes], fps, seuil, lissage_s, duree_s):
            passage = lignes[rangs]
            if np.mean([distance(k, int(images[k])) > loin for k in passage]) >= part_ailleurs:
                continue
            fin = int(images[passage[-1]])
            suite = range(fin, fin + round(apres_s * fps) + 1)
            if not any(distance(passage[-1], image) <= apres for image in suite):
                continue
            debut = images[passage[0]]
            for k in toutes[(images[toutes] >= debut) & (images[toutes] <= fin)]:
                ballon = ballon_dans_les_mains(boites[k], 0.0, conf)
                tenus[int(images[k])] = (ballon, np.array(boites[k][:4], float))
    return tenus


def lancers(porteurs, positions, largeur, fps, dedans_m=4.0, pause_s=3.0, ecart_s=10.0):
    """Touches (début, fin, joueur) d'un extrait ; la fin est le lâcher du ballon.

    Le même joueur qui tient le ballon deux fois en moins de `pause_s` fait une seule touche. Si
    une autre suit à moins de `ecart_s`, seule la dernière compte : avant, on se passe le ballon.
    Sur 188 touches annotées de 5 matchs, 99 % sont à plus de 10 s de la suivante.

    Parameters
    ----------
    porteurs : np.ndarray
        Rang (n,) du joueur qui a le ballon dans les mains à chaque image, -1 sinon.
    positions : np.ndarray
        Positions (n, m, 2) des joueurs en mètres.
    largeur : float
        Largeur du terrain. Plus loin que `dedans_m` de la ligne, le porteur est un gardien.
    fps : float
    """
    touches = []
    for t in np.flatnonzero(porteurs >= 0):
        joueur = int(porteurs[t])
        y = positions[t, joueur, 1]
        if not max(-y, y - largeur) > -dedans_m:
            continue
        if touches and touches[-1][2] == joueur and t - touches[-1][1] <= pause_s * fps:
            touches[-1][1] = int(t)
        else:
            touches.append([int(t), int(t), joueur])
    return [
        tuple(touche)
        for k, touche in enumerate(touches)
        if k + 1 == len(touches) or touches[k + 1][1] - touche[1] >= ecart_s * fps
    ]


def ramasses(porteurs, positions, largeur, touches, dedans_m=4.0):
    """Images (n,) où un joueur a le ballon dans les mains près d'une touche sans le lancer.

    Il l'a ramassé et le donne au lanceur : le jeu est arrêté, ce n'est pas une possession.
    """
    y = positions[np.arange(len(porteurs)), porteurs, 1]
    au_bord = (porteurs >= 0) & (np.maximum(-y, y - largeur) > -dedans_m)
    for debut, fin, _ in touches:
        au_bord[debut : fin + 1] = False
    return au_bord
