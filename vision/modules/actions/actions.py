"""Actions de jeu : qui a le ballon, passes, conduites, tirs et sorties, à partir des trajectoires.

Pas de modèle entraîné : des règles sur les boîtes des joueurs et du ballon.

1. `distances_ballon` : distance entre le ballon et chaque joueur, en tailles de joueur.
2. `cassures` : changement brusque de vitesse du ballon, signe qu'on l'a touché.
3. `porteur` : joueur qui a le ballon à chaque image, ou personne. Choix de coût total le plus bas
   sur tout l'extrait (Viterbi) : un joueur prend ou lâche plus facilement le ballon à une cassure.
4. `possessions` : suites d'images d'un même porteur, sans les contacts trop brefs.
5. `actions` : une possession qui passe à un coéquipier est une passe réussie ; à un adversaire,
   une passe ratée et une récupération ; vers le but, un tir.

Mesures contre les actions annotées de SoccerTrack v2 : `eval/evaluer_actions.py`.
"""

import numpy as np

PERSONNE = -1


def distances_ballon(boites, ballon):
    """Distance entre le ballon et la boîte de chaque joueur, en hauteurs de ce joueur.

    En pixels et non en mètres : un ballon en l'air se projette loin de sa vraie place au sol,
    mais il reste à côté du joueur dans l'image.

    Parameters
    ----------
    boites : np.ndarray
        Boîtes (n, m, 4) des m joueurs sur n images : x, y, largeur, hauteur. NaN si absent.
    ballon : np.ndarray
        Centre (n, 2) du ballon en pixels. NaN si absent.

    Returns
    -------
    np.ndarray
        (n, m), NaN si le joueur ou le ballon est absent.
    """
    haut_gauche = boites[..., :2] - ballon[:, None]
    bas_droite = ballon[:, None] - boites[..., :2] - boites[..., 2:]
    ecart = np.maximum(np.maximum(haut_gauche, bas_droite), 0)
    return np.linalg.norm(ecart, axis=2) / boites[..., 3]


def cassures(ballon, taille, demi_fenetre=5):
    """Changement de vitesse du ballon à chaque image, en tailles de joueur par image.

    Vitesse avant et vitesse après : pentes de deux droites ajustées sur `demi_fenetre` images de
    chaque côté. Zéro si le ballon est vu sur moins de 3 images d'un côté.

    Parameters
    ----------
    ballon : np.ndarray
        Centre (n, 2) du ballon en pixels, NaN si absent.
    taille : np.ndarray
        Taille (n,) d'un joueur à l'endroit du ballon, en pixels.

    Returns
    -------
    np.ndarray
        (n,)
    """
    n = len(ballon)
    vu = np.isfinite(ballon[:, 0])
    resultat = np.zeros(n)

    def pente(images):
        images = images[vu[images]]
        if len(images) < 3:
            return None
        t = images - images.mean()
        return (t[:, None] * ballon[images]).sum(axis=0) / (t**2).sum()

    for image in np.flatnonzero(vu):
        avant = pente(np.arange(max(0, image - demi_fenetre), image + 1))
        apres = pente(np.arange(image, min(n, image + demi_fenetre + 1)))
        if avant is not None and apres is not None:
            resultat[image] = np.linalg.norm(apres - avant) / taille[image]
    return resultat


def taille_pres_du_ballon(boites, ballon):
    """Hauteur (n,) en pixels du joueur le plus proche du ballon, à chaque image."""
    centres = boites[..., :2] + boites[..., 2:] / 2
    ecarts = np.linalg.norm(centres - ballon[:, None], axis=2)
    ecarts = np.where(np.isfinite(ecarts), ecarts, np.inf)
    proche = ecarts.argmin(axis=1)
    lignes = np.arange(len(boites))
    tailles = np.where(np.isfinite(ecarts[lignes, proche]), boites[lignes, proche, 3], np.nan)
    return np.where(np.isfinite(tailles), tailles, np.nanmedian(boites[..., 3]))


def ballon_sur(confiances, part=0.5, demi_fenetre=3):
    """Images où le ballon est vu avec assez de confiance pour juger qui l'a.

    Un ballon mal vu saute d'une fausse détection à l'autre : sur C1 et C2, les fausses
    possessions ont une confiance de moins de 0,2 et les vraies de 0,4 à 0,9.

    Parameters
    ----------
    confiances : np.ndarray
        Confiance (n,) du ballon, 0 s'il est absent.
    part : float, optional
        Confiance minimale, en part de celle des images les mieux vues (90e centile) : la même
        règle sert donc à une vidéo où le détecteur est moins sûr de lui.

    Returns
    -------
    np.ndarray
        Booléens (n,).
    """
    vues = confiances[confiances > 0]
    if len(vues) == 0:
        return np.zeros(len(confiances), dtype=bool)
    noyau = np.ones(2 * demi_fenetre + 1)
    lissees = np.convolve(confiances, noyau, "same")
    lissees /= np.convolve(np.ones(len(confiances)), noyau, "same")
    return (confiances > 0) & (lissees >= part * np.percentile(vues, 90))


def porteur(distances, cassure, vu, reglages):
    """Joueur qui a le ballon à chaque image, par le chemin de coût total le plus bas.

    Parameters
    ----------
    distances : np.ndarray
        (n, m), voir `distances_ballon`.
    cassure : np.ndarray
        (n,), voir `cassures`.
    vu : np.ndarray
        Booléens (n,) : ballon vu avec assez de confiance, voir `ballon_sur`.
    reglages : dict
        `distance` (en tailles de joueur, où le coût d'avoir le ballon vaut 1), `cout_max`,
        `cout_libre` (coût par image de « personne »), `cout_prise` et `cout_prise_cassure` (coût
        d'un changement de porteur, sans et avec cassure), `cassure` (cassure franche).

    Returns
    -------
    np.ndarray
        Colonne (n,) du porteur, PERSONNE si le ballon est libre.
    """
    n, m = distances.shape
    couts = np.minimum((distances / reglages["distance"]) ** 2, reglages["cout_max"])
    couts = np.where(np.isfinite(couts), couts, reglages["cout_max"])
    couts = np.column_stack([couts, np.full(n, reglages["cout_libre"])])
    # Ballon non vu : aucun indice, « personne » est un peu préféré
    couts[~vu] = np.r_[np.full(m, 0.3), 0.0]

    force = np.clip(cassure / reglages["cassure"], 0, 1)
    force = np.maximum.reduce([force, np.r_[force[1:], 0], np.r_[0, force[:-1]]])
    prises = reglages["cout_prise"] * (1 - force) + reglages["cout_prise_cassure"] * force

    total = couts[0].copy()
    origines = np.zeros((n, m + 1), dtype=int)
    for t in range(1, n):
        meilleur = int(total[:m].argmin())
        depuis_joueur = total[meilleur] + prises[t]  # d'un joueur à un autre
        depuis_libre = total[m] + prises[t] / 2
        source = m if depuis_libre <= depuis_joueur else meilleur
        prise = min(depuis_libre, depuis_joueur)
        garde = total[:m] <= prise
        origines[t, :m] = np.where(garde, np.arange(m), source)
        lacher = total[meilleur] + prises[t] / 2
        origines[t, m] = m if total[m] <= lacher else meilleur
        total = np.append(np.where(garde, total[:m], prise), min(total[m], lacher)) + couts[t]

    chemin = np.empty(n, dtype=int)
    chemin[-1] = total.argmin()
    for t in range(n - 1, 0, -1):
        chemin[t - 1] = origines[t, chemin[t]]
    return np.where(chemin == m, PERSONNE, chemin)


def suites(porteurs, trou=1):
    """Possessions (début, fin incluse, joueur), réunies si un joueur reprend à `trou` images."""
    resultat = []
    for t, joueur in enumerate(porteurs):
        if joueur == PERSONNE:
            continue
        if resultat and resultat[-1][2] == joueur and t - resultat[-1][1] <= trou:
            resultat[-1][1] = t
        else:
            resultat.append([t, t, int(joueur)])
    return [tuple(possession) for possession in resultat]


def sans_impossibles(liste, positions, fps, vitesse_max, portee_m=2.0):
    """Retire les possessions que le ballon n'a pas eu le temps d'atteindre.

    Un ballon en l'air passe à l'image devant un joueur bien plus loin sur le terrain : il semble
    alors faire 20 m en 2 images. Des deux possessions en conflit, la plus courte est la fausse.

    Parameters
    ----------
    liste : list of tuple
        Possessions (début, fin incluse, joueur).
    positions : np.ndarray
        Positions (n, m, 2) des joueurs en mètres.
    vitesse_max : float
        Vitesse maximale du ballon entre deux joueurs, en m/s.
    portee_m : float, optional
        Distance totale à laquelle les deux joueurs peuvent toucher le ballon.
    """
    liste = list(liste)
    while True:
        pire, rang = vitesse_max, None
        for k, ((_, fin, a), (debut, _, b)) in enumerate(zip(liste, liste[1:], strict=False)):
            distance = np.linalg.norm(positions[fin, a] - positions[debut, b]) - portee_m
            vitesse = distance / max(debut - fin, 1) * fps
            if a != b and vitesse > pire:
                pire, rang = vitesse, k
        if rang is None:
            return liste
        durees = [liste[k][1] - liste[k][0] for k in (rang, rang + 1)]
        del liste[rang if durees[0] < durees[1] else rang + 1]


def possessions(distances, cassure, vu, equipes, positions, fps, reglages):
    """Possessions de l'extrait, sans les simples passages du ballon près d'un joueur.

    Parameters
    ----------
    distances, cassure, vu
        Voir `porteur`.
    equipes : np.ndarray
        Équipe (m,) de chaque joueur.
    positions : np.ndarray
        Positions (n, m, 2) des joueurs en mètres.
    fps : float
        Images par seconde.
    reglages : dict
        Ceux de `porteur`, plus `contact_bref_s` et `cassure_min` (un contact plus bref et sans
        cassure n'est pas une possession), `ballon_max_ms` (voir `sans_impossibles`), `trou_s`
        (perte de vue acceptée au milieu d'une possession).

    Returns
    -------
    list of tuple
        (début, fin incluse, colonne du joueur).
    """
    bref = reglages["contact_bref_s"] * fps
    trou = round(reglages["trou_s"] * fps)
    force = np.maximum.reduce([np.roll(cassure, k) for k in range(-3, 4)])

    franches = []
    for debut, fin, joueur in suites(porteur(distances, cassure, vu, reglages)):
        touche = force[debut : fin + 1].max() >= reglages["cassure_min"]
        if fin - debut + 1 >= bref or touche:
            franches.append((debut, fin, joueur))

    # Adversaire frôlé entre deux possessions de la même équipe
    gardees = []
    for k, (debut, fin, joueur) in enumerate(franches):
        if 0 < k < len(franches) - 1 and fin - debut < bref:
            (_, fin_avant, avant), (debut_apres, _, apres) = franches[k - 1], franches[k + 1]
            encadre = equipes[avant] == equipes[apres] != equipes[joueur]
            cassure_forte = force[debut : fin + 1].max() >= 1
            if encadre and debut_apres - fin_avant < 2 * fps and not cassure_forte:
                continue
        gardees.append((debut, fin, joueur))

    porteurs = np.full(len(distances), PERSONNE)
    for debut, fin, joueur in sans_impossibles(gardees, positions, fps, reglages["ballon_max_ms"]):
        porteurs[debut : fin + 1] = joueur
    return suites(porteurs, trou)


def equipe_en_possession(liste, equipes, n_images, fps, trou_max_s=10.0):
    """Équipe qui a le ballon à chaque image, passes entre coéquipiers comprises.

    Returns
    -------
    np.ndarray
        Équipe (n_images,), PERSONNE quand on ne sait pas.
    """
    resultat = np.full(n_images, PERSONNE)
    for k, (debut, fin, joueur) in enumerate(liste):
        jusqu_a = fin + 1
        if k + 1 < len(liste):
            suivant, _, receveur = liste[k + 1]
            if equipes[receveur] == equipes[joueur] and suivant - fin < trou_max_s * fps:
                jusqu_a = suivant
        resultat[debut:jusqu_a] = equipes[joueur]
    return resultat


def sens_attaque(positions, equipes, longueur):
    """But attaqué par chaque équipe : celle dont le joueur le plus reculé est à gauche va à droite.

    Vaut pour une seule mi-temps.

    Parameters
    ----------
    positions : np.ndarray
        (n, m, 2) en mètres, NaN si absent.
    equipes : np.ndarray
        (m,) : 0 ou 1.

    Returns
    -------
    dict
        {équipe: 1 si elle attaque vers x = longueur, -1 vers x = 0}
    """
    x = positions[..., 0]
    presents = np.isfinite(x).mean(axis=0) > 0.3
    if not presents.any():
        presents = np.isfinite(x).any(axis=0)
    moyennes = np.array([np.nanmean(x[:, j]) if presents[j] else np.nan for j in range(x.shape[1])])
    scores = []
    for equipe in (0, 1):
        siens = moyennes[(equipes == equipe) & np.isfinite(moyennes)]
        # Le gardien est loin de ses coéquipiers : le plus proche d'une ligne de but
        scores.append(siens.min() + siens.max() - longueur if len(siens) else 0.0)
    vers_droite = 0 if scores[0] < scores[1] else 1
    return {vers_droite: 1, 1 - vers_droite: -1}


def sorties(ballon_m, sur, dimensions, fps, marge_m=0.5, duree_s=0.12):
    """Instants où le ballon sort du terrain.

    Parameters
    ----------
    ballon_m : np.ndarray
        Position (n, 2) du ballon en mètres.
    sur : np.ndarray
        Booléens (n,), voir `ballon_sur`.

    Returns
    -------
    list of int
        Première image de chaque sortie.
    """
    longueur, largeur = dimensions
    x, y = ballon_m[:, 0], ballon_m[:, 1]
    dehors = sur & (
        (x < -marge_m) | (x > longueur + marge_m) | (y < -marge_m) | (y > largeur + marge_m)
    )
    resultat, dernier = [], -np.inf
    bords = np.flatnonzero(np.diff(np.r_[False, dehors, False].astype(int)))
    for debut, fin in zip(bords[::2], bords[1::2], strict=True):
        if fin - debut < duree_s * fps:
            continue
        # Un ballon qui roule derrière la ligne ne sort qu'une fois
        if debut - dernier > 3 * fps:
            resultat.append(int(debut))
        dernier = fin
    return resultat


def vise_le_but(depart, vitesse, sens, dimensions, reglages):
    """Le ballon part-il assez vite, d'assez près, vers le but adverse ?

    Parameters
    ----------
    depart, vitesse : np.ndarray
        Position (2,) en mètres et vitesse (2,) en m/s du ballon après la frappe.
    sens : int
        1 si l'équipe attaque vers x = longueur, -1 sinon.
    reglages : dict
        `tir_distance_m`, `tir_vitesse_ms`, `tir_ecart_m` (écart accepté au poteau).
    """
    longueur, largeur = dimensions
    but = longueur if sens > 0 else 0.0
    reste = (but - depart[0]) * sens
    if not np.isfinite(vitesse).all() or not 0 < reste < reglages["tir_distance_m"]:
        return False
    if np.linalg.norm(vitesse) < reglages["tir_vitesse_ms"] or vitesse[0] * sens <= 0:
        return False
    arrivee = depart[1] + vitesse[1] * reste / (vitesse[0] * sens)
    return bool(abs(arrivee - largeur / 2) < 7.32 / 2 + reglages["tir_ecart_m"])


def vitesse_apres(ballon_m, vu, image, fps, duree_s=0.32):
    """Vitesse (2,) du ballon en m/s juste après une image, NaN s'il n'est pas assez vu."""
    images = np.arange(image, min(len(ballon_m), image + round(duree_s * fps) + 1))
    images = images[vu[images]]
    if len(images) < 3:
        return np.full(2, np.nan)
    t = images - images.mean()
    return (t[:, None] * ballon_m[images]).sum(axis=0) / (t**2).sum() * fps


def valeur_passe(depart, arrivee, adversaires, sens, dimensions):
    """Ce qu'une passe apporte : adversaires éliminés, progression, pression sur le passeur.

    Parameters
    ----------
    depart, arrivee : np.ndarray
        Positions (2,) du passeur et du receveur en mètres.
    adversaires : np.ndarray
        Positions (k, 2) des adversaires au départ de la passe, NaN si absents.
    sens : int
        1 si l'équipe attaque vers x = longueur, -1 sinon.

    Returns
    -------
    dict
        `elimines` : adversaires entre le ballon et leur but avant la passe et plus après.
        `progressive` : passe qui rapproche le ballon du but d'au moins un quart de la distance.
        `pression_m` : distance de l'adversaire le plus proche du passeur, None si inconnue.
    """
    longueur, largeur = dimensions
    but = np.array([longueur if sens > 0 else 0.0, largeur / 2])
    avant, apres = np.linalg.norm(but - depart), np.linalg.norm(but - arrivee)
    x = adversaires[:, 0] * sens
    ecarts = np.linalg.norm(adversaires - depart, axis=1)
    return {
        "elimines": int(((x > depart[0] * sens) & (x <= arrivee[0] * sens)).sum()),
        "progressive": bool(apres <= 0.75 * avant),
        "pression_m": float(np.nanmin(ecarts)) if np.isfinite(ecarts).any() else None,
    }


def actions(liste, equipes, positions, ballon_m, vu, sens, dimensions, fps, reglages):
    """Passes, tirs, conduites, récupérations et sorties, dans l'ordre du temps.

    Parameters
    ----------
    liste : list of tuple
        Voir `possessions`.
    equipes : np.ndarray
        Équipe (m,) de chaque joueur.
    positions : np.ndarray
        Positions (n, m, 2) des joueurs en mètres.
    ballon_m : np.ndarray
        Positions (n, 2) du ballon en mètres.
    vu : np.ndarray
        Booléens (n,), voir `ballon_sur`.
    sens : dict
        Voir `sens_attaque`.
    dimensions : tuple of float
        (longueur, largeur) du terrain.
    reglages : dict
        Section `actions` de la config.

    Returns
    -------
    list of dict
        `type` (passe, tir, conduite, recuperation, sortie), `image`, `image_fin`, `joueur`,
        `equipe`, `depart`, `arrivee` ; pour une passe `receveur`, `reussie`, `longueur_m`, `centre`
        et ceux de `valeur_passe`.
    """
    longueur, largeur = dimensions
    dehors = sorties(ballon_m, vu, dimensions, fps)
    resultat = []

    def place(image, joueur):
        return positions[image, joueur]

    for k, (debut, fin, joueur) in enumerate(liste):
        equipe = int(equipes[joueur])
        depart = place(fin, joueur)
        commun = {"joueur": joueur, "equipe": equipe}
        trajet = positions[debut : fin + 1, joueur]
        trajet = trajet[np.isfinite(trajet[:, 0])]
        if fin - debut >= reglages["conduite_s"] * fps and len(trajet) > 1:
            resultat.append(
                {
                    "type": "conduite",
                    "image": debut,
                    "image_fin": fin,
                    "depart": trajet[0],
                    "arrivee": trajet[-1],
                    "longueur_m": float(np.linalg.norm(trajet[-1] - trajet[0])),
                    **commun,
                }
            )
        vitesse = vitesse_apres(ballon_m, vu, fin, fps)
        if vise_le_but(depart, vitesse, sens[equipe], dimensions, reglages):
            resultat.append(
                {"type": "tir", "image": fin, "image_fin": fin, "depart": depart, **commun}
            )
            continue
        if k + 1 == len(liste):
            continue
        debut_suivant, _, receveur = liste[k + 1]
        sorti = any(fin <= t < debut_suivant for t in dehors)
        if debut_suivant - fin > reglages["passe_max_s"] * fps or receveur == joueur or sorti:
            continue
        arrivee = place(debut_suivant, receveur)
        if equipes[receveur] != equipe:
            resultat.append(
                {
                    "type": "recuperation",
                    "image": debut_suivant,
                    "image_fin": debut_suivant,
                    "depart": arrivee,
                    "joueur": receveur,
                    "equipe": int(equipes[receveur]),
                }
            )
        distance = float(np.linalg.norm(arrivee - depart))
        if distance < reglages["passe_min_m"]:  # ballon disputé, pas une passe
            continue
        # Centre : parti d'une aile du dernier tiers, arrivé devant le but
        but = longueur if sens[equipe] > 0 else 0.0
        aile = abs(but - depart[0]) < longueur / 4 and abs(depart[1] - largeur / 2) > 16
        surface = abs(but - arrivee[0]) < 16.5 and abs(arrivee[1] - largeur / 2) < 20.16
        resultat.append(
            {
                "type": "passe",
                "image": fin,
                "image_fin": debut_suivant,
                "depart": depart,
                "arrivee": arrivee,
                "receveur": receveur,
                "reussie": bool(equipes[receveur] == equipe),
                "longueur_m": distance,
                "centre": bool(aile and surface),
                **valeur_passe(
                    depart, arrivee, positions[fin, equipes != equipe], sens[equipe], dimensions
                ),
                **commun,
            }
        )
    for image in dehors:
        resultat.append(
            {"type": "sortie", "image": image, "image_fin": image, "depart": ballon_m[image]}
        )
    resultat.sort(key=lambda action: action["image"])
    return resultat
