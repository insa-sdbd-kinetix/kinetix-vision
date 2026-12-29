"""Actions de jeu : qui a le ballon, passes, conduites, tirs et sorties, à partir des trajectoires.

Pas de modèle entraîné : des règles sur les boîtes des joueurs et du ballon.

1. `distances_ballon` : distance entre le ballon et chaque joueur, en tailles de joueur.
2. `cassures` : changement brusque de vitesse du ballon, signe qu'on l'a touché.
3. `porteur` : joueur qui a le ballon à chaque image, ou personne. Choix de coût total le plus bas
   sur tout l'extrait (Viterbi) : un joueur prend ou lâche plus facilement le ballon à une cassure.
4. `possessions` : suites d'images d'un même porteur, sans les contacts trop brefs.
5. `actions` : une possession qui passe à un coéquipier est une passe réussie ; à un adversaire,
   une passe ratée et une récupération ; vers le but, un tir.
6. `remise_en_jeu` : touche, corner ou 6 mètres, d'après la place du passeur. La sortie du ballon,
   souvent mal vue près des lignes, s'en déduit.
7. `buts` : un but est toujours suivi d'un engagement, que la place des 22 joueurs suffit à voir.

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


def dater_sorties(sorties, liste, retard):
    """Sorties ramenées à `retard` images au plus après le dernier joueur qui a touché le ballon.

    Le ballon est souvent perdu de vue quand il sort, puis revu derrière la ligne plusieurs secondes
    après : la première image où il est vu dehors arrive trop tard.
    """
    datees = []
    for image in sorties:
        fins = [min(fin, image) for debut, fin, _ in liste if debut <= image]
        datees.append(min(image, max(fins) + retard) if fins else image)
    return datees


def sommets(notes, seuil, ecart=8):
    """Images où la note dépasse `seuil` et toutes celles à moins de `ecart` images."""
    autour = np.lib.stride_tricks.sliding_window_view(np.pad(notes, ecart), 2 * ecart + 1)
    return np.flatnonzero((notes >= seuil) & (notes == autour.max(axis=1)))


def revoir_sorties(sorties, note, liste, fps, reglages):
    """Sorties des règles, corrigées par la note « sortie » du réseau.

    Les règles voient mal l'instant de la sortie : le ballon est souvent perdu à ce moment. Chaque
    sortie est ramenée au plus fort de la note, retirée si la note reste basse, et les sommets de
    la note sans sortie proche en ajoutent une, sauf si un joueur a le ballon.

    Parameters
    ----------
    sorties : list of int
        Images des sorties trouvées par les règles.
    note : np.ndarray
        Note (n,), voir `reseau.lire_actions`.
    liste : list of tuple
        Possessions (début, fin, joueur).
    reglages : dict
        `sortie`, note d'une sortie que les règles n'ont pas vue ; `sortie_min`, note sous laquelle
        une sortie des règles est fausse ; `sortie_ecart_s`, écart accepté entre les deux.

    Returns
    -------
    list of int
    """
    ecart = round(reglages["sortie_ecart_s"] * fps)
    gardees = []
    for image in sorties:
        debut = max(image - ecart, 0)
        autour = note[debut : image + ecart + 1]
        if autour.max(initial=0) >= reglages["sortie_min"]:
            gardees.append(debut + int(autour.argmax()))
    ajoutees = [
        int(image)
        for image in sommets(note, reglages["sortie"], round(0.32 * fps))
        if not any(abs(image - autre) < 3 * fps for autre in gardees)
        and not any(debut <= image <= fin for debut, fin, _ in liste)
    ]
    return sorted(gardees + ajoutees)


def une_par_arret(sorties, liste, buts=()):
    """Une seule sortie par arrêt de jeu, aucune après un but.

    Tant que personne n'a rejoué le ballon, il est déjà hors du jeu : le ballon qu'on va
    chercher, ou celui au fond des filets, ne « sort » pas une deuxième fois.

    Parameters
    ----------
    sorties : list of int
        Images des sorties.
    liste : list of tuple
        Possessions (début, fin, joueur). Un arrêt va d'une fin de possession à la suivante.
    buts : iterable of int, optional
        Images des buts.

    Returns
    -------
    list of int
    """
    fins = [fin for _, fin, _ in liste]
    pris = {int(np.searchsorted(fins, image, side="right")) for image in buts}
    gardees = []
    for image in sorted(sorties):
        arret = int(np.searchsorted(fins, image, side="right"))
        if arret not in pris:
            gardees.append(image)
            pris.add(arret)
    return gardees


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


def remise_en_jeu(place, pause_s, adversaires, sens, dimensions, reglages):
    """La passe remet-elle le ballon en jeu ? D'après les règles du football, pas d'après le ballon.

    Seul un joueur qui fait une touche tient le ballon derrière la ligne. Sur 1 089 passes et 43
    touches annotées, 0,8 % des premières et 67 % des secondes partent à moins de 50 cm de la ligne.

    Parameters
    ----------
    place : np.ndarray
        Position (2,) du passeur juste avant la passe.
    pause_s : float
        Temps depuis que quelqu'un d'autre avait le ballon.
    adversaires : np.ndarray
        Positions (k, 2) des adversaires à cet instant.
    sens : int
        Voir `sens_attaque`.
    dimensions : tuple of float
        (longueur, largeur) du terrain.
    reglages : dict
        `remises` dans la section `actions` de la config.

    Returns
    -------
    str or None
        "touche", "corner", "six_metres" ou None.
    """
    longueur, largeur = dimensions
    du_but = longueur - place[0] if sens > 0 else place[0]  # but adverse
    de_la_ligne = min(place[1], largeur - place[1])
    arret = pause_s >= reglages["pause_s"]
    if arret and max(abs(du_but), abs(de_la_ligne)) < reglages["corner_m"]:
        return "corner"
    # En plein jeu, un ballon contrôlé au ras de la ligne n'est pas une touche ; après un arrêt, si
    if de_la_ligne < (0 if arret else -reglages["touche_m"]):
        return "touche"
    # 6 mètres : surface de but (5,5 m sur 18,3 m), et les adversaires hors de la surface
    au_but = np.abs(np.array([longueur - du_but, place[1] - largeur / 2]))
    if arret and au_but[0] < 5.5 + reglages["marge_m"] and au_but[1] < 9.2 + reglages["marge_m"]:
        # Ils attendent souvent juste derrière la ligne : même marge pour l'erreur de position
        x = adversaires[:, 0] if sens > 0 else longueur - adversaires[:, 0]
        de_l_axe = np.abs(adversaires[:, 1] - largeur / 2)
        dedans = (x < 16.5 - reglages["marge_m"]) & (de_l_axe < 20.16 - reglages["marge_m"])
        if dedans.sum() <= 1:
            return "six_metres"
    return None


def touches_possibles(touches, liste, fps, delai_s=1.6):
    """Touches lancées au moins `delai_s` après la dernière possession d'un autre joueur.

    Plus tôt, le ballon n'a pas eu le temps de sortir et d'être ramassé : c'est un ballon aérien
    contrôlé près de la ligne. Sur 198 touches annotées de 5 matchs, le délai est d'au moins 1,7 s.
    """
    gardees = []
    for debut, fin, joueur in touches:
        avant = [f for d, f, j in liste if j != joueur and d < debut]
        if not avant or fin - max(avant) >= delai_s * fps:
            gardees.append((debut, fin, joueur))
    return gardees


def avec_touches(liste, touches):
    """Possessions, plus celles des lanceurs, qui remplacent les possessions du même moment."""
    libres = [
        p for p in liste if not any(p[0] <= fin and p[1] >= debut for debut, fin, _ in touches)
    ]
    return sorted(libres + list(touches))


def remises(liste, equipes, positions, sens, dimensions, fps, reglages, touches=(), arretes=()):
    """Remise en jeu de chaque possession, et image où le ballon était sorti juste avant.

    Returns
    -------
    genres : list of (str or None)
        Voir `remise_en_jeu`.
    sorties : list of (int or None)
        Fin de la dernière possession d'un autre joueur, None sans remise en jeu.
    """
    genres, sorties_avant = [], []
    for k, (debut, fin, joueur) in enumerate(liste):
        avant = [f for _, f, j in liste[:k] if j != joueur]
        pause = (fin - avant[-1]) / fps if avant else np.inf
        place = np.nanmedian(positions[max(0, round(fin - fps)) : fin + 1, joueur], axis=0)
        adversaires = positions[fin, equipes != equipes[joueur]]
        genre = remise_en_jeu(
            place, pause, adversaires, sens[equipes[joueur]], dimensions, reglages["remises"]
        )
        if (debut, fin, joueur) in touches:
            genre = "touche"
        for _, frappe, tireur, genre_arrete in arretes:
            if (fin, joueur) == (frappe, tireur):
                genre = genre_arrete
        genres.append(genre)
        sorties_avant.append(avant[-1] if genre and avant else None)
    return genres, sorties_avant


def engagements(positions, equipes, sens, dimensions, fps, reglages):
    """Coups d'envoi : chaque équipe est dans son camp, et un joueur est au centre.

    Sur deux mi-temps annotées (90 min), les deux buts sont suivis d'une telle image, et rien
    d'autre n'y ressemble.

    Parameters
    ----------
    positions, equipes, sens, dimensions, fps
        Voir `actions`.
    reglages : dict
        `engagement` dans la section `actions` de la config.

    Returns
    -------
    list of tuple
        (image, équipe qui engage), dernière image de chaque mise en place.
    """
    milieu = np.array(dimensions) / 2
    direction = np.array([sens[equipe] for equipe in equipes])
    vus = np.isfinite(positions[..., 0])
    chez_adversaire = (positions[..., 0] - milieu[0]) * direction > reglages["marge_m"]
    au_centre = np.where(vus, np.linalg.norm(positions - milieu, axis=2), np.inf)
    en_place = (
        (vus.sum(axis=1) >= reglages["joueurs_min"])
        & (chez_adversaire.sum(axis=1) <= reglages["tolerance"])
        & (au_centre.min(axis=1) < reglages["rayon_m"])
    )
    resultat = []
    for image in np.flatnonzero(en_place):
        coup = int(image), int(equipes[au_centre[image].argmin()])
        if resultat and image - resultat[-1][0] < reglages["retour_s"] * fps:
            resultat[-1] = coup
        else:
            resultat.append(coup)
    return resultat


def arrivee_au_but(ballon_m, debut, fin, sens, dimensions, fps, marge_m=2.0, pause_s=15.0):
    """Image où le ballon arrive dans le but, la dernière fois avant un engagement.

    Entre le but et l'engagement, on va chercher le ballon au fond des filets puis on le rapporte
    au centre : son dernier passage devant le but est celui du but marqué.

    Parameters
    ----------
    ballon_m : np.ndarray
        Position (T, 2) du ballon en mètres, NaN si absent.
    debut, fin : int
        Images entre lesquelles chercher.
    sens : int
        1 si l'équipe qui marque attaque vers les x croissants, -1 sinon.
    dimensions : tuple of float
    fps : float
    marge_m : float, optional
        Distance acceptée autour des poteaux et devant la ligne.
    pause_s : float, optional
        Le ballon est souvent perdu dans les filets : un trou plus court ne coupe pas le passage.

    Returns
    -------
    int or None
    """
    ligne = dimensions[0] if sens > 0 else 0.0
    ecarts = np.abs(ballon_m[debut:fin] - [ligne, dimensions[1] / 2])
    dedans = np.flatnonzero((ecarts[:, 0] <= marge_m) & (ecarts[:, 1] <= 7.32 / 2 + marge_m))
    if len(dedans) == 0:
        return None
    coupures = np.flatnonzero(np.diff(dedans) > pause_s * fps)
    return debut + int(dedans[coupures[-1] + 1 if len(coupures) else 0])


def buts(trouvees, equipes, positions, ballon_m, sens, dimensions, fps, reglages):
    """Buts, déduits des engagements : l'équipe qui engage vient de l'encaisser.

    Le but est daté par le dernier tir de l'équipe qui marque avant l'arrivée du ballon dans le but
    (voir `arrivee_au_but`), sinon par cette arrivée, sinon `habituel_s` avant l'engagement.

    Parameters
    ----------
    trouvees : list of dict
        Actions déjà trouvées.
    equipes, positions, ballon_m, sens, dimensions, fps, reglages
        Voir `actions`.

    Returns
    -------
    list of dict
        Actions `but`. `joueur` est None si aucun tir n'a été vu.
    """
    limites = reglages["engagement"]
    resultat = []
    for image, encaisse in engagements(positions, equipes, sens, dimensions, fps, limites):
        fin = image - limites["retour_s"] * fps
        if fin <= 0:  # début de mi-temps
            continue
        marque = 1 - encaisse
        debut = max(int(fin - limites["attente_s"] * fps), 0)
        arrivee = arrivee_au_but(ballon_m, debut, int(fin), sens[marque], dimensions, fps)
        avant, apres = (fin - 60 * fps, fin) if arrivee is None else (arrivee - 10 * fps, arrivee)
        tirs = [
            a
            for a in sorted(trouvees, key=lambda a: a["image"])
            if a["type"] == "tir" and a["equipe"] == marque and avant < a["image"] <= apres
        ]
        if tirs:
            quand, joueur, depart = tirs[-1]["image"], tirs[-1]["joueur"], tirs[-1]["depart"]
        elif arrivee is not None:
            quand, joueur, depart = arrivee, None, None
        else:
            quand = max(image - round(limites["habituel_s"] * fps), 0)
            joueur, depart = None, None
        but = {"type": "but", "image": int(quand), "image_fin": image, "equipe": marque}
        resultat.append(but | {"joueur": joueur, "depart": depart})
    return resultat


def tirs_deduits(
    liste, genres, trouvees, equipes, positions, sens, dimensions, fps, reglages, refuses=()
):
    """Tirs non vus, déduits de ce qui les suit : six mètres, corner ou ballon gardé par le gardien.

    Le ballon est rarement vu à la frappe. Mais sur 20 mi-temps annotées, un six mètres suit un tir
    73 % du temps quand la dernière action de l'attaque est à moins de 30 m du but, un corner 67 %,
    un ballon gardé 6 s par la défense dans sa surface 73 %. Au mieux, 141 des 229 tirs.

    Parameters
    ----------
    liste : list of tuple
        Voir `possessions`.
    genres : list of (str or None)
        Remise en jeu de chaque possession, voir `remises`.
    trouvees : list of dict
        Actions déjà trouvées. Une passe ratée qui était un tir en est retirée.
    equipes, positions, sens, dimensions, fps, reglages, refuses
        Voir `actions`.

    Returns
    -------
    list of dict
        Les actions, avec les tirs déduits (`deduit` vrai).
    """
    longueur, largeur = dimensions
    resultat = list(trouvees)
    for k, genre in enumerate(genres):
        debut, lache, joueur = liste[k]
        attaque = int(equipes[joueur]) if genre == "corner" else 1 - int(equipes[joueur])
        avant = [n for n in range(k) if liste[n][2] != joueur]
        if genre not in ("six_metres", "corner"):  # sinon, un tir arrêté par le gardien ?
            if genre or not avant or equipes[liste[avant[-1]][2]] != attaque:
                continue
            x, y = positions[lache, joueur]
            du_but = longueur - x if sens[attaque] > 0 else x
            garde = lache - liste[avant[-1]][1] >= reglages["tir_garde_s"] * fps
            if not (garde and du_but < 16.5 and abs(y - largeur / 2) < 20.16):
                continue
        siennes = [n for n in avant if equipes[liste[n][2]] == attaque]
        if not siennes:
            continue
        _, fin, tireur = liste[siennes[-1]]
        limite = fin - reglages["tir_deduit_s"] * fps
        but = np.array([longueur if sens[attaque] > 0 else 0.0, largeur / 2])
        depart = positions[fin, tireur]
        deja = any(a["type"] == "tir" and limite <= a["image"] <= debut for a in resultat)
        arret = liste[avant[-1]][1]
        if (
            deja
            or liste[siennes[-1]] in refuses
            or arret - fin > reglages["tir_deduit_s"] * fps
            or not np.linalg.norm(depart - but) < reglages["tir_deduit_m"]
        ):
            continue
        resultat = [a for a in resultat if not (a["type"] == "passe" and a["image"] == fin)]
        tir = {"type": "tir", "image": fin, "image_fin": fin, "depart": depart, "deduit": True}
        resultat.append(tir | {"joueur": tireur, "equipe": attaque})
    return resultat


def actions(
    liste,
    equipes,
    positions,
    ballon_m,
    vu,
    sens,
    dimensions,
    fps,
    reglages,
    touches=(),
    lances=None,
    tirs=(),
    refuses=(),
    arretes=(),
    note_sortie=None,
):
    """Passes, tirs, buts, conduites, récupérations et sorties, dans l'ordre du temps.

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
    touches : list of tuple, optional
        Possessions de `liste` où le joueur tient le ballon au-dessus de la tête.
    lances, tirs : set of tuple, optional
        Possessions de `liste` finies par un ballon lancé, par un tir, voir
        `reseau.touches_de_balle`. None : un lancer se déduit de la possession suivante.
    refuses : set of tuple, optional
        Possessions de `liste` qui ne finissent pas par un tir, même si le ballon part vers le but :
        sinon, la moitié des centres seraient des tirs.
    arretes : list of tuple, optional
        Voir `arrets.coups_arretes`.
    note_sortie : np.ndarray, optional
        Voir `revoir_sorties`.

    Returns
    -------
    list of dict
        `type` (passe, tir, but, conduite, recuperation, sortie), `image`, `image_fin`, `joueur`,
        `equipe`, `depart`, `arrivee` ; pour une passe `receveur` (None si le ballon sort),
        `reussie`, `longueur_m`, `centre`, `remise` et ceux de `valeur_passe`. `deduit` : tir non
        vu, voir `tirs_deduits`.
    """
    longueur, largeur = dimensions
    # Le ballon tenu par le lanceur est déjà sorti ; en l'air juste après, il paraît hors du terrain
    vol = round(reglages["remises"]["vol_s"] * fps)
    dehors = [
        t
        for t in sorties(ballon_m, vu, dimensions, fps)
        if not any(debut <= t <= fin + vol for debut, fin, _ in touches)
    ]
    genres, avant_remise = remises(
        liste, equipes, positions, sens, dimensions, fps, reglages, touches, arretes
    )
    # Sortie déduite de la remise en jeu, si le ballon n'a pas été vu dehors entre-temps
    lieux = {}
    for (debut, _, joueur), genre, image in zip(liste, genres, avant_remise, strict=True):
        if genre == "coup_franc":  # une faute : le ballon n'est pas sorti
            continue
        if image is not None and not any(image - 3 * fps <= t <= debut for t in dehors):
            sortie = min(debut, image + round(reglages["remises"]["sortie_s"] * fps))
            dehors.append(sortie)
            if genre != "six_metres":  # la touche et le corner se jouent là où le ballon est sorti
                lieux[sortie] = positions[debut, joueur]
    dehors = dater_sorties(dehors, liste, round(reglages["remises"]["sortie_max_s"] * fps))
    if note_sortie is not None:
        revues = revoir_sorties(dehors, note_sortie, liste, fps, reglages["reseau"])
        # Le lieu suit la sortie qu'il décrit
        for image in list(lieux):
            proche = min(revues, key=lambda t: abs(t - image), default=None)
            if proche is not None and abs(proche - image) <= 3 * fps:
                lieux[proche] = lieux[image]
        dehors = revues
    dehors = une_par_arret(dehors, liste)
    resultat, douteux = [], []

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
        lance = lances is not None and (debut, fin, joueur) in lances
        vitesse = vitesse_apres(ballon_m, vu, fin, fps)
        tir = vise_le_but(depart, vitesse, sens[equipe], dimensions, reglages)
        if genres[k] in ("corner", "touche"):  # on ne marque pas directement sur une touche
            tir = False
        if (lance or lances is None) and (tir or (debut, fin, joueur) in tirs):
            frappe = {"type": "tir", "image": fin, "image_fin": fin, "depart": depart, **commun}
            if (debut, fin, joueur) not in refuses:
                resultat.append(frappe)
                continue
            douteux.append(frappe)
        if k + 1 == len(liste):
            continue
        debut_suivant, _, receveur = liste[k + 1]
        arrivee = place(debut_suivant, receveur)
        sorties_ici = [t for t in dehors if fin <= t < debut_suivant]
        if sorties_ici:
            # Sorti loin du joueur : une passe ratée, 24 fois sur 28. Tout près : une conduite.
            if lance or (lances is None and genres[k + 1] == "touche" and receveur != joueur):
                distance = float(np.linalg.norm(arrivee - depart))
                if lance or distance >= reglages["remises"]["passe_dehors_m"]:
                    adversaires = positions[fin, equipes != equipe]
                    valeur = valeur_passe(depart, arrivee, adversaires, sens[equipe], dimensions)
                    resultat.append(
                        {
                            "type": "passe",
                            "image": fin,
                            "image_fin": sorties_ici[0],
                            "depart": depart,
                            "arrivee": arrivee,
                            "receveur": None,
                            "reussie": False,
                            "longueur_m": distance,
                            "centre": False,
                            "remise": genres[k],
                            **valeur,
                            **commun,
                        }
                    )
            continue
        trop_long = debut_suivant - fin > reglages["passe_max_s"] * fps
        if not lance and (trop_long or receveur == joueur):
            continue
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
        dispute = distance < reglages["passe_min_m"]  # ballon disputé, pas une passe
        if not lance and (dispute or lances is not None):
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
                "receveur": receveur if receveur != joueur else None,
                "reussie": bool(equipes[receveur] == equipe),
                "longueur_m": distance,
                "centre": bool(aile and surface),
                "remise": genres[k],
                **valeur_passe(
                    depart, arrivee, positions[fin, equipes != equipe], sens[equipe], dimensions
                ),
                **commun,
            }
        )
    if reglages.get("tir_deduit_s"):
        resultat = tirs_deduits(
            liste, genres, resultat, equipes, positions, sens, dimensions, fps, reglages, refuses
        )
    # Un but suit : la frappe refusée était bien un tir
    marques = buts(
        resultat + douteux, equipes, positions, ballon_m, sens, dimensions, fps, reglages
    )
    for image in une_par_arret(dehors, liste, [but["image"] for but in marques]):
        depart = lieux.get(image, ballon_m[image])
        resultat.append({"type": "sortie", "image": image, "image_fin": image, "depart": depart})
    # Un but est aussi un tir, même si la frappe n'a pas été vue
    frappes = {(a["image"], a["joueur"]) for a in resultat if a["type"] == "tir"}
    ajouts = {(b["image"], b["joueur"]): b for b in marques}
    ajouts = {cle: but for cle, but in ajouts.items() if cle not in frappes}
    resultat = [
        a for a in resultat if a["type"] != "passe" or (a["image"], a["joueur"]) not in ajouts
    ]
    resultat += [b | {"type": "tir", "deduit": b["depart"] is None} for b in ajouts.values()]
    resultat += marques
    resultat.sort(key=lambda action: action["image"])
    return resultat
