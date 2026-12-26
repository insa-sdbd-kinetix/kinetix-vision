"""Équipes et rôles : couleur du maillot de chaque détection, puis lissage le long des pistes.

1. `descripteurs_maillots` : pour chaque boîte, couleur du torse et du short (moyenne et
   médiane Lab, histogramme teinte x saturation), sans les pixels d'herbe.
2. `etiqueter_equipes` : k-means à 2 groupes sur ces descripteurs normalisés, avec une marge
   de confiance par détection. Les gardiens (`sans_les_extremes`) et tout groupe trop petit pour
   être une équipe ne comptent pas : un seul maillot fluo suffisait à former un groupe
   (journal du 25/12). Sur C1 et C2 (17/12), 94 et 97 % des détections ont la bonne équipe,
   contre 86 et 89 % avec la seule médiane Lab du torse.
3. Le suivi (`suivi.creer_tracker(..., penalite_equipe=...)`) se sert des étiquettes sûres
   pour ne pas relier deux joueurs d'équipes différentes.
4. `roles_et_equipes` : gardiens (la personne la plus proche de sa ligne de but), personnes
   hors des lignes (arbitres de touche, staff), puis équipe de chaque piste lissée par
   `lisser_equipe` ; une piste est coupée là où son équipe change (changement de joueur).
"""

import cv2
import numpy as np
from sklearn.cluster import KMeans

# Rôle rendu par `roles_et_equipes` pour les arbitres (les équipes sont 0 et 1)
ARBITRE = 2

# Bandes de la boîte (part de la hauteur) : torse et short ; part de la largeur gardée
TORSE = (0.12, 0.50)
SHORT = (0.50, 0.75)
LARGEUR = (0.2, 0.8)
# Teinte OpenCV (0-180) et saturation minimale des pixels d'herbe
HERBE_TEINTE = (30, 90)
HERBE_SATURATION = 50
N_TEINTES = 12


def descripteur_zone(hsv, lab):
    """Descripteur de couleur d'une zone : médiane et moyenne Lab, histogramme teinte x saturation.

    Parameters
    ----------
    hsv, lab : np.ndarray
        Pixels (k, 3) de la zone, en HSV et en Lab (OpenCV, 8 bits).

    Returns
    -------
    np.ndarray
        (30,) : médiane Lab (3), moyenne Lab (3), histogramme 12 teintes x 2 saturations (24).
    """
    if len(hsv) == 0:
        return np.zeros(6 + 2 * N_TEINTES, dtype=np.float32)
    herbe = (
        (hsv[:, 0] > HERBE_TEINTE[0])
        & (hsv[:, 0] < HERBE_TEINTE[1])
        & (hsv[:, 1] > HERBE_SATURATION)
    )
    garde = ~herbe if (~herbe).sum() >= 3 else np.ones(len(hsv), dtype=bool)
    pixels_lab = lab[garde].astype(np.float32)
    teintes = (hsv[garde, 0].astype(int) * N_TEINTES // 180).clip(0, N_TEINTES - 1)
    saturees = (hsv[garde, 1] > 80).astype(int)
    histogramme = np.bincount(teintes * 2 + saturees, minlength=2 * N_TEINTES)
    histogramme = histogramme.astype(np.float32) / max(garde.sum(), 1)
    return np.concatenate(
        [np.median(pixels_lab, axis=0), pixels_lab.mean(axis=0), histogramme]
    ).astype(np.float32)


def descripteurs_maillots(image, boites):
    """Décrit la couleur du torse et du short de chaque joueur.

    Parameters
    ----------
    image : np.ndarray
        Image BGR (h, w, 3).
    boites : np.ndarray
        Boîtes (n, 4) : x, y, largeur, hauteur, en pixels.

    Returns
    -------
    np.ndarray
        Descripteurs (n, 60) : torse puis short, voir `descripteur_zone`.
    """
    boites = np.asarray(boites, dtype=np.float32).reshape(-1, 4)
    if len(boites) == 0:
        return np.zeros((0, 12 + 4 * N_TEINTES), dtype=np.float32)
    hauteur, largeur = image.shape[:2]
    resultat = []
    for x, y, w, h in boites:
        x0 = max(int(x + LARGEUR[0] * w), 0)
        x1 = min(int(np.ceil(x + LARGEUR[1] * w)), largeur)
        # Couleurs converties sur la seule boîte : 6 fois plus rapide que l'image 4K entière
        haut = max(int(y + TORSE[0] * h), 0)
        bas = min(int(np.ceil(y + SHORT[1] * h)), hauteur)
        morceau = image[haut : max(bas, haut), x0 : max(x1, x0)]
        if morceau.size == 0:
            resultat.append(np.zeros(12 + 4 * N_TEINTES, dtype=np.float32))
            continue
        hsv = cv2.cvtColor(morceau, cv2.COLOR_BGR2HSV)
        lab = cv2.cvtColor(morceau, cv2.COLOR_BGR2LAB)
        parties = []
        for debut, fin in (TORSE, SHORT):
            y0 = max(int(y + debut * h), 0) - haut
            y1 = min(int(np.ceil(y + fin * h)), hauteur) - haut
            zone = (slice(max(y0, 0), max(y1, y0, 0)), slice(None))
            parties.append(descripteur_zone(hsv[zone].reshape(-1, 3), lab[zone].reshape(-1, 3)))
        resultat.append(np.concatenate(parties))
    return np.array(resultat, dtype=np.float32)


def sans_les_extremes(images, x, joueurs):
    """Joueurs (n,) sans le plus à gauche ni le plus à droite de chaque image, souvent les gardiens.

    Parameters
    ----------
    images : np.ndarray
        Image (n,) de chaque détection.
    x : np.ndarray
        Position (n,) dans la longueur du terrain.
    joueurs : np.ndarray
        Booléens (n,) : les détections à considérer. Rendus tels quels s'il en resterait moins
        de la moitié (3 joueurs par image ou moins).
    """
    garde = np.array(joueurs, dtype=bool)
    lignes = np.flatnonzero(garde)
    if len(lignes) == 0:
        return garde
    lignes = lignes[np.lexsort((x[lignes], images[lignes]))]
    change = np.diff(images[lignes]) != 0
    garde[lignes[np.r_[True, change] | np.r_[change, True]]] = False
    return garde if 2 * garde.sum() >= len(lignes) else np.array(joueurs, dtype=bool)


def etiqueter_equipes(descripteurs, ajuster=None, graine=0, part_min=0.25):
    """Range chaque détection dans l'une des 2 équipes, avec une confiance.

    Les descripteurs sont normalisés (moyenne 0, écart-type 1 par colonne), puis un k-means à
    2 groupes les sépare. Une équipe, c'est environ la moitié des joueurs : un groupe de moins de
    `part_min` est une tenue à part (gardien, arbitre), on l'écarte et on recommence.

    Parameters
    ----------
    descripteurs : np.ndarray
        Descripteurs (n, d) de `descripteurs_maillots`, sur tout l'extrait.
    ajuster : np.ndarray or None, optional
        Booléens (n,) : détections qui servent à placer les 2 groupes (les joueurs, sans les
        arbitres ni le staff). None = toutes.
    graine : int, optional
        Graine du k-means.

    Returns
    -------
    etiquettes : np.ndarray
        Équipe (n,) : 0 ou 1.
    marges : np.ndarray
        Confiance (n,) entre 0 et 1 : écart relatif des distances aux deux centres.
    ecarts : np.ndarray
        Distance (n,) au centre le plus proche, divisée par sa médiane sur les joueurs : vers 1
        pour un maillot d'équipe, plus pour une autre tenue (arbitre, chasuble, gardien).
    """
    n = len(descripteurs)
    if ajuster is None:
        ajuster = np.ones(n, dtype=bool)
    if ajuster.sum() < 2:
        return np.zeros(n, dtype=int), np.zeros(n, dtype=np.float32), np.ones(n, np.float32)
    bruts = np.asarray(descripteurs, dtype=np.float64)
    for _ in range(5):
        x = (bruts - bruts[ajuster].mean(axis=0)) / (bruts[ajuster].std(axis=0) + 1e-6)
        kmeans = KMeans(n_clusters=2, n_init=10, random_state=graine).fit(x[ajuster])
        distances = np.linalg.norm(x[:, None, :] - kmeans.cluster_centers_[None], axis=2)
        groupe = distances.argmin(axis=1)
        tailles = np.bincount(groupe[ajuster], minlength=2)
        reste = ajuster & (groupe == tailles.argmax())
        if tailles.min() >= part_min * tailles.sum() or reste.sum() < 2:
            break
        ajuster = reste
    marges = np.abs(distances[:, 0] - distances[:, 1]) / (distances.sum(axis=1) + 1e-9)
    proche = distances.min(axis=1)
    ecarts = proche / max(float(np.median(proche[ajuster])), 1e-9)
    return (
        distances.argmin(axis=1).astype(int),
        marges.astype(np.float32),
        ecarts.astype(np.float32),
    )


def joueurs_pris_pour_arbitres(
    images, autres, positions, descripteurs, dimensions, arbitres_max=5, ecart_max=1.7
):
    """Joueurs d'une équipe que le détecteur prend pour des arbitres (maillot noir, par exemple).

    Un match compte 1 à 3 arbitres dans le terrain. Si la classe « autre » y voit plus de
    `arbitres_max` personnes à la fois, elle a pris une équipe pour des arbitres : tous ceux qui
    portent l'un des deux maillots du terrain redeviennent des joueurs. On compte à plus de 5 m
    des lignes : plus près, on trouve aussi les remplaçants et le public du bord.

    Parameters
    ----------
    images : np.ndarray
        Image (n,) de chaque détection.
    autres : np.ndarray
        Booléens (n,) : détection de la classe « autre ».
    positions : np.ndarray
        Positions (n, 2) en mètres, origine au coin du terrain.
    descripteurs : np.ndarray
        Descripteurs (n, d) de `descripteurs_maillots`.
    dimensions : tuple of float
        (longueur, largeur) du terrain.
    arbitres_max : int, optional
        Nombre médian d'« autres » dans le terrain au-delà duquel la classe est fausse.
    ecart_max : float, optional
        Écart de couleur au-delà duquel ce n'est pas un maillot d'équipe, voir
        `etiqueter_equipes`.

    Returns
    -------
    np.ndarray
        Booléens (n,) : détections à compter comme joueurs. Tous faux si la classe est fiable.
    """
    images, autres = np.asarray(images), np.asarray(autres, dtype=bool)
    if not autres.any():
        return np.zeros(len(autres), dtype=bool)
    bord = np.minimum(positions, np.asarray(dimensions) - positions).min(axis=1)
    _, rang = np.unique(images, return_inverse=True)
    if np.median(np.bincount(rang, autres & (bord > 5.0))) <= arbitres_max:
        return np.zeros(len(autres), dtype=bool)
    _, _, ecarts = etiqueter_equipes(descripteurs, ajuster=bord > 5.0)
    return (bord > 1.0) & (ecarts <= ecart_max)


def lisser_equipe(etiquettes, poids, penalite):
    """Équipe la plus probable à chaque instant d'une piste (Viterbi à 2 états).

    Chaque détection coûte `poids` si l'équipe choisie n'est pas son étiquette ; changer
    d'équipe coûte `penalite`. Un changement n'est donc gardé que si assez de détections sûres
    le confirment : c'est le cas quand la piste passe d'un joueur à un joueur de l'autre équipe.

    Parameters
    ----------
    etiquettes : np.ndarray
        Équipe (n,) de chaque détection de la piste, dans l'ordre du temps.
    poids : np.ndarray
        Confiance (n,) de chaque étiquette.
    penalite : float
        Coût d'un changement d'équipe.

    Returns
    -------
    np.ndarray
        Équipe (n,) lissée.
    """
    n = len(etiquettes)
    if n == 0:
        return np.zeros(0, dtype=int)
    cout = np.array([poids[0] * (etiquettes[0] != 0), poids[0] * (etiquettes[0] != 1)], float)
    retour = np.zeros((n, 2), dtype=int)
    for t in range(1, n):
        nouveau = np.empty(2)
        for etat in (0, 1):
            rester, changer = cout[etat], cout[1 - etat] + penalite
            retour[t, etat] = etat if rester <= changer else 1 - etat
            nouveau[etat] = min(rester, changer) + poids[t] * (etiquettes[t] != etat)
        cout = nouveau
    etats = np.empty(n, dtype=int)
    etats[-1] = int(np.argmin(cout))
    for t in range(n - 1, 0, -1):
        etats[t - 1] = retour[t, etats[t]]
    return etats


def groupes_par_image(images):
    """Indices des détections de chaque image (liste de tableaux)."""
    ordre = np.argsort(images, kind="stable")
    return np.split(ordre, np.flatnonzero(np.diff(images[ordre])) + 1)


def gardiens(
    images,
    ids,
    positions,
    dimensions,
    autres=None,
    bande_m=22.0,
    part_min=0.5,
    longueur_min=25,
    recul_max_m=1.0,
    recul_autre_m=15.0,
):
    """Pistes de gardiens : le plus souvent la personne la plus proche de sa ligne de but.

    On ne regarde que la bande centrale du terrain (à moins de `bande_m` de l'axe), pour ne
    pas prendre un arbitre de touche ou un joueur au poteau de corner. Une piste qui reste
    derrière la ligne (ramasseur, photographe, arbitre de but) n'est pas un gardien.

    Parameters
    ----------
    images, ids : np.ndarray
        Image et piste (n,) de chaque détection.
    positions : np.ndarray
        Positions (n, 2) en mètres, origine au coin du terrain.
    dimensions : tuple of float
        (longueur, largeur) du terrain en mètres.
    autres : np.ndarray or None, optional
        Booléens (n,) : détection de la classe « autre » (arbitre, staff). Le détecteur confond
        parfois un gardien avec un arbitre : une piste « autre » n'est pas exclue, mais si elle
        reste sur la ligne de but (à moins de 2 m, comme un arbitre de but), elle compte comme
        plus loin de `recul_autre_m`.
    recul_max_m : float, optional
        Distance médiane acceptée derrière la ligne de but (erreur de calibration).

    Returns
    -------
    set of int
    """
    longueur, largeur = dimensions
    x, y = positions[:, 0], positions[:, 1]
    centrale = np.abs(y - largeur / 2) < bande_m
    recul = np.zeros(len(images))
    for piste in np.unique(ids):
        dans_piste = ids == piste
        x_piste = np.median(x[dans_piste])
        if x_piste < -recul_max_m or x_piste > longueur + recul_max_m:
            centrale[dans_piste] = False
        if autres is not None and min(x_piste, longueur - x_piste) < 2.0:
            recul[dans_piste] = recul_autre_m * autres[dans_piste].mean()
    profond = np.zeros(len(images), dtype=bool)
    # Calculé avant la boucle : refait à chaque image, il prenait 15 minutes sur une mi-temps
    a_gauche, a_droite = x + recul, x - recul
    for groupe in groupes_par_image(images):
        groupe = groupe[centrale[groupe]]
        if len(groupe):
            profond[groupe[np.argmin(a_gauche[groupe])]] = True
            profond[groupe[np.argmax(a_droite[groupe])]] = True
    resultat = set()
    for piste in np.unique(ids):
        dans_piste = ids == piste
        if dans_piste.sum() >= longueur_min and profond[dans_piste].mean() > part_min:
            resultat.add(int(piste))
    return resultat


def equipe_cote_gauche(images, positions, etiquettes, exclus, dimensions):
    """Équipe qui défend le but de gauche (x = 0).

    À chaque image, l'équipe dont la position moyenne est la plus à gauche (gardiens exclus) a une
    voix. Sur 1131 extraits de 30 s, 6 erreurs, contre 18 en ne regardant que la personne la plus
    reculée de chaque côté (journal du 26/12).

    Returns
    -------
    int
        0 ou 1.
    """
    longueur, largeur = dimensions
    x, y = positions[:, 0], positions[:, 1]
    dedans = (y > 0) & (y < largeur) & (x > 0) & (x < longueur) & ~exclus
    votes = np.zeros(2)
    for groupe in groupes_par_image(images):
        groupe = groupe[dedans[groupe]]
        premiere = etiquettes[groupe] == 0
        if min(premiere.sum(), (~premiere).sum()) < 2:
            continue
        votes[int(x[groupe][premiere].mean() > x[groupe][~premiere].mean())] += 1
    return int(np.argmax(votes))


def roles_et_equipes(
    images, ids, positions, etiquettes, marges, dimensions, reglages, autres=None, ecarts=None
):
    """Rôle et équipe de chaque détection suivie ; pistes coupées aux changements d'équipe.

    Parameters
    ----------
    images, ids : np.ndarray
        Image et piste (n,) de chaque détection suivie.
    positions : np.ndarray
        Positions (n, 2) en mètres, origine au coin du terrain.
    etiquettes, marges : np.ndarray
        Équipe (n,) et confiance (n,) de chaque détection, voir `etiqueter_equipes`.
    dimensions : tuple of float
        (longueur, largeur) du terrain.
    reglages : dict
        `penalite_changement` (coût d'un changement d'équipe dans `lisser_equipe`, en
        détections sûres), `part_hors_lignes` (au-delà, la piste est un arbitre de touche ou
        du staff), `marge_lignes_m`, `part_autre`.
    autres : np.ndarray or None, optional
        Booléens (n,) : détection de la classe « autre » du détecteur (arbitres, staff). Une
        piste dont plus de `part_autre` des détections sont « autre » est un arbitre, sauf si
        c'est un gardien (le détecteur les confond parfois, journal du 17/12).
    ecarts : np.ndarray or None, optional
        Écart de couleur (n,) aux équipes, voir `etiqueter_equipes`. Une piste dont l'écart
        médian dépasse `ecart_couleur_max` ne porte pas un maillot d'équipe : arbitre,
        remplaçant en chasuble, staff (sauf gardien).

    Returns
    -------
    nouveaux_ids : np.ndarray
        Piste (n,) après coupure, numérotée dans l'ordre d'apparition.
    roles : np.ndarray
        Rôle (n,) : 0, 1 ou ARBITRE.
    """
    longueur, largeur = dimensions
    images = np.asarray(images)
    ids = np.asarray(ids)
    n = len(ids)
    nouveaux_ids = np.zeros(n, dtype=int)
    roles = np.full(n, ARBITRE, dtype=int)
    if n == 0:
        return nouveaux_ids, roles
    poids = np.clip(marges / max(float(np.median(marges)), 1e-9), 0, 3)
    if autres is None:
        autres = np.zeros(n, dtype=bool)
    # Gardiens cherchés parmi toutes les pistes : le détecteur prend parfois un gardien pour
    # un « autre », et l'arbitre est rarement la personne la plus proche d'un but.
    pistes_gardiens = gardiens(images, ids, positions, dimensions, autres)
    est_gardien = np.isin(ids, list(pistes_gardiens))
    # Les arbitres et le staff ne votent pas pour le côté des équipes
    pistes_autres = [p for p in np.unique(ids) if autres[ids == p].mean() > 0.5]
    joueurs = ~np.isin(ids, pistes_autres)
    gauche = equipe_cote_gauche(images, positions, etiquettes, est_gardien | ~joueurs, dimensions)
    marge_m = reglages.get("marge_lignes_m", 0.3)
    x, y = positions[:, 0], positions[:, 1]
    dehors = (y < -marge_m) | (y > largeur + marge_m) | (x < -marge_m) | (x > longueur + marge_m)

    morceaux = []  # (première image, indices, rôle)
    for piste in np.unique(ids):
        indices = np.flatnonzero(ids == piste)
        indices = indices[np.argsort(images[indices], kind="stable")]
        if piste in pistes_gardiens:
            cote = gauche if np.median(x[indices]) < longueur / 2 else 1 - gauche
            morceaux.append((images[indices[0]], indices, cote))
            continue
        hors_lignes = dehors[indices].mean() > reglages.get("part_hors_lignes", 0.5)
        autre = autres is not None and autres[indices].mean() > reglages.get("part_autre", 0.5)
        ecart_max = reglages.get("ecart_couleur_max")
        couleur = ecarts is not None and ecart_max and np.median(ecarts[indices]) > ecart_max
        if hors_lignes or autre or couleur:
            morceaux.append((images[indices[0]], indices, ARBITRE))
            continue
        etats = lisser_equipe(
            etiquettes[indices], poids[indices], reglages.get("penalite_changement", 25.0)
        )
        debut = 0
        for k in range(1, len(indices) + 1):
            if k == len(indices) or etats[k] != etats[debut]:
                morceaux.append((images[indices[debut]], indices[debut:k], etats[debut]))
                debut = k

    morceaux.sort(key=lambda m: m[0])
    for numero, (_, indices, role) in enumerate(morceaux, start=1):
        nouveaux_ids[indices] = numero
        roles[indices] = role
    return nouveaux_ids, roles
