"""Détection des personnes et du ballon avec YOLO (COCO, ou détecteurs affinés par l'équipe).

On fait un seul passage du modèle par image. Les groupes de classes rendus sont « personnes »
(joueurs), « autres » (arbitres, staff : détecteur à 2 classes) et « ballons ».
"""

import numpy as np
import torch
from torchvision.ops import batched_nms

# Numéros des classes COCO qui nous intéressent
PERSONNE = 0
BALLON = 32

# Classes gardées par défaut : {nom du groupe: numéros de classe du modèle}. Un autre modèle
# (par exemple le détecteur de ballon soccana) passe ses propres numéros, voir `ids_par_nom`.
CLASSES_COCO = {"personnes": [PERSONNE], "ballons": [BALLON]}


def boites_vers_tableau(boites):
    """Convertit les boîtes Ultralytics en tableau numpy.

    Parameters
    ----------
    boites : ultralytics.engine.results.Boxes
        Boîtes rendues par `modele.predict`.

    Returns
    -------
    np.ndarray
        Tableau (n, 6) : x, y, largeur, hauteur, confiance, classe. Coin haut gauche, pixels.
    """
    # Sur GPU, Ultralytics rend les boîtes dans la mémoire de la carte : numpy ne lit que la
    # mémoire du CPU, donc on les y copie d'abord.
    if hasattr(boites, "cpu"):
        boites = boites.cpu()
    xyxy = np.asarray(boites.xyxy, dtype=np.float32).reshape(-1, 4)
    confiance = np.asarray(boites.conf, dtype=np.float32).reshape(-1)
    classe = np.asarray(boites.cls, dtype=np.float32).reshape(-1)

    tableau = np.zeros((len(xyxy), 6), dtype=np.float32)
    tableau[:, 0] = xyxy[:, 0]
    tableau[:, 1] = xyxy[:, 1]
    tableau[:, 2] = xyxy[:, 2] - xyxy[:, 0]
    tableau[:, 3] = xyxy[:, 3] - xyxy[:, 1]
    tableau[:, 4] = confiance
    tableau[:, 5] = classe
    return tableau


def ids_par_nom(noms, *mots):
    """Numéros des classes dont le nom contient l'un des mots (sans tenir compte de la casse).

    Parameters
    ----------
    noms : dict
        {numéro: nom} des classes du modèle (`modele.names` chez Ultralytics).
    *mots : str
        Par exemple "ball".

    Returns
    -------
    list of int
        Par exemple [1] pour le modèle soccana (0 Player, 1 Ball, 2 Referee).
    """
    ids = []
    for numero, nom in noms.items():
        for mot in mots:
            if mot.lower() in str(nom).lower():
                ids.append(int(numero))
                break
    return ids


def ids_ballon(noms):
    """Classes « ballon » d'un modèle ; un modèle à une seule classe est un détecteur de ballon.

    Ultralytics renomme en « item » la classe d'un modèle entraîné avec `single_cls`.

    Returns
    -------
    list of int
    """
    return ids_par_nom(noms, "ball") or ([int(next(iter(noms)))] if len(noms) == 1 else [])


def classes_du_modele(noms):
    """Groupes de classes d'un détecteur de personnes, d'après les noms de ses classes.

    COCO : `person` et `sports ball`. Détecteur de l'équipe (`entrainement/jeu_joueurs.py`) :
    `person` (joueurs et gardiens) et, s'il a été entraîné avec un professeur, `autre`
    (arbitres, arbitres de touche, staff).

    Parameters
    ----------
    noms : dict
        {numéro: nom} des classes du modèle.

    Returns
    -------
    dict
        {"personnes": [...], "autres": [...], "ballons": [...]}.
    """
    groupes = {"personnes": "person", "autres": "autre", "ballons": "sports ball"}
    return {
        groupe: [int(k) for k, nom in noms.items() if nom == cible]
        for groupe, cible in groupes.items()
    }


def iou_boites(a, b):
    """IoU de chaque boîte de `a` (n, 4) avec chaque boîte de `b` (m, 4), format x, y, w, h."""
    a = np.asarray(a, dtype=np.float32).reshape(-1, 4)
    b = np.asarray(b, dtype=np.float32).reshape(-1, 4)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 0] + a[:, None, 2], b[None, :, 0] + b[None, :, 2])
    y2 = np.minimum(a[:, None, 1] + a[:, None, 3], b[None, :, 1] + b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    union = (a[:, 2] * a[:, 3])[:, None] + (b[:, 2] * b[:, 3])[None, :] - inter
    return inter / np.maximum(union, 1e-9)


def fusionner_classes(personnes, autres, iou_max=0.6):
    """Réunit joueurs et autres personnes, sans doublon entre les deux classes.

    YOLO fait la suppression des doublons classe par classe : une même personne peut sortir à
    la fois en joueur et en « autre ». On garde alors la boîte la plus confiante.

    Parameters
    ----------
    personnes, autres : np.ndarray
        Détections (n, 5) et (m, 5) : x, y, largeur, hauteur, confiance.
    iou_max : float, optional
        Au-delà, deux boîtes de classes différentes sont la même personne.

    Returns
    -------
    boites : np.ndarray
        Détections (k, 5) gardées.
    est_autre : np.ndarray
        Booléens (k,) : la boîte gardée vient de la classe « autre ».
    """
    personnes = np.asarray(personnes, dtype=np.float32).reshape(-1, 5)
    autres = np.asarray(autres, dtype=np.float32).reshape(-1, 5)
    garde_p = np.ones(len(personnes), dtype=bool)
    garde_a = np.ones(len(autres), dtype=bool)
    if len(personnes) and len(autres):
        iou = iou_boites(personnes[:, :4], autres[:, :4])
        for i, j in zip(*np.nonzero(iou > iou_max), strict=True):
            if personnes[i, 4] >= autres[j, 4]:
                garde_a[j] = False
            else:
                garde_p[i] = False
    boites = np.concatenate([personnes[garde_p], autres[garde_a]])
    est_autre = np.r_[np.zeros(garde_p.sum(), bool), np.ones(garde_a.sum(), bool)]
    return boites, est_autre


def liste_classes(classes):
    """Tous les numéros de classe à demander au modèle.

    Parameters
    ----------
    classes : dict
        {nom du groupe: numéros de classe}, voir `CLASSES_COCO`.

    Returns
    -------
    list of int
    """
    numeros = []
    for ids in classes.values():
        numeros.extend(ids)
    return sorted(set(numeros))


def separer_classes(tableau, classes=None):
    """Sépare les personnes et les ballons.

    Parameters
    ----------
    tableau : np.ndarray
        Tableau (n, 6) rendu par `boites_vers_tableau`.
    classes : dict or None, optional
        {nom du groupe: numéros de classe}. None = `CLASSES_COCO`.

    Returns
    -------
    dict
        {"personnes": (n, 5), "ballons": (m, 5)}, colonnes x, y, largeur, hauteur, confiance.
        Un groupe sans numéro de classe est vide.
    """
    if classes is None:
        classes = CLASSES_COCO
    groupes = {"personnes": [], "ballons": []}
    groupes.update(classes)
    resultat = {}
    for nom, ids in groupes.items():
        garde = np.isin(tableau[:, 5], ids)
        resultat[nom] = tableau[garde, :5]
    return resultat


def detecter(modele, image, imgsz, conf, classes=None):
    """Détecte les personnes et les ballons sur l'image entière.

    Parameters
    ----------
    modele : ultralytics.YOLO
        Modèle déjà chargé.
    image : np.ndarray
        Image BGR (h, w, 3).
    imgsz : int
        Taille à laquelle YOLO redimensionne l'image (côté le plus long, en pixels).
    conf : float
        Seuil de confiance minimal.
    classes : dict or None, optional
        {nom du groupe: numéros de classe}. None = `CLASSES_COCO`.

    Returns
    -------
    dict
        {"personnes": (n, 5), "ballons": (m, 5)}, voir `separer_classes`.
    """
    if classes is None:
        classes = CLASSES_COCO
    resultats = modele.predict(
        image, imgsz=imgsz, conf=conf, classes=liste_classes(classes), verbose=False
    )
    tableau = boites_vers_tableau(resultats[0].boxes)
    return separer_classes(tableau, classes)


def positions_tuiles(longueur_image, taille, pas):
    """Positions de départ des tuiles le long d'un côté de l'image.

    Parameters
    ----------
    longueur_image : int
        Largeur ou hauteur de l'image, en pixels.
    taille : int
        Côté d'une tuile, en pixels.
    pas : int
        Décalage entre deux tuiles, en pixels.

    Returns
    -------
    list of int
        Positions de départ. La dernière tuile touche le bord de l'image.
    """
    positions = list(range(0, max(longueur_image - taille, 0) + 1, pas))
    if positions[-1] + taille < longueur_image:
        positions.append(longueur_image - taille)
    return positions


def tuiles_sur_carte(image, coins, taille, imgsz):
    """Lot de tuiles agrandies, préparé d'un coup sur la carte graphique.

    Donner les tuiles une par une à Ultralytics fait agrandir et envoyer chacune par le
    processeur. Ici l'image est envoyée une fois, découpée et agrandie sur la carte.

    Parameters
    ----------
    image : torch.Tensor
        Image BGR (h, w, 3) en uint8, déjà sur la carte.
    coins : list of tuple
        Coin haut gauche (x, y) de chaque tuile, entière dans l'image.
    taille, imgsz : int
        Côté de la tuile dans l'image, puis à l'entrée du modèle.

    Returns
    -------
    torch.Tensor
        Lot RGB (n, 3, imgsz, imgsz) entre 0 et 1.
    """
    lot = torch.stack([image[y : y + taille, x : x + taille] for x, y in coins])
    lot = lot.permute(0, 3, 1, 2).flip(1).float() / 255
    if imgsz == taille:
        return lot
    return torch.nn.functional.interpolate(lot, (imgsz, imgsz), mode="bilinear").clamp_(0, 1)


def detecter_tuiles(
    modele,
    image,
    taille,
    recouvrement,
    conf,
    iou_nms=0.5,
    classes=None,
    imgsz=None,
    lot=16,
    masque=None,
    precision=None,
):
    """Détecte sur des tuiles carrées à la résolution d'origine (principe de SAHI).

    Les tuiles se recouvrent un peu. Un joueur coupé entre deux tuiles est donc détecté deux
    fois : on supprime les doublons par NMS, classe par classe.

    Parameters
    ----------
    modele : ultralytics.YOLO
        Modèle déjà chargé.
    image : np.ndarray
        Image BGR (h, w, 3).
    taille : int
        Côté d'une tuile, en pixels.
    recouvrement : float
        Part de la tuile partagée avec la suivante (0,2 = 20 %).
    conf : float
        Seuil de confiance minimal.
    iou_nms : float, optional
        Recouvrement au-delà duquel deux boîtes sont des doublons.
    classes : dict or None, optional
        {nom du groupe: numéros de classe}. None = `CLASSES_COCO`.
    imgsz : int or None, optional
        Taille de la tuile passée au modèle. None = `taille`. Plus grande que `taille`, la
        tuile est agrandie : un petit objet (le ballon) paraît plus gros au modèle. Les boîtes
        rendues restent en pixels de l'image d'origine.
    lot : int, optional
        Nombre de tuiles passées au modèle en un seul appel.
    masque : np.ndarray or None, optional
        Booléens (h, w) : zone utile de l'image. Une tuile sans aucun pixel utile n'est pas
        passée au modèle (ciel, tribunes). None = toutes les tuiles.
    precision : int or None, optional
        16 = calcul en demi-précision sur GPU (`quantize` d'Ultralytics, ignoré sur CPU).
        None = précision par défaut du modèle.

    Returns
    -------
    dict
        {"personnes": (n, 5), "ballons": (m, 5)}, voir `separer_classes`.
    """
    if classes is None:
        classes = CLASSES_COCO
    imgsz = imgsz or taille
    hauteur, largeur = image.shape[:2]
    pas = max(int(taille * (1 - recouvrement)), 1)

    coins = [
        (x0, y0)
        for y0 in positions_tuiles(hauteur, taille, pas)
        for x0 in positions_tuiles(largeur, taille, pas)
    ]
    if masque is not None:
        coins = [(x0, y0) for x0, y0 in coins if masque[y0 : y0 + taille, x0 : x0 + taille].any()]
    morceaux = [np.zeros((0, 6), np.float32)]
    appareil = getattr(modele, "device", None)
    sur_carte = getattr(appareil, "type", None) == "cuda"
    if sur_carte and min(hauteur, largeur) >= taille and imgsz % 32 == 0:
        image = torch.from_numpy(np.ascontiguousarray(image)).to(appareil)
    # Les tuiles passent par lots : un appel au modèle pour plusieurs tuiles (bien plus rapide
    # sur GPU quand les tuiles sont petites et nombreuses).
    for debut in range(0, len(coins), lot):
        paquet = coins[debut : debut + lot]
        if isinstance(image, torch.Tensor):
            tuiles, echelle = tuiles_sur_carte(image, paquet, taille, imgsz), taille / imgsz
        else:
            tuiles, echelle = [image[y : y + taille, x : x + taille] for x, y in paquet], 1.0
        options = {} if precision is None else {"quantize": precision}
        resultats = modele.predict(
            tuiles, imgsz=imgsz, conf=conf, classes=liste_classes(classes), verbose=False, **options
        )
        for (x0, y0), resultat in zip(paquet, resultats, strict=True):
            tableau = boites_vers_tableau(resultat.boxes)
            # Coordonnées de la tuile -> coordonnées de l'image entière
            tableau[:, :4] *= echelle
            tableau[:, 0] += x0
            tableau[:, 1] += y0
            morceaux.append(tableau)

    tout = np.concatenate(morceaux)
    if len(tout) > 0:
        xyxy = tout[:, :4].copy()
        xyxy[:, 2] = tout[:, 0] + tout[:, 2]
        xyxy[:, 3] = tout[:, 1] + tout[:, 3]
        garde = batched_nms(
            torch.from_numpy(xyxy),
            torch.from_numpy(tout[:, 4]),
            torch.from_numpy(tout[:, 5]),
            iou_nms,
        )
        tout = tout[garde.numpy()]
    return separer_classes(tout, classes)
