"""Détection des personnes et du ballon avec un YOLO pré-entraîné sur COCO.

On fait un seul passage du modèle par image : il rend à la fois les personnes et les ballons.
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


def detecter_tuiles(modele, image, taille, recouvrement, conf, iou_nms=0.5, classes=None):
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

    Returns
    -------
    dict
        {"personnes": (n, 5), "ballons": (m, 5)}, voir `separer_classes`.
    """
    if classes is None:
        classes = CLASSES_COCO
    hauteur, largeur = image.shape[:2]
    pas = max(int(taille * (1 - recouvrement)), 1)

    morceaux = []
    for y0 in positions_tuiles(hauteur, taille, pas):
        for x0 in positions_tuiles(largeur, taille, pas):
            tuile = image[y0 : y0 + taille, x0 : x0 + taille]
            resultats = modele.predict(
                tuile, imgsz=taille, conf=conf, classes=liste_classes(classes), verbose=False
            )
            tableau = boites_vers_tableau(resultats[0].boxes)
            # Coordonnées de la tuile -> coordonnées de l'image entière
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
