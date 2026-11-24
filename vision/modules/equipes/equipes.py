"""Séparation des équipes par la couleur du maillot, et repérage de l'arbitre.

Les équipes sont trouvées par un k-means à 2 groupes. L'arbitre, lui, n'est pas trouvé par le
k-means : il est trop peu représenté, et un k-means à 3 groupes coupe plutôt une équipe en deux
(essai du 19/11). On donne donc la couleur de sa tenue dans la config du match.
"""

import cv2
import numpy as np
from sklearn.cluster import KMeans

# Numéro de groupe rendu par `attribuer_roles` pour les arbitres (les équipes sont 0 et 1)
ARBITRE = 2

# Couleurs de tenue d'arbitre qu'on peut choisir dans la config (BGR, valeurs typiques)
COULEURS_ARBITRE = {
    "noir": (20, 20, 20),
    "gris": (128, 128, 128),
    "blanc": (235, 235, 235),
    "jaune": (0, 220, 230),
    "orange": (0, 140, 255),
    "rouge": (40, 40, 200),
    "rose": (180, 105, 255),
    "vert": (60, 170, 60),
    "bleu_clair": (230, 180, 90),
    "bleu": (160, 60, 20),
    "violet": (140, 40, 120),
}


def couleurs_maillots(image, boites):
    """Mesure la couleur du maillot de chaque joueur.

    On prend la médiane des pixels du torse, en Lab. Le torse est la bande de 15 % à 50 %
    de la hauteur de la boîte, au centre de la largeur : on évite la tête, le short et
    l'herbe autour du joueur.

    Parameters
    ----------
    image : np.ndarray
        Image BGR (h, w, 3).
    boites : np.ndarray
        Boîtes (n, 4) : x, y, largeur, hauteur, en pixels.

    Returns
    -------
    np.ndarray
        Couleurs (n, 3) en Lab. Une boîte hors de l'image donne (0, 0, 0).
    """
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    hauteur_image, largeur_image = lab.shape[:2]
    couleurs = np.zeros((len(boites), 3), dtype=np.float32)

    for k in range(len(boites)):
        x, y, w, h = boites[k]
        x0 = max(int(x + 0.25 * w), 0)
        x1 = min(int(np.ceil(x + 0.75 * w)), largeur_image)
        y0 = max(int(y + 0.15 * h), 0)
        y1 = min(int(np.ceil(y + 0.50 * h)), hauteur_image)
        if x1 > x0 and y1 > y0:
            torse = lab[y0:y1, x0:x1].reshape(-1, 3)
            couleurs[k] = np.median(torse, axis=0)
    return couleurs


def separer_equipes(couleurs, k=2, graine=0):
    """Range les couleurs en k groupes par k-means.

    Parameters
    ----------
    couleurs : np.ndarray
        Couleurs (n, 3).
    k : int, optional
        Nombre de groupes.
    graine : int, optional
        Graine du k-means, pour avoir toujours le même résultat.

    Returns
    -------
    np.ndarray
        Numéro de groupe (n,), de 0 à k - 1.
    """
    if len(couleurs) < k:
        return np.zeros(len(couleurs), dtype=int)
    kmeans = KMeans(n_clusters=k, n_init=10, random_state=graine)
    return kmeans.fit_predict(couleurs)


def vote_par_piste(ids, etiquettes):
    """Donne à chaque piste le groupe le plus fréquent parmi ses détections.

    Parameters
    ----------
    ids : np.ndarray
        Identifiant de piste de chaque détection (n,).
    etiquettes : np.ndarray
        Groupe de chaque détection (n,).

    Returns
    -------
    dict
        {id de piste: groupe}.
    """
    vote = {}
    for piste in np.unique(ids):
        groupes_de_la_piste = etiquettes[ids == piste]
        vote[int(piste)] = int(np.bincount(groupes_de_la_piste).argmax())
    return vote


def couleur_lab(nom):
    """Convertit une couleur de la palette `COULEURS_ARBITRE` en Lab.

    Parameters
    ----------
    nom : str
        Nom de la couleur, par exemple "noir".

    Returns
    -------
    np.ndarray
        Couleur (3,) en Lab, dans le même espace que `couleurs_maillots`.
    """
    bgr = np.array([[COULEURS_ARBITRE[nom]]], dtype=np.uint8)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    return lab[0, 0].astype(np.float32)


def attribuer_roles(ids, couleurs, etiquettes, couleur_arbitre=None):
    """Donne à chaque piste son équipe (0 ou 1) ou le rôle d'arbitre.

    Chaque piste prend d'abord le groupe majoritaire de ses détections. Si on connaît la
    couleur de l'arbitre, une piste dont la couleur médiane est plus proche de celle de
    l'arbitre que des deux équipes devient un arbitre.

    Parameters
    ----------
    ids : np.ndarray
        Identifiant de piste de chaque détection (n,).
    couleurs : np.ndarray
        Couleur Lab de chaque détection (n, 3).
    etiquettes : np.ndarray
        Groupe de chaque détection (n,), rendu par `separer_equipes` avec k=2.
    couleur_arbitre : np.ndarray or None, optional
        Couleur Lab (3,) de la tenue de l'arbitre, ou None s'il n'y a pas d'arbitre.

    Returns
    -------
    dict
        {id de piste: 0, 1 ou ARBITRE}.
    """
    roles = vote_par_piste(ids, etiquettes)
    if couleur_arbitre is None:
        return roles

    centre_equipe_0 = couleurs[etiquettes == 0].mean(axis=0)
    centre_equipe_1 = couleurs[etiquettes == 1].mean(axis=0)
    for piste in roles:
        couleur_piste = np.median(couleurs[ids == piste], axis=0)
        distance_0 = np.linalg.norm(couleur_piste - centre_equipe_0)
        distance_1 = np.linalg.norm(couleur_piste - centre_equipe_1)
        distance_arbitre = np.linalg.norm(couleur_piste - couleur_arbitre)
        if distance_arbitre < distance_0 and distance_arbitre < distance_1:
            roles[piste] = ARBITRE
    return roles


def vote_glissant(ids, images, etiquettes, demi_fenetre):
    """Donne à chaque détection le groupe majoritaire de sa piste autour de cette image.

    Le vote sur toute la piste se trompe quand une piste passe d'un joueur à un autre de
    l'autre équipe (fréquent dans les regroupements) : toute la piste prend alors une seule
    équipe. Ici, chaque détection ne vote qu'avec les détections de la même piste situées
    à moins de `demi_fenetre` images d'elle. En cas d'égalité, la détection garde son groupe.

    Parameters
    ----------
    ids : np.ndarray
        Identifiant de piste de chaque détection (n,).
    images : np.ndarray
        Numéro d'image de chaque détection (n,).
    etiquettes : np.ndarray
        Groupe de chaque détection (n,), rendu par `separer_equipes`.
    demi_fenetre : int
        Demi-largeur de la fenêtre, en images (12 = fenêtre d'environ 1 s à 25 im/s).

    Returns
    -------
    np.ndarray
        Groupe de chaque détection (n,) après le vote.
    """
    ids = np.asarray(ids)
    images = np.asarray(images)
    etiquettes = np.asarray(etiquettes)
    resultat = etiquettes.copy()

    for piste in np.unique(ids):
        indices = np.flatnonzero(ids == piste)
        images_piste = images[indices]
        groupes_piste = etiquettes[indices]
        for k in range(len(indices)):
            voisines = np.abs(images_piste - images_piste[k]) <= demi_fenetre
            comptes = np.bincount(groupes_piste[voisines])
            gagnants = np.flatnonzero(comptes == comptes.max())
            if len(gagnants) == 1:
                resultat[indices[k]] = gagnants[0]
    return resultat
