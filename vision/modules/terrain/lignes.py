"""Calibration automatique d'une caméra fixe à partir des lignes blanches du terrain.

1. Image du terrain vide : médiane de quelques images de la vidéo (la caméra ne bouge pas).
2. Lignes : pixels plus blancs que le gazon, allongés, avec leur orientation.
3. Recherche : beaucoup de caméras au hasard, on garde celles dont le terrain dessiné tombe sur
   les lignes trouvées, avec la bonne orientation, puis on les affine.
4. Calage final sur l'image elle-même : au fond du terrain la touche ne fait qu'un pixel, pâle, et
   l'étape 2 lui préfère ce qui est peint derrière elle.
"""

import os
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from scipy.ndimage import map_coordinates, uniform_filter1d
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from vision.modules.terrain.camera import (
    projeter_rayon,
    rayon_image,
    taille_personnes,
    terrain_vers_image,
)

N_ORIENTATIONS = 8
LARGEUR_RECHERCHE = 1000  # px, taille de travail de la recherche
LARGEUR_FINE = 3000  # px, taille de travail du calage final
# Bornes des paramètres de `camera` : focale, centre vertical, rotation, position, étirement,
# distorsion. Caméra derrière la touche (y > 66 m), entre 3 et 45 m de haut.
BAS = np.array([np.log(0.05), -0.6, -4, -4, -4, 20, 66, -45, -0.06, -0.3, -0.15])
HAUT = np.array([np.log(2.5), 0.6, 4, 4, 4, 85, 130, -3, 0.06, 0.3, 0.15])
# Seuil, étendue et bruit minimal pour compter une ligne : lignes nettes, puis lignes pâles aussi
SENSIBILITES = ((3.0, 5.0, 1.0), (2.5, 4.0, 0.3))
N_DEPARTS = 12  # caméras affinées pour chaque projection
ELEVATION_MIN = 0.1  # rad, angle sous lequel la caméra voit le centre du terrain (6 degrés)
A_PRIORI = np.array([0, 2.0, 0, 0, 0, 0, 0, 0, 15.0, 8.0, 8.0])
# Calage final : la courbure en plus, et les formes (distorsion, courbure) essayées
BAS_FIN, HAUT_FIN = np.append(BAS, -0.15), np.append(HAUT, 0.15)
A_PRIORI_FIN = np.append(A_PRIORI, 5.0)
FORMES = ((0.04, -0.06), (0.0, 0.0), (-0.04, 0.06))
# Dispersion de départ de la recherche locale, dans le même ordre
DISPERSION = np.array([0.1, 0.03, 0.05, 0.05, 0.05, 3.0, 4.0, 2.0, 0.01, 0.03, 0.02])


def mediane_images(images):
    """Médiane de plusieurs images (h, w, 3) : les joueurs disparaissent."""
    images = np.stack(images)
    bandes = [
        np.median(images[:, debut : debut + 100], axis=0)
        for debut in range(0, images.shape[1], 100)  # par bandes, pour la mémoire
    ]
    return np.concatenate(bandes).astype(np.uint8)


def fond_video(chemin, n_images=31):
    """Image du terrain vide : médiane de `n_images` images réparties dans la vidéo."""
    video = cv2.VideoCapture(str(chemin))
    total = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    images = []
    for numero in np.linspace(0, max(total - 2, 0), n_images).astype(int):
        video.set(cv2.CAP_PROP_POS_FRAMES, int(numero))
        lue, image = video.read()
        if lue:
            images.append(image)
    video.release()
    if not images:
        raise ValueError(f"aucune image lisible dans {chemin}")
    return mediane_images(images)


def masque_gazon(image):
    """Plus grande zone de la teinte dominante du bas de l'image : booléens (h, w)."""
    hauteur, largeur = image.shape[:2]
    echelle = LARGEUR_RECHERCHE / largeur
    petite = cv2.resize(image, None, fx=echelle, fy=echelle, interpolation=cv2.INTER_AREA)
    petite = cv2.GaussianBlur(petite, (0, 0), 1.2).astype(np.float32)
    somme = petite.sum(axis=2) + 1
    vert, rouge = petite[..., 1] / somme, petite[..., 2] / somme
    h, w = vert.shape
    zone = np.zeros((h, w), dtype=bool)
    zone[int(0.4 * h) : int(0.95 * h), int(0.2 * w) : int(0.8 * w)] = True
    zone &= (somme > 40) & (vert > 0.34)
    if zone.sum() < 100:
        raise ValueError("pas de gazon trouvé dans l'image")
    histo, bords_v, bords_r = np.histogram2d(
        vert[zone], rouge[zone], bins=60, range=[[0.3, 0.8], [0.0, 0.5]]
    )
    i, j = np.unravel_index(cv2.GaussianBlur(histo, (0, 0), 1.0).argmax(), histo.shape)
    v, r = bords_v[i : i + 2].mean(), bords_r[j : j + 2].mean()
    for _ in range(4):
        proche = zone & (np.abs(vert - v) < 0.04) & (np.abs(rouge - r) < 0.04)
        v, r = np.median(vert[proche]), np.median(rouge[proche])
    # Gazon à l'ombre : plus bleu, moins rouge, mais le vert domine encore
    masque = (vert > v - 0.05) & (rouge < r + 0.045) & (rouge > r - 0.12)
    masque &= somme > 0.25 * np.median(somme[zone])
    masque = cv2.morphologyEx(masque.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    masque = cv2.morphologyEx(masque, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    _, zones, tailles, _ = cv2.connectedComponentsWithStats(masque)
    masque = zones == 1 + np.argmax(tailles[1:, 4])
    # Un terrain vu en entier est convexe dans l'image, même en panoramique : l'enveloppe
    # rend les coins à l'ombre et les joueurs, d'une autre teinte.
    contours, _ = cv2.findContours(
        masque.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )
    plein = np.zeros((h, w), np.uint8)
    cv2.fillConvexPoly(plein, cv2.convexHull(np.concatenate(contours)), 1)
    plein = cv2.resize(plein, (largeur, hauteur), interpolation=cv2.INTER_NEAREST)
    return plein.astype(bool)


def _crete(force, angle, largeur):
    """Vrai là où la force est maximale en travers de la ligne (milieu du trait)."""
    y, x = np.mgrid[: force.shape[0], : force.shape[1]].astype(np.float32)
    dx, dy = -np.sin(angle), np.cos(angle)
    crete = force > 0
    for ecart in np.array([1.0, 2.0, 4.0]) * max(1.0, largeur / 3000):
        for signe in (-1, 1):
            pas = np.float32(signe * ecart)
            voisin = cv2.remap(force, x + pas * dx, y + pas * dy, cv2.INTER_LINEAR)
            crete &= force >= 0.97 * voisin
    return crete


def detecter_lignes(image, sensibilite=SENSIBILITES[0]):
    """Lignes blanches du terrain.

    Parameters
    ----------
    image : np.ndarray
        Terrain vide (h, w, 3) en BGR.
    sensibilite : tuple of float, optional
        Un des réglages de `SENSIBILITES`.

    Returns
    -------
    force : np.ndarray
        (h, w) entre 0 et 1.
    angle : np.ndarray
        (h, w), direction de la ligne en radians, entre 0 et pi (axe vertical vers le bas).
    """
    seuil, etendue, bruit_min = sensibilite
    largeur = image.shape[1]
    gazon = masque_gazon(image)
    couleurs = image.astype(np.float32)
    # Blancheur : bleu et rouge en plus de ceux du gazon voisin, à la même quantité de vert.
    # Ombre, soleil et bandes de tonte changent peu ce rapport d'un pixel à l'autre.
    petite = cv2.resize(image, None, fx=0.125, fy=0.125, interpolation=cv2.INTER_AREA)
    voisin = cv2.medianBlur(petite, max(5, largeur // 320) | 1).astype(np.float32) + 1
    voisin = cv2.resize(voisin, (largeur, image.shape[0]), interpolation=cv2.INTER_LINEAR)
    vert = couleurs[..., 1] / voisin[..., 1]
    blanc = np.minimum(
        couleurs[..., 0] - voisin[..., 0] * vert, couleurs[..., 2] - voisin[..., 2] * vert
    ).clip(0)
    k = max(9, largeur // 230) | 1
    disque = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    fin = blanc - cv2.morphologyEx(cv2.GaussianBlur(blanc, (3, 3), 0), cv2.MORPH_OPEN, disque)
    clarte = couleurs.mean(axis=2)
    fin = fin.clip(0) * (clarte > cv2.blur(clarte, (k, k)))

    longueur = max(15, largeur // 130) | 1
    force = np.zeros_like(fin)
    angle = np.zeros_like(fin)
    centre = longueur // 2
    for degres in np.arange(0, 180, 7.5):
        a = np.radians(degres)
        dx, dy = centre * np.cos(a), centre * np.sin(a)
        noyau = np.zeros((longueur, longueur), np.float32)
        debut = (int(round(centre - dx)), int(round(centre - dy)))
        fin_trait = (int(round(centre + dx)), int(round(centre + dy)))
        cv2.line(noyau, debut, fin_trait, 1, 1)
        reponse = cv2.filter2D(fin, -1, noyau / noyau.sum())
        angle[reponse > force] = a
        force = np.maximum(force, reponse)

    # Bruit du gazon autour : médiane locale, que les lignes, rares, ne changent pas. Une ligne
    # lointaine et pâle compte alors autant qu'une ligne proche.
    petite = cv2.resize(force, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    haut = max(np.percentile(petite[petite > 0], 99.5), 1e-3) if (petite > 0).any() else 1.0
    octets = (petite / haut * 255).clip(0, 255).astype(np.uint8)
    bruit = cv2.medianBlur(octets, 31).astype(np.float32) * haut / 255
    bruit = cv2.resize(bruit, (largeur, image.shape[0])) + bruit_min
    force = ((force / bruit - seuil) / etendue).clip(0, 1) * _crete(force, angle, largeur)
    k = largeur // 150 | 1
    autour = cv2.dilate(gazon.astype(np.uint8), np.ones((k, k), np.uint8))
    force = force * autour
    return force.astype(np.float32), angle


def modele_lignes(dimensions=(105.0, 68.0), pas=1.0):
    """Points des lignes réglementaires d'un terrain de foot et leur direction, en mètres."""
    longueur, largeur = dimensions
    milieu = largeur / 2
    segments = [
        ((0, 0), (longueur, 0)),
        ((0, largeur), (longueur, largeur)),
        ((0, 0), (0, largeur)),
        ((longueur, 0), (longueur, largeur)),
        ((longueur / 2, 0), (longueur / 2, largeur)),
    ]
    for ligne_but, sens in ((0, 1), (longueur, -1)):
        for profondeur, demi in ((16.5, 20.16), (5.5, 9.16)):
            x = ligne_but + sens * profondeur
            segments.append(((ligne_but, milieu - demi), (x, milieu - demi)))
            segments.append(((ligne_but, milieu + demi), (x, milieu + demi)))
            segments.append(((x, milieu - demi), (x, milieu + demi)))
    points, directions = [], []
    for debut, fin in segments:
        debut, fin = np.array(debut, dtype=float), np.array(fin, dtype=float)
        norme = np.linalg.norm(fin - debut)
        t = np.linspace(0, 1, int(norme / pas) + 1)[:, None]
        points.append(debut + (fin - debut) * t)
        directions.append(np.tile((fin - debut) / norme, (len(t), 1)))
    ouverture = np.arccos(5.5 / 9.15)  # arc visible hors de la surface
    arcs = [
        (longueur / 2, 0, 2 * np.pi),
        (11, -ouverture, ouverture),
        (longueur - 11, np.pi - ouverture, np.pi + ouverture),
    ]
    for x, debut, fin in arcs:
        t = np.linspace(debut, fin, int(9.15 * (fin - debut) / pas) + 1)
        points.append(np.column_stack([x + 9.15 * np.cos(t), milieu + 9.15 * np.sin(t)]))
        directions.append(np.column_stack([-np.sin(t), np.cos(t)]))
    return np.concatenate(points), np.concatenate(directions)


def _champs(force, angle, flous, largeur_champ=LARGEUR_RECHERCHE):
    """Cartes floutées des lignes par orientation, pour chaque flou, à `largeur_champ` pixels."""
    largeur = force.shape[1]
    echelle = largeur_champ / largeur
    case = np.round(angle / np.pi * N_ORIENTATIONS).astype(int) % N_ORIENTATIONS
    couches = []
    for orientation in range(N_ORIENTATIONS):
        couche = force * (case == orientation)
        couche = cv2.resize(couche, None, fx=echelle, fy=echelle, interpolation=cv2.INTER_AREA)
        couches.append(np.minimum(couche * 3, 1))
    couches = np.stack(couches)
    voisines = np.maximum(np.roll(couches, 1, axis=0), np.roll(couches, -1, axis=0))
    couches = np.maximum(couches, 0.7 * voisines)
    total = couches.max(axis=0)
    champs = []
    for flou in flous:
        carte = np.stack([cv2.GaussianBlur(c, (0, 0), flou) for c in couches])
        seuil = np.median(carte.max(axis=0)[total > 0.5])
        carte = np.minimum(carte / seuil, 1)
        champs.append(np.concatenate([carte, carte[:1]]))  # la dernière case touche la première
    return champs, total


def _lire(champ, pixels, angles):
    """Valeur du champ aux pixels, pour des lignes de direction `angles`."""
    case = (angles % np.pi) / np.pi * N_ORIENTATIONS
    return map_coordinates(champ, [case, pixels[:, 1], pixels[:, 0]], order=1, mode="constant")


def _dessiner(points, directions, parametres, taille, projection):
    """Pixels du modèle, angle de la ligne et longueur (px) d'un mètre de ligne en chaque point."""
    camera = {"parametres": parametres, "taille": taille, "projection": projection}
    pixels = terrain_vers_image(points, camera)
    pas = terrain_vers_image(points + 0.1 * directions, camera) - pixels
    longueurs = np.linalg.norm(pas, axis=1) * 10
    angles = np.arctan2(pas[:, 1], pas[:, 0])
    perdus = ~np.isfinite(pixels).all(axis=1) | ~np.isfinite(longueurs)
    pixels[perdus], angles[perdus], longueurs[perdus] = -1e6, 0, 0
    return pixels, angles, longueurs


def _tirer_cameras(alea, n, points, boite, taille, projection):
    """Caméras au hasard derrière la touche, cadrées pour que le terrain remplisse `boite`.

    Returns
    -------
    parametres : np.ndarray
        (m, 11), voir `camera`.
    pixels : np.ndarray
        (m, n_points, 2).
    """
    largeur, hauteur = taille
    (gauche, droite_), (haut, bas) = boite
    marges = alea.uniform(-0.03, 0.18, (n, 2)) * (droite_ - gauche)
    gauche, droite_ = gauche - marges[:, 0], droite_ + marges[:, 1]
    recul = np.exp(alea.uniform(np.log(2), np.log(45), n))
    altitude = np.exp(alea.uniform(np.log(4), np.log(30), n))
    position = np.column_stack([alea.uniform(35, 70, n), 68 + recul, -altitude])
    # De la vue plongeante vers le terrain au regard horizontal
    vise = np.column_stack(
        [alea.uniform(35, 70, n), alea.uniform(5, 60, n), -altitude * alea.uniform(0, 1, n)]
    )
    avant = vise - position
    avant /= np.linalg.norm(avant, axis=1, keepdims=True)
    droite = np.cross([0.0, 0.0, 1.0], avant)
    droite /= np.linalg.norm(droite, axis=1, keepdims=True)
    rotation = np.stack([droite, np.cross(avant, droite), avant], axis=1)
    roulis = np.zeros((n, 3))
    roulis[:, 2] = alea.normal(0, 0.03, n)
    roulis = Rotation.from_rotvec(roulis).as_matrix()
    rotation = roulis @ rotation

    monde = np.column_stack([points, np.zeros(len(points))])
    rayons = np.einsum("nij,npj->npi", rotation, monde[None] - position[:, None])
    normalises = projeter_rayon(rayons.reshape(-1, 3), projection).reshape(n, -1, 2)
    etendue = np.ptp(normalises, axis=1)
    focale = (droite_ - gauche) / etendue[:, 0]
    pixels = normalises * focale[:, None, None]
    # Le terrain est cadré à l'horizontale par un décalage du centre, petit le plus souvent
    milieu = (pixels[..., 0].min(axis=1) + pixels[..., 0].max(axis=1)) / 2
    decalage = ((gauche + droite_) / 2 - largeur / 2 - milieu).clip(-0.12 * largeur, 0.12 * largeur)
    decalage *= alea.random(n) < 0.5
    pixels[..., 0] += (largeur / 2 + decalage)[:, None]
    # Une des deux touches tombe sur une hauteur où il y a des lignes
    vise_haut = alea.random(n) < 0.5
    ancre = np.where(vise_haut, pixels[..., 1].min(axis=1), pixels[..., 1].max(axis=1))
    dispersion = 0.15 * (bas - haut)
    cible = np.where(vise_haut, haut, bas) + alea.normal(0, dispersion, n)
    centre = cible - ancre
    pixels[..., 1] += centre[:, None]

    hauteur_terrain = np.ptp(pixels[..., 1], axis=1)
    garde = np.abs(centre - hauteur / 2) < 0.55 * hauteur
    garde &= (hauteur_terrain < 2.0 * (bas - haut)) & (hauteur_terrain > 0.6 * (bas - haut))
    milieu = (pixels[..., 0].min(axis=1) + pixels[..., 0].max(axis=1)) / 2
    garde &= np.abs(milieu - (gauche + droite_) / 2) < 0.1 * largeur
    if projection == "perspective":
        garde &= rayons[..., 2].min(axis=1) > 0.5
    vecteurs = Rotation.from_matrix(rotation).as_rotvec()
    parametres = np.column_stack(
        [
            np.log(focale / largeur),
            (centre - hauteur / 2) / hauteur,
            vecteurs,
            position,
            np.zeros((n, 2)),
            decalage / largeur,
        ]
    )
    return parametres[garde], pixels[garde]


def _dessiner_lot(points, directions, parametres, taille, projection):
    """Comme `_dessiner`, pour n caméras à la fois."""
    largeur, hauteur = taille
    n = len(parametres)
    rotation = Rotation.from_rotvec(parametres[:, 2:5]).as_matrix()
    focale = np.exp(parametres[:, 0]) * largeur
    bouts = np.concatenate([points, points + 0.1 * directions])
    monde = np.column_stack([bouts, np.zeros(len(bouts))])
    rayons = np.einsum("nij,npj->npi", rotation, monde[None] - parametres[:, None, 5:8])
    normalises = projeter_rayon(rayons.reshape(-1, 3), projection).reshape(n, -1, 2)
    k = parametres[:, 9, None, None]
    normalises = normalises * (1 + k * (normalises**2).sum(axis=2, keepdims=True))
    pixels = normalises * focale[:, None, None]
    pixels[..., 1] *= np.exp(parametres[:, 8])[:, None]
    pixels += np.column_stack(
        [largeur * (0.5 + parametres[:, 10]), hauteur * (0.5 + parametres[:, 1])]
    )[:, None]
    pas = pixels[:, len(points) :] - pixels[:, : len(points)]
    angles = np.arctan2(pas[..., 1], pas[..., 0])
    return pixels[:, : len(points)], angles, np.linalg.norm(pas, axis=2) * 10


def _accord_joueurs(pieds, parametres, taille, projection, marge=2.0):
    """Part des joueurs dans le terrain (0 à 1), pour n caméras.

    Rien sur leur répartition : un extrait peut se jouer d'un seul côté. Attendre deux équipes
    étalées sur tout le terrain écartait la bonne caméra 6 fois sur 11 (journal du 24/12).
    """
    n = len(parametres)
    largeur, hauteur = taille
    centre = np.column_stack(
        [largeur * (0.5 + parametres[:, 10]), hauteur * (0.5 + parametres[:, 1])]
    )
    focale = np.exp(parametres[:, 0]) * largeur
    echelle = np.column_stack([focale, focale * np.exp(parametres[:, 8])])
    deformes = (pieds[None] - centre[:, None]) / echelle[:, None]
    normalises = deformes
    for _ in range(6):
        rayon = (normalises**2).sum(axis=2, keepdims=True)
        normalises = deformes / (1 + parametres[:, 9, None, None] * rayon)
    rayons = rayon_image(normalises.reshape(-1, 2), projection).reshape(n, -1, 3)
    rotation = Rotation.from_rotvec(parametres[:, 2:5]).as_matrix()
    rayons = np.einsum("npj,nji->npi", rayons, rotation)
    position = parametres[:, None, 5:8]
    with np.errstate(divide="ignore", invalid="ignore"):
        distance = -position[..., 2] / rayons[..., 2]
        x = position[..., 0] + rayons[..., 0] * distance
        y = position[..., 1] + rayons[..., 1] * distance
    dedans = (distance > 0) & (x > -marge) & (x < 105 + marge) & (y > -marge) & (y < 68 + marge)
    return dedans.mean(axis=1)


def _vraisemblance(pieds, parametres, taille, projection):
    """Facteur entre 0 et 1 : joueurs dans le terrain, caméra pas au ras du sol."""
    elevation = np.arctan2(-parametres[:, 7], np.abs(parametres[:, 6] - 34))
    facteur = np.minimum(1, elevation / ELEVATION_MIN)
    if pieds is not None and len(pieds):
        facteur = facteur * _accord_joueurs(pieds, parametres, taille, projection)
    return facteur


def _accords(
    points,
    directions,
    parametres,
    taille,
    projection,
    champ,
    longueur_vue,
    pieds=None,
):
    """Part des lignes en commun entre le terrain dessiné et l'image (score F1), pour n caméras.

    Compter les deux côtés évite les caméras qui écrasent tout le terrain sur une seule ligne.
    Pondéré par `_vraisemblance`, moins un a priori faible sur la forme de l'image.
    """
    pixels, angles, longueurs = _dessiner_lot(points, directions, parametres, taille, projection)
    longueurs = np.nan_to_num(np.minimum(longueurs, 0.05 * taille[0]))
    pixels = np.nan_to_num(pixels, nan=-1e6, posinf=-1e6, neginf=-1e6)
    valeurs = _lire(champ, pixels.reshape(-1, 2), angles.ravel()).reshape(angles.shape)
    commun = (valeurs * longueurs).sum(axis=1)
    accords = 2 * commun / (longueurs.sum(axis=1) + longueur_vue)
    accords = accords * _vraisemblance(pieds, parametres, taille, projection)
    return accords - 0.02 * ((A_PRIORI * parametres) ** 2).sum(axis=1)


def _chercher_autour(
    alea,
    depart,
    points,
    directions,
    taille,
    projection,
    champs,
    longueur_vue,
    pieds,
    dispersion=1.0,
):
    """Recherche locale par tirages successifs (méthode de l'entropie croisée).

    On tire des caméras autour de la meilleure, on garde les 8 % qui collent le mieux, et on
    recommence autour d'elles. Passe les creux où une descente simple reste bloquée (ligne de
    but accrochée à une barrière, par exemple).
    """
    moyenne = depart.copy()
    covariance = np.diag((dispersion * DISPERSION) ** 2)
    meilleure = depart
    for champ in champs:
        for _ in range(10):
            tirage = alea.multivariate_normal(moyenne, covariance, 600, method="cholesky")
            tirage = np.clip(np.vstack([meilleure, tirage]), BAS, HAUT)
            accords = _accords(
                points, directions, tirage, taille, projection, champ, longueur_vue, pieds
            )
            ordre = np.argsort(-accords)[:50]
            meilleure = tirage[ordre[0]]
            moyenne = tirage[ordre].mean(axis=0)
            covariance = np.cov(tirage[ordre].T) * 1.3 + np.diag((DISPERSION * 1e-3) ** 2)
        covariance = covariance * 4
    return meilleure


def _caler_au_pixel(parametres, force, angle, taille, projection, dimensions, rayons):
    """Cale la caméra sur le milieu des lignes, cherché le long de leur normale."""
    points, directions = modele_lignes(dimensions, pas=1.0)
    largeur, hauteur = taille
    unite = largeur / 4096
    lisse = cv2.GaussianBlur(force, (0, 0), max(1.0, unite))
    for rayon in rayons:
        pixels, angles, longueurs = _dessiner(points, directions, parametres, taille, projection)
        normale = np.column_stack([-np.sin(angles), np.cos(angles)])
        ecarts = np.linspace(-rayon, rayon, 41) * unite
        x = pixels[:, None, 0] + normale[:, None, 0] * ecarts
        y = pixels[:, None, 1] + normale[:, None, 1] * ecarts
        vues = map_coordinates(lisse, [y, x], order=1, mode="constant")
        orientation = map_coordinates(angle, [y, x], order=0, mode="constant")
        vues = vues * np.abs(np.cos(orientation - angles[:, None])) ** 8
        vues = vues * np.exp(-((ecarts / (rayon * unite)) ** 2))
        meilleur = vues.argmax(axis=1)
        valeur = vues.max(axis=1)
        trouve = (valeur > 0.15) & (longueurs > 0)
        if trouve.sum() < 40:
            return parametres
        cible = pixels[trouve] + normale[trouve] * ecarts[meilleur[trouve], None]
        poids = np.sqrt(valeur[trouve].clip(0, 1))

        def residus(p, cible=cible, poids=poids, trouve=trouve, normale=normale):
            camera = {"parametres": p, "taille": taille, "projection": projection}
            ecart = terrain_vers_image(points[trouve], camera) - cible
            ecart = np.nan_to_num((ecart * normale[trouve]).sum(axis=1) * poids / unite, nan=1e3)
            return np.concatenate([ecart, 3 * A_PRIORI * p])

        depart = np.clip(parametres, BAS + 1e-6, HAUT - 1e-6)
        parametres = least_squares(
            residus, depart, bounds=(BAS, HAUT), loss="soft_l1", f_scale=2.0, max_nfev=30
        ).x
    return parametres


def _cartes(force, angle, pieds, flous, largeur_champ):
    """Champs de lignes, taille de travail, longueur de lignes vue et pieds à cette taille."""
    champs, total = _champs(force, angle, flous, largeur_champ)
    # Une ligne fait 2 à 3 px de large à la taille de recherche
    vue = (total > 0.3).sum() / 2.5
    if pieds is not None:
        pieds = pieds * largeur_champ / force.shape[1]
    return champs, total, (total.shape[1], total.shape[0]), vue, pieds


def _chercher_cameras(force, angle, pieds, dimensions, projection, n, graine):
    """Les 3 meilleures caméras d'une projection, calées au pixel."""
    champs, total, petite, vue, pieds_petits = _cartes(
        force, angle, pieds, (12, 6, 3), LARGEUR_RECHERCHE
    )
    champs_fins, _, fine, _, pieds_fins = _cartes(force, angle, pieds, (4, 2, 1), LARGEUR_FINE)
    vue_fine = vue * LARGEUR_FINE / LARGEUR_RECHERCHE
    lignes, colonnes = np.nonzero(total > 0.3)
    if len(lignes) < 100:
        return []
    boites = [(np.percentile(colonnes, [2, 98]), np.percentile(lignes, [2, 98]))]
    if pieds is not None:
        # Les joueurs occupent presque tout le terrain : bon cadrage de départ
        x, y = np.percentile(pieds_petits, [3, 97], axis=0).T
        boites.append((x, y))

    modele = modele_lignes(dimensions, pas=2.0)
    alea = np.random.default_rng(graine)
    candidats = []
    for tour in range(n // 2000):
        boite = boites[tour % len(boites)]
        tirage, pixels = _tirer_cameras(alea, 2000, modele[0], boite, petite, projection)
        pas = np.diff(pixels, axis=1, append=pixels[:, -1:])
        longueurs = np.linalg.norm(pas, axis=2)
        longueurs[longueurs > 0.05 * petite[0]] = 0  # saut d'une ligne à la suivante
        angles = np.arctan2(pas[..., 1], pas[..., 0])
        valeurs = _lire(champs[0], pixels.reshape(-1, 2), angles.ravel()).reshape(angles.shape)
        scores = 2 * (valeurs * longueurs).sum(axis=1) / (longueurs.sum(axis=1) + vue)
        scores = scores * _vraisemblance(pieds_petits, tirage, petite, projection)
        candidats.extend(zip(scores, tirage, strict=True))
    candidats.sort(key=lambda c: -c[0])
    departs = []
    for _, parametres in candidats:
        if len(departs) == N_DEPARTS:
            break
        # Départs différents les uns des autres : au moins un écart de 1,5 dispersion
        ecarts = [np.abs((parametres - d) / DISPERSION).max() for d in departs]
        if not ecarts or min(ecarts) > 1.5:
            departs.append(parametres)

    affines = []
    for depart in departs:
        parametres = _chercher_autour(
            alea, depart, *modele, petite, projection, champs, vue, pieds_petits
        )
        accord = _accords(
            *modele, parametres[None], petite, projection, champs[2], vue, pieds_petits
        )[0]
        affines.append((accord, parametres))
    affines.sort(key=lambda c: -c[0])
    trouvees = []
    for _, parametres in affines[:3]:
        parametres = _chercher_autour(
            alea,
            parametres,
            *modele,
            fine,
            projection,
            champs_fins,
            vue_fine,
            pieds_fins,
            dispersion=0.3,
        )
        parametres = _caler_au_pixel(
            parametres,
            force,
            angle,
            (force.shape[1], force.shape[0]),
            projection,
            dimensions,
            rayons=(6, 5, 4),
        )
        trouvees.append((projection, parametres))
    return trouvees


def _traits(gris, pixels, normales, ecarts, cotes):
    """Clarté (n, m) d'un trait à chaque écart en travers des lignes, en niveaux de gris.

    C'est la clarté au-dessus du plus clair des deux côtés : une bande de tonte ou le bord du gazon,
    clairs d'un seul côté, ne comptent pas. Moyenne sur 2,5 m le long de la ligne.
    """

    def lire(distances):
        x = pixels[:, :1] + normales[:, :1] * distances
        y = pixels[:, 1:] + normales[:, 1:] * distances
        return uniform_filter1d(map_coordinates(gris, [y, x], order=1, mode="nearest"), 5, axis=0)

    voisins = np.maximum(lire(ecarts - cotes[:, None]), lire(ecarts + cotes[:, None]))
    return lire(ecarts[None]) - voisins


def _sommets(valeurs, seuil):
    """Booléens (n, m) : maximums locaux de chaque ligne du tableau, au-dessus du seuil."""
    sommets = np.zeros(valeurs.shape, dtype=bool)
    milieu = valeurs[:, 1:-1]
    sommets[:, 1:-1] = (milieu >= valeurs[:, :-2]) & (milieu >= valeurs[:, 2:])
    return sommets & (valeurs >= seuil)


def _limite_interieure(traits, ecarts, seuil):
    """Écart (n,) du trait continu le plus à l'intérieur, pour les points d'une limite du terrain.

    Vote sur 30 m de ligne, chaque point plafonné : des lettres plus blanches que la touche, mais
    avec des trous, ne l'emportent pas. `ecarts` va de l'intérieur vers l'extérieur.
    """
    votes = uniform_filter1d(np.clip(traits, 0, 1.5 * seuil), 61, axis=0, mode="nearest")
    votes = uniform_filter1d(votes, 3, axis=1, mode="nearest")
    return ecarts[_sommets(votes, 0.5 * votes.max(axis=1, keepdims=True)).argmax(axis=1)]


def caler_sur_image(
    image, camera, dimensions=(105.0, 68.0), rayons=(10, 6, 4, 3), colonnes=None, rappel=0.3
):
    """Cale une caméra déjà proche sur les traits clairs de l'image, courbure comprise.

    Les touches et les lignes de but sont cherchées depuis l'intérieur du terrain : derrière elles,
    il peut y avoir des lettres peintes, un muret ou un autre terrain. Au fond, un pixel vaut 60 cm
    et devant 5 cm : les écarts sont pesés en conséquence.

    Parameters
    ----------
    image : np.ndarray
        Terrain vide (h, w, 3) en BGR, voir `fond_video`.
    camera : dict
        Caméra juste à une dizaine de pixels près (pour une image de 4096 px de large).
    dimensions : tuple of float, optional
        Longueur et largeur du terrain, en mètres.
    rayons : sequence of float, optional
        Distance de recherche de chaque tour, en pixels pour une image de 4096 px.
    colonnes : tuple of int or None, optional
        Ne caler que cette bande de l'image (début, fin), voir `raccorder`.
    rappel : float, optional
        Avec `colonnes` : poids qui retient le terrain à sa place de départ. Sans lui, une moitié
        de terrain glisse le long de ses lignes.

    Returns
    -------
    dict
        Copie de `camera` aux paramètres recalés, ou `camera` si trop peu de lignes sont visibles.
    """
    gris = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(float)
    hauteur, largeur = gris.shape
    unite = largeur / 4096
    points, directions = modele_lignes(dimensions, pas=0.5)
    vers_dehors = np.where(points <= 0, -1.0, np.where(points >= np.array(dimensions), 1.0, 0.0))
    # Une surface touche la ligne de but par le bout : elle n'est pas une limite du terrain
    limite = np.abs((vers_dehors * directions[:, ::-1]).sum(axis=1)) > 0.5
    travers = np.where(limite[:, None], vers_dehors, directions[:, ::-1] * [1, -1])
    cotes_terrain = [limite & (vers_dehors[:, axe] == sens) for axe in (0, 1) for sens in (-1, 1)]
    parametres = np.append(camera["parametres"], np.zeros(12 - len(camera["parametres"])))
    debut, fin = colonnes or (0, largeur)
    reperes = np.zeros((0, 2))
    if colonnes:
        x, y = np.meshgrid(np.linspace(0, dimensions[0], 15), np.linspace(0, dimensions[1], 9))
        reperes = np.column_stack([x.ravel(), y.ravel()])
        reperes = reperes[
            (np.abs(terrain_vers_image(reperes, camera)[:, 0] - (debut + fin) / 2))
            < (fin - debut) / 2
        ]

    def projeter_reperes(p):
        return terrain_vers_image(reperes, {**camera, "parametres": p})

    departs = projeter_reperes(parametres)

    def projeter(p, choix=slice(None)):
        return terrain_vers_image(points[choix], {**camera, "parametres": p})

    for tour, rayon in enumerate(rayons):
        pixels, angles, longueurs = _dessiner(
            points, directions, parametres, camera["taille"], camera["projection"]
        )
        normales = np.column_stack([-np.sin(angles), np.cos(angles)])
        pas = terrain_vers_image(points + 0.1 * travers, {**camera, "parametres": parametres})
        px_par_m = ((pas - pixels) * normales).sum(axis=1) * 10
        normales[limite & (px_par_m < 0)] *= -1
        px_par_m = np.nan_to_num(np.abs(px_par_m))
        ecarts = np.arange(-rayon, rayon + 0.01, 0.5) * unite
        cotes = np.maximum(2 * unite, 0.1 * px_par_m + 1.5 * unite)
        traits = _traits(gris, pixels, normales, ecarts, cotes)
        # Une limite se cherche à 4 m au plus : la surface de but est à 5,5 m
        portee = np.where(limite, np.clip(4 * px_par_m, 4 * unite, rayon * unite), rayon * unite)
        traits[np.abs(ecarts) > portee[:, None]] = 0
        visibles = (longueurs > 0) & (pixels > 5).all(axis=1)
        visibles &= (pixels < np.array([largeur, hauteur]) - 5).all(axis=1)
        visibles &= (pixels[:, 0] >= debut) & (pixels[:, 0] < fin)
        if (visibles & ~limite).sum() < 100:
            return camera
        seuil = max(6.0, 0.25 * np.median(traits[visibles & ~limite].max(axis=1)))
        for cote in cotes_terrain:
            choix = np.flatnonzero(cote & visibles)
            if len(choix) > 20:
                milieu = _limite_interieure(traits[choix], ecarts, seuil)
                loin = np.abs(ecarts - milieu[:, None]) > 1.5 * unite
                traits[choix] = np.where(loin, 0, traits[choix])
        sommets = _sommets(traits, np.where(limite, 0.4, 1.0)[:, None] * seuil)
        proches = np.exp(-((ecarts / (rayon * unite)) ** 2))
        preferes = np.where(sommets, traits * np.where(limite[:, None], 1.0, proches), 0)
        trouves = visibles & sommets.any(axis=1)
        if trouves.sum() < 100:
            return camera
        normales = normales[trouves]
        cible = pixels[trouves] + normales * ecarts[preferes.argmax(axis=1)[trouves], None]
        poids = np.median(px_par_m[trouves]) / np.maximum(px_par_m[trouves], 0.5)
        poids = np.sqrt(poids).clip(0.3, 4)

        def residus(
            p, cible=cible, poids=poids, trouves=trouves, normales=normales, departs=departs
        ):
            ecart = ((projeter(p, trouves) - cible) * normales).sum(axis=1) / unite
            glisse = projeter_reperes(p) - departs
            glisse = np.nan_to_num(glisse.ravel(), nan=1e3) * rappel / unite
            ecart = np.nan_to_num(ecart, nan=1e3) * poids
            return np.concatenate([ecart, 3 * A_PRIORI_FIN * p, glisse])

        def descendre(depart, bas=BAS_FIN, haut=HAUT_FIN, residus=residus):
            depart = np.clip(depart, bas + 1e-7, haut - 1e-7)
            options = {"loss": "soft_l1", "f_scale": 3.0, "max_nfev": 100, "x_scale": "jac"}
            return least_squares(residus, depart, bounds=(bas, haut), **options)

        if colonnes and tour < 3:
            # D'abord la direction seule : elle suit un saut de toute la moitié sans la déformer
            bas, haut = parametres - 1e-5, parametres + 1e-5
            bas[2:5], haut[2:5] = BAS_FIN[2:5], HAUT_FIN[2:5]
            n = trouves.sum()
            parametres = descendre(parametres, bas, haut, lambda p, n=n, f=residus: f(p)[:n]).x
            departs = projeter_reperes(parametres)
            continue
        # La descente reste bloquée sur la forme de départ : on en impose d'autres, puis on libère
        essais = [descendre(parametres)]
        for forme in FORMES:
            bas, haut, depart = BAS_FIN.copy(), HAUT_FIN.copy(), parametres.copy()
            depart[[9, 11]] = forme
            bas[[9, 11]], haut[[9, 11]] = np.array(forme) - 1e-5, np.array(forme) + 1e-5
            essais.append(descendre(descendre(depart, bas, haut).x))
        parametres = min(essais, key=lambda essai: essai.cost).x
    return {**camera, "parametres": [float(p) for p in parametres]}


def _ecart_lignes(image, camera, dimensions, portee=12):
    """Écart moyen (px, pour 4096 de large) entre les lignes dessinées et celles de l'image."""
    gris = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(float)
    unite = gris.shape[1] / 4096
    points, directions = modele_lignes(dimensions, pas=0.5)
    pixels = terrain_vers_image(points, camera)
    pas = terrain_vers_image(points + 0.1 * directions, camera) - pixels
    longueurs = np.linalg.norm(pas, axis=1)
    visibles = (pixels > 15).all(axis=1) & (pixels < np.array(gris.shape[::-1]) - 15).all(axis=1)
    visibles &= (longueurs > 0) & (longueurs < 0.01 * gris.shape[1])  # pas à cheval sur le raccord
    normales = np.column_stack([-pas[:, 1], pas[:, 0]])[visibles] / longueurs[visibles, None]
    ecarts = np.arange(-portee, portee + 0.1, 0.5) * unite
    cotes = np.full(visibles.sum(), 3 * unite)
    traits = _traits(gris, pixels[visibles], normales, ecarts, cotes)
    trouves = np.abs(ecarts[traits.argmax(axis=1)]) / unite
    return float(trouves[traits.max(axis=1) > 6].mean())


def raccorder(
    image, camera, dimensions=(105.0, 68.0), gain=0.85, parts=(0.46, 0.48, 0.5, 0.52, 0.54)
):
    """Une caméra par moitié d'image, si le panoramique est l'assemblage de deux caméras.

    Au raccord, les lignes peuvent sauter de quelques pixels : 9 px sur 132831, soit 4 m au fond
    du terrain, qu'aucune caméra seule ne peut suivre.

    Parameters
    ----------
    image, camera, dimensions
        Voir `caler_sur_image` ; `camera` déjà calée.
    gain : float, optional
        Les deux moitiés sont gardées si l'écart aux lignes tombe sous cette part de l'écart d'une
        seule caméra.
    parts : sequence of float, optional
        Places essayées pour le raccord, en part de la largeur.

    Returns
    -------
    dict
        `camera`, avec `raccord` (`colonne`, et `parametres` à droite) si c'est mieux.
    """
    largeur = image.shape[1]
    colonnes = [round(part * largeur) for part in parts]
    bornes = [(0, colonne) for colonne in colonnes] + [(colonne, largeur) for colonne in colonnes]
    with ProcessPoolExecutor(min(len(bornes), os.cpu_count() or 1)) as pool:
        rayons = (16, 10, 6, 16, 10, 6, 4, 3, 3)
        attendus = [
            pool.submit(caler_sur_image, image, camera, dimensions, rayons, b) for b in bornes
        ]
        calees = [attendu.result() for attendu in attendus]
    essais = []
    for k, colonne in enumerate(colonnes):
        raccord = {"colonne": colonne, "parametres": calees[k + len(colonnes)]["parametres"]}
        essai = {**calees[k], "raccord": raccord}
        essais.append((_ecart_lignes(image, essai, dimensions), k, essai))
    seule = _ecart_lignes(image, camera, dimensions)
    ecart, _, meilleure = min(essais)
    print(f"lignes à {seule:.1f} px avec une caméra, {ecart:.1f} px avec deux")
    return meilleure if ecart < gain * seule else camera


def tourner_sur_image(image, camera, dimensions=(105.0, 68.0), ecart_deg=1.5, accord_min=0.2):
    """Tourne une caméra connue pour que le terrain dessiné suive les lignes de l'image.

    Pour une caméra déplacée par le vent : sa place et son objectif n'ont pas changé, seule sa
    direction est cherchée. Contrairement à `caler_sur_image`, retrouve un décalage de 100 px.

    Parameters
    ----------
    image, camera, dimensions
        Voir `caler_sur_image`.
    ecart_deg : float, optional
        Écart type des premières rotations essayées, en degrés sur chaque axe.
    accord_min : float, optional
        Part des lignes en commun sous laquelle la rotation trouvée ne vaut rien : 0,40 en plein
        jour sur 132831, 0,02 de nuit sur 117092, où elle partait 150 px à côté.

    Returns
    -------
    dict or None
        Copie de `camera`, tournée. None si les lignes sont trop pâles pour s'y fier.
    """
    try:
        force, angle = detecter_lignes(image)
    except ValueError:  # pelouse introuvable : image trop sombre
        return None
    champs, total = _champs(force, angle, (12, 6, 3, 1.5))
    if (total > 0.3).sum() < 100:
        return None
    vue = (total > 0.3).sum() / 2.5
    echelle = LARGEUR_RECHERCHE / camera["taille"][0]
    modele = modele_lignes(dimensions, pas=2.0)
    depart = np.array(camera["parametres"], dtype=float)
    rotation = Rotation.from_rotvec(depart[2:5])

    def tourner(rotvec):
        parametres = depart.copy()
        parametres[2:5] = (Rotation.from_rotvec(rotvec) * rotation).as_rotvec()
        return parametres

    def accord(rotvec, champ):
        pixels, angles, longueurs = _dessiner(
            *modele, tourner(rotvec), camera["taille"], camera["projection"]
        )
        longueurs = np.minimum(longueurs * echelle, 0.05 * LARGEUR_RECHERCHE)
        commun = (_lire(champ, pixels * echelle, angles) * longueurs).sum()
        return 2 * commun / (longueurs.sum() + vue)

    alea = np.random.default_rng(0)
    moyenne, ecarts = np.zeros(3), np.full(3, np.radians(ecart_deg))
    for champ in champs:
        for _ in range(6):
            tirage = np.vstack([moyenne, alea.normal(moyenne, ecarts, (150, 3))])
            meilleurs = tirage[np.argsort([-accord(r, champ) for r in tirage])[:15]]
            moyenne, ecarts = meilleurs.mean(axis=0), meilleurs.std(axis=0) * 1.3 + 1e-5
        ecarts = ecarts * 2
    if accord(moyenne, champs[2]) < accord_min:
        return None
    return {**camera, "parametres": [float(v) for v in tourner(moyenne)]}


def calibrer(
    image,
    joueurs=None,
    dimensions=(105.0, 68.0),
    taille_joueurs_m=(1.4, 2.3),
    projections=("sphere", "perspective"),
    n=60000,
    graines=(0, 1),
    sensibilites=2,
):
    """Calibre une caméra fixe qui voit tout le terrain, sans aucun clic.

    Une recherche par projection, par sensibilité aux lignes et par graine, en parallèle ; la
    caméra gardée est celle qui suit le mieux les lignes nettes et les lignes pâles, parmi celles
    où les joueurs ont une taille humaine : une caméra fausse peut suivre des lignes par hasard.

    Parameters
    ----------
    image : np.ndarray
        Terrain vide (h, w, 3) en BGR, voir `fond_video`.
    joueurs : np.ndarray or None, optional
        Boîtes (n, >=4) des personnes détectées sur quelques images : x, y, largeur, hauteur.
        Leurs pieds doivent tomber dans le terrain, pour la plupart.
    dimensions : tuple of float, optional
        Longueur et largeur du terrain, en mètres.
    taille_joueurs_m : tuple of float, optional
        Taille médiane des joueurs acceptée, en mètres. Ignorée sans `joueurs`.
    projections : sequence of str, optional
        Formes d'image à essayer. Un panoramique cylindrique se cale aussi bien en sphérique.
    n : int, optional
        Caméras tirées au hasard pour chaque recherche.
    graines : sequence of int, optional
        Graines du tirage.
    sensibilites : int, optional
        Nombre de réglages de `SENSIBILITES` essayés.

    Returns
    -------
    dict or None
        Caméra de `camera.ajuster_camera`, avec `accord` : part des lignes en commun entre le
        terrain dessiné et l'image (0 à 1). None si aucune ligne n'est visible, ou si aucune
        caméra ne donne une taille humaine aux joueurs.
    """
    hauteur, largeur = image.shape[:2]
    pieds = None
    if joueurs is not None:
        joueurs = np.asarray(joueurs, dtype=float)
        pieds = np.column_stack([joueurs[:, 0] + joueurs[:, 2] / 2, joueurs[:, 1] + joueurs[:, 3]])
    cartes = [detecter_lignes(image, sensibilite) for sensibilite in SENSIBILITES[:sensibilites]]
    taches = [
        (*carte, pieds, dimensions, projection, n, graine)
        for carte in cartes
        for projection in projections
        for graine in graines
    ]
    if len(taches) == 1:
        trouvees = _chercher_cameras(*taches[0])
    else:
        with ProcessPoolExecutor(min(len(taches), os.cpu_count() or 1)) as pool:
            resultats = pool.map(_chercher_cameras, *zip(*taches, strict=True))
            trouvees = [camera for resultat in resultats for camera in resultat]

    modele = modele_lignes(dimensions, pas=2.0)
    juges = []
    for carte in cartes:
        _, total = _champs(*carte, (3,))
        vue = (total > 0.3).sum() / 2.5 * LARGEUR_FINE / LARGEUR_RECHERCHE
        champs, _, fine, _, pieds_fins = _cartes(*carte, pieds, (2,), LARGEUR_FINE)
        juges.append((champs[0], vue, pieds_fins))
    meilleure = None
    for projection, parametres in trouvees:
        camera = {
            "projection": projection,
            "taille": [largeur, hauteur],
            "parametres": [float(p) for p in parametres],
        }
        if joueurs is not None:
            taille = taille_personnes(joueurs, camera, dimensions)
            if not taille_joueurs_m[0] < taille < taille_joueurs_m[1]:
                continue
        juge = (*modele, parametres[None], fine, projection)
        camera["accord"] = float(np.mean([_accords(*juge, *carte)[0] for carte in juges]))
        if meilleure is None or camera["accord"] > meilleure["accord"]:
            meilleure = camera
    return meilleure and caler_sur_image(image, meilleure, dimensions)
