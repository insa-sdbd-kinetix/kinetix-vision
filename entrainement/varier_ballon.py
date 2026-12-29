"""Varie la couleur du ballon et l'éclairage des tuiles d'entraînement du ballon.

Toutes les vidéos annotées ont un ballon blanc, sur pelouse synthétique et le plus souvent de
jour. Un détecteur appris là-dessus rate un ballon orange pourtant bien visible et choisit une
chaussure blanche (vu sur Alfheim, 24/12). Chaque tuile avec ballon est donc copiée avec un ballon
d'une autre couleur, et des bouts d'équipement blancs prennent parfois la même couleur : le
modèle doit apprendre la forme, pas la teinte.

    python entrainement/varier_ballon.py <train.txt> --sortie <dossier>

Écrit `<dossier>/images/train`, `<dossier>/labels/train` et `<dossier>/train.txt` (les tuiles
de départ, puis les copies variées).
"""

import argparse
import os
import zlib
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

# Ballons du commerce, en BGR entre 0 et 1 : orange, jaune, rose, rouge, jaune-vert, bleu, blanc
COULEURS = np.array(
    [
        [0.15, 0.50, 1.00],
        [0.25, 0.40, 1.00],
        [0.15, 0.90, 1.00],
        [0.70, 0.35, 1.00],
        [0.25, 0.20, 0.95],
        [0.30, 1.00, 0.85],
        [1.00, 0.55, 0.20],
        [1.00, 1.00, 1.00],
    ]
)
CHANCES = np.array([0.22, 0.16, 0.18, 0.10, 0.08, 0.08, 0.04, 0.14])


def teinter(image, centre, taille, couleur):
    """Donne une couleur aux pixels blancs d'une ellipse, sans toucher à l'herbe autour.

    Parameters
    ----------
    image : np.ndarray
        Image BGR float32 entre 0 et 255, modifiée sur place.
    centre : tuple of float
        Colonne et ligne du centre.
    taille : tuple of float
        Largeur et hauteur de l'ellipse, en pixels.
    couleur : array_like
        BGR entre 0 et 1.
    """
    h, w = image.shape[:2]
    rayon = int(np.ceil(max(taille) / 2)) + 2
    x0, x1 = max(int(centre[0]) - rayon, 0), min(int(centre[0]) + rayon + 1, w)
    y0, y1 = max(int(centre[1]) - rayon, 0), min(int(centre[1]) + rayon + 1, h)
    zone = image[y0:y1, x0:x1]
    if zone.size == 0:
        return
    lignes, colonnes = np.mgrid[y0:y1, x0:x1]
    distance = np.hypot(
        (colonnes - centre[0]) / (taille[0] / 2 + 1), (lignes - centre[1]) / (taille[1] / 2 + 1)
    )
    # L'herbe a peu de bleu et de rouge : le plus petit canal dit à quel point un pixel est blanc
    blancheur = zone.min(axis=2)
    bas, haut = np.percentile(blancheur, 25), np.percentile(blancheur, 97)
    poids = np.clip((blancheur - bas) / max(haut - bas, 1.0), 0, 1) * np.clip(
        4 - 4 * distance, 0, 1
    )
    clair = zone.max(axis=2, keepdims=True)
    zone[:] = zone * (1 - poids[..., None]) + poids[..., None] * clair * np.asarray(couleur)


def eclairer(image, tirage):
    """Change contraste, couleurs, bruit et compression, comme une autre caméra (BGR float32)."""
    image = 255 * np.clip(image / 255, 0, 1) ** tirage.uniform(0.6, 1.5)
    gris = image.mean(axis=2, keepdims=True)
    image = gris + (image - gris) * tirage.uniform(0.3, 1.7)
    image = image * tirage.uniform(0.85, 1.15, size=3) * tirage.uniform(0.7, 1.2)
    if tirage.random() < 0.3:
        image = cv2.GaussianBlur(image, (0, 0), tirage.uniform(0.4, 1.0))
    image = image + tirage.normal(0, tirage.uniform(0, 7), size=image.shape)
    return np.clip(image, 0, 255).astype(np.uint8)


def varier(image, boites, tirage):
    """Copie variée d'une tuile.

    Parameters
    ----------
    image : np.ndarray
        Tuile BGR.
    boites : np.ndarray
        Boîtes du ballon (n, 4) : centre x, centre y, largeur, hauteur, entre 0 et 1.
    tirage : np.random.Generator
        Générateur aléatoire.

    Returns
    -------
    np.ndarray
        Tuile BGR de même taille.
    """
    h, w = image.shape[:2]
    copie = image.astype(np.float32)
    couleur = COULEURS[tirage.choice(len(COULEURS), p=CHANCES)]
    couleur = np.clip(couleur * tirage.uniform(0.85, 1.1, size=3), 0, 1)
    if tirage.random() < 0.5:
        # Leurres : une à trois taches blanches loin du ballon prennent aussi la couleur
        blanc = image.min(axis=2) > max(np.percentile(image.min(axis=2), 97), 90)
        for x, y, bw, bh in boites:
            marge = 1.5 * max(bw * w, bh * h)
            cv2.circle(  # le ballon lui-même n'est pas un leurre
                masque := blanc.astype(np.uint8), (int(x * w), int(y * h)), int(marge) + 2, 0, -1
            )
            blanc = masque.astype(bool)
        lignes, colonnes = np.nonzero(blanc)
        for i in tirage.integers(0, len(lignes), size=tirage.integers(1, 4)) if len(lignes) else []:
            teinter(copie, (colonnes[i], lignes[i]), tirage.uniform(6, 20, size=2), couleur)
    for x, y, bw, bh in boites:
        teinter(copie, (x * w, y * h), (bw * w, bh * h), couleur)
    return eclairer(copie, tirage)


def lire_boites(chemin):
    """Boîtes (n, 4) d'un fichier d'étiquettes YOLO, vide si absent."""
    if not os.path.exists(chemin) or os.path.getsize(chemin) == 0:
        return np.zeros((0, 4))
    return np.loadtxt(chemin, ndmin=2)[:, 1:5]


def traiter(chemin, sortie, part_negatives):
    """Écrit la copie variée d'une tuile. Rend son chemin, ou None si la tuile est laissée."""
    etiquettes = chemin.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"
    boites = lire_boites(etiquettes)
    tirage = np.random.default_rng(zlib.crc32(chemin.encode()))
    if len(boites) == 0 and tirage.random() > part_negatives:
        return None
    image = cv2.imread(chemin)
    if image is None:
        return None
    nom = f"{Path(chemin).stem}_{zlib.crc32(chemin.encode()):08x}_couleur"
    cible = sortie / "images/train" / f"{nom}.jpg"
    cv2.imwrite(
        str(cible),
        varier(image, boites, tirage),
        [cv2.IMWRITE_JPEG_QUALITY, int(tirage.integers(55, 97))],
    )
    lignes = [f"0 {' '.join(f'{v:.6f}' for v in b)}\n" for b in boites]
    (sortie / "labels/train" / f"{nom}.txt").write_text("".join(lignes), encoding="utf-8")
    return str(cible)


def main():
    parseur = argparse.ArgumentParser(description=__doc__)
    parseur.add_argument("tuiles", help="liste des tuiles, une par ligne")
    parseur.add_argument("--sortie", required=True)
    parseur.add_argument("--part-negatives", type=float, default=0.4)
    args = parseur.parse_args()

    sortie = Path(args.sortie).resolve()
    for sous_dossier in ("images/train", "labels/train"):
        (sortie / sous_dossier).mkdir(parents=True, exist_ok=True)
    chemins = Path(args.tuiles).read_text(encoding="utf-8").split()
    cv2.setNumThreads(1)
    with Pool(min(24, os.cpu_count())) as groupe:
        faire = partial(traiter, sortie=sortie, part_negatives=args.part_negatives)
        copies = [c for c in groupe.map(faire, chemins, chunksize=50) if c]
    (sortie / "train.txt").write_text("\n".join(chemins + copies) + "\n", encoding="utf-8")
    print(f"{len(chemins)} tuiles, {len(copies)} copies variées -> {sortie / 'train.txt'}")


if __name__ == "__main__":
    main()
