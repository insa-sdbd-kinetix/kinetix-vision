"""Étiquettes ballon automatiques pour affiner YOLO (SCRUM-203).

SoccerTrack v2 donne la position du ballon en mètres. Elle n'est fiable qu'aux images
d'événements (passes, conduites, tirs...) : entre deux événements, c'est une interpolation.
On garde donc ces images-là, on ramène la position en pixels avec la calibration fournie
(table pixel -> mètres inversée), et on découpe une tuile à pleine résolution autour du ballon.
Les plages de V1 et V2 (eval/videos.yaml) restent hors de l'entraînement.

Exemple (sur le serveur GPU, depuis la racine du dépôt) :
    python entrainement/etiquettes_ballon.py \
        donnees/soccertrack_v2/videos/128057/128057_panorama_1st_half.mp4 \
        --sortie donnees/entrainement/ballon_128057
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval.chargeurs import charger_ballon, charger_evenements  # noqa: E402

DIAMETRE_BALLON_M = 0.22


def arbre_inverse(table):
    """Prépare la recherche mètres -> pixels dans la table pixel -> mètres.

    Parameters
    ----------
    table : np.ndarray
        Table (h, w, 2) : position (x, y) en mètres de chaque pixel, origine au coin.

    Returns
    -------
    scipy.spatial.cKDTree
        Arbre sur les positions terrain de tous les pixels.
    """
    return cKDTree(table.reshape(-1, 2))


def metres_vers_pixels(points_m, table, arbre):
    """Pixel dont la position terrain est la plus proche de chaque point.

    Parameters
    ----------
    points_m : array_like
        Points (n, 2) en mètres, origine au coin (repère de la table).
    table : np.ndarray
        Table (h, w, 2), voir `arbre_inverse`.
    arbre : scipy.spatial.cKDTree
        Arbre rendu par `arbre_inverse(table)`.

    Returns
    -------
    pixels : np.ndarray
        Points (n, 2) en pixels (x, y).
    ecarts_m : np.ndarray
        Distance (n,) entre le point et la position du pixel trouvé. Grande = hors image.
    """
    ecarts_m, indices = arbre.query(np.asarray(points_m, dtype=np.float32).reshape(-1, 2))
    lignes, colonnes = np.divmod(indices, table.shape[1])
    return np.column_stack([colonnes, lignes]).astype(np.float32), ecarts_m


def taille_ballon_px(point_px, table, mini=6, maxi=24):
    """Diamètre apparent du ballon (en pixels) à cet endroit de l'image.

    Parameters
    ----------
    point_px : array_like
        Point (x, y) en pixels.
    table : np.ndarray
        Table (h, w, 2) pixel -> mètres.
    mini, maxi : int, optional
        Bornes du diamètre rendu.

    Returns
    -------
    float
        Diamètre en pixels, échelle locale mesurée sur 10 pixels horizontaux.
    """
    hauteur, largeur = table.shape[:2]
    x = int(np.clip(point_px[0], 5, largeur - 6))
    y = int(np.clip(point_px[1], 0, hauteur - 1))
    metres = np.hypot(*(table[y, x + 5] - table[y, x - 5]))
    pixels_par_metre = 10 / max(float(metres), 1e-6)
    return float(np.clip(DIAMETRE_BALLON_M * pixels_par_metre, mini, maxi))


def boite_ballon(point_px, diametre):
    """Boîte du ballon posé au sol : le point projeté est le bas de la boîte.

    Returns
    -------
    np.ndarray
        Boîte (4,) : x, y du coin haut gauche, largeur, hauteur, en pixels.
    """
    x, y = point_px
    return np.array([x - diametre / 2, y - diametre, diametre, diametre], dtype=np.float32)


def placer_tuile(boite, taille, largeur, hauteur, rng):
    """Coin haut gauche d'une tuile carrée qui contient toute la boîte, à une place au hasard.

    Returns
    -------
    tuple of int
        (x0, y0) de la tuile, qui reste dans l'image.
    """
    x, y, w, h = boite
    x_min = int(np.clip(np.ceil(x + w - taille), 0, largeur - taille))
    x_max = int(np.clip(np.floor(x), 0, largeur - taille))
    y_min = int(np.clip(np.ceil(y + h - taille), 0, hauteur - taille))
    y_max = int(np.clip(np.floor(y), 0, hauteur - taille))
    return int(rng.integers(x_min, x_max + 1)), int(rng.integers(y_min, y_max + 1))


def ligne_yolo(boite, x0, y0, taille):
    """Ligne d'étiquette YOLO (classe 0) pour la boîte dans la tuile.

    Returns
    -------
    str
        "0 cx cy w h", coordonnées normalisées par la taille de la tuile.
    """
    x, y, w, h = boite
    cx = (x - x0 + w / 2) / taille
    cy = (y - y0 + h / 2) / taille
    return f"0 {cx:.6f} {cy:.6f} {w / taille:.6f} {h / taille:.6f}"


def images_a_etiqueter(evenements, ballon, exclues, part_validation):
    """Images d'événements à garder, et leur jeu (entraînement ou validation).

    La validation prend la fin de la mi-temps (découpe dans le temps : deux images
    voisines ne se retrouvent pas de part et d'autre).

    Parameters
    ----------
    evenements : list of dict
        Rendu par `charger_evenements` (clé `image`).
    ballon : dict
        Rendu par `charger_ballon`.
    exclues : list of tuple
        Plages (début, fin exclue) à garder hors de tout jeu (V1, V2).
    part_validation : float
        Part des images (en temps) gardée pour la validation.

    Returns
    -------
    dict
        {image: ("train" ou "val", (x, y) en mètres, origine au centre)}.
    """
    position = {int(i): k for k, i in enumerate(ballon["image"])}
    gardees = {}
    for evenement in evenements:
        image = evenement["image"]
        if any(debut <= image < fin for debut, fin in exclues) or image not in position:
            continue
        k = position[image]
        if ballon["status"][k] == -1:
            continue
        gardees[image] = (float(ballon["x_m"][k]), float(ballon["y_m"][k]))
    if not gardees:
        return {}
    coupe = np.quantile(sorted(gardees), 1 - part_validation)
    return {i: ("val" if i >= coupe else "train", p) for i, p in sorted(gardees.items())}


def main():
    parseur = argparse.ArgumentParser()
    parseur.add_argument("video", help="vidéo de la mi-temps complète")
    parseur.add_argument("--sortie", required=True, help="dossier du jeu YOLO")
    parseur.add_argument("--config", default="configs/football.yaml")
    parseur.add_argument("--videos", default="eval/videos.yaml")
    parseur.add_argument("--taille-tuile", type=int, default=640)
    parseur.add_argument("--part-validation", type=float, default=0.2)
    parseur.add_argument("--negatives", type=int, default=1, help="tuiles sans ballon par image")
    parseur.add_argument("--graine", type=int, default=0)
    args = parseur.parse_args()

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    videos = yaml.safe_load(open(args.videos, encoding="utf-8"))
    table = np.load(cfg["calibration"]["table"])
    centre = np.array([cfg["terrain"]["longueur_m"] / 2, cfg["terrain"]["largeur_m"] / 2])
    exclues = [(v["debut"], v["fin"]) for k, v in videos["videos"].items() if k in ("v1", "v2")]

    evenements = charger_evenements(videos["verite"]["evenements"])
    ballon = charger_ballon(videos["verite"]["ballon"])
    images = images_a_etiqueter(evenements, ballon, exclues, args.part_validation)
    print(f"{len(images)} images d'événements gardées (V1 et V2 exclues)")

    arbre = arbre_inverse(table)
    rng = np.random.default_rng(args.graine)
    sortie = Path(args.sortie)
    for jeu in ("train", "val"):
        (sortie / "images" / jeu).mkdir(parents=True, exist_ok=True)
        (sortie / "labels" / jeu).mkdir(parents=True, exist_ok=True)

    video = cv2.VideoCapture(args.video)
    hauteur, largeur = table.shape[:2]
    taille = args.taille_tuile
    derniere = max(images)
    comptes = {"train": 0, "val": 0, "hors_image": 0}
    numero = 0
    while numero <= derniere and video.grab():
        if numero in images:
            jeu, position_m = images[numero]
            ok, image = video.retrieve()
            pixel, ecart = metres_vers_pixels(np.add(position_m, centre)[None], table, arbre)
            if not ok or image.shape[:2] != (hauteur, largeur) or ecart[0] > 1.0:
                comptes["hors_image"] += 1
            else:
                boite = boite_ballon(pixel[0], taille_ballon_px(pixel[0], table))
                x0, y0 = placer_tuile(boite, taille, largeur, hauteur, rng)
                nom = f"{numero:06d}"
                tuile = image[y0 : y0 + taille, x0 : x0 + taille]
                cv2.imwrite(str(sortie / "images" / jeu / f"{nom}.jpg"), tuile)
                (sortie / "labels" / jeu / f"{nom}.txt").write_text(
                    ligne_yolo(boite, x0, y0, taille) + "\n"
                )
                # Tuiles sans ballon (fond, joueurs, lignes) : moins de fausses détections
                for n in range(args.negatives):
                    nx0 = int(rng.integers(0, largeur - taille + 1))
                    ny0 = int(rng.integers(0, hauteur - taille + 1))
                    bx, by, bw, bh = boite
                    if nx0 - bw < bx < nx0 + taille and ny0 - bh < by < ny0 + taille:
                        continue
                    nom_neg = f"{numero:06d}_n{n}"
                    cv2.imwrite(
                        str(sortie / "images" / jeu / f"{nom_neg}.jpg"),
                        image[ny0 : ny0 + taille, nx0 : nx0 + taille],
                    )
                    (sortie / "labels" / jeu / f"{nom_neg}.txt").write_text("")
                comptes[jeu] += 1
        numero += 1
    video.release()

    (sortie / "data.yaml").write_text(
        yaml.safe_dump(
            {
                "path": str(sortie.resolve()),
                "train": "images/train",
                "val": "images/val",
                "names": {0: "ballon"},
            },
            sort_keys=False,
        )
    )
    print(f"tuiles avec ballon : {comptes} -> {sortie / 'data.yaml'}")


if __name__ == "__main__":
    main()
