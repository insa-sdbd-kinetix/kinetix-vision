"""Assemble un jeu YOLO « ballon » en tuiles de 640 px, à partir de plusieurs sources YOLO.

Le ballon fait ~10 px sur nos panoramiques 4K comme sur les images de bord de terrain
(box2boxcam) ou TV (Roboflow). On découpe chaque image en une tuile de 640 px qui contient le
ballon (placée au hasard) et, au besoin, une tuile sans ballon. À l'entraînement et en
production, ces tuiles sont agrandies x2 (imgsz 1280) : le ballon passe à ~20 px.

Chaque source s'écrit nom:dossier_images:dossier_labels:jeu (jeu = train ou val).
Exemple :
    python entrainement/jeu_ballon.py --sortie donnees/entrainement/ballon_v1 \
        --source b2b:$B/images/train:$B/labels/train:train \
        --source b2b:$B/images/val:$B/labels/val:val   (B=donnees/externes/box2boxcam)
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import yaml

EXTENSIONS = {".jpg", ".jpeg", ".png"}


def lire_etiquettes(chemin, largeur, hauteur):
    """Boîtes d'un fichier d'étiquettes YOLO, en pixels.

    Returns
    -------
    np.ndarray
        Boîtes (n, 4) : x, y du coin haut gauche, largeur, hauteur.
    """
    if not Path(chemin).exists():
        return np.zeros((0, 4), np.float32)
    lignes = [ligne.split() for ligne in Path(chemin).read_text().splitlines() if ligne.strip()]
    boites = np.array([[float(v) for v in ligne[1:5]] for ligne in lignes], np.float32)
    if len(boites) == 0:
        return np.zeros((0, 4), np.float32)
    cx, cy, w, h = boites.T
    return np.column_stack(
        [(cx - w / 2) * largeur, (cy - h / 2) * hauteur, w * largeur, h * hauteur]
    )


def placer_tuile(boite, taille, largeur, hauteur, rng):
    """Coin d'une tuile carrée qui contient toute la boîte, à une place au hasard."""
    x, y, w, h = boite
    x_min = int(np.clip(np.ceil(x + w - taille), 0, max(largeur - taille, 0)))
    x_max = int(np.clip(np.floor(x), 0, max(largeur - taille, 0)))
    y_min = int(np.clip(np.ceil(y + h - taille), 0, max(hauteur - taille, 0)))
    y_max = int(np.clip(np.floor(y), 0, max(hauteur - taille, 0)))
    return int(rng.integers(x_min, max(x_max, x_min) + 1)), int(
        rng.integers(y_min, max(y_max, y_min) + 1)
    )


def boites_dans_tuile(boites, x0, y0, taille, part_min=0.5):
    """Boîtes ramenées dans la tuile, gardées si au moins `part_min` de leur surface y est.

    Returns
    -------
    np.ndarray
        Boîtes (m, 4) coupées au bord de la tuile, en pixels de la tuile.
    """
    gardees = []
    for x, y, w, h in boites:
        x1, y1 = max(x, x0), max(y, y0)
        x2, y2 = min(x + w, x0 + taille), min(y + h, y0 + taille)
        if x2 <= x1 or y2 <= y1:
            continue
        if (x2 - x1) * (y2 - y1) >= part_min * w * h:
            gardees.append([x1 - x0, y1 - y0, x2 - x1, y2 - y1])
    return np.array(gardees, np.float32).reshape(-1, 4)


def lignes_yolo(boites, taille):
    """Lignes d'étiquettes YOLO (classe 0) pour des boîtes en pixels de la tuile."""
    return [
        f"0 {(x + w / 2) / taille:.6f} {(y + h / 2) / taille:.6f} {w / taille:.6f} {h / taille:.6f}"
        for x, y, w, h in boites
    ]


def ecrire_tuile(image, boites, x0, y0, taille, nom, dossier_images, dossier_labels):
    """Écrit la tuile et ses étiquettes (fichier vide si pas de ballon)."""
    tuile = image[y0 : y0 + taille, x0 : x0 + taille]
    if tuile.shape[0] < taille or tuile.shape[1] < taille:
        # Image plus petite que la tuile : on complète en gris (comme le letterbox de YOLO)
        fond = np.full((taille, taille, 3), 114, np.uint8)
        fond[: tuile.shape[0], : tuile.shape[1]] = tuile
        tuile = fond
    cv2.imwrite(str(dossier_images / f"{nom}.jpg"), tuile, [cv2.IMWRITE_JPEG_QUALITY, 95])
    lignes = lignes_yolo(boites_dans_tuile(boites, x0, y0, taille), taille)
    (dossier_labels / f"{nom}.txt").write_text("".join(ligne + "\n" for ligne in lignes))


def main():
    parseur = argparse.ArgumentParser()
    parseur.add_argument("--sortie", required=True)
    parseur.add_argument("--source", action="append", required=True)
    parseur.add_argument("--taille", type=int, default=640)
    parseur.add_argument("--negatives", type=float, default=0.5, help="tuiles vides par image")
    parseur.add_argument("--graine", type=int, default=0)
    args = parseur.parse_args()

    rng = np.random.default_rng(args.graine)
    sortie = Path(args.sortie)
    comptes = {}
    for texte in args.source:
        nom_source, dossier_images, dossier_labels, jeu = texte.split(":")
        sortie_images = sortie / "images" / jeu
        sortie_labels = sortie / "labels" / jeu
        sortie_images.mkdir(parents=True, exist_ok=True)
        sortie_labels.mkdir(parents=True, exist_ok=True)
        n_ballon = n_vide = 0
        for chemin in sorted(Path(dossier_images).iterdir()):
            if chemin.suffix.lower() not in EXTENSIONS:
                continue
            image = cv2.imread(str(chemin))
            if image is None:
                continue
            hauteur, largeur = image.shape[:2]
            boites = lire_etiquettes(Path(dossier_labels) / f"{chemin.stem}.txt", largeur, hauteur)
            base = f"{nom_source}_{chemin.stem}"[:150]
            for k, boite in enumerate(boites):
                x0, y0 = placer_tuile(boite, args.taille, largeur, hauteur, rng)
                ecrire_tuile(
                    image, boites, x0, y0, args.taille, f"{base}_b{k}", sortie_images, sortie_labels
                )
                n_ballon += 1
            # Tuile sans ballon (fond, joueurs, lignes, ballons hors jeu non annotés exclus)
            if len(boites) == 0 or rng.random() < args.negatives:
                for _ in range(10):
                    x0 = int(rng.integers(0, max(largeur - args.taille, 0) + 1))
                    y0 = int(rng.integers(0, max(hauteur - args.taille, 0) + 1))
                    if len(boites_dans_tuile(boites, x0, y0, args.taille, part_min=0.0)) == 0:
                        ecrire_tuile(
                            image,
                            boites,
                            x0,
                            y0,
                            args.taille,
                            f"{base}_n",
                            sortie_images,
                            sortie_labels,
                        )
                        n_vide += 1
                        break
        comptes[f"{nom_source}/{jeu}"] = {"avec_ballon": n_ballon, "vides": n_vide}
        print(nom_source, jeu, comptes[f"{nom_source}/{jeu}"], flush=True)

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
    (sortie / "comptes.yaml").write_text(yaml.safe_dump(comptes, sort_keys=False))


if __name__ == "__main__":
    main()
