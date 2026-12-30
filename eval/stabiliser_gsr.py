"""Corrige la vérité GSR d'un match dont la caméra bouge (132831, mât dans le vent).

Le dataset a calculé ses positions avec une calibration fixe : quand la caméra penche, elles se
décalent de plusieurs mètres. Chaque position repasse donc par son pixel (calibration fournie),
est ramenée à l'image de référence, puis projetée avec la caméra calée par run.py.

À lancer après run.py sur le même match :
    python eval/stabiliser_gsr.py video.mp4 gsr.npy --match 132831 --fin 7500 --sortie s.npy
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import map_coordinates

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE))
from run import charger_config  # noqa: E402
from vision.modules.terrain.camera import image_vers_terrain  # noqa: E402
from vision.modules.terrain.stabilite import (  # noqa: E402
    coefficients_a,
    suivre_camera,
    vers_reference,
)

CENTRE = np.array([52.5, 34.0])  # le GSR compte depuis le centre du terrain


def pixels_gsr(positions, carte, homographie):
    """Pixels bruts (n, 2) de positions (n, 2) en mètres, avec la calibration du dataset.

    `homographie` va du terrain à l'image corrigée, `carte` de l'image corrigée au pixel brut.
    """
    corriges = cv2.perspectiveTransform(positions[:, None].astype(float), homographie)
    x, y = corriges[:, 0].T
    return np.column_stack(
        [map_coordinates(carte[..., axe].astype(float), [y, x], order=1) for axe in (0, 1)]
    )


def main():
    parseur = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parseur.add_argument("video")
    parseur.add_argument("gsr", help="copie compacte, voir chargeurs.compacter_gsr")
    parseur.add_argument("--match", required=True)
    parseur.add_argument("--debut", type=int, default=0)
    parseur.add_argument("--fin", type=int, required=True)
    parseur.add_argument("--pas", type=int, default=5, help="images gardées : une sur pas")
    parseur.add_argument("--sortie", required=True)
    args = parseur.parse_args()

    calibration = charger_config(RACINE / "configs/football.yaml", args.match)["calibration"]
    gsr = np.load(args.gsr, mmap_mode="r")
    choix = (gsr[:, 0] >= args.debut) & (gsr[:, 0] < args.fin) & (gsr[:, 0] % args.pas == 0)
    gsr = np.array(gsr[choix])
    carte = np.load(calibration["carte_distorsion"])
    homographie = np.load(calibration["homographie_terrain_vers_image"])
    pixels = pixels_gsr(gsr[:, 9:11] + CENTRE, carte, homographie)

    images = np.unique(gsr[:, 0]).astype(int)
    mouvement = suivre_camera(args.video, images, cv2.imread(calibration["reference"]))
    camera = json.loads(Path(calibration["camera"]).read_text())
    for image in images:
        ici = gsr[:, 0] == image
        places = vers_reference(pixels[ici], coefficients_a(mouvement, image), mouvement["taille"])
        gsr[ici, 9:11] = image_vers_terrain(places, camera) - CENTRE
    np.save(args.sortie, gsr)
    print(f"{len(images)} images -> {args.sortie}")


if __name__ == "__main__":
    main()
