"""Étude de calibration (décision 2 du 19/11) : plaque mince contre calibration fournie.

Exemple :
    python eval/calibration.py [--config configs/football.yaml]

1. Points non vus : on ajuste sur une partie des 65 points de calibration, on mesure sur
   les autres.
2. Pieds des joueurs : pieds des boîtes de la vérité MOT projetés, comparés aux positions GSR.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import yaml
from scipy.optimize import linear_sum_assignment

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE))
from eval.chargeurs import (  # noqa: E402
    charger_gsr,
    charger_mot,
    charger_points_calibration,
    lire_json,
)
from run import charger_config, charger_table  # noqa: E402
from vision.modules.terrain.terrain import (  # noqa: E402
    appliquer_homographie,
    homographie_4_points,
    plaque_mince,
)
from vision.modules.trajectoires.trajectoires import pieds, projeter  # noqa: E402

# 20 points qu'on cliquerait à la main : coins, surfaces, ligne médiane
CLIQUABLES = [
    "(0,0)",
    "(105,0)",
    "(0,68)",
    "(105,68)",
    "(52.5,0)",
    "(52.5,68)",
    "(0,13.84)",
    "(0,54.16)",
    "(16.5,13.84)",
    "(16.5,54.16)",
    "(105,13.84)",
    "(105,54.16)",
    "(88.5,13.84)",
    "(88.5,54.16)",
    "(0,24.84)",
    "(0,43.16)",
    "(5.5,24.84)",
    "(5.5,43.16)",
    "(105,24.84)",
    "(105,43.16)",
]
COINS = ["(0,0)", "(105,0)", "(0,68)", "(105,68)"]
# Point central, plus deux points du rond central sur la ligne médiane
CENTRE = ["(52.5,34)", "(52.5,43.15)", "(52.5,24.85)"]


def resume(erreurs):
    """Résume une liste d'erreurs en une ligne de texte.

    Parameters
    ----------
    erreurs : array_like
        Erreurs en mètres.

    Returns
    -------
    str
        Médiane, 90e centile et maximum.
    """
    erreurs = np.asarray(erreurs)
    mediane = np.median(erreurs)
    p90 = np.percentile(erreurs, 90)
    return f"médiane {mediane:.2f} m, p90 {p90:.2f} m, max {erreurs.max():.2f} m"


def distances(projection, points_px, points_m):
    """Distance entre les points projetés et leur vraie position.

    Parameters
    ----------
    projection : callable
        Fonction pixels (n, 2) -> mètres (n, 2).
    points_px, points_m : np.ndarray
        Points (n, 2) en pixels et leur position (n, 2) en mètres.

    Returns
    -------
    np.ndarray
        Distances (n,) en mètres.
    """
    return np.linalg.norm(projection(points_px) - points_m, axis=1)


def erreurs_pieds(projection, mot, gsr, images):
    """Distance entre les pieds MOT projetés et les positions GSR.

    Les joueurs MOT et GSR n'ont pas les mêmes identifiants : on les apparie au mieux
    (algorithme hongrois) image par image.

    Parameters
    ----------
    projection : callable
        Fonction pixels (n, 2) -> mètres (n, 2), repère coin.
    mot : np.ndarray
        Boîtes MOT (n, 10).
    gsr : dict
        {image: lignes GSR}, positions avec l'origine au centre.
    images : list of int
        Images à utiliser.

    Returns
    -------
    np.ndarray
        Erreurs en mètres.
    """
    erreurs = []
    for image in images:
        boites = mot[mot[:, 0] == image][:, 2:6]
        positions = projection(pieds(boites)) - [52.5, 34.0]
        verite = gsr[image][:, 9:11]
        couts = np.linalg.norm(positions[:, None] - verite[None], axis=2)
        lignes, colonnes = linear_sum_assignment(np.nan_to_num(couts, nan=1e6))
        erreurs.extend(couts[lignes, colonnes])
    return np.array(erreurs)


def main():
    parseur = argparse.ArgumentParser()
    parseur.add_argument("--config", default=str(RACINE / "configs/football.yaml"))
    parseur.add_argument("--videos", default=str(RACINE / "eval/videos.yaml"))
    parseur.add_argument("--match", default="128057", help="match de eval/videos.yaml")
    args = parseur.parse_args()

    cfg = charger_config(args.config, args.match)["calibration"]
    with open(args.videos, encoding="utf-8") as f:
        videos = yaml.safe_load(f)
    px, m = charger_points_calibration(str(RACINE / cfg["points"]))
    cles = list(lire_json(RACINE / cfg["points"]))
    # Ici on mesure la calibration fournie, plus celle du pipeline (type: points)
    table = charger_table({"calibration": {**cfg, "type": "soccertrack_v2"}})

    def fournie(points):
        return projeter(points, table)

    idx_cliquables = [cles.index(c) for c in CLIQUABLES]
    idx_coins = [cles.index(c) for c in COINS]
    idx_23 = [cles.index(c) for c in CLIQUABLES + CENTRE]
    non_vus_20 = [i for i in range(len(cles)) if i not in idx_cliquables]
    non_vus_23 = [i for i in range(len(cles)) if i not in idx_23]

    plaque_20 = plaque_mince(px[idx_cliquables], m[idx_cliquables])
    plaque_23 = plaque_mince(px[idx_23], m[idx_23])
    plaque_65 = plaque_mince(px, m)
    homographie_coins = homographie_4_points(px[idx_coins], m[idx_coins])

    def homographie_4(points):
        return appliquer_homographie(points, homographie_coins)

    erreurs_fournie = distances(fournie, px, m)

    print(f"## 1. Points non vus ({len(non_vus_20)} points, ajustement sur 20 cliquables)")
    print(f"- calibration fournie : {resume(erreurs_fournie[non_vus_20])}")
    print(
        "- plaque mince, 20 points cliquables : "
        + resume(distances(plaque_20, px[non_vus_20], m[non_vus_20]))
    )
    print(
        "- homographie 4 coins (image brute) : "
        + resume(distances(homographie_4, px[non_vus_20], m[non_vus_20]))
    )
    print(
        f"- plaque mince, 23 points (20 + centre) : "
        f"{resume(distances(plaque_23, px[non_vus_23], m[non_vus_23]))} "
        f"({len(non_vus_23)} non vus)"
    )
    print(f"- calibration fournie (mêmes {len(non_vus_23)} points) : ", end="")
    print(resume(erreurs_fournie[non_vus_23]))

    # Tirages au hasard : n points pour ajuster, les autres pour mesurer
    generateur = np.random.default_rng(0)
    for n in (10, 20, 30):
        medianes = []
        for _ in range(200):
            ajustement = generateur.choice(len(px), n, replace=False)
            test = np.setdiff1d(np.arange(len(px)), ajustement)
            plaque = plaque_mince(px[ajustement], m[ajustement])
            medianes.append(np.median(distances(plaque, px[test], m[test])))
        print(
            f"- plaque mince, {n} points au hasard (200 tirages) : médiane des médianes "
            f"{np.median(medianes):.2f} m, p90 {np.percentile(medianes, 90):.2f} m"
        )

    print("\n## 2. Pieds des joueurs (boîtes de la vérité MOT -> positions GSR)")
    verite = videos["matchs"][args.match]
    mot = charger_mot(str(RACINE / verite["mot"]))
    n_images_clip = int(mot[:, 0].max()) + 1
    gsr = charger_gsr(str(RACINE / verite["gsr_compact"]), 0, n_images_clip)
    images = list(range(0, n_images_clip, 50))
    print(f"({len(images)} images du clip, une toutes les 2 s)")
    methodes = [
        ("calibration fournie", fournie),
        ("plaque mince, 20 points cliquables", plaque_20),
        ("plaque mince, 23 points (20 + centre)", plaque_23),
        ("plaque mince, 65 points", plaque_65),
        ("homographie 4 coins (image brute)", homographie_4),
    ]
    for nom, projection in methodes:
        print(f"- {nom} : {resume(erreurs_pieds(projection, mot, gsr, images))}")


if __name__ == "__main__":
    main()
