"""Cherche un décalage temporel entre les positions GSR et la vidéo (boîtes MOT).

Exemple :
    python eval/decalage_gsr.py [--pas 10] [--max 25]

Pour chaque décalage d (de -max à +max images), on compare les pieds des boîtes MOT de
l'image k, projetés sur le terrain, aux positions GSR de l'image k + d. Le bon décalage est
celui qui donne la plus petite erreur médiane.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import yaml
from scipy.optimize import linear_sum_assignment

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE))
from eval.chargeurs import charger_gsr, charger_mot  # noqa: E402
from run import charger_config, charger_table  # noqa: E402
from vision.modules.trajectoires.trajectoires import pieds, projeter  # noqa: E402


def erreurs_appariees(positions, verite):
    """Distances entre deux nuages de points, après appariement optimal (algorithme hongrois).

    Parameters
    ----------
    positions : np.ndarray
        Positions (n, 2) en mètres.
    verite : np.ndarray
        Positions (m, 2) en mètres.

    Returns
    -------
    np.ndarray
        Distances des min(n, m) paires appariées.
    """
    couts = np.linalg.norm(positions[:, None] - verite[None], axis=2)
    couts = np.nan_to_num(couts, nan=1e6)
    lignes, colonnes = linear_sum_assignment(couts)
    return couts[lignes, colonnes]


def main():
    parseur = argparse.ArgumentParser()
    parseur.add_argument("--pas", type=int, default=10, help="une image sur `pas`")
    parseur.add_argument("--max", type=int, default=25, help="décalage maximal, en images")
    parseur.add_argument("--match", default="128057", help="match de eval/videos.yaml")
    args = parseur.parse_args()

    with open(RACINE / "eval/videos.yaml", encoding="utf-8") as f:
        videos = yaml.safe_load(f)
    verite = videos["matchs"][args.match]
    cfg = charger_config(RACINE / "configs/football.yaml", args.match)
    table = charger_table(cfg)
    mot = charger_mot(str(RACINE / verite["mot"]))
    n_images = int(mot[:, 0].max()) + 1
    gsr = charger_gsr(str(RACINE / verite["gsr_compact"]), 0, n_images + args.max)

    # Pieds MOT projetés (repère centre, comme le GSR), une image sur `pas`
    images = list(range(args.max, n_images - args.max, args.pas))
    pieds_mot = {}
    for image in images:
        boites = mot[mot[:, 0] == image][:, 2:6]
        pieds_mot[image] = projeter(pieds(boites), table) - [52.5, 34.0]

    print(f"{len(images)} images, une toutes les {args.pas}")
    print("décalage  erreur médiane (m)")
    resultats = {}
    for decalage in range(-args.max, args.max + 1):
        erreurs = []
        for image in images:
            verite = gsr[image + decalage][:, 9:11]
            erreurs.extend(erreurs_appariees(pieds_mot[image], verite))
        resultats[decalage] = float(np.median(erreurs))
        print(f"{decalage:+4d}      {resultats[decalage]:.3f}")

    meilleur = min(resultats, key=resultats.get)
    print(f"Meilleur décalage : {meilleur:+d} image(s), erreur médiane {resultats[meilleur]:.3f} m")
    print(f"(décalage 0 : {resultats[0]:.3f} m)")


if __name__ == "__main__":
    main()
