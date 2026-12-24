"""Étiquettes ballon tirées d'un résultat complet du pipeline (24/12).

Le détecteur de ballon n'avait appris que sur 2 matchs de SoccerTrack v2. Sur les autres, le
pipeline entier sert de professeur : deux détecteurs, puis la trajectoire. Une image où le ballon
est peu visible est étiquetée quand la trajectoire qui l'entoure est longue et sûre. Les candidats
loin de ce ballon sûr (point blanc, chaussure) donnent des tuiles sans ballon.

Exemple :
    python entrainement/etiquettes_resultat.py clips/118575.mp4 --resultat m118575.json \
        --detections donnees/cache/detections/118575_....npz --sortie donnees/entrainement/r118575
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from entrainement.etiquettes_trajectoire import chaines_sures  # noqa: E402
from entrainement.jeu_ballon import ecrire_tuile, placer_tuile  # noqa: E402
from eval.chargeurs import lire_json  # noqa: E402


def ballons_du_resultat(resultat):
    """{image: (boîte (5,), interpolé)} du ballon, d'après un result.json."""
    return {
        image["frame_index"]: (
            np.array([*objet["video_bbox_px"], objet["confidence"] or 0.0]),
            objet["state"] != "detected",
        )
        for image in resultat["frames"]
        for objet in image["objects"]
        if objet["type"] == "ball"
    }


def pire_faux(candidats, ballon, conf_min, distance_min):
    """Candidat le plus confiant loin du vrai ballon, ou None.

    Parameters
    ----------
    candidats : np.ndarray
        Boîtes (n, 5) avec confiance.
    ballon : np.ndarray
        Boîte (5,) du vrai ballon.
    conf_min : float
    distance_min : float
        Écart minimal en pixels : en dessous, c'est peut-être le même ballon.
    """
    if not len(candidats):
        return None
    ecarts = candidats[:, :2] + candidats[:, 2:4] / 2 - ballon[:2] - ballon[2:4] / 2
    loin = candidats[(candidats[:, 4] >= conf_min) & (np.abs(ecarts).max(axis=1) >= distance_min)]
    return loin[loin[:, 4].argmax()] if len(loin) else None


def main():
    parseur = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parseur.add_argument("video")
    parseur.add_argument("--resultat", required=True)
    parseur.add_argument("--detections", required=True, help="cache de run.py --cache-detections")
    parseur.add_argument("--sortie", required=True)
    parseur.add_argument("--longueur-min", type=int, default=12, help="détections par trajectoire")
    parseur.add_argument("--conf-moyenne-min", type=float, default=0.45)
    parseur.add_argument("--pas", type=int, default=4, help="une image sûre sur `pas`")
    parseur.add_argument("--conf-faux", type=float, default=0.15)
    parseur.add_argument("--taille", type=int, default=320)
    args = parseur.parse_args()

    trajectoire = ballons_du_resultat(lire_json(args.resultat))
    sures = chaines_sures(trajectoire, args.longueur_min, args.conf_moyenne_min)
    gardees = dict(sorted(sures.items())[:: args.pas])
    dossiers = [Path(args.sortie) / genre / "train" for genre in ("images", "labels")]
    for dossier in dossiers:
        dossier.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    nom = Path(args.video).stem
    video, numero, n_faux = cv2.VideoCapture(args.video), 0, 0
    with np.load(args.detections) as cache:
        while video.grab():
            if numero in gardees:
                _, image = video.retrieve()
                hauteur, largeur = image.shape[:2]
                ballon = gardees[numero]
                faux = pire_faux(cache[f"b{numero}"], ballon, args.conf_faux, args.taille)
                tuiles = [("", ballon)] + ([] if faux is None else [("_faux", faux)])
                for suffixe, boite in tuiles:
                    x0, y0 = placer_tuile(boite[:4], args.taille, largeur, hauteur, rng)
                    ecrire_tuile(
                        image,
                        ballon[None, :4],
                        x0,
                        y0,
                        args.taille,
                        f"r{nom}_{numero:06d}{suffixe}",
                        *dossiers,
                    )
                n_faux += faux is not None
            numero += 1
    video.release()
    print(f"{nom} : {len(gardees)} tuiles avec ballon, {n_faux} sans -> {args.sortie}")


if __name__ == "__main__":
    main()
