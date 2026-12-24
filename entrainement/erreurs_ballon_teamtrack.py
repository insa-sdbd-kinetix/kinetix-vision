"""Tuiles des erreurs du détecteur de ballon sur les clips TeamTrack d'entraînement (24/12).

Le détecteur actuel passe sur une image sur `--pas`, puis on garde :

- ses faux ballons (drapeau d'arbitre, chaussure, chasuble) : tuile sans étiquette ;
- les vrais ballons qu'il voit mal (très haut sur le ciel, flou) : deux tuiles étiquetées.

Un faux ballon qui ne bouge pas de tout le clip est laissé de côté : c'est souvent un vrai ballon de
réserve posé au bord du terrain, qui n'est pas annoté.

Exemple :
    python entrainement/erreurs_ballon_teamtrack.py /tmp/tt_mot donnees/entrainement/erreurs \
        --poids ballon_v5.pt --clips F_20200220_1_0030_0060
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from entrainement.jeu_ballon import boites_dans_tuile, lignes_yolo, placer_tuile  # noqa: E402
from vision.modules.joueurs.joueurs import detecter_tuiles, ids_ballon  # noqa: E402


def trier_candidats(candidats, vrai, rayon=30.0, conf_faux=0.1, conf_sure=0.25):
    """Faux ballons et vrai ballon mal vu d'une image.

    Parameters
    ----------
    candidats : np.ndarray
        Détections (n, 5) : x, y, largeur, hauteur, confiance.
    vrai : np.ndarray
        Boîte (4,) du ballon annoté.
    rayon : float, optional
        Distance entre centres en dessous de laquelle c'est le bon ballon, en pixels.
    conf_faux, conf_sure : float, optional
        Un faux compte au-dessus de `conf_faux` ; le vrai est mal vu en dessous de `conf_sure`.

    Returns
    -------
    faux : np.ndarray
        Détections (k, 5) fausses.
    mal_vu : bool
    """
    candidats = np.asarray(candidats, dtype=float).reshape(-1, 5)
    centres = candidats[:, :2] + candidats[:, 2:4] / 2
    proche = np.linalg.norm(centres - (vrai[:2] + vrai[2:4] / 2), axis=1) < rayon
    faux = candidats[~proche & (candidats[:, 4] > conf_faux)]
    return faux, not (candidats[proche, 4] > conf_sure).any()


def retirer_fixes(faux, rayon=6.0, part=0.3):
    """Retire de {image: faux (k, 5)} ce qui reste au même endroit dans `part` des images."""
    points = {n: f[:, :2] + f[:, 2:4] / 2 for n, f in faux.items()}
    gardes = {}
    for n, f in faux.items():
        vus = np.zeros(len(f))
        for autres in points.values():
            if len(autres) and len(f):
                ecarts = np.linalg.norm(points[n][:, None] - autres[None], axis=2)
                vus += ecarts.min(axis=1) < rayon
        gardes[n] = f[vus / max(len(faux), 1) < part]
    return gardes


def traiter_clip(modele, dossier, clip, sortie, taille, pas, rng):
    """Écrit les tuiles d'erreur d'un clip ; rend (faux ballons, ballons mal vus)."""
    ballon = {
        int(ligne[0]): ligne[1:5]
        for ligne in np.loadtxt(Path(dossier) / "ballon" / f"{clip}.txt", ndmin=2)
    }
    classes = {"ballons": ids_ballon(modele.names)}
    images, faux, mal_vus = {}, {}, []
    video = cv2.VideoCapture(str(Path(dossier) / "clips" / f"{clip}.mp4"))
    numero = 0
    while video.grab():
        if numero % pas == 0 and numero in ballon:
            image = video.retrieve()[1]
            candidats = detecter_tuiles(
                modele, image, taille, 0.15, 0.05, classes=classes, imgsz=640, precision=16
            )["ballons"]
            faux[numero], mal_vu = trier_candidats(candidats, ballon[numero])
            images[numero] = image
            if mal_vu:
                mal_vus.append(numero)
        numero += 1
    video.release()

    for nom in ("images", "labels"):
        (Path(sortie) / nom / "train").mkdir(parents=True, exist_ok=True)
    comptes = [0, 0]
    faux = retirer_fixes(faux)
    for numero, image in images.items():
        hauteur, largeur = image.shape[:2]
        vrai = ballon[numero][None]
        cibles = [(f[:4], 0) for f in faux[numero][np.argsort(-faux[numero][:, 4])][:4]]
        cibles += [(ballon[numero], 1)] * (2 if numero in mal_vus else 0)
        for k, (boite, sorte) in enumerate(cibles):
            x0, y0 = placer_tuile(boite, taille, largeur, hauteur, rng)
            nom = f"err_{clip}_{numero:04d}_{k}"
            chemin = Path(sortie) / "images/train" / f"{nom}.jpg"
            tuile = image[y0 : y0 + taille, x0 : x0 + taille]
            cv2.imwrite(str(chemin), tuile, [cv2.IMWRITE_JPEG_QUALITY, 95])
            lignes = lignes_yolo(boites_dans_tuile(vrai, x0, y0, taille), taille)
            (Path(sortie) / "labels/train" / f"{nom}.txt").write_text("\n".join(lignes))
            comptes[sorte] += 1
    return comptes


def main():
    parseur = argparse.ArgumentParser(description=__doc__)
    parseur.add_argument("dossier", help="sortie de preparer_teamtrack.py")
    parseur.add_argument("sortie")
    parseur.add_argument("--poids", required=True)
    parseur.add_argument("--clips", nargs="+", required=True)
    parseur.add_argument("--taille", type=int, default=320)
    parseur.add_argument("--pas", type=int, default=12)
    args = parseur.parse_args()

    from ultralytics import YOLO

    modele = YOLO(args.poids)
    rng = np.random.default_rng(0)
    for clip in args.clips:
        comptes = traiter_clip(modele, args.dossier, clip, args.sortie, args.taille, args.pas, rng)
        print(
            f"{clip} : {comptes[0]} faux ballons, {comptes[1]} tuiles de ballon mal vu", flush=True
        )


if __name__ == "__main__":
    main()
