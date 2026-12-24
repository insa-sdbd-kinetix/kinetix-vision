"""Tuiles « ballon » à partir des clips TeamTrack préparés par `preparer_teamtrack.py` (24/12).

Le ballon y est annoté à la main sur chaque image, aussi flou, en l'air ou à moitié caché. Pour une
image sur `--pas` : une tuile de `--taille` pixels qui contient le ballon, placée au hasard, et
une fois sur deux une tuile sans ballon autour d'un joueur (têtes, chaussures, lignes).

Exemple :
    python entrainement/tuiles_ballon_teamtrack.py /tmp/tt_mot donnees/entrainement/ballon_tt \
        --train F_20200220_1_0030_0060 --val F_20220220_1_1800_1830
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from entrainement.jeu_ballon import boites_dans_tuile, lignes_yolo, placer_tuile  # noqa: E402


def ecrire_clip(dossier, clip, sortie, partie, taille, pas, rng):
    """Écrit les tuiles d'un clip ; rend (avec ballon, sans ballon)."""
    ballon = {
        int(ligne[0]): ligne[1:5]
        for ligne in np.loadtxt(Path(dossier) / "ballon" / f"{clip}.txt", ndmin=2)
    }
    joueurs = np.loadtxt(Path(dossier) / f"{clip}.txt", delimiter=",", ndmin=2)
    numeros_joueurs = np.unique(joueurs[:, 0])
    for nom in ("images", "labels"):
        (Path(sortie) / nom / partie).mkdir(parents=True, exist_ok=True)
    video = cv2.VideoCapture(str(Path(dossier) / "clips" / f"{clip}.mp4"))
    numero, avec, sans = 0, 0, 0
    while video.grab():
        if numero % pas == 0 and numero in ballon:
            image = video.retrieve()[1]
            hauteur, largeur = image.shape[:2]
            boites = ballon[numero][None]
            coins = [placer_tuile(boites[0], taille, largeur, hauteur, rng)]
            if rng.random() < 0.5:
                proche = numeros_joueurs[np.abs(numeros_joueurs - numero).argmin()]
                boite = rng.choice(joueurs[joueurs[:, 0] == proche, 2:6])
                coins.append(placer_tuile(boite, taille, largeur, hauteur, rng))
            for k, (x0, y0) in enumerate(coins):
                dedans = boites_dans_tuile(boites, x0, y0, taille)
                if k and len(boites_dans_tuile(boites, x0, y0, taille, part_min=0.0)):
                    continue
                nom = f"tt_{clip}_{numero:04d}_{k}"
                tuile = image[y0 : y0 + taille, x0 : x0 + taille]
                chemin = Path(sortie) / "images" / partie / f"{nom}.jpg"
                cv2.imwrite(str(chemin), tuile, [cv2.IMWRITE_JPEG_QUALITY, 95])
                texte = "\n".join(lignes_yolo(dedans, taille))
                (Path(sortie) / "labels" / partie / f"{nom}.txt").write_text(texte)
                avec += len(dedans) > 0
                sans += len(dedans) == 0
        numero += 1
    video.release()
    return avec, sans


def main():
    parseur = argparse.ArgumentParser(description=__doc__)
    parseur.add_argument("dossier")
    parseur.add_argument("sortie")
    parseur.add_argument("--train", nargs="+", default=[])
    parseur.add_argument("--val", nargs="+", default=[])
    parseur.add_argument("--taille", type=int, default=320)
    parseur.add_argument("--pas", type=int, default=3)
    args = parseur.parse_args()
    rng = np.random.default_rng(0)
    for partie, clips in (("train", args.train), ("val", args.val)):
        for clip in clips:
            comptes = ecrire_clip(
                args.dossier, clip, args.sortie, partie, args.taille, args.pas, rng
            )
            print(partie, clip, *comptes, flush=True)


if __name__ == "__main__":
    main()
