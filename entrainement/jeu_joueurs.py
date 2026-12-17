"""Jeu YOLO de joueurs à partir des clips MOT de SoccerTrack v2 (SCRUM-203).

Les clips MOT (4 min par match, `mot/clips/<match>.mp4`) ont une vraie boîte par joueur et par
image (`mot/<match>.txt`, arbitres non annotés). On prend une image sur `--pas`, on la coupe en
tuiles carrées de `--taille` pixels à pleine résolution, et on écrit les tuiles et leurs boîtes
(classe 0, nommée `person` comme dans COCO, pour que le pipeline la reconnaisse sans réglage).

Échelle : une tuile de 1024 px passée au modèle en 640 px est réduite de 0,625, exactement comme
l'image entière (4096 px) détectée en 2560 px par `run.py`. Le modèle s'entraîne donc à la taille
de joueur qu'il verra ensuite.

Matchs : split officiel du SoccerTrack Challenge 2025. Entraînement 117092, 118575, 118576,
118577, 118578, 128058 ; validation 117093, 132877 ; test 128057 (C1) et 132831 (C2), jamais ici.

Exemple :
    python entrainement/jeu_joueurs.py --sortie /tmp/kinetix/joueurs \
        --entrainement 117092 118575 --validation 117093
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vision.modules.joueurs.joueurs import positions_tuiles  # noqa: E402

TEST = {"128057", "132831"}  # C1 et C2 : jamais dans l'entraînement


def lire_mot(chemin):
    """Boîtes MOT d'un clip : {image: tableau (n, 4) x, y, largeur, hauteur}.

    Images numérotées à partir de 0 (voir eval/README.md).
    """
    brut = np.loadtxt(chemin, delimiter=",", ndmin=2)
    boites = {}
    for image in np.unique(brut[:, 0]).astype(int):
        boites[int(image)] = brut[brut[:, 0] == image, 2:6]
    return boites


def boites_tuile(boites, x0, y0, taille, part_min=0.4):
    """Boîtes coupées au bord de la tuile, en coordonnées de la tuile.

    Une boîte dont il reste moins de `part_min` de la surface est oubliée.

    Returns
    -------
    np.ndarray
        (k, 4) x, y, largeur, hauteur dans la tuile.
    """
    if len(boites) == 0:
        return np.zeros((0, 4))
    x1 = np.clip(boites[:, 0] - x0, 0, taille)
    y1 = np.clip(boites[:, 1] - y0, 0, taille)
    x2 = np.clip(boites[:, 0] + boites[:, 2] - x0, 0, taille)
    y2 = np.clip(boites[:, 1] + boites[:, 3] - y0, 0, taille)
    reste = (x2 - x1) * (y2 - y1)
    garde = (reste >= part_min * boites[:, 2] * boites[:, 3]) & (x2 - x1 >= 3) & (y2 - y1 >= 3)
    return np.stack([x1, y1, x2 - x1, y2 - y1], axis=1)[garde]


def lignes_yolo(boites, taille, classe=0):
    """Lignes YOLO (`classe cx cy w h`, normalisées)."""
    return [
        f"{classe} {(x + w / 2) / taille:.6f} {(y + h / 2) / taille:.6f} "
        f"{w / taille:.6f} {h / taille:.6f}"
        for x, y, w, h in boites
    ]


def ecrire_match(match, dossier_mot, sortie, partie, pas, taille, recouvrement):
    """Écrit les tuiles d'un match dans `sortie/images/<partie>` et `sortie/labels/<partie>`."""
    boites = lire_mot(Path(dossier_mot) / f"{match}.txt")
    video = cv2.VideoCapture(str(Path(dossier_mot) / "clips" / f"{match}.mp4"))
    images = Path(sortie) / "images" / partie
    labels = Path(sortie) / "labels" / partie
    images.mkdir(parents=True, exist_ok=True)
    labels.mkdir(parents=True, exist_ok=True)
    numero, n_tuiles = 0, 0
    while video.grab():
        if numero % pas == 0 and numero in boites:
            image = video.retrieve()[1]
            hauteur, largeur = image.shape[:2]
            ecart = int(taille * (1 - recouvrement))
            for y0 in positions_tuiles(hauteur, taille, ecart):
                for x0 in positions_tuiles(largeur, taille, ecart):
                    tuile = image[y0 : y0 + taille, x0 : x0 + taille]
                    dedans = boites_tuile(boites[numero], x0, y0, taille)
                    nom = f"j{match}_{numero:06d}_{x0:04d}_{y0:04d}"
                    cv2.imwrite(str(images / f"{nom}.jpg"), tuile, [cv2.IMWRITE_JPEG_QUALITY, 95])
                    texte = "\n".join(lignes_yolo(dedans, taille))
                    (labels / f"{nom}.txt").write_text(texte + "\n" if texte else "")
                    n_tuiles += 1
        numero += 1
    video.release()
    return n_tuiles


def main():
    parseur = argparse.ArgumentParser()
    parseur.add_argument("--sortie", required=True)
    parseur.add_argument("--mot", default="donnees/soccertrack_v2/mot", help="dossier MOT")
    parseur.add_argument("--entrainement", nargs="+", required=True)
    parseur.add_argument("--validation", nargs="+", required=True)
    parseur.add_argument("--pas", type=int, default=10, help="une image sur ... (entraînement)")
    parseur.add_argument("--pas-validation", type=int, default=50)
    parseur.add_argument("--taille", type=int, default=1024)
    parseur.add_argument("--recouvrement", type=float, default=0.2)
    args = parseur.parse_args()

    interdits = TEST & set(args.entrainement + args.validation)
    if interdits:
        raise SystemExit(f"Matchs de test interdits dans le jeu : {sorted(interdits)}")
    for partie, matchs, pas in (
        ("train", args.entrainement, args.pas),
        ("val", args.validation, args.pas_validation),
    ):
        for match in matchs:
            n = ecrire_match(
                match, args.mot, args.sortie, partie, pas, args.taille, args.recouvrement
            )
            print(partie, match, n, "tuiles", flush=True)
    racine = Path(args.sortie).resolve()
    (racine / "data.yaml").write_text(
        f"path: {racine}\ntrain: images/train\nval: images/val\nnames:\n  0: person\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
