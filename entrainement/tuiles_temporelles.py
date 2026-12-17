"""Tuiles « temporelles » pour un détecteur de ballon à 3 images (SCRUM-203).

La caméra de SoccerTrack v2 est fixe : entre les images t-ecart, t et t+ecart, un ballon qui
bouge se déplace, alors que les points blancs du gazon, les plaques d'égout et les ballons
de réserve posés au bord ne bougent pas. On met donc dans les 3 canaux d'une tuile les
niveaux de gris des images t-ecart, t et t+ecart (principe de TrackNet) : un objet immobile
reste gris, un objet qui bouge laisse une trace colorée. Le détecteur se règle ensuite comme
un YOLO ordinaire, sans changer son architecture.

Les tuiles déjà étiquetées (jeu v3) ne gardent pas leur position dans l'image : on la
retrouve par corrélation (d'abord à 1/4 de la résolution, puis au pixel près), on relit les
images voisines et on écrit la tuile temporelle en PNG avec les mêmes étiquettes. Les tuiles
des jeux externes (sans images voisines) ont leurs 3 canaux égaux : ballon immobile.

Exemple (une tranche d'images d'un match, à lancer en parallèle) :
    python entrainement/tuiles_temporelles.py --liste donnees/entrainement/ballon_v3/train.txt \
        --match 128057 --video donnees/soccertrack_v2/videos/128057/128057_panorama_1st_half.mp4 \
        --debut 6000 --fin 14000 --sortie donnees/entrainement/ballon_t
"""

import argparse
import re
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vision.modules.ballon.ballon import empiler_temps  # noqa: E402

MOTIF = re.compile(r"^[a-z]+(\d{6})_(\d{6})")
REDUCTION = 4  # facteur de la recherche grossière


def retrouver_tuile(gris_image, gris_tuile, gris_reduite=None):
    """Position (x0, y0) d'une tuile découpée dans l'image, et l'erreur de correspondance.

    Parameters
    ----------
    gris_image : np.ndarray
        Image entière en niveaux de gris.
    gris_tuile : np.ndarray
        Tuile en niveaux de gris (même échelle, éventuellement recompressée en JPEG).
    gris_reduite : np.ndarray or None
        Image réduite de `REDUCTION`, si elle est déjà calculée.

    Returns
    -------
    x0, y0 : int
    erreur : float
        Écart absolu moyen (0-255) entre la tuile et l'image à cette position.
    """
    if gris_reduite is None:
        gris_reduite = cv2.resize(
            gris_image, None, fx=1 / REDUCTION, fy=1 / REDUCTION, interpolation=cv2.INTER_AREA
        )
    petite = cv2.resize(
        gris_tuile, None, fx=1 / REDUCTION, fy=1 / REDUCTION, interpolation=cv2.INTER_AREA
    )
    score = cv2.matchTemplate(gris_reduite, petite, cv2.TM_SQDIFF)
    _, _, (gx, gy), _ = cv2.minMaxLoc(score)
    h, w = gris_tuile.shape
    marge = REDUCTION + 2
    xa, ya = max(gx * REDUCTION - marge, 0), max(gy * REDUCTION - marge, 0)
    xb = min(gx * REDUCTION + marge + w, gris_image.shape[1])
    yb = min(gy * REDUCTION + marge + h, gris_image.shape[0])
    fenetre = gris_image[ya:yb, xa:xb]
    if fenetre.shape[0] < h or fenetre.shape[1] < w:
        return 0, 0, 255.0
    score = cv2.matchTemplate(fenetre, gris_tuile, cv2.TM_SQDIFF)
    _, _, (fx, fy), _ = cv2.minMaxLoc(score)
    x0, y0 = xa + fx, ya + fy
    erreur = float(np.abs(gris_image[y0 : y0 + h, x0 : x0 + w].astype(int) - gris_tuile).mean())
    return x0, y0, erreur


def lire_liste(chemin, match):
    """Tuiles de la liste qui viennent de ce match, groupées par numéro d'image.

    Returns
    -------
    dict
        {numéro d'image: [chemin de la tuile, ...]}
    """
    groupes = {}
    for ligne in Path(chemin).read_text(encoding="utf-8").split():
        nom = Path(ligne).name
        trouve = MOTIF.match(nom)
        if trouve and trouve.group(1) == match:
            groupes.setdefault(int(trouve.group(2)), []).append(Path(ligne))
    return groupes


def chemin_etiquette(chemin_image):
    """Fichier d'étiquettes YOLO d'une image (dossier images -> labels)."""
    parties = list(chemin_image.parts)
    i = len(parties) - 1 - parties[::-1].index("images")
    parties[i] = "labels"
    return Path(*parties).with_suffix(".txt")


def main():
    parseur = argparse.ArgumentParser()
    parseur.add_argument("--liste", required=True, help="train.txt du jeu d'origine")
    parseur.add_argument("--match", help="match à traiter ; sans --match : jeux externes")
    parseur.add_argument("--video")
    parseur.add_argument("--debut", type=int, default=0)
    parseur.add_argument("--fin", type=int, default=10**9)
    parseur.add_argument("--ecart", type=int, default=2)
    parseur.add_argument("--erreur-max", type=float, default=6.0)
    parseur.add_argument("--sortie", required=True)
    args = parseur.parse_args()

    images = Path(args.sortie) / "images"
    labels = Path(args.sortie) / "labels"
    images.mkdir(parents=True, exist_ok=True)
    labels.mkdir(parents=True, exist_ok=True)

    def ecrire(tuile, source):
        cv2.imwrite(str(images / f"{source.stem}.png"), tuile)
        etiquette = chemin_etiquette(source)
        texte = etiquette.read_text() if etiquette.exists() else ""
        (labels / f"{source.stem}.txt").write_text(texte)

    if args.match is None:
        # Jeux externes : pas d'images voisines, 3 canaux égaux
        n = 0
        for ligne in Path(args.liste).read_text(encoding="utf-8").split():
            source = Path(ligne)
            if MOTIF.match(source.name):
                continue
            gris = cv2.cvtColor(cv2.imread(str(source)), cv2.COLOR_BGR2GRAY)
            ecrire(empiler_temps(gris, gris, gris), source)
            n += 1
        print(n, "tuiles externes")
        return

    groupes = {
        k: v for k, v in lire_liste(args.liste, args.match).items() if args.debut <= k < args.fin
    }
    if not groupes:
        return
    besoins = sorted(groupes)
    video = cv2.VideoCapture(args.video)
    premier = max(besoins[0] - args.ecart, 0)
    video.set(cv2.CAP_PROP_POS_FRAMES, premier)
    tampon = {}
    numero, ecrites, rejetees = premier, 0, 0
    voulues = {k + d for k in besoins for d in (-args.ecart, 0, args.ecart)}
    while numero <= besoins[-1] + args.ecart and video.grab():
        if numero in voulues:
            _, image = video.retrieve()
            tampon[numero] = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        centre = numero - args.ecart
        if centre in groupes and all(centre + d in tampon for d in (-args.ecart, 0, args.ecart)):
            gris = tampon[centre]
            reduite = cv2.resize(
                gris, None, fx=1 / REDUCTION, fy=1 / REDUCTION, interpolation=cv2.INTER_AREA
            )
            for source in groupes[centre]:
                tuile = cv2.cvtColor(cv2.imread(str(source)), cv2.COLOR_BGR2GRAY)
                x0, y0, erreur = retrouver_tuile(gris, tuile, reduite)
                if erreur > args.erreur_max:
                    rejetees += 1
                    continue
                h, w = tuile.shape
                morceaux = [
                    tampon[centre + d][y0 : y0 + h, x0 : x0 + w]
                    for d in (-args.ecart, 0, args.ecart)
                ]
                ecrire(empiler_temps(*morceaux), source)
                ecrites += 1
        for vieux in [k for k in tampon if k < numero - 2 * args.ecart]:
            del tampon[vieux]
        numero += 1
    video.release()
    print(args.match, args.debut, args.fin, "écrites", ecrites, "rejetées", rejetees)


if __name__ == "__main__":
    main()
