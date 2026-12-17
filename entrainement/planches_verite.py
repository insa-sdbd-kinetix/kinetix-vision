"""Planches pour annoter le ballon au pixel sur des images tirées au hasard (SCRUM-203).

La vérité ballon de SoccerTrack v2 n'est fiable qu'aux événements, et à 1-2 m près : elle ne
départage plus nos détecteurs. On tire donc des images au hasard dans le clip MOT (exclu de
l'entraînement), on réunit les candidats de plusieurs détecteurs à faible confiance, et on
dessine des planches : à gauche la zone autour du ballon SoccerTrack (interpolé), à droite
les meilleurs candidats agrandis et numérotés. Une personne note ensuite, pour chaque image,
le numéro du candidat qui est le ballon (ou rien). `verite_pixel.py` relit ces notes.

Exemple :
    python entrainement/planches_verite.py --match 128057 --n 60 \
        --detecteur v3=donnees/modeles/essais/v3_e3.pt:320:640 \
        --sortie donnees/verite_pixel/128057
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from entrainement.etiquettes_ballon import arbre_inverse, metres_vers_pixels  # noqa: E402
from eval.chargeurs import charger_ballon  # noqa: E402
from vision.modules.ballon.ballon import empiler_temps  # noqa: E402
from vision.modules.joueurs.joueurs import detecter_tuiles, ids_ballon  # noqa: E402
from vision.modules.trajectoires.trajectoires import dans_terrain, pieds, projeter  # noqa: E402

ZONE = (500, 250)  # largeur, hauteur de la zone autour du ballon SoccerTrack, en pixels
VIGNETTE = 60  # côté d'une vignette de candidat, en pixels d'origine (affichée x2)
N_CANDIDATS = 8
LIGNES_PAR_PLANCHE = 5
ECART = 2  # détecteurs temporels (suffixe :temps) : images t-2, t, t+2


def fusionner(candidats, rayon=8.0):
    """Regroupe les candidats de plusieurs détecteurs qui désignent le même objet.

    Parameters
    ----------
    candidats : list of (x, y, conf, nom)
        Centre en pixels, confiance, nom du détecteur.
    rayon : float
        Distance en pixels sous laquelle deux candidats sont le même objet.

    Returns
    -------
    list of dict
        {"x", "y", "conf": {nom: conf}}, du plus confiant au moins confiant.
    """
    groupes = []
    for x, y, conf, nom in sorted(candidats, key=lambda c: -c[2]):
        for g in groupes:
            if np.hypot(g["x"] - x, g["y"] - y) < rayon:
                g["conf"][nom] = max(g["conf"].get(nom, 0.0), float(conf))
                break
        else:
            groupes.append({"x": float(x), "y": float(y), "conf": {nom: float(conf)}})
    return groupes


def decouper(image, cx, cy, largeur, hauteur):
    """Morceau de l'image centré sur (cx, cy), complété en noir au bord.

    Returns
    -------
    morceau : np.ndarray
    x0, y0 : int
        Coin haut gauche du morceau dans l'image.
    """
    x0, y0 = int(round(cx - largeur / 2)), int(round(cy - hauteur / 2))
    morceau = np.zeros((hauteur, largeur, 3), np.uint8)
    h, w = image.shape[:2]
    xa, ya, xb, yb = max(x0, 0), max(y0, 0), min(x0 + largeur, w), min(y0 + hauteur, h)
    if xa < xb and ya < yb:
        morceau[ya - y0 : yb - y0, xa - x0 : xb - x0] = image[ya:yb, xa:xb]
    return morceau, x0, y0


def ligne_planche(image, numero, gsr_px, groupes):
    """Une ligne de planche : zone SoccerTrack et vignettes numérotées."""
    zone, x0, y0 = decouper(image, gsr_px[0], gsr_px[1], *ZONE)
    zone = zone.copy()
    cv2.drawMarker(
        zone, (int(gsr_px[0] - x0), int(gsr_px[1] - y0)), (0, 0, 255), cv2.MARKER_CROSS, 10, 1
    )
    for k, g in enumerate(groupes, 1):
        px, py = int(g["x"] - x0), int(g["y"] - y0)
        if 0 <= px < ZONE[0] and 0 <= py < ZONE[1]:
            cv2.circle(zone, (px, py), 14, (0, 255, 255), 1)
            cv2.putText(zone, str(k), (px + 12, py - 12), 0, 0.5, (0, 255, 255), 1)
    cv2.putText(zone, f"image {numero}", (5, 18), 0, 0.6, (255, 255, 255), 2)
    cote = 2 * VIGNETTE
    droite = np.zeros((ZONE[1], 4 * cote, 3), np.uint8)
    for k, g in enumerate(groupes):
        vignette, _, _ = decouper(image, g["x"], g["y"], VIGNETTE, VIGNETTE)
        vignette = cv2.resize(vignette, (cote, cote), interpolation=cv2.INTER_CUBIC)
        cv2.putText(vignette, str(k + 1), (4, 18), 0, 0.6, (0, 255, 255), 2)
        ligne, colonne = divmod(k, 4)
        droite[ligne * cote : (ligne + 1) * cote, colonne * cote : (colonne + 1) * cote] = vignette
    rangee = np.hstack([zone, np.full((ZONE[1], 6, 3), 128, np.uint8), droite])
    return np.vstack([rangee, np.full((6, rangee.shape[1], 3), 128, np.uint8)])


def main():
    parseur = argparse.ArgumentParser()
    parseur.add_argument("--match", required=True)
    parseur.add_argument("--n", type=int, default=60)
    parseur.add_argument("--graine", type=int, default=0)
    parseur.add_argument("--fin", type=int, default=5976)
    parseur.add_argument("--detecteur", action="append", required=True)
    parseur.add_argument("--conf", type=float, default=0.02)
    parseur.add_argument("--config", default="configs/football.yaml")
    parseur.add_argument("--videos", default="eval/videos.yaml")
    parseur.add_argument("--sortie", required=True)
    args = parseur.parse_args()

    from ultralytics import YOLO

    from run import charger_config

    cfg = charger_config(args.config, args.match)
    verite = yaml.safe_load(open(args.videos, encoding="utf-8"))["matchs"][args.match]
    table = np.load(cfg["calibration"]["table"])
    arbre = arbre_inverse(table)
    longueur, largeur = cfg["terrain"]["longueur_m"], cfg["terrain"]["largeur_m"]
    centre = np.array([longueur / 2, largeur / 2])
    marge = cfg["filtre_hors_terrain"]["marge_m"]
    ballon = charger_ballon(verite["ballon"])
    trio = zip(ballon["image"], ballon["x_m"], ballon["y_m"], strict=True)
    gsr = {int(i): (x, y) for i, x, y in trio}

    detecteurs = []
    for texte in args.detecteur:
        nom, reste = texte.split("=", 1)
        morceaux = reste.split(":")
        chemin, taille, imgsz = morceaux[:3]
        temporel = len(morceaux) > 3 and morceaux[3] == "temps"
        modele = YOLO(chemin)
        detecteurs.append(
            (nom, modele, int(taille), int(imgsz), ids_ballon(modele.names), temporel)
        )

    rng = np.random.default_rng(args.graine)
    tirees = sorted(int(i) for i in rng.choice(np.arange(25, args.fin), args.n, replace=False))
    sortie = Path(args.sortie)
    sortie.mkdir(parents=True, exist_ok=True)

    video = cv2.VideoCapture(verite["source"])
    numero, lignes, fiches = 0, [], []
    voulues = {k + d for k in tirees for d in (-ECART, 0, ECART)}
    tampon = {}
    while numero <= tirees[-1] + ECART and video.grab():
        if numero in voulues:
            tampon[numero] = video.retrieve()[1]
        if numero - ECART in tirees:
            numero_image = numero - ECART
            image = tampon[numero_image]
            temps = empiler_temps(
                tampon.get(numero_image - ECART, image),
                image,
                tampon.get(numero_image + ECART, image),
            )
            candidats = []
            for nom, modele, taille, imgsz, ids, temporel in detecteurs:
                entree = temps if temporel else image
                boites = detecter_tuiles(
                    modele, entree, taille, 0.15, args.conf, classes={"b": ids}, imgsz=imgsz
                )["b"]
                if len(boites) == 0:
                    continue
                positions = projeter(pieds(boites[:, :4]), table)
                boites = boites[dans_terrain(positions, longueur, largeur, marge)]
                for x, y, w, h, conf in boites[:, :5]:
                    candidats.append((x + w / 2, y + h / 2, conf, nom))
            groupes = fusionner(candidats)[:N_CANDIDATS]
            point = np.array(gsr.get(numero_image, (0.0, 0.0))) + centre
            gsr_px = metres_vers_pixels(point[None], table, arbre)[0][0]
            lignes.append(ligne_planche(image, numero_image, gsr_px, groupes))
            fiches.append({"image": numero_image, "gsr_px": gsr_px.tolist(), "candidats": groupes})
        for vieux in [k for k in tampon if k < numero - 2 * ECART]:
            del tampon[vieux]
        numero += 1
    video.release()

    for k in range(0, len(lignes), LIGNES_PAR_PLANCHE):
        planche = np.vstack(lignes[k : k + LIGNES_PAR_PLANCHE])
        cv2.imwrite(str(sortie / f"planche_{k // LIGNES_PAR_PLANCHE:02d}.jpg"), planche)
    (sortie / "candidats.json").write_text(
        json.dumps({"match": args.match, "images": fiches}, indent=1) + "\n", encoding="utf-8"
    )
    print(len(fiches), "images ->", sortie)


if __name__ == "__main__":
    main()
