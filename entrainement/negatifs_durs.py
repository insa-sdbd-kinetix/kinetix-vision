"""Négatifs durs pour le détecteur de ballon : ses fausses détections sur nos vidéos (SCRUM-203).

Sur la mi-temps complète, hors du clip MOT (extraits de mesure), une image sur `pas` : on
détecte les ballons, et une détection confiante loin de la position GSR du ballon (plus de
`distance_min_m`) est une fausse détection (point blanc du gazon, tribune, chaussure...).
On écrit une tuile autour d'elle, sans étiquette, si la position GSR du ballon est hors de la
tuile (avec une marge). Entre les événements, la position GSR est reconstruite : elle peut
être fausse de quelques mètres, d'où la grande distance minimale.

Exemple :
    python entrainement/negatifs_durs.py \
        donnees/soccertrack_v2/videos/132831/132831_panorama_1st_half.mp4 --match 132831 \
        --poids donnees/modeles/essais/v1_n.pt --sortie donnees/entrainement/durs_132831
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from entrainement.etiquettes_ballon import arbre_inverse, metres_vers_pixels  # noqa: E402
from entrainement.jeu_ballon import ecrire_tuile  # noqa: E402
from eval.chargeurs import charger_ballon  # noqa: E402
from vision.modules.joueurs.joueurs import detecter_tuiles, ids_ballon  # noqa: E402
from vision.modules.trajectoires.trajectoires import dans_terrain, pieds, projeter  # noqa: E402

FIN_CLIP = 5976


def fausses_detections(ballons, positions_m, ballon_m, distance_min_m, conf_min):
    """Indices des détections confiantes loin du vrai ballon.

    Parameters
    ----------
    ballons : np.ndarray
        Détections (m, 5).
    positions_m : np.ndarray
        Position terrain (m, 2) de chaque détection, même repère que `ballon_m`.
    ballon_m : array_like
        Position (2,) du ballon.
    distance_min_m, conf_min : float

    Returns
    -------
    np.ndarray
        Indices, du plus confiant au moins confiant.
    """
    if len(ballons) == 0:
        return np.zeros(0, dtype=int)
    loin = np.hypot(*(np.asarray(positions_m) - np.asarray(ballon_m)).T) > distance_min_m
    garde = np.flatnonzero(loin & (ballons[:, 4] >= conf_min))
    return garde[np.argsort(-ballons[garde, 4])]


def main():
    parseur = argparse.ArgumentParser()
    parseur.add_argument("video", help="vidéo de la mi-temps complète")
    parseur.add_argument("--match", required=True)
    parseur.add_argument("--poids", required=True)
    parseur.add_argument("--sortie", required=True)
    parseur.add_argument("--pas", type=int, default=25, help="une image sur `pas`")
    parseur.add_argument("--tuile-detection", type=int, default=320)
    parseur.add_argument("--imgsz", type=int, default=640)
    parseur.add_argument("--conf-min", type=float, default=0.25)
    parseur.add_argument("--distance-min-m", type=float, default=8.0)
    parseur.add_argument("--par-image", type=int, default=2)
    parseur.add_argument("--taille", type=int, default=320)
    parseur.add_argument("--config", default="configs/football.yaml")
    parseur.add_argument("--videos", default="eval/videos.yaml")
    parseur.add_argument("--graine", type=int, default=0)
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
    positions = {}
    for k, image in enumerate(ballon["image"]):
        p = np.array([ballon["x_m"][k], ballon["y_m"][k]], dtype=float)
        if image >= FIN_CLIP and image % args.pas == 0 and ballon["status"][k] != -1:
            if np.isfinite(p).all():
                positions[int(image)] = p + centre  # repère de la table (origine au coin)

    modele = YOLO(args.poids)
    classes = {"ballons": ids_ballon(modele.names)}
    rng = np.random.default_rng(args.graine)
    dossier_images = Path(args.sortie) / "images" / "train"
    dossier_labels = Path(args.sortie) / "labels" / "train"
    dossier_images.mkdir(parents=True, exist_ok=True)
    dossier_labels.mkdir(parents=True, exist_ok=True)
    vide = np.zeros((0, 4), np.float32)

    n_tuiles = 0
    video = cv2.VideoCapture(args.video)
    numero, derniere = 0, max(positions)
    while numero <= derniere and video.grab():
        if numero in positions:
            _, image = video.retrieve()
            hauteur, largeur_px = image.shape[:2]
            ballons = detecter_tuiles(
                modele,
                image,
                args.tuile_detection,
                0.15,
                args.conf_min,
                classes=classes,
                imgsz=args.imgsz,
            )["ballons"]
            pos = projeter(pieds(ballons[:, :4]), table)
            garde = dans_terrain(pos - centre, longueur, largeur, marge) if len(pos) else []
            ballons, pos = ballons[garde], pos[garde]
            vrai_px, _ = metres_vers_pixels([positions[numero]], table, arbre)
            vx, vy = vrai_px[0]
            choix = fausses_detections(
                ballons, pos, positions[numero], args.distance_min_m, args.conf_min
            )
            for j in choix[: args.par_image]:
                x, y, w, h = ballons[j, :4]
                x0 = int(
                    np.clip(
                        x + w / 2 - rng.integers(40, args.taille - 40), 0, largeur_px - args.taille
                    )
                )
                y0 = int(
                    np.clip(
                        y + h / 2 - rng.integers(40, args.taille - 40), 0, hauteur - args.taille
                    )
                )
                m = 80  # le vrai ballon ne doit pas être dans la tuile, même à 80 px près
                if x0 - m < vx < x0 + args.taille + m and y0 - m < vy < y0 + args.taille + m:
                    continue
                nom = f"dur{args.match}_{numero:06d}_{j}"
                ecrire_tuile(image, vide, x0, y0, args.taille, nom, dossier_images, dossier_labels)
                n_tuiles += 1
        numero += 1
        if numero % 10000 == 0:
            print(f"image {numero} : {n_tuiles} tuiles", flush=True)
    video.release()
    print(f"fin : {n_tuiles} négatifs durs -> {args.sortie}")


if __name__ == "__main__":
    main()
