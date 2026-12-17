"""Étiquettes ballon par auto-apprentissage sur nos vidéos : trajectoires sûres (SCRUM-203).

Les pseudo-étiquettes aux événements (`pseudo_etiquettes.py`) ne couvrent que ~15 % des
événements. Ici, sur la mi-temps complète hors du clip MOT, on prend des fenêtres de
`duree` images toutes les `periode` images. Le détecteur donne les candidats, on retire les
candidats hors terrain et immobiles, et on cherche les trajectoires
(`ballon.trajectoire_ballon`). Seules les détections d'une trajectoire longue (au moins
`longueur_min` détections) et confiante (confiance moyenne d'au moins `conf_moyenne_min`)
deviennent des étiquettes : un faux ballon (point blanc, lettre peinte) ne bouge pas comme le
ballon. Une détection sur `pas_tuile` est gardée, pour éviter les doublons.

Exemple :
    python entrainement/etiquettes_trajectoire.py \
        donnees/soccertrack_v2/videos/132831/132831_panorama_1st_half.mp4 --match 132831 \
        --poids donnees/modeles/essais/v2a_e27.pt --sortie donnees/entrainement/traj_132831
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from entrainement.jeu_ballon import ecrire_tuile, placer_tuile  # noqa: E402
from vision.modules.ballon.ballon import retirer_immobiles, trajectoire_ballon  # noqa: E402
from vision.modules.joueurs.joueurs import detecter_tuiles, ids_ballon  # noqa: E402
from vision.modules.trajectoires.trajectoires import dans_terrain, pieds, projeter  # noqa: E402

FIN_CLIP = 5976


def chaines_sures(trajectoire, longueur_min, conf_moyenne_min):
    """Détections (non interpolées) des trajectoires longues et confiantes.

    Parameters
    ----------
    trajectoire : dict
        {numéro: (boîte (5,), interpolé)}, sortie de `trajectoire_ballon`.
    longueur_min : int
        Nombre minimal de détections dans une suite.
    conf_moyenne_min : float

    Returns
    -------
    dict
        {numéro: boîte (5,)}.

    Notes
    -----
    Une suite = images consécutives de la trajectoire (détectées ou interpolées).
    """
    gardees = {}
    numeros = sorted(trajectoire)
    debut = 0
    for k in range(1, len(numeros) + 1):
        if k < len(numeros) and numeros[k] == numeros[k - 1] + 1:
            continue
        suite = numeros[debut:k]
        detectees = {n: trajectoire[n][0] for n in suite if not trajectoire[n][1]}
        if len(detectees) >= longueur_min:
            if np.mean([b[4] for b in detectees.values()]) >= conf_moyenne_min:
                gardees.update(detectees)
        debut = k
    return gardees


def main():
    parseur = argparse.ArgumentParser()
    parseur.add_argument("video", help="vidéo de la mi-temps complète")
    parseur.add_argument("--match", required=True)
    parseur.add_argument("--poids", required=True)
    parseur.add_argument("--sortie", required=True)
    parseur.add_argument("--periode", type=int, default=500, help="une fenêtre toutes les ...")
    parseur.add_argument("--duree", type=int, default=50, help="images par fenêtre")
    parseur.add_argument("--tuile-detection", type=int, default=320)
    parseur.add_argument("--imgsz", type=int, default=640)
    parseur.add_argument("--conf", type=float, default=0.1)
    parseur.add_argument("--longueur-min", type=int, default=8)
    parseur.add_argument("--conf-moyenne-min", type=float, default=0.5)
    parseur.add_argument("--pas-tuile", type=int, default=3)
    parseur.add_argument("--taille", type=int, default=320)
    parseur.add_argument("--config", default="configs/football.yaml")
    parseur.add_argument("--graine", type=int, default=0)
    parseur.add_argument("--debut", type=int, default=FIN_CLIP, help="1re image (tranche)")
    parseur.add_argument("--fin", type=int, default=None, help="image de fin, exclue (tranche)")
    args = parseur.parse_args()

    from ultralytics import YOLO

    from run import charger_config

    cfg = charger_config(args.config, args.match)
    table = np.load(cfg["calibration"]["table"])
    longueur, largeur = cfg["terrain"]["longueur_m"], cfg["terrain"]["largeur_m"]
    centre = np.array([longueur / 2, largeur / 2])
    marge = cfg["filtre_hors_terrain"]["marge_m"]
    reglages = cfg["ballon"]

    modele = YOLO(args.poids)
    classes = {"ballons": ids_ballon(modele.names)}
    rng = np.random.default_rng(args.graine)
    dossier_images = Path(args.sortie) / "images" / "train"
    dossier_labels = Path(args.sortie) / "labels" / "train"
    dossier_images.mkdir(parents=True, exist_ok=True)
    dossier_labels.mkdir(parents=True, exist_ok=True)

    def traiter(fenetre):
        """Trajectoires de la fenêtre, puis tuiles des détections sûres."""
        numeros = [n for n, _, _ in fenetre]
        candidats, _ = retirer_immobiles([c for _, _, c in fenetre], **reglages["immobiles"])
        trajectoire = trajectoire_ballon(numeros, candidats, reglages["trajectoire"])
        sures = chaines_sures(trajectoire, args.longueur_min, args.conf_moyenne_min)
        images = {n: im for n, im, _ in fenetre}
        n_ecrites = 0
        for i, (n, boite) in enumerate(sorted(sures.items())):
            if i % args.pas_tuile:
                continue
            image = images[n]
            hauteur, largeur_px = image.shape[:2]
            b = boite[None, :4]
            x0, y0 = placer_tuile(b[0], args.taille, largeur_px, hauteur, rng)
            ecrire_tuile(
                image,
                b,
                x0,
                y0,
                args.taille,
                f"traj{args.match}_{n:06d}",
                dossier_images,
                dossier_labels,
            )
            n_ecrites += 1
        return n_ecrites

    video = cv2.VideoCapture(args.video)
    fenetre, numero, n_tuiles, n_fenetres = [], 0, 0, 0
    while video.grab():
        if args.fin is not None and numero >= args.fin:
            break
        if numero >= max(args.debut, FIN_CLIP) and numero % args.periode < args.duree:
            _, image = video.retrieve()
            ballons = detecter_tuiles(
                modele,
                image,
                args.tuile_detection,
                0.15,
                args.conf,
                classes=classes,
                imgsz=args.imgsz,
            )["ballons"]
            if len(ballons):
                pos = projeter(pieds(ballons[:, :4]), table) - centre
                ballons = ballons[dans_terrain(pos, longueur, largeur, marge)]
            fenetre.append((numero, image, ballons))
        elif fenetre:
            n_tuiles += traiter(fenetre)
            n_fenetres += 1
            fenetre = []
            if n_fenetres % 20 == 0:
                print(f"image {numero} : {n_fenetres} fenêtres, {n_tuiles} tuiles", flush=True)
        numero += 1
    if fenetre:
        n_tuiles += traiter(fenetre)
    video.release()
    print(f"fin : {n_fenetres} fenêtres, {n_tuiles} tuiles avec ballon -> {args.sortie}")


if __name__ == "__main__":
    main()
