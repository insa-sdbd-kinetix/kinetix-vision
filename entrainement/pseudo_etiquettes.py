"""Étiquettes ballon sur nos propres vidéos (SoccerTrack v2), justes au pixel (SCRUM-203).

La position GSR du ballon est fausse de 1 à 2 m (journal du 16/12) : elle ne peut pas servir
de boîte. Mais elle dit où chercher. Aux images d'événements de la mi-temps complète, un
détecteur de ballon donne des candidats (tuiles agrandies, seuil bas) ; on garde le candidat
le plus confiant à moins de `rayon_m` de la position GSR. La boîte vient du détecteur (juste
au pixel), la position GSR sert de contrôle. On suit ensuite ce ballon sur quelques images
avant et après (candidat le plus proche, à moins de `saut_px`), pour avoir plus d'exemples.

Le clip MOT (images 0-5975, extraits de mesure V1-V5, C1, C2) est exclu.
Sortie : tuiles de `taille` px au format YOLO, comme entrainement/jeu_ballon.py.

Exemple :
    python entrainement/pseudo_etiquettes.py \
        donnees/soccertrack_v2/videos/128057/128057_panorama_1st_half.mp4 --match 128057 \
        --poids donnees/modeles/soccana/Model/weights/best.pt \
        --sortie donnees/entrainement/pseudo_128057
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from entrainement.jeu_ballon import ecrire_tuile, placer_tuile  # noqa: E402
from eval.chargeurs import charger_ballon, charger_evenements  # noqa: E402
from vision.modules.joueurs.joueurs import detecter_tuiles, ids_ballon  # noqa: E402
from vision.modules.trajectoires.trajectoires import pieds, projeter  # noqa: E402

FIN_CLIP = 5976  # images 0-5975 : clip MOT, où sont tous les extraits de mesure


def choisir_pres_de(candidats, positions_m, cible_m, rayon_m):
    """Candidat le plus confiant à moins de `rayon_m` de la cible.

    Parameters
    ----------
    candidats : np.ndarray
        Candidats (m, 5) : x, y, largeur, hauteur, confiance.
    positions_m : np.ndarray
        Position terrain (m, 2) de chaque candidat (même repère que la cible).
    cible_m : array_like
        Position (2,) attendue.
    rayon_m : float

    Returns
    -------
    int or None
        Indice du candidat gardé.
    """
    if len(candidats) == 0:
        return None
    ecarts = np.hypot(*(np.asarray(positions_m) - np.asarray(cible_m)).T)
    proches = np.flatnonzero(ecarts < rayon_m)
    if len(proches) == 0:
        return None
    return int(proches[np.argmax(candidats[proches, 4])])


def suivre_voisin(candidats, boite, saut_px, conf_min):
    """Candidat qui prolonge la boîte d'une image voisine (centre à moins de `saut_px`).

    Returns
    -------
    int or None
    """
    if len(candidats) == 0:
        return None
    centre = boite[:2] + boite[2:4] / 2
    centres = candidats[:, :2] + candidats[:, 2:4] / 2
    ecarts = np.hypot(*(centres - centre).T)
    possibles = np.flatnonzero((ecarts < saut_px) & (candidats[:, 4] >= conf_min))
    if len(possibles) == 0:
        return None
    return int(possibles[np.argmin(ecarts[possibles])])


def main():
    parseur = argparse.ArgumentParser()
    parseur.add_argument("video", help="vidéo de la mi-temps complète")
    parseur.add_argument("--match", required=True)
    parseur.add_argument("--poids", required=True, help="détecteur de ballon (YOLO)")
    parseur.add_argument("--sortie", required=True)
    parseur.add_argument("--tuile-detection", type=int, default=640)
    parseur.add_argument("--imgsz", type=int, default=1280)
    parseur.add_argument("--conf", type=float, default=0.05)
    parseur.add_argument("--conf-min", type=float, default=0.15, help="seuil pour l'étiquette")
    parseur.add_argument("--rayon-m", type=float, default=2.5)
    parseur.add_argument("--voisins", type=int, default=3, help="images suivies avant/après")
    parseur.add_argument("--saut-px", type=float, default=25.0)
    parseur.add_argument("--taille", type=int, default=320, help="tuiles du jeu d'entraînement")
    parseur.add_argument("--negatives", type=float, default=0.5)
    parseur.add_argument("--config", default="configs/football.yaml")
    parseur.add_argument("--videos", default="eval/videos.yaml")
    parseur.add_argument("--graine", type=int, default=0)
    args = parseur.parse_args()

    from ultralytics import YOLO

    from run import charger_config

    cfg = charger_config(args.config, args.match)
    videos = yaml.safe_load(open(args.videos, encoding="utf-8"))
    verite = videos["matchs"][args.match]
    table = np.load(cfg["calibration"]["table"])
    centre = np.array([cfg["terrain"]["longueur_m"] / 2, cfg["terrain"]["largeur_m"] / 2])

    ballon = charger_ballon(verite["ballon"])
    position = {int(i): k for k, i in enumerate(ballon["image"])}
    evenements = {}
    for evenement in charger_evenements(verite["evenements"]):
        image = evenement["image"]
        k = position.get(image)
        if image < FIN_CLIP or k is None or ballon["status"][k] == -1:
            continue
        cible = np.array([ballon["x_m"][k], ballon["y_m"][k]], dtype=float)
        if np.isfinite(cible).all():
            evenements[image] = cible + centre  # repère de la table (origine au coin)
    a_lire = set()
    for image in evenements:
        a_lire.update(range(image - args.voisins, image + args.voisins + 1))
    print(f"{len(evenements)} événements hors du clip, {len(a_lire)} images à lire", flush=True)

    modele = YOLO(args.poids)
    classes = {"ballons": ids_ballon(modele.names)}
    rng = np.random.default_rng(args.graine)
    sortie = Path(args.sortie)
    dossier_images = sortie / "images" / "train"
    dossier_labels = sortie / "labels" / "train"
    dossier_images.mkdir(parents=True, exist_ok=True)
    dossier_labels.mkdir(parents=True, exist_ok=True)

    def etiqueter(evenement, fenetre):
        """Choisit le ballon à l'événement, le suit sur les voisines, écrit les tuiles."""
        cand_ev = fenetre[evenement][1]
        if len(cand_ev) == 0:
            return 0
        positions = projeter(pieds(cand_ev[:, :4]), table)
        k = choisir_pres_de(cand_ev, positions, evenements[evenement], args.rayon_m)
        if k is None or cand_ev[k, 4] < args.conf_min:
            return 0
        gardees = {evenement: cand_ev[k]}
        for sens in (-1, 1):
            boite = cand_ev[k]
            for pas in range(1, args.voisins + 1):
                voisine = evenement + sens * pas
                if voisine not in fenetre:
                    break
                j = suivre_voisin(fenetre[voisine][1], boite, args.saut_px, args.conf_min)
                if j is None:
                    break
                boite = fenetre[voisine][1][j]
                gardees[voisine] = boite
        for n, boite in gardees.items():
            image = fenetre[n][0]
            hauteur, largeur = image.shape[:2]
            b = boite[None, :4]
            x0, y0 = placer_tuile(b[0], args.taille, largeur, hauteur, rng)
            nom = f"st{args.match}_{n:06d}"
            ecrire_tuile(image, b, x0, y0, args.taille, nom, dossier_images, dossier_labels)
            if rng.random() < args.negatives:
                for _ in range(10):
                    nx0 = int(rng.integers(0, largeur - args.taille + 1))
                    ny0 = int(rng.integers(0, hauteur - args.taille + 1))
                    bx, by = b[0, :2]
                    marge = 60
                    dedans_x = nx0 - marge < bx < nx0 + args.taille + marge
                    dedans_y = ny0 - marge < by < ny0 + args.taille + marge
                    if not (dedans_x and dedans_y):
                        vide = np.zeros((0, 4), np.float32)
                        ecrire_tuile(
                            image,
                            vide,
                            nx0,
                            ny0,
                            args.taille,
                            nom + "_n",
                            dossier_images,
                            dossier_labels,
                        )
                        break
        return len(gardees)

    # Lecture dans l'ordre (sûr et rapide), détection seulement sur les images utiles.
    # On garde en mémoire la fenêtre des événements en cours, pas toute la vidéo.
    a_traiter = sorted(evenements)
    fenetre = {}
    n_etiquettes = n_evenements = 0
    video = cv2.VideoCapture(args.video)
    numero, derniere = 0, max(a_lire)
    while numero <= derniere and video.grab():
        if numero in a_lire:
            ok, image = video.retrieve()
            if ok:
                det = detecter_tuiles(
                    modele,
                    image,
                    args.tuile_detection,
                    0.15,
                    args.conf,
                    classes=classes,
                    imgsz=args.imgsz,
                )
                fenetre[numero] = (image, det["ballons"])
        while a_traiter and a_traiter[0] + args.voisins <= numero:
            evenement = a_traiter.pop(0)
            if evenement in fenetre:
                n = etiqueter(evenement, fenetre)
                n_etiquettes += n
                n_evenements += n > 0
        premier = a_traiter[0] - args.voisins if a_traiter else numero + 1
        fenetre = {n: v for n, v in fenetre.items() if n >= premier}
        numero += 1
        if numero % 5000 == 0:
            print(
                f"image {numero} : {n_evenements} événements, {n_etiquettes} étiquettes", flush=True
            )
    video.release()
    print(
        f"fin : {n_evenements}/{len(evenements)} événements gardés, "
        f"{n_etiquettes} tuiles avec ballon -> {sortie}"
    )


if __name__ == "__main__":
    main()
