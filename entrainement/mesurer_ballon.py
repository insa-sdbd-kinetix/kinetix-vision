"""Mesure rapide de détecteurs de ballon aux images d'événements des clips MOT (SCRUM-203).

Ne lance pas le pipeline : on lit seulement les images d'événements du clip (77 pour 128057,
106 pour 132831, extraits C1 et C2), on détecte en tuiles et on compare à la position du
ballon de SoccerTrack v2 (fiable aux événements seulement, à ~1 m près). Deux chiffres :
- `taux_2m` : le candidat le plus confiant (dans le terrain) est à moins de 2 m ;
- `rappel_2m` : au moins un candidat est à moins de 2 m. C'est le plafond de ce que la
  trajectoire peut atteindre avec ce détecteur.

Chaque détecteur s'écrit nom=chemin:taille_tuile:imgsz[:prétraitement] (voir
`ballon.pretraiter`), ou `temps` pour un détecteur temporel (`ballon.empiler_temps`).
Plusieurs échelles se combinent avec + : `320+640:640+640` détecte sur des tuiles de 320 px
agrandies à 640 et sur des tuiles de 640 px, et réunit les candidats.

Avec --verite-pixel, on mesure plutôt sur les images annotées au pixel
(`eval/verite_ballon/`) : les écarts sont alors comptés en unités de 12 pixels (`taux_1m`
devient « candidat choisi à moins de 12 px », `rappel_2m` « un candidat à moins de 24 px »).

Exemple :
    python entrainement/mesurer_ballon.py --match 128057 --match 132831 \
        --detecteur soccana=donnees/modeles/soccana/Model/weights/best.pt:640:1280 \
        --detecteur kinetix_n=donnees/entrainement/runs/ballon_v1_320_n/weights/best.pt:320:640
"""

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval.evaluer import ballon_aux_evenements  # noqa: E402
from eval.verite_pixel import TOLERANCE_PX, charger_verite  # noqa: E402
from vision.modules.ballon.ballon import empiler_temps, pretraiter  # noqa: E402
from vision.modules.joueurs.joueurs import detecter_tuiles, ids_ballon  # noqa: E402
from vision.modules.trajectoires.trajectoires import dans_terrain, pieds, projeter  # noqa: E402

FIN_CLIP = 5976
ECART = 2  # images entre deux canaux des détecteurs temporels (voir tuiles_temporelles.py)


def resumer(ecarts_choisi, ecarts_meilleur, n_candidats):
    """Taux à 1 et 2 m du candidat choisi, et plafond (meilleur candidat) à 2 m.

    Parameters
    ----------
    ecarts_choisi, ecarts_meilleur : list of float
        Écart en mètres par image (NaN = aucun candidat).
    n_candidats : list of int

    Returns
    -------
    dict
    """
    c = np.nan_to_num(np.asarray(ecarts_choisi, float), nan=99.0)
    m = np.nan_to_num(np.asarray(ecarts_meilleur, float), nan=99.0)
    if len(c) == 0:
        return {"n_images": 0}
    return {
        "n_images": int(len(c)),
        "taux_1m": round(float(np.mean(c < 1)), 4),
        "taux_2m": round(float(np.mean(c < 2)), 4),
        "rappel_1m": round(float(np.mean(m < 1)), 4),
        "rappel_2m": round(float(np.mean(m < 2)), 4),
        "rappel_3m": round(float(np.mean(m < 3)), 4),
        "candidats_median": float(np.median(n_candidats)),
    }


def main():
    parseur = argparse.ArgumentParser()
    parseur.add_argument("--match", action="append", required=True)
    parseur.add_argument("--detecteur", action="append", required=True)
    parseur.add_argument("--conf", type=float, default=0.05)
    parseur.add_argument("--recouvrement", type=float, default=0.15)
    parseur.add_argument("--config", default="configs/football.yaml")
    parseur.add_argument("--videos", default="eval/videos.yaml")
    parseur.add_argument("--sortie", default="eval/resultats")
    parseur.add_argument("--verite-pixel", action="store_true", help="images annotées au pixel")
    args = parseur.parse_args()

    import torch
    from ultralytics import YOLO

    from run import charger_config

    videos = yaml.safe_load(open(args.videos, encoding="utf-8"))
    detecteurs = []
    for texte in args.detecteur:
        nom, reste = texte.split("=", 1)
        morceaux = reste.split(":")
        chemin, taille, imgsz = morceaux[:3]
        pretraitement = morceaux[3] if len(morceaux) > 3 else None
        modele = YOLO(chemin)
        echelles = [
            (int(t), int(i)) for t, i in zip(taille.split("+"), imgsz.split("+"), strict=True)
        ]
        detecteurs.append(
            {
                "nom": nom,
                "chemin": chemin,
                "taille": taille,
                "imgsz": imgsz,
                "echelles": echelles,
                "pretraitement": pretraitement,
                "modele": modele,
                "classes": {"ballons": ids_ballon(modele.names)},
            }
        )

    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "aucun"
    bilan = {"date": datetime.now().isoformat(timespec="seconds"), "gpu": gpu, "conf": args.conf}
    for match in args.match:
        cfg = charger_config(args.config, match)
        verite = videos["matchs"][match]
        table = np.load(cfg["calibration"]["table"])
        longueur, largeur = cfg["terrain"]["longueur_m"], cfg["terrain"]["largeur_m"]
        centre = np.array([longueur / 2, largeur / 2])
        marge = cfg["filtre_hors_terrain"]["marge_m"]
        if args.verite_pixel:
            cibles = {i: np.array(p) for i, p in charger_verite(match).items()}
        else:
            evenements = ballon_aux_evenements(verite).items()
            cibles = {i: np.array(p) for i, p in evenements if i < FIN_CLIP}

        resultats = {
            d["nom"]: {"choisi": [], "meilleur": [], "n": [], "temps": 0.0} for d in detecteurs
        }
        video = cv2.VideoCapture(verite["source"])
        # Les détecteurs temporels voient aussi les images numero - ECART et numero + ECART :
        # on traite donc chaque image cible avec ECART images de retard.
        numero, derniere = 0, max(cibles)
        voulues = {c + d for c in cibles for d in (-ECART, 0, ECART)}
        tampon = {}
        while numero <= derniere + ECART and video.grab():
            if numero in voulues:
                tampon[numero] = video.retrieve()[1]
            cible_courante = numero - ECART
            if cible_courante in cibles:
                image = tampon[cible_courante]
                for d in detecteurs:
                    t0 = time.perf_counter()
                    if d["pretraitement"] == "temps":
                        entree = empiler_temps(
                            tampon.get(cible_courante - ECART, image),
                            image,
                            tampon.get(cible_courante + ECART, image),
                        )
                    else:
                        entree = pretraiter(image, d["pretraitement"])
                    ballons = np.vstack(
                        [
                            detecter_tuiles(
                                d["modele"],
                                entree,
                                taille,
                                args.recouvrement,
                                args.conf,
                                classes=d["classes"],
                                imgsz=imgsz,
                            )["ballons"][:, :5]
                            for taille, imgsz in d["echelles"]
                        ]
                    )
                    positions = projeter(pieds(ballons[:, :4]), table)
                    garde = dans_terrain(positions, longueur, largeur, marge)
                    ballons, positions = ballons[garde], positions[garde] - centre
                    if args.verite_pixel:
                        # écart en pixels, compté en unités de TOLERANCE_PX
                        positions = (ballons[:, :2] + ballons[:, 2:4] / 2) / TOLERANCE_PX
                        cible = cibles[cible_courante] / TOLERANCE_PX
                    else:
                        cible = cibles[cible_courante]
                    r = resultats[d["nom"]]
                    r["temps"] += time.perf_counter() - t0
                    r["n"].append(len(ballons))
                    if len(ballons) == 0:
                        r["choisi"].append(np.nan)
                        r["meilleur"].append(np.nan)
                        continue
                    ecarts = np.hypot(*(positions - cible).T)
                    r["choisi"].append(float(ecarts[np.argmax(ballons[:, 4])]))
                    r["meilleur"].append(float(ecarts.min()))
            for vieux in [k for k in tampon if k < numero - 2 * ECART]:
                del tampon[vieux]
            numero += 1
        video.release()

        for d in detecteurs:
            r = resultats[d["nom"]]
            mesures = resumer(r["choisi"], r["meilleur"], r["n"])
            mesures["temps_par_image_s"] = round(r["temps"] / max(len(r["n"]), 1), 3)
            mesures.update({"chemin": d["chemin"], "tuile": d["taille"], "imgsz": d["imgsz"]})
            bilan.setdefault(match, {})[d["nom"]] = mesures
            print(match, d["nom"], json.dumps(mesures), flush=True)

    noms = "-".join(d["nom"] for d in detecteurs)
    horodatage = datetime.now().strftime("%Y%m%d-%H%M")
    genre = "pixel" if args.verite_pixel else "evenements"
    sortie = Path(args.sortie) / f"ballon_{genre}_{noms}_{horodatage}.mesures.json"
    sortie.write_text(json.dumps(bilan, indent=2) + "\n", encoding="utf-8")
    print("->", sortie)


if __name__ == "__main__":
    main()
