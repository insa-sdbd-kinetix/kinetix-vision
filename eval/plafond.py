"""Plafond de mesure : la vérité MOT (boîtes parfaites, vrais ID) passée dans les mêmes mesures.

Exemple :
    python eval/plafond.py v1      -> eval/resultats/plafond_v1_mot.json (+ .essai.json)
    python eval/evaluer.py eval/resultats/plafond_v1_mot.json     -> ligne de synthese.csv
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import cv2
import yaml

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE))
from eval.chargeurs import charger_mot, infos_extrait  # noqa: E402
from run import charger_config, charger_table  # noqa: E402
from vision.modules.trajectoires.trajectoires import pieds, projeter  # noqa: E402

FPS = 25.0


def resultat_verite(mot, table, debut, fin):
    """Construit les frames du result.json à partir des boîtes MOT.

    Parameters
    ----------
    mot : np.ndarray
        Boîtes MOT (n, 10), voir `chargeurs.charger_mot`.
    table : np.ndarray
        Table pixel -> mètres.
    debut, fin : int
        Plage d'images, `fin` exclue.

    Returns
    -------
    list of dict
        Une frame par image, au format du result.json.
    """
    frames = []
    for image in range(debut, fin):
        lignes = mot[mot[:, 0] == image]
        positions = projeter(pieds(lignes[:, 2:6]), table)
        objets = []
        for k in range(len(lignes)):
            objets.append(
                {
                    "id": f"player_{int(lignes[k, 1])}",
                    "type": "player",
                    "team": None,
                    "video_bbox_px": lignes[k, 2:6].tolist(),
                    "position_m": positions[k].tolist(),
                    "confidence": 1.0,
                    "state": "detected",
                }
            )
        frames.append({"frame_index": image, "timestamp_s": image / FPS, "objects": objets})
    return frames


def main():
    parseur = argparse.ArgumentParser()
    parseur.add_argument("video_id", help="extrait de eval/videos.yaml, par exemple v1")
    args = parseur.parse_args()

    with open(RACINE / "eval/videos.yaml", encoding="utf-8") as f:
        videos = yaml.safe_load(f)
    extrait = infos_extrait(videos, args.video_id)
    cfg = charger_config(RACINE / "configs/football.yaml", extrait["match"])
    debut = extrait["debut"]
    fin = extrait["fin"]
    table = charger_table(cfg)
    mot = charger_mot(str(RACINE / extrait["mot"]))
    video = cv2.VideoCapture(str(RACINE / extrait["source"]))
    resolution = [
        int(video.get(cv2.CAP_PROP_FRAME_WIDTH)),
        int(video.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    ]
    video.release()

    resultat = {
        "metadata": {
            "video_id": args.video_id,
            "sport": "football",
            "resolution": resolution,
            "fps": FPS,
            "pitch_dimensions_m": {"length": 105.0, "width": 68.0},
        },
        "calibration": {},
        "frames": resultat_verite(mot, table, debut, fin),
    }
    sortie = RACINE / f"eval/resultats/plafond_{args.video_id}_mot.json"
    with open(sortie, "w", encoding="utf-8") as f:
        json.dump(resultat, f)
        f.write("\n")  # fin de fichier propre (hook pre-commit)

    # Même fiche d'essai que run.py, sans temps ni énergie
    essai = {
        "nom": f"plafond_{args.video_id}_verite_mot",
        "date": datetime.now().isoformat(timespec="seconds"),
        "resultat": str(sortie.relative_to(RACINE)),
        "match": extrait["match"],
        "video_id": args.video_id,
        "debut": debut,
        "fin": fin,
        "n_images": fin - debut,
        "resolution": resolution,
        "modele": "verite MOT",
        "imgsz": None,
        "tuiles": False,
        "tracker": "verite MOT",
        "conf": None,
        "marge_filtre_m": None,
        "k_equipes": None,
        "arbitre": None,
        "repetitions": 0,
        "temps_total_s": None,
        "temps_etapes_s": {},
        "energie_wh": None,
        "ram_max_go": None,
        "detections_brutes": None,
        "detections_apres_filtre": None,
        "equipes": {"pistes_arbitres": []},
        "machine": {"cpu": None, "gpu": None, "torch": None, "ultralytics": None},
    }
    with open(sortie.with_suffix(".essai.json"), "w", encoding="utf-8") as f:
        json.dump(essai, f, indent=2)
        f.write("\n")  # fin de fichier propre (hook pre-commit)
    print(sortie)


if __name__ == "__main__":
    main()
