"""Affine YOLO11 sur la seule classe ballon, en tuiles à pleine résolution (SCRUM-203).

À lancer sur un serveur GPU de l'INSA, dans tmux. Poids gardés à chaque époque, arrêt
anticipé, énergie mesurée par CodeCarbon. Les poids restent dans donnees/ (hors de Git).

Exemple :
    python entrainement/entrainer_ballon.py donnees/entrainement/ballon_128057/data.yaml \
        --device 0 --nom ballon_yolo11n_640
"""

import argparse
import json
import time
from pathlib import Path


def main():
    parseur = argparse.ArgumentParser()
    parseur.add_argument("data", help="data.yaml rendu par etiquettes_ballon.py")
    parseur.add_argument("--modele", default="donnees/modeles/yolo11n.pt")
    parseur.add_argument("--imgsz", type=int, default=640)
    parseur.add_argument("--epochs", type=int, default=100)
    parseur.add_argument("--patience", type=int, default=15)
    parseur.add_argument("--batch", type=int, default=32)
    parseur.add_argument("--device", default="0")
    parseur.add_argument("--projet", default="donnees/entrainement/runs")
    parseur.add_argument("--nom", default="ballon")
    parseur.add_argument(
        "--lr0",
        type=float,
        default=0.0,
        help="pas de départ (AdamW) ; 0 = choisi par Ultralytics (0,002, trop fort pour affiner)",
    )
    parseur.add_argument("--cache", default="ram", help="ram, disk ou vide (pas de cache)")
    parseur.add_argument(
        "--temporel",
        action="store_true",
        help="tuiles à 3 images (tuiles_temporelles.py) : ni teinte ni saturation modifiées",
    )
    args = parseur.parse_args()

    from codecarbon import OfflineEmissionsTracker
    from ultralytics import YOLO

    energie = OfflineEmissionsTracker(
        country_iso_code="FRA", save_to_file=False, log_level="error", measure_power_secs=5
    )
    energie.start()
    t0 = time.perf_counter()
    modele = YOLO(args.modele)
    pas = {"optimizer": "AdamW", "lr0": args.lr0, "cos_lr": True} if args.lr0 else {}
    modele.train(
        **pas,
        data=args.data,
        imgsz=args.imgsz,
        epochs=args.epochs,
        patience=args.patience,
        batch=args.batch,
        device=args.device,
        project=str(Path(args.projet).resolve()),
        name=args.nom,
        exist_ok=True,
        save_period=1,
        single_cls=False,
        # Le ballon est petit et rond : pas de mosaïque à la fin, pas de retournement vertical
        close_mosaic=10,
        flipud=0.0,
        plots=True,
        cache=args.cache or False,
        workers=8,
        # Détecteur temporel : les couleurs codent le mouvement, on ne les change pas
        hsv_h=0.0 if args.temporel else 0.015,
        hsv_s=0.0 if args.temporel else 0.7,
    )
    duree = time.perf_counter() - t0
    energie.stop()

    bilan = {
        "data": args.data,
        "modele_depart": args.modele,
        "imgsz": args.imgsz,
        "epochs_max": args.epochs,
        "patience": args.patience,
        "batch": args.batch,
        "device": args.device,
        "lr0": args.lr0 or "auto",
        "temporel": args.temporel,
        "duree_s": round(duree, 1),
        "energie_wh": round(float(energie.final_emissions_data.energy_consumed) * 1000, 2),
        "poids": str(Path(args.projet) / args.nom / "weights" / "best.pt"),
    }
    sortie = Path(args.projet) / args.nom / "bilan_entrainement.json"
    sortie.write_text(json.dumps(bilan, indent=2), encoding="utf-8")
    print(json.dumps(bilan, indent=2))


if __name__ == "__main__":
    main()
