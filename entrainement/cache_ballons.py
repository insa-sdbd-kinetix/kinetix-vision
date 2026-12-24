"""Refait une partie des détections d'un cache de `run.py` (SCRUM-203).

Le cache des détections (`run.py --cache-detections`) dépend du détecteur de joueurs et du
détecteur de ballon. Pour essayer un nouveau détecteur de ballon (`--poids`), on garde les
personnes d'un cache existant et on recalcule les ballons ; pour un nouveau détecteur de joueurs
(`--joueurs`), on garde les ballons et on recalcule les personnes. Les calculs passent par les
mêmes fonctions que le pipeline (`run.detecter_ballons`, `detecter`, `run.lire_images`), et le
fichier écrit porte le nom que `run.py` cherchera : le pipeline complet le réutilise ensuite
sans rien redétecter.

Exemples :
    python entrainement/cache_ballons.py --video-id c1 \
        --source donnees/cache/detections/<cache du clip avec un autre détecteur>.npz \
        --poids donnees/modeles/essais/v3s_e6.pt
    python entrainement/cache_ballons.py --video-id c1 --source <cache>.npz \
        --joueurs donnees/modeles/essais/joueurs_s.pt
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def nom_cache(source, poids_ballon=None, joueurs=None, tuiles=None, conf=0.05):
    """Nom du cache que `run.chemin_cache` donnerait avec les nouveaux détecteurs.

    Parameters
    ----------
    source : str
        Nom du cache de départ, par exemple
        `128057_0-5976_yolo11n_2560_ballon-kinetix-t320x640-v3_e3.npz`.
    poids_ballon, joueurs : str, optional
        Nouveaux poids du ballon (détecteur kinetix) et des joueurs.
    tuiles : dict, optional
        Tuiles du détecteur kinetix (`taille`, `imgsz`), obligatoire avec `poids_ballon`.
    conf : float, optional
        Seuil des candidats ballon, qui entre dans le nom avec `poids_ballon`.
    """
    debut, ballon = Path(source).stem.split("_ballon-", 1)
    morceaux = debut.split("_")
    if joueurs:
        morceaux = [morceaux[0], morceaux[1], Path(joueurs).stem, morceaux[-1]]
    if poids_ballon:
        ballon = f"kinetix-t{tuiles['taille']}x{tuiles['imgsz']}-{Path(poids_ballon).stem}"
        ballon += f"-c{conf:g}"
    return "_".join(morceaux) + f"_ballon-{ballon}.npz"


def main():
    parseur = argparse.ArgumentParser()
    parseur.add_argument("--video-id", required=True, help="extrait de eval/videos.yaml")
    parseur.add_argument("--source", required=True, help="cache existant")
    parseur.add_argument("--poids", default=None, help="nouveau détecteur de ballon (kinetix)")
    parseur.add_argument("--temporel", type=int, default=0)
    parseur.add_argument("--conf", type=float, default=None, help="seuil des candidats ballon")
    parseur.add_argument("--joueurs", default=None, help="nouveau détecteur de joueurs")
    parseur.add_argument("--config", default="configs/football.yaml")
    parseur.add_argument("--videos", default="eval/videos.yaml")
    args = parseur.parse_args()
    if not (args.poids or args.joueurs):
        raise SystemExit("--poids ou --joueurs : rien à refaire")

    from ultralytics import YOLO

    from run import charger_cache, charger_config, detecter_ballons, lire_images, sauver_cache
    from vision.modules.joueurs.joueurs import detecter, ids_ballon

    videos = yaml.safe_load(open(args.videos, encoding="utf-8"))
    extrait = videos["videos"][args.video_id]
    match = extrait["match"]
    cfg = charger_config(args.config, match)
    cfg["ballon"]["methode"] = "kinetix"
    cfg["ballon"]["kinetix"]["temporel"] = args.temporel
    if args.conf is not None:
        cfg["ballon"]["kinetix"]["conf"] = args.conf
    ballon = YOLO(args.poids) if args.poids else None
    joueurs = YOLO(args.joueurs) if args.joueurs else None
    detection = cfg["detection"]

    cache = charger_cache(args.source)
    video = cv2.VideoCapture(videos["matchs"][match]["source"])
    video.set(cv2.CAP_PROP_POS_FRAMES, extrait["debut"])
    lecteur = lire_images(video, extrait["debut"], extrait["fin"], args.temporel)
    vide = np.zeros((0, 5), np.float32)
    for numero, image, avant, apres in lecteur:
        cache.setdefault(numero, {"personnes": vide, "ballons": vide})
        if ballon is not None:
            classes = {"ballons": ids_ballon(ballon.names)}
            cache[numero]["ballons"] = detecter_ballons(
                [ballon], classes, image, cfg, voisins=(avant, apres)
            )
        if joueurs is not None:
            cache[numero]["personnes"] = detecter(
                joueurs, image, detection["imgsz"], detection["conf"]
            )["personnes"]
        if numero % 500 == 0:
            fiche = cache[numero]
            print(numero, len(fiche["personnes"]), len(fiche["ballons"]), flush=True)
    video.release()

    kinetix = cfg["ballon"]["kinetix"]
    nom = nom_cache(args.source, args.poids, args.joueurs, kinetix["tuiles"], kinetix["conf"])
    sortie = Path(args.source).parent / nom
    sauver_cache(cache, sortie)
    print("->", sortie)


if __name__ == "__main__":
    main()
