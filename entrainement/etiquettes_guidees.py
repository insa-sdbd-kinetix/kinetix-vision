"""Étiquettes ballon guidées par la position annotée, là où le détecteur voit mal (24/12).

`etiquettes_resultat.py` n'étiquette que les ballons déjà trouvés par le pipeline : le détecteur
n'apprend rien de ceux qu'il rate. SoccerTrack v2 donne la position du ballon en mètres, à quelques
mètres près : trop imprécis pour une boîte, assez pour savoir où regarder. On cherche donc le ballon
de près, sur 4 tuiles autour de cette position, avec un seuil très bas ; on ne garde que les
candidats proches d'elle, et la trajectoire la plus cohérente donne les boîtes.

Exemple :
    python entrainement/etiquettes_guidees.py --match 118575 --resultat m118575.json \
        --detections donnees/cache/detections/118575_....npz --sortie donnees/entrainement/g118575
"""

import argparse
import copy
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE))
from entrainement.etiquettes_resultat import pire_faux  # noqa: E402
from entrainement.etiquettes_trajectoire import chaines_sures  # noqa: E402
from entrainement.jeu_ballon import ecrire_tuile, placer_tuile  # noqa: E402
from eval.chargeurs import charger_ballon, lire_json  # noqa: E402
from vision.modules.ballon.ballon import choisir_ballons, fusionner_candidats  # noqa: E402
from vision.modules.terrain.camera import table_camera  # noqa: E402

TAILLE = 320  # côté d'une tuile, en pixels : la même que run.py
PAS_TABLE = 4  # la position annotée est cherchée sur un pixel sur 4


def positions_annotees(chemin, debut, n, dimensions):
    """Ballon annoté de chaque image du clip, en mètres depuis le coin ; NaN si inconnu.

    Parameters
    ----------
    chemin : str
        Fichier `*_ball.npz` de la mi-temps.
    debut : int
        Image de la mi-temps où commence le clip.
    n : int
        Nombre d'images du clip.
    dimensions : tuple of float
        Longueur et largeur du terrain.

    Returns
    -------
    np.ndarray
        Positions (n, 2).
    """
    ballon = charger_ballon(chemin)
    rangs = ballon["image"] - debut
    garde = (rangs >= 0) & (rangs < n) & (ballon["status"] != -1)
    positions = np.full((n, 2), np.nan)
    positions[rangs[garde]] = np.c_[ballon["x_m"], ballon["y_m"]][garde] + np.array(dimensions) / 2
    return positions


def vers_pixel(position, table):
    """Pixel (x, y) dont le point au sol est le plus proche de `position`, en mètres."""
    reduite = table[::PAS_TABLE, ::PAS_TABLE]
    ecarts = np.nan_to_num(((reduite - position) ** 2).sum(axis=2), nan=np.inf)
    y, x = np.unravel_index(ecarts.argmin(), ecarts.shape)
    return x * PAS_TABLE, y * PAS_TABLE


def coins_autour(centre, largeur, hauteur, ecart=120):
    """Coins des 4 tuiles qui couvrent les environs de `centre`, sans sortir de l'image."""
    coins = []
    for dy in (-ecart, ecart):
        for dx in (-ecart, ecart):
            x = int(np.clip(centre[0] + dx - TAILLE / 2, 0, largeur - TAILLE))
            y = int(np.clip(centre[1] + dy - TAILLE / 2, 0, hauteur - TAILLE))
            coins.append((x, y))
    return coins


def garder_proches(candidats, position, table, rayon_m, cote_max=40, ratio_max=1.6):
    """Candidats (n, 5) ronds, assez petits, et à moins de `rayon_m` de la position annotée.

    Sans la forme, un morceau de ligne blanche ou un joueur entier est étiqueté ballon.
    """
    if not len(candidats):
        return candidats
    cotes = np.sort(candidats[:, 2:4], axis=1)
    candidats = candidats[(cotes[:, 1] <= cote_max) & (cotes[:, 1] <= ratio_max * cotes[:, 0])]
    x = (candidats[:, 0] + candidats[:, 2] / 2).astype(int).clip(0, table.shape[1] - 1)
    y = (candidats[:, 1] + candidats[:, 3]).astype(int).clip(0, table.shape[0] - 1)
    ecarts = np.linalg.norm(table[y, x] - position, axis=1)
    return candidats[ecarts <= rayon_m]


def detecter_autour(modeles, image, coins, conf):
    """Candidats (n, 5) des tuiles, avis des détecteurs réunis, en pixels de l'image."""
    tuiles = [image[y : y + TAILLE, x : x + TAILLE] for x, y in coins]
    avis = []
    for modele in modeles:
        boites = []
        for (x, y), vues in zip(
            coins,
            modele.predict(tuiles, imgsz=640, conf=conf, verbose=False),
            strict=True,
        ):
            b = vues.boxes
            xyxy = b.xyxy.cpu().numpy()
            tailles = xyxy[:, 2:] - xyxy[:, :2]
            boites.append(np.c_[xyxy[:, :2] + [x, y], tailles, b.conf.cpu().numpy()])
        boites = np.concatenate(boites)
        if len(boites):
            uniques = cv2.dnn.NMSBoxes(boites[:, :4].tolist(), boites[:, 4].tolist(), conf, 0.3)
            boites = boites[np.array(uniques).ravel()]
        avis.append(boites)
    fusion = avis[0]
    for autre in avis[1:]:
        fusion = fusionner_candidats(fusion, autre)
    return fusion


def main():
    parseur = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parseur.add_argument("--match", required=True, help="match de eval/videos.yaml")
    parseur.add_argument("--resultat", required=True, help="result.json : joueurs et calibration")
    parseur.add_argument(
        "--detections", help="cache de run.py --cache-detections, pour les tuiles sans ballon"
    )
    parseur.add_argument("--sortie", required=True)
    parseur.add_argument("--config", default=str(RACINE / "configs/football.yaml"))
    parseur.add_argument("--rayon-m", type=float, default=6.0)
    parseur.add_argument("--conf", type=float, default=0.02)
    parseur.add_argument("--longueur-min", type=int, default=8, help="détections par trajectoire")
    parseur.add_argument("--conf-moyenne-min", type=float, default=0.2)
    parseur.add_argument("--pas", type=int, default=3, help="une image sûre sur `pas`")
    parseur.add_argument("--conf-faux", type=float, default=0.15)
    args = parseur.parse_args()

    from ultralytics import YOLO

    with open(args.config, encoding="utf-8") as f:
        reglages = copy.deepcopy(yaml.safe_load(f)["ballon"])
    poids = reglages["kinetix"]
    modeles = [
        YOLO(str(RACINE / poids["dossier"] / nom)) for nom in (poids["fichier"], poids["second"])
    ]
    reglages["incertain"] = None  # la position annotée remplace ce garde-fou
    reglages["trajectoire"]["conf_neutre"] = 0.05
    with open(RACINE / "eval/videos.yaml", encoding="utf-8") as f:
        match = yaml.safe_load(f)["matchs"][args.match]

    resultat = lire_json(args.resultat)
    dimensions = tuple(resultat["metadata"]["pitch_dimensions_m"].values())
    frames = resultat["frames"]
    table = table_camera(resultat["calibration"]["camera"])
    annotees = positions_annotees(
        match["ballon"], match.get("debut_clip", 0), len(frames), dimensions
    )
    video = cv2.VideoCapture(str(RACINE / match["source"]))
    candidats, joueurs = [], []
    for frame, position in zip(frames, annotees, strict=True):
        ok, image = video.read()
        trouves = np.zeros((0, 5), dtype=np.float32)
        if ok and np.isfinite(position).all():
            coins = coins_autour(vers_pixel(position, table), image.shape[1], image.shape[0])
            trouves = detecter_autour(modeles, image, coins, args.conf)
            trouves = garder_proches(trouves, position, table, args.rayon_m)
        candidats.append(trouves)
        boites = [o["video_bbox_px"] for o in frame["objects"] if o["type"] == "player"]
        joueurs.append(np.array(boites, dtype=float).reshape(-1, 4))
    trajectoire = choisir_ballons(list(range(len(frames))), candidats, joueurs, reglages)
    sures = chaines_sures(trajectoire, args.longueur_min, args.conf_moyenne_min)
    gardees = dict(sorted(sures.items())[:: args.pas])

    dossiers = [Path(args.sortie) / genre / "train" for genre in ("images", "labels")]
    for dossier in dossiers:
        dossier.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    video.set(cv2.CAP_PROP_POS_FRAMES, 0)
    n_faux = 0
    cache = np.load(args.detections) if args.detections else None
    for numero in range(len(frames)):
        if not video.grab():
            break
        if numero not in gardees:
            continue
        _, image = video.retrieve()
        ballon, faux = gardees[numero], None
        if cache is not None:
            faux = pire_faux(cache[f"b{numero}"], ballon, args.conf_faux, TAILLE)
        for suffixe, boite in [("", ballon)] + ([] if faux is None else [("_faux", faux)]):
            x0, y0 = placer_tuile(boite[:4], TAILLE, image.shape[1], image.shape[0], rng)
            nom = f"g{args.match}_{numero:06d}{suffixe}"
            ecrire_tuile(image, ballon[None, :4], x0, y0, TAILLE, nom, *dossiers)
        n_faux += faux is not None
    video.release()
    deja = {f["frame_index"] for f in frames if any(o["type"] == "ball" for o in f["objects"])}
    print(
        f"{args.match} : ballon sûr sur {len(sures)} images sur {len(frames)}, dont "
        f"{len(set(sures) - deja)} où le pipeline ne montrait rien ; "
        f"{len(gardees)} tuiles avec ballon, {n_faux} sans -> {args.sortie}"
    )


if __name__ == "__main__":
    main()
