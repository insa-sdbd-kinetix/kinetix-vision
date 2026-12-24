"""Étiquettes ballon guidées par la position annotée, là où le détecteur voit mal (24/12).

Apprendre des ballons que le pipeline trouve déjà n'aide pas pour ceux qu'il rate. SoccerTrack v2
donne la position du ballon en mètres, à quelques mètres près : trop imprécis pour une boîte, assez
pour savoir où regarder. On cherche donc le ballon de près, sur 4 tuiles autour de cette position,
avec un seuil très bas ; on ne garde que les candidats proches d'elle, et la trajectoire la plus
cohérente donne les boîtes.

Contre-exemples : le candidat le plus net sur le terrain, loin du ballon (point de penalty, ligne,
chaussure). Derrière les lignes, un candidat net est un ballon de réserve : il est étiqueté ballon.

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
from entrainement.etiquettes_trajectoire import chaines_sures  # noqa: E402
from entrainement.jeu_ballon import ecrire_tuile, placer_tuile  # noqa: E402
from eval.chargeurs import charger_ballon, lire_json  # noqa: E402
from vision.modules.ballon.ballon import choisir_ballons, fusionner_candidats  # noqa: E402
from vision.modules.terrain.camera import table_camera  # noqa: E402

TAILLE = 320  # côté d'une tuile, en pixels : la même que run.py
LOT = 16  # images traitées ensemble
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


def au_sol(boites, table):
    """Points au sol (n, 2), en mètres, sous le milieu du bas des boîtes."""
    x = (boites[:, 0] + boites[:, 2] / 2).astype(int).clip(0, table.shape[1] - 1)
    y = (boites[:, 1] + boites[:, 3]).astype(int).clip(0, table.shape[0] - 1)
    return table[y, x]


def separer_autres(candidats, ballon, table, dimensions, conf_faux=0.15, conf_reserve=0.5):
    """Autres candidats de l'image : ballons de réserve, et pire erreur sur le terrain.

    Parameters
    ----------
    candidats : np.ndarray
        Boîtes (n, 5) avec confiance.
    ballon : np.ndarray
        Boîte du ballon en jeu.
    table : np.ndarray
        Position au sol de chaque pixel.
    dimensions : tuple of float
        Longueur et largeur du terrain.
    conf_faux, conf_reserve : float, optional
        Confiance minimale d'une erreur et d'un ballon de réserve.

    Returns
    -------
    tuple
        Boîtes (k, 4) des ballons de réserve, boîte (5,) de l'erreur ou None. L'erreur est à plus
        d'une tuile du ballon : plus près, c'est peut-être lui.
    """
    ecarts = candidats[:, :2] + candidats[:, 2:4] / 2 - ballon[:2] - ballon[2:4] / 2
    ecarts = np.abs(ecarts).max(axis=1)
    sol = au_sol(candidats, table)
    dedans = ((sol >= 0) & (sol <= np.array(dimensions))).all(axis=1)
    reserves = candidats[~dedans & (candidats[:, 4] >= conf_reserve) & (ecarts > ballon[2:4].max())]
    faux = candidats[dedans & (candidats[:, 4] >= conf_faux) & (ecarts >= TAILLE)]
    return reserves[:, :4], faux[faux[:, 4].argmax()] if len(faux) else None


def garder_proches(candidats, position, table, rayon_m, cote_max=40, ratio_max=1.6):
    """Candidats (n, 5) ronds, assez petits, et à moins de `rayon_m` de la position annotée.

    Sans la forme, un morceau de ligne blanche ou un joueur entier est étiqueté ballon.
    """
    if not len(candidats):
        return candidats
    cotes = np.sort(candidats[:, 2:4], axis=1)
    candidats = candidats[(cotes[:, 1] <= cote_max) & (cotes[:, 1] <= ratio_max * cotes[:, 0])]
    return candidats[np.linalg.norm(au_sol(candidats, table) - position, axis=1) <= rayon_m]


def detecter_autour(modeles, images, coins, conf):
    """Candidats (n, 5) de chaque image, avis des détecteurs réunis, en pixels de l'image.

    `coins` : coins des tuiles à fouiller, une liste par image.
    """
    tuiles = [(k, x, y) for k, autour in enumerate(coins) for x, y in autour]
    pixels = [images[k][y : y + TAILLE, x : x + TAILLE] for k, x, y in tuiles]
    avis = []
    for modele in modeles:
        trouves = [[np.zeros((0, 5))] for _ in images]
        for (k, x, y), vues in zip(
            tuiles, modele.predict(pixels, imgsz=640, conf=conf, verbose=False), strict=True
        ):
            xyxy = vues.boxes.xyxy.cpu().numpy()
            boites = np.c_[xyxy[:, :2] + [x, y], xyxy[:, 2:] - xyxy[:, :2]]
            trouves[k].append(np.c_[boites, vues.boxes.conf.cpu().numpy()])
        for k, boites in enumerate(map(np.concatenate, trouves)):
            uniques = cv2.dnn.NMSBoxes(boites[:, :4].tolist(), boites[:, 4].tolist(), conf, 0.3)
            trouves[k] = boites[np.array(uniques, dtype=int).ravel()]
        avis.append(trouves)
    if len(avis) == 1:
        return avis[0]
    return [fusionner_candidats(a, b) for a, b in zip(*avis, strict=True)]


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
    candidats = []
    for debut in range(0, len(frames), LOT):
        images, coins = [], []
        for position in annotees[debut : debut + LOT]:
            ok, image = video.read()
            images.append(image)
            connue = ok and np.isfinite(position).all()
            coins.append(
                coins_autour(vers_pixel(position, table), image.shape[1], image.shape[0])
                if connue
                else []
            )
        trouves = [np.zeros((0, 5))] * len(images)
        if any(coins):
            trouves = detecter_autour(modeles, images, coins, args.conf)
        candidats += [
            garder_proches(boites, position, table, args.rayon_m)
            for boites, position in zip(trouves, annotees[debut : debut + LOT], strict=True)
        ]
    joueurs = [
        np.array(
            [o["video_bbox_px"] for o in f["objects"] if o["type"] == "player"], dtype=float
        ).reshape(-1, 4)
        for f in frames
    ]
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
        ballon, faux, reserves = gardees[numero], None, np.zeros((0, 4))
        if cache is not None:
            reserves, faux = separer_autres(cache[f"b{numero}"], ballon, table, dimensions)
        for suffixe, boite in [("", ballon)] + ([] if faux is None else [("_faux", faux)]):
            x0, y0 = placer_tuile(boite[:4], TAILLE, image.shape[1], image.shape[0], rng)
            nom = f"g{args.match}_{numero:06d}{suffixe}"
            ecrire_tuile(image, np.vstack([ballon[:4], reserves]), x0, y0, TAILLE, nom, *dossiers)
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
