"""Étiquettes ballon guidées par la position annotée, là où le détecteur voit mal (24/12).

Apprendre des ballons que le pipeline trouve déjà n'aide pas pour ceux qu'il rate. SoccerTrack v2
donne la position du ballon en mètres, à quelques mètres près : trop imprécis pour une boîte, assez
pour savoir où regarder. On cherche donc le ballon de près, sur 4 tuiles autour de cette position,
avec un seuil très bas ; on ne garde que les candidats proches d'elle, et la trajectoire la plus
cohérente donne les boîtes.

Contre-exemples : le candidat le plus net sur le terrain, loin du ballon (point de penalty, ligne,
chaussure). Derrière les lignes, un candidat net est un ballon de réserve : il est étiqueté ballon.
Une tuile qui montre un objet douteux derrière les lignes n'est pas gardée.

Les candidats sont gardés dans `<sortie>/candidats.npz` : relancer après un changement de tri prend
une minute au lieu de dix.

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
from entrainement.jeu_ballon import boites_dans_tuile, ecrire_tuile, placer_tuile  # noqa: E402
from eval.chargeurs import charger_ballon, lire_json  # noqa: E402
from run import zones_ballon_pose  # noqa: E402
from vision.modules.ballon.ballon import (  # noqa: E402
    choisir_ballons,
    fusionner_candidats,
    retirer_decor,
)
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


def garder_sures(ballons, conf_min=0.25, trou_max=12, ecart_px=15.0):
    """Ballons sûrs, et ballons peu sûrs placés sur le trajet entre deux ballons sûrs proches.

    Les ballons peu sûrs sont ceux que le détecteur doit apprendre, mais beaucoup sont faux.
    Mesuré sur les images vérifiées au pixel : 62 étiquettes justes et 0 fausse sur C1, 52 et 7 sur
    C2 (sans ce tri : 62 et 6, 52 et 12).

    Parameters
    ----------
    ballons : dict
        {image: boîte (5,)}.
    conf_min : float, optional
        Confiance d'un ballon sûr.
    trou_max : int, optional
        Écart maximal, en images, entre les deux ballons sûrs.
    ecart_px : float, optional
        Distance maximale à la ligne droite entre eux.

    Returns
    -------
    dict
        Les ballons gardés.
    """
    centres = {k: b[:2] + b[2:4] / 2 for k, b in ballons.items()}
    surs = np.array(sorted(k for k, b in ballons.items() if b[4] >= conf_min))
    gardes = {}
    for k, boite in ballons.items():
        if boite[4] < conf_min:
            rang = np.searchsorted(surs, k)
            if rang in (0, len(surs)) or surs[rang] - surs[rang - 1] > trou_max:
                continue
            avant, apres = surs[rang - 1], surs[rang]
            part = (k - avant) / (apres - avant)
            attendu = centres[avant] + (centres[apres] - centres[avant]) * part
            if np.linalg.norm(centres[k] - attendu) > ecart_px:
                continue
        gardes[k] = boite
    return gardes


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
        Boîtes (k, 4) des ballons de réserve, boîtes (d, 4) des objets douteux derrière les lignes,
        boîte (5,) de l'erreur ou None. L'erreur est à plus d'une tuile du ballon : plus près,
        c'est peut-être lui.
    """
    ecarts = candidats[:, :2] + candidats[:, 2:4] / 2 - ballon[:2] - ballon[2:4] / 2
    ecarts = np.abs(ecarts).max(axis=1)
    sol = au_sol(candidats, table)
    dedans = ((sol >= 0) & (sol <= np.array(dimensions))).all(axis=1)
    ailleurs = candidats[~dedans & (ecarts > ballon[2:4].max())]
    net = ailleurs[:, 4] >= conf_reserve
    douteux = ailleurs[~net & (ailleurs[:, 4] >= conf_faux / 2)]
    faux = candidats[dedans & (candidats[:, 4] >= conf_faux) & (ecarts >= TAILLE)]
    return ailleurs[net, :4], douteux[:, :4], faux[faux[:, 4].argmax()] if len(faux) else None


def exemples_verificateur(sures, partout, table, dimensions, loin=60.0, reserve=0.3, par_image=2):
    """Ballons sûrs et faux candidats, pour apprendre au vérificateur (`verificateur_ballon.py`).

    Parameters
    ----------
    sures : dict
        {image: boîte (5,)} du ballon.
    partout : list of np.ndarray
        Candidats (n, 5) de chaque image.
    table : np.ndarray
        Position au sol de chaque pixel.
    dimensions : tuple of float
        Longueur et largeur du terrain.
    loin : float, optional
        Distance au ballon, en pixels, à partir de laquelle un candidat est faux.
    reserve : float, optional
        Derrière les lignes, un candidat plus net est peut-être un ballon de réserve : laissé.
    par_image : int, optional
        Nombre de faux gardés par image, les plus trompeurs.

    Returns
    -------
    np.ndarray
        Lignes (n, 4) : image, x, y, et 1 pour un ballon ou 0.
    """
    lignes = []
    for numero, ballon in sures.items():
        centre = ballon[:2] + ballon[2:4] / 2
        lignes.append((numero, *centre, 1))
        candidats = partout[numero][np.argsort(-partout[numero][:, 4])]
        points = candidats[:, :2] + candidats[:, 2:4] / 2
        sol = au_sol(candidats, table)
        dehors = ~((sol >= 0) & (sol <= np.array(dimensions))).all(axis=1)
        faux = np.linalg.norm(points - centre, axis=1) > loin
        faux &= ~(dehors & (candidats[:, 4] >= reserve))
        lignes += [(numero, *point, 0) for point in points[faux][:par_image]]
    return np.array(lignes, dtype=float).reshape(-1, 4)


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


def chercher(source, depart, annotees, table, modeles, conf):
    """Candidats (n, 5) de chaque image à partir de `depart`, autour de la position annotée."""
    video = cv2.VideoCapture(source)
    video.set(cv2.CAP_PROP_POS_FRAMES, depart)
    candidats = []
    for debut in range(0, len(annotees), LOT):
        images, coins = [], []
        for position in annotees[debut : debut + LOT]:
            ok, image = video.read()
            images.append(image)
            autour = []
            if ok and np.isfinite(position).all():
                hauteur, largeur = image.shape[:2]
                autour = coins_autour(vers_pixel(position, table), largeur, hauteur)
            coins.append(autour)
        if any(coins):
            candidats += detecter_autour(modeles, images, coins, conf)
        else:
            candidats += [np.zeros((0, 5))] * len(images)
    video.release()
    return candidats


def main():
    parseur = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parseur.add_argument("--match", required=True, help="match de eval/videos.yaml")
    parseur.add_argument("--resultat", required=True, help="result.json : joueurs et calibration")
    parseur.add_argument("--detections", required=True, help="cache de run.py --cache-detections")
    parseur.add_argument("--sortie", required=True)
    parseur.add_argument("--config", default=str(RACINE / "configs/football.yaml"))
    parseur.add_argument("--videos", default=str(RACINE / "eval/videos.yaml"))
    parseur.add_argument("--rayon-m", type=float, default=6.0)
    parseur.add_argument("--conf", type=float, default=0.02)
    parseur.add_argument("--longueur-min", type=int, default=8, help="détections par trajectoire")
    parseur.add_argument("--conf-moyenne-min", type=float, default=0.2)
    parseur.add_argument("--pas", type=int, default=3, help="une image sûre sur `pas`")
    args = parseur.parse_args()

    from ultralytics import YOLO

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    reglages = copy.deepcopy(cfg["ballon"])
    poids = reglages["kinetix"]
    noms = (poids["fichier"], poids.get("second"))
    modeles = [YOLO(str(RACINE / poids["dossier"] / nom)) for nom in noms if nom]
    reglages["incertain"] = None  # la position annotée remplace ce garde-fou
    reglages["trajectoire"]["conf_neutre"] = 0.05
    with open(args.videos, encoding="utf-8") as f:
        match = yaml.safe_load(f)["matchs"][args.match]

    resultat = lire_json(args.resultat)
    dimensions = tuple(resultat["metadata"]["pitch_dimensions_m"].values())
    frames = resultat["frames"]
    depart = frames[0]["frame_index"]  # une tranche de mi-temps ne commence pas à 0
    table = table_camera(resultat["calibration"]["camera"])
    annotees = positions_annotees(
        match["ballon"], match.get("debut_clip", 0) + depart, len(frames), dimensions
    )
    source = str(RACINE / match["source"])
    memoire = Path(args.sortie) / "candidats.npz"
    if memoire.exists():
        with np.load(memoire) as gardes:
            autour = [gardes[f"c{k}"] for k in range(len(frames))]
    else:
        autour = chercher(source, depart, annotees, table, modeles, args.conf)
        memoire.parent.mkdir(parents=True, exist_ok=True)
        np.savez(memoire, **{f"c{k}": boites for k, boites in enumerate(autour)})
    with np.load(args.detections) as cache:
        partout = [cache[f"b{depart + k}"] for k in range(len(frames))]
    # Un objet du décor n'est cherché de près que par moments : c'est dans les détections de tout
    # l'extrait qu'on voit qu'il ne bouge jamais.
    tous = [np.vstack([a, b]) for a, b in zip(autour, partout, strict=True)]
    tous = retirer_decor(tous, zones_ballon_pose(table, cfg), **reglages["decor"])
    candidats = [
        garder_proches(boites, position, table, args.rayon_m)
        for boites, position in zip(tous, annotees, strict=True)
    ]
    joueurs = [
        np.array(
            [o["video_bbox_px"] for o in f["objects"] if o["type"] == "player"], dtype=float
        ).reshape(-1, 4)
        for f in frames
    ]
    trajectoire = choisir_ballons(list(range(len(frames))), candidats, joueurs, reglages)
    sures = chaines_sures(trajectoire, args.longueur_min, args.conf_moyenne_min)
    sures = garder_sures(sures)
    gardees = dict(sorted(sures.items())[:: args.pas])
    exemples = exemples_verificateur(sures, partout, table, dimensions)
    np.save(Path(args.sortie) / "exemples.npy", exemples + [depart, 0, 0, 0])

    dossiers = [Path(args.sortie) / genre / "train" for genre in ("images", "labels")]
    for dossier in dossiers:
        dossier.mkdir(parents=True, exist_ok=True)
        for ancienne in dossier.glob(f"g{args.match}_*"):
            ancienne.unlink()
    rng = np.random.default_rng(0)
    video = cv2.VideoCapture(source)
    video.set(cv2.CAP_PROP_POS_FRAMES, depart)
    comptes = {"": 0, "_faux": 0}
    for numero in range(len(frames)):
        if not video.grab():
            break
        if numero not in gardees:
            continue
        _, image = video.retrieve()
        ballon = gardees[numero]
        reserves, douteux, faux = separer_autres(partout[numero], ballon, table, dimensions)
        boites = np.vstack([ballon[:4], reserves])
        for suffixe, boite in [("", ballon)] + ([] if faux is None else [("_faux", faux)]):
            x0, y0 = placer_tuile(boite[:4], TAILLE, image.shape[1], image.shape[0], rng)
            if len(boites_dans_tuile(douteux, x0, y0, TAILLE)):
                continue
            nom = f"g{args.match}_{depart + numero:06d}{suffixe}"
            ecrire_tuile(image, boites, x0, y0, TAILLE, nom, *dossiers)
            comptes[suffixe] += 1
    video.release()
    deja = {
        f["frame_index"] - depart for f in frames if any(o["type"] == "ball" for o in f["objects"])
    }
    print(
        f"{args.match} : ballon sûr sur {len(sures)} images sur {len(frames)}, dont "
        f"{len(set(sures) - deja)} où le pipeline ne montrait rien ; "
        f"{comptes['']} tuiles avec ballon, {comptes['_faux']} sans -> {args.sortie}"
    )


if __name__ == "__main__":
    main()
