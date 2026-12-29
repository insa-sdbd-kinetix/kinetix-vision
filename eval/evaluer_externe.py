"""Évalue un result.json sur une vidéo d'une autre source que SoccerTrack v2.

Sert à vérifier que le pipeline marche avec une caméra qu'il n'a jamais vue. Deux formats de
vérité (voir eval/README.md) :

- TeamTrack : fichier MOT, pistes 0 à 21 = joueurs (11 par équipe), piste 22 = ballon ;
- Alfheim : « image x y » du ballon, en pixels.

Avec `--soccertrack`, mesure aussi les joueurs des clips de SoccerTrack v2 sans positions GSR
(`evaluer.py` en a besoin) : pistes 1 à 22 = joueurs, pas de ballon, IoU d'au moins 0,5 comme dans
le protocole.

Exemple :
    python eval/evaluer_externe.py resultat.json --mot F_20220220_1_1500_1530.txt
    python eval/evaluer_externe.py resultat.json --ballon ballon.txt
    python eval/evaluer_externe.py resultat.json --soccertrack donnees/soccertrack_v2/mot/117093.txt
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(RACINE))
from chargeurs import charger_mot, lire_json  # noqa: E402
from evaluer import lire_predictions  # noqa: E402
from mesures import accord_equipes, mesures_suivi_pixels  # noqa: E402

PISTE_BALLON = 22
JOUEURS_PAR_EQUIPE = 11
IOU_MIN = 0.3  # boîtes de TeamTrack plus larges que les nôtres (IoU médiane 0,6)


def centres_ballon(resultat):
    """{image: (x, y, détecté)} du ballon dans le résultat, en pixels."""
    centres = {}
    for frame in resultat["frames"]:
        for objet in frame["objects"]:
            if objet["type"] == "ball":
                x, y, w, h = objet["video_bbox_px"]
                centres[frame["frame_index"]] = (x + w / 2, y + h / 2, objet["state"] == "detected")
    return centres


def mesurer_ballon(verite, centres, tolerance_px):
    """Part des images où le ballon est juste, et part de faux parmi les ballons donnés.

    Parameters
    ----------
    verite : dict
        {image: (x, y)}.
    centres : dict
        Voir `centres_ballon`.
    tolerance_px : float
        Écart accepté.

    Returns
    -------
    dict
        `ballon_juste`, `ballon_faux` (donné ailleurs), `ballon_absent` : parts des images de
        la vérité.
    """
    justes = faux = 0
    for image, (x, y) in verite.items():
        if image in centres:
            if np.hypot(centres[image][0] - x, centres[image][1] - y) <= tolerance_px:
                justes += 1
            else:
                faux += 1
    n = max(len(verite), 1)
    return {
        "ballon_images": len(verite),
        "ballon_juste": justes / n,
        "ballon_faux": faux / n,
        "ballon_absent": 1 - (justes + faux) / n,
    }


def evaluer_mot(resultat, mot, tolerance_px):
    """Joueurs, équipes et ballon contre un fichier MOT de TeamTrack."""
    fps = resultat["metadata"]["fps"]
    images = [frame["frame_index"] for frame in resultat["frames"]]
    pred = lire_predictions(resultat, np.zeros(2))
    boites, equipes, ballon = {}, {}, {}
    for image in images:
        lignes = mot[mot[:, 0] == image]
        joueurs = lignes[lignes[:, 1] != PISTE_BALLON]
        boites[image] = (joueurs[:, 1].astype(int), joueurs[:, 2:6])
        for piste in joueurs[:, 1].astype(int):
            equipes[(image, piste)] = int(piste >= JOUEURS_PAR_EQUIPE)
        for _, _, x, y, w, h in lignes[lignes[:, 1] == PISTE_BALLON][:, :6]:
            ballon[image] = (x + w / 2, y + h / 2)
    mesures, apparies = mesures_suivi_pixels(boites, pred["joueurs"], images, fps, IOU_MIN)
    mesures["equipes_accord"] = accord_equipes(apparies, equipes, pred["equipes"])
    mesures["joueurs_par_image"] = float(np.mean([len(pred["joueurs"][i][0]) for i in images]))
    mesures["identites"] = len({i for ids, _ in pred["joueurs"].values() for i in ids})
    mesures.update(mesurer_ballon(ballon, centres_ballon(resultat), tolerance_px))
    return mesures


def evaluer_soccertrack(resultat, mot):
    """Joueurs contre un fichier MOT de SoccerTrack v2, avec le protocole d'`evaluer.py`.

    Parameters
    ----------
    resultat : dict
        Contenu du result.json.
    mot : np.ndarray
        Lignes image (à partir de 0), piste, x, y, largeur, hauteur. Toutes les pistes sont des
        joueurs : la piste 22, ballon de TeamTrack, est ici le 22e joueur.

    Returns
    -------
    dict
        Voir `mesures.mesures_suivi_pixels`.
    """
    images = [frame["frame_index"] for frame in resultat["frames"]]
    boites = {}
    for image in images:
        lignes = mot[mot[:, 0] == image]
        boites[image] = (lignes[:, 1].astype(int), lignes[:, 2:6])
    joueurs = lire_predictions(resultat, np.zeros(2))["joueurs"]
    mesures, _ = mesures_suivi_pixels(boites, joueurs, images, resultat["metadata"]["fps"])
    return mesures


def lire_mot(chemin):
    """Lignes d'un fichier MOT, images ramenées à partir de 0."""
    mot = charger_mot(chemin)
    mot[:, 0] -= mot[:, 0].min()
    return mot


def main():
    parseur = argparse.ArgumentParser(description=__doc__)
    parseur.add_argument("resultat")
    parseur.add_argument("--mot", help="vérité MOT (TeamTrack)")
    parseur.add_argument("--ballon", help="vérité « image x y » du ballon (Alfheim)")
    parseur.add_argument("--soccertrack", help="vérité MOT (SoccerTrack v2), joueurs seulement")
    parseur.add_argument("--tolerance", type=float, default=20.0, help="écart ballon, en pixels")
    args = parseur.parse_args()
    resultat = lire_json(args.resultat)
    if args.soccertrack:
        mesures = evaluer_soccertrack(resultat, lire_mot(args.soccertrack))
    elif args.mot:
        mot = lire_mot(args.mot)
        if 0 not in mot[:, 1]:
            raise SystemExit("Pas de piste 0 : fichier SoccerTrack v2 ? Utiliser --soccertrack.")
        mesures = evaluer_mot(resultat, mot, args.tolerance)
    else:
        lignes = np.loadtxt(args.ballon, ndmin=2)
        verite = {int(image): (x, y) for image, x, y in lignes}
        mesures = mesurer_ballon(verite, centres_ballon(resultat), args.tolerance)
    mesures = {cle: round(float(valeur), 4) for cle, valeur in mesures.items()}
    sortie = Path(args.resultat).with_suffix(".externe.json")
    with open(sortie, "w", encoding="utf-8") as f:
        json.dump(mesures, f, indent=2)
        f.write("\n")
    print(json.dumps(mesures))


if __name__ == "__main__":
    main()
