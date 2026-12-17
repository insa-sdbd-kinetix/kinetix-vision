"""Diagnostic des rôles, des équipes et du ballon d'un essai.

    python eval/diagnostic_roles.py eval/resultats/<essai>.json [--videos eval/videos.yaml]

Compte les erreurs visibles sur la vidéo de rendu, que les mesures globales cachent :

- boîtes « joueur » sans joueur MOT en face, et parmi elles celles au-delà des lignes de
  touche ou de but (arbitres de touche, remplaçants, ramasseurs) ;
- gardiens (rôle GSR « goalkeeper ») rendus comme arbitres, et joueurs rendus comme arbitres ;
- équipe d'un même joueur MOT qui change d'une image à l'autre ;
- images sans ballon, et trous de plus d'une seconde.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import yaml

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from chargeurs import ROLES, charger_ballon, charger_gsr, infos_extrait, lire_json  # noqa: E402
from evaluer import lire_verite  # noqa: E402
from mesures import mesures_suivi_pixels  # noqa: E402

from run import charger_config  # noqa: E402


def lire_objets(resultat, centre):
    """Range les personnes et le ballon du result.json par image.

    Parameters
    ----------
    resultat : dict
        Contenu du result.json.
    centre : np.ndarray
        Centre du terrain (2,) dans le repère coin.

    Returns
    -------
    personnes : dict
        {image: (ids (n,), boîtes (n, 4), types (n,), équipes (n,), positions (n, 2))},
        positions avec l'origine au centre.
    ballon : dict
        {image: position (2,)}, origine au centre.
    """
    personnes = {}
    ballon = {}
    for frame in resultat["frames"]:
        image = frame["frame_index"]
        ids, boites, types, equipes, positions = [], [], [], [], []
        for objet in frame["objects"]:
            position = np.array(objet["position_m"]) - centre
            if objet["type"] == "ball":
                ballon[image] = position
                continue
            ids.append(int(objet["id"].split("_")[1]))
            boites.append(objet["video_bbox_px"])
            types.append(objet["type"])
            equipes.append(objet.get("team"))
            positions.append(position)
        personnes[image] = (
            np.array(ids, dtype=int),
            np.array(boites, dtype=float).reshape(-1, 4),
            np.array(types, dtype=object),
            np.array(equipes, dtype=object),
            np.array(positions, dtype=float).reshape(-1, 2),
        )
    return personnes, ballon


def trous(images_avec, images, fps):
    """Trous (suites d'images sans ballon) de plus d'une seconde.

    Parameters
    ----------
    images_avec : set
        Images où le résultat donne un ballon.
    images : list of int
        Images de l'extrait, dans l'ordre.
    fps : float
        Images par seconde.

    Returns
    -------
    list of int
        Longueur de chaque trou de plus de `fps` images.
    """
    longueurs = []
    courant = 0
    for image in images:
        if image in images_avec:
            if courant > fps:
                longueurs.append(courant)
            courant = 0
        else:
            courant += 1
    if courant > fps:
        longueurs.append(courant)
    return longueurs


def diagnostiquer(resultat, videos):
    """Calcule le diagnostic d'un essai.

    Parameters
    ----------
    resultat : dict
        Contenu du result.json.
    videos : dict
        Contenu de eval/videos.yaml.

    Returns
    -------
    dict
        Comptes et parts, voir le docstring du module.
    """
    metadata = resultat["metadata"]
    fps = metadata["fps"]
    longueur = metadata["pitch_dimensions_m"]["length"]
    largeur = metadata["pitch_dimensions_m"]["width"]
    centre = np.array([longueur / 2, largeur / 2])
    images = [frame["frame_index"] for frame in resultat["frames"]]

    extrait = infos_extrait(videos, metadata["video_id"])
    cfg = charger_config(RACINE / "configs/football.yaml", extrait["match"])
    table = np.load(RACINE / cfg["calibration"]["table"])
    vt = lire_verite(extrait, table, images, centre)
    personnes, ballon = lire_objets(resultat, centre)

    # Rôle GSR de chaque piste MOT (joueur ou gardien)
    gsr = charger_gsr(extrait["gsr_compact"], min(images), max(images) + 1)
    role_gsr = {}
    for lignes in gsr.values():
        for ligne in lignes:
            role_gsr[int(ligne[1])] = int(ligne[2])
    role_mot = {}
    for id_mot, id_gsr in vt["correspondance"].items():
        role_mot[int(id_mot)] = role_gsr.get(id_gsr)

    # Appariement en pixels de toutes les personnes rendues (arbitres compris)
    pred = {image: (p[0], p[1]) for image, p in personnes.items()}
    _, apparies = mesures_suivi_pixels(vt["boites"], pred, images, fps)
    joueurs = {}
    for image, (ids, boites, types, _, _) in personnes.items():
        joueurs[image] = (ids[types == "player"], boites[types == "player"])
    suivi, _ = mesures_suivi_pixels(vt["boites"], joueurs, images, fps)
    paires = {}
    for (image, _), ligne in apparies.iterrows():
        paires.setdefault(image, {})[int(ligne["HId"])] = int(ligne["OId"])

    # 1. Boîtes « joueur » sans joueur MOT : où sont-elles ?
    n_joueurs = 0
    n_faux = 0
    n_faux_dehors = 0
    for image in images:
        ids, _, types, _, positions = personnes[image]
        apparies_image = paires.get(image, {})
        for k in range(len(ids)):
            if types[k] != "player":
                continue
            n_joueurs += 1
            if int(ids[k]) in apparies_image:
                continue
            n_faux += 1
            x, y = positions[k]
            if abs(y) > largeur / 2 + 0.5 or abs(x) > longueur / 2 + 0.5:
                n_faux_dehors += 1

    # 2. Rôles : gardiens et joueurs rendus comme arbitres ; équipes par joueur MOT
    n_gardiens = 0
    n_gardiens_arbitres = 0
    n_joueurs_vt = 0
    n_joueurs_arbitres = 0
    equipes_par_mot = {}
    equipes_gardiens = []
    for image in images:
        ids, _, types, equipes, _ = personnes[image]
        index = {int(ids[k]): k for k in range(len(ids))}
        for id_pred, id_mot in paires.get(image, {}).items():
            k = index[id_pred]
            role = role_mot.get(id_mot)
            if role == ROLES["goalkeeper"]:
                n_gardiens += 1
                n_gardiens_arbitres += types[k] == "referee"
                equipe_vraie = vt["equipes"].get((image, id_mot))
                if equipes[k] in ("home", "away") and equipe_vraie in (0, 1):
                    equipes_gardiens.append((equipes[k] == "home", equipe_vraie))
            elif role == ROLES["player"]:
                n_joueurs_vt += 1
                n_joueurs_arbitres += types[k] == "referee"
                if equipes[k] in ("home", "away"):
                    equipe_vraie = vt["equipes"].get((image, id_mot))
                    equipes_par_mot.setdefault(id_mot, []).append(
                        (equipes[k] == "home", equipe_vraie)
                    )

    # Correspondance home/away <-> équipe GSR : la meilleure des deux, sur toutes les paires
    toutes = [(h, v) for liste in equipes_par_mot.values() for h, v in liste if v in (0, 1)]
    accord = np.mean([int(h) == v for h, v in toutes]) if toutes else float("nan")
    inverse = accord < 0.5
    n_mauvaises = 0
    n_changements = 0
    joueurs_instables = 0
    for liste in equipes_par_mot.values():
        predites = np.array([h for h, _ in liste], dtype=int)
        vraies = np.array([v if v in (0, 1) else -1 for _, v in liste])
        if inverse:
            predites = 1 - predites
        mauvaises = (predites != vraies) & (vraies >= 0)
        n_mauvaises += int(mauvaises.sum())
        n_changements += int((np.diff(predites) != 0).sum())
        joueurs_instables += int(mauvaises.mean() > 0.1)
    minutes = len(images) / fps / 60
    if equipes_gardiens:
        bonnes = [int(h) == (1 - v if inverse else v) for h, v in equipes_gardiens]
        gardiens_bonne_equipe = 100 * float(np.mean(bonnes))
    else:
        gardiens_bonne_equipe = float("nan")

    # 3. Ballon : présence et trous
    longueurs = trous(set(ballon), images, fps)
    reference = charger_ballon(extrait["ballon"])
    proches = []
    for k in range(len(reference["image"])):
        image = int(reference["image"][k])
        xy = np.array([reference["x_m"][k], reference["y_m"][k]], dtype=float)
        if image in personnes and reference["status"][k] != -1 and np.isfinite(xy).all():
            proches.append(image in ballon and np.linalg.norm(ballon[image] - xy) < 3.0)

    return {
        "rappel": suivi["rappel"],
        "precision": suivi["precision"],
        "idf1": suivi["idf1"],
        "id_switch_par_min": suivi["id_switch_par_min"],
        "joueurs_rendus": n_joueurs,
        "faux_joueurs_pct": 100 * n_faux / max(n_joueurs, 1),
        "faux_joueurs_hors_lignes_par_image": n_faux_dehors / len(images),
        "faux_joueurs_par_image": n_faux / len(images),
        "gardiens_en_arbitre_pct": 100 * n_gardiens_arbitres / max(n_gardiens, 1),
        "gardiens_bonne_equipe_pct": gardiens_bonne_equipe,
        "joueurs_en_arbitre_pct": 100 * n_joueurs_arbitres / max(n_joueurs_vt, 1),
        "equipe_fausse_pct": 100 * n_mauvaises / max(len(toutes), 1),
        "changements_equipe_par_min": n_changements / minutes,
        "joueurs_equipe_instable": joueurs_instables,
        "joueurs_suivis": len(equipes_par_mot),
        "ballon_present_pct": 100 * len(ballon) / len(images),
        "ballon_trous_sup_1s": len(longueurs),
        "ballon_plus_long_trou_s": max(longueurs, default=0) / fps,
        "ballon_a_3m_reference_pct": 100 * float(np.mean(proches)) if proches else float("nan"),
    }


def main():
    parseur = argparse.ArgumentParser()
    parseur.add_argument("resultats", nargs="+", help="result.json d'essais")
    parseur.add_argument("--videos", default=str(RACINE / "eval/videos.yaml"))
    args = parseur.parse_args()
    with open(args.videos, encoding="utf-8") as f:
        videos = yaml.safe_load(f)
    for chemin in args.resultats:
        print(Path(chemin).name)
        for cle, valeur in diagnostiquer(lire_json(chemin), videos).items():
            if isinstance(valeur, float):
                valeur = round(valeur, 2)
            print(f"  {cle}: {valeur}")


if __name__ == "__main__":
    main()
