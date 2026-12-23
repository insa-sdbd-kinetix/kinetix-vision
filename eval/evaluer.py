"""Évalue un result.json contre la vérité terrain et ajoute une ligne à synthese.csv.

Exemple :
    python eval/evaluer.py eval/resultats/<essai>.json [--videos eval/videos.yaml]

Lit aussi <essai>.essai.json (temps, énergie, RAM, paramètres), écrit par run.py.
Écrit <essai>.mesures.json et ajoute une ligne à eval/resultats/synthese.csv.
"""

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
import yaml

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(RACINE))
from chargeurs import (  # noqa: E402
    charger_ballon,
    charger_evenements,
    charger_gsr,
    charger_mot,
    infos_extrait,
    lire_json,
)
from mesures import (  # noqa: E402
    accord_equipes,
    correspondance_identifiants,
    erreurs_position,
    mediane_et_p90,
    mesures_suivi_pixels,
    part_hors_terrain,
    part_vitesses_aberrantes,
    taux_ballon,
)

from run import charger_config  # noqa: E402
from vision.modules.trajectoires.trajectoires import pieds, projeter  # noqa: E402

SYNTHESE = Path(__file__).resolve().parent / "resultats" / "synthese.csv"
# Protocole de mesure de la détection et du suivi (colonne `protocole` de synthese.csv).
# Les lignes plus anciennes valent "metres_2m" : appariement à moins de 2 m en mètres.
PROTOCOLE = "pixels_iou05"

# Colonnes de synthese.csv, dans l'ordre
COLONNES = [
    "date",
    "nom",
    "match",
    "video_id",
    "debut",
    "fin",
    "n_images",
    "resolution",
    "modele",
    "imgsz",
    "tuiles",
    "tracker",
    "reglages_suivi",
    "detections_en_cache",
    "conf",
    "marge_filtre_m",
    "k_equipes",
    "arbitre",
    "filtre_ballon",
    "methode_ballon",
    "lissage_s",
    "repetitions",
    "protocole",
    "rappel",
    "precision",
    "precision_avec_arbitres",
    "rappel_avec_arbitres",
    "idf1_avec_arbitres",
    "id_switch_par_min_avec_arbitres",
    "idf1",
    "id_switch",
    "id_switch_par_min",
    "fragmentations",
    "mota",
    "erreur_pos_med_m",
    "erreur_pos_p90_m",
    "hors_terrain_pct",
    "vitesses_sup_10ms_pct",
    "ballon_taux_1m",
    "ballon_taux_2m",
    "ballon_n_images",
    "ballon_present_pct",
    "equipes_accord",
    "vote_equipes_s",
    "pistes_arbitres",
    "detections_brutes",
    "detections_apres_filtre",
    "temps_total_s",
    "temps_par_image_s",
    "temps_lecture_s",
    "temps_detection_s",
    "temps_projection_filtre_s",
    "temps_suivi_s",
    "temps_equipes_s",
    "temps_ballon_s",
    "energie_wh",
    "ram_max_go",
    "cpu",
    "gpu",
    "torch",
    "ultralytics",
    "resultat",
]

# Colonnes recopiées telles quelles depuis <essai>.essai.json
COLONNES_ESSAI = [
    "date",
    "nom",
    "match",
    "video_id",
    "debut",
    "fin",
    "n_images",
    "modele",
    "imgsz",
    "tuiles",
    "tracker",
    "reglages_suivi",
    "detections_en_cache",
    "conf",
    "marge_filtre_m",
    "k_equipes",
    "arbitre",
    "lissage_s",
    "repetitions",
    "detections_brutes",
    "detections_apres_filtre",
    "temps_total_s",
    "energie_wh",
    "ram_max_go",
    "resultat",
]

# Colonnes affichées à la fin de l'évaluation
COLONNES_AFFICHEES = [
    "nom",
    "rappel",
    "precision",
    "precision_avec_arbitres",
    "idf1",
    "id_switch_par_min",
    "fragmentations",
    "erreur_pos_med_m",
    "erreur_pos_p90_m",
    "hors_terrain_pct",
    "vitesses_sup_10ms_pct",
    "ballon_taux_1m",
    "ballon_taux_2m",
    "ballon_n_images",
    "ballon_present_pct",
    "equipes_accord",
    "temps_total_s",
    "energie_wh",
    "ram_max_go",
]


def lire_predictions(resultat, centre):
    """Range les objets du result.json par image.

    Parameters
    ----------
    resultat : dict
        Contenu du result.json.
    centre : np.ndarray
        Position (2,) du centre du terrain dans le repère de sortie (origine au coin).
        Les positions rendues ont l'origine au centre, comme la vérité GSR.

    Returns
    -------
    dict
        Clés :
        - "joueurs" : {image: (ids, boîtes (n, 4))}, sans les arbitres ;
        - "tous" : {image: (ids, boîtes (n, 4))}, arbitres compris ;
        - "positions" : {(image, id): position (2,)}, arbitres compris ;
        - "pistes" : {id: [(image, x, y), ...]}, pour les vitesses ;
        - "equipes" : {(image, id): "home" / "away" / None} ;
        - "ballon" : {image: position (2,)}.
    """
    joueurs = {}
    tous = {}
    positions = {}
    pistes = {}
    equipes = {}
    ballon = {}
    for frame in resultat["frames"]:
        image = frame["frame_index"]
        ids_joueurs, boites_joueurs = [], []
        ids_tous, boites_tous = [], []
        for objet in frame["objects"]:
            position = np.array(objet["position_m"]) - centre
            if objet["type"] == "ball":
                ballon[image] = position
                continue
            piste = int(objet["id"].split("_")[1])
            ids_tous.append(piste)
            boites_tous.append(objet["video_bbox_px"])
            positions[(image, piste)] = position
            pistes.setdefault(piste, []).append((image, position[0], position[1]))
            if objet["type"] == "player":
                ids_joueurs.append(piste)
                boites_joueurs.append(objet["video_bbox_px"])
                equipes[(image, piste)] = objet["team"]
        joueurs[image] = (
            np.array(ids_joueurs, dtype=int),
            np.array(boites_joueurs, dtype=float).reshape(-1, 4),
        )
        tous[image] = (
            np.array(ids_tous, dtype=int),
            np.array(boites_tous, dtype=float).reshape(-1, 4),
        )
    return {
        "joueurs": joueurs,
        "tous": tous,
        "positions": positions,
        "pistes": pistes,
        "equipes": equipes,
        "ballon": ballon,
    }


def lire_verite(extrait, table, images, centre):
    """Charge la vérité terrain d'un extrait : boîtes MOT et positions GSR.

    Les identifiants MOT et GSR ne sont pas les mêmes : on les relie par
    `correspondance_identifiants`, à partir des pieds MOT projetés sur le terrain.

    Parameters
    ----------
    extrait : dict
        Extrait et vérité de son match, voir `chargeurs.infos_extrait`.
    table : np.ndarray
        Table pixel -> mètres du match.
    images : list of int
        Images de l'extrait.
    centre : np.ndarray
        Position (2,) du centre du terrain dans le repère coin.

    Returns
    -------
    dict
        Clés :
        - "boites" : {image: (ids MOT, boîtes (n, 4))} ;
        - "positions" : {(image, id GSR): position (2,)}, origine au centre ;
        - "equipes" : {(image, id MOT): 0 ou 1} ;
        - "correspondance" : {id MOT: id GSR}.
    """
    mot = charger_mot(extrait["mot"])
    gsr = charger_gsr(extrait["gsr_compact"], min(images), max(images) + 1)

    boites = {}
    pieds_mot = {}
    for image in images:
        lignes = mot[mot[:, 0] == image]
        boites[image] = (lignes[:, 1].astype(int), lignes[:, 2:6])
        pieds_mot[image] = (
            lignes[:, 1].astype(int),
            projeter(pieds(lignes[:, 2:6]), table) - centre,
        )

    positions_gsr = {}
    positions = {}
    equipe_gsr = {}
    for image, lignes in gsr.items():
        positions_gsr[image] = (lignes[:, 1].astype(int), lignes[:, 9:11].astype(float))
        for ligne in lignes:
            positions[(image, int(ligne[1]))] = ligne[9:11].astype(float)
            equipe_gsr[(image, int(ligne[1]))] = int(ligne[3])

    correspondance = correspondance_identifiants(pieds_mot, positions_gsr, images)
    equipes = {}
    for image in images:
        for id_mot in boites[image][0]:
            id_gsr = correspondance.get(int(id_mot))
            if (image, id_gsr) in equipe_gsr:
                equipes[(image, int(id_mot))] = equipe_gsr[(image, id_gsr)]
    return {
        "boites": boites,
        "positions": positions,
        "equipes": equipes,
        "correspondance": correspondance,
    }


def ballon_aux_evenements(verite):
    """Position du ballon de la vérité, seulement aux images d'événements (passes, tirs...).

    Entre les événements, la position fournie est interpolée : on ne s'en sert pas.

    Parameters
    ----------
    verite : dict
        Vérité du match (clés `ballon` et `evenements`), voir `chargeurs.infos_extrait`.

    Returns
    -------
    dict
        {image: (x, y)} en mètres, origine au centre.
    """
    ballon = charger_ballon(verite["ballon"])
    images_evenements = set()
    for evenement in charger_evenements(verite["evenements"]):
        images_evenements.add(evenement["image"])

    positions = {}
    for k in range(len(ballon["image"])):
        image = int(ballon["image"][k])
        x = float(ballon["x_m"][k])
        y = float(ballon["y_m"][k])
        # status -1 = pas de donnée ; sur 132831, certaines positions sont aussi vides (NaN)
        if image in images_evenements and ballon["status"][k] != -1 and np.isfinite([x, y]).all():
            positions[image] = (x, y)
    return positions


def evaluer(chemin_resultat, chemin_videos):
    """Calcule toutes les mesures d'un essai.

    Parameters
    ----------
    chemin_resultat : str
        Chemin du result.json.
    chemin_videos : str
        Chemin de eval/videos.yaml (chemins de la vérité terrain).

    Returns
    -------
    dict
        Une ligne de synthese.csv : {colonne: valeur}, dans l'ordre de `COLONNES`.
    """
    resultat = lire_json(chemin_resultat)
    essai = lire_json(Path(chemin_resultat).with_suffix(".essai.json"))
    with open(chemin_videos, encoding="utf-8") as f:
        videos = yaml.safe_load(f)

    metadata = resultat["metadata"]
    fps = metadata["fps"]
    longueur = metadata["pitch_dimensions_m"]["length"]
    largeur = metadata["pitch_dimensions_m"]["width"]
    # Le result.json a l'origine au coin du terrain, la vérité GSR au centre
    centre = np.array([longueur / 2, largeur / 2])
    images = [frame["frame_index"] for frame in resultat["frames"]]

    # Vérité terrain et calibration du match de l'extrait
    extrait = infos_extrait(videos, metadata["video_id"])
    cfg = charger_config(RACINE / "configs/football.yaml", extrait["match"])
    table = np.load(RACINE / cfg["calibration"]["table"])
    vt = lire_verite(extrait, table, images, centre)
    pred = lire_predictions(resultat, centre)

    # Détection et suivi : en pixels, contre les boîtes MOT
    mesures, apparies = mesures_suivi_pixels(vt["boites"], pred["joueurs"], images, fps)
    mesures_tous, _ = mesures_suivi_pixels(vt["boites"], pred["tous"], images, fps)
    # Projection : en mètres, sur toutes les paires appariées
    erreurs = erreurs_position(apparies, pred["positions"], vt["positions"], vt["correspondance"])
    mesures["erreur_pos_med_m"], mesures["erreur_pos_p90_m"] = mediane_et_p90(erreurs)
    taux, n_images_ballon = taux_ballon(pred["ballon"], ballon_aux_evenements(extrait), images)

    ligne = {}
    for cle in COLONNES_ESSAI:
        ligne[cle] = essai.get(cle)
    ligne["resolution"] = "x".join(str(v) for v in essai["resolution"])
    ligne.update(mesures)
    ligne["precision_avec_arbitres"] = mesures_tous["precision"]
    ligne["rappel_avec_arbitres"] = mesures_tous["rappel"]
    ligne["idf1_avec_arbitres"] = mesures_tous["idf1"]
    ligne["id_switch_par_min_avec_arbitres"] = mesures_tous["id_switch_par_min"]
    toutes_positions = list(pred["positions"].values())
    ligne["protocole"] = PROTOCOLE
    ligne["hors_terrain_pct"] = 100 * part_hors_terrain(toutes_positions, longueur, largeur)
    ligne["vitesses_sup_10ms_pct"] = 100 * part_vitesses_aberrantes(pred["pistes"], fps)
    ligne["ballon_taux_1m"] = taux
    # La vérité ballon est placée près du joueur qui fait l'action (~1 m, journal du 16/12)
    ligne["ballon_taux_2m"], _ = taux_ballon(
        pred["ballon"], ballon_aux_evenements(extrait), images, seuil_m=2.0
    )
    ligne["ballon_n_images"] = n_images_ballon
    ligne["equipes_accord"] = accord_equipes(apparies, vt["equipes"], pred["equipes"])
    ligne["pistes_arbitres"] = len(essai["equipes"]["pistes_arbitres"])
    ligne["vote_equipes_s"] = essai["equipes"].get("vote_fenetre_s")
    ligne["filtre_ballon"] = essai.get("filtre_ballon", False)
    # Essais d'avant le 16/12 : toujours la baseline COCO
    ligne["methode_ballon"] = essai.get("methode_ballon", "coco")
    # Part des images de l'extrait où le résultat donne un ballon (détecté ou interpolé)
    ligne["ballon_present_pct"] = 100 * len(pred["ballon"]) / max(len(images), 1)
    if essai["temps_total_s"] is None:
        ligne["temps_par_image_s"] = float("nan")
    else:
        ligne["temps_par_image_s"] = essai["temps_total_s"] / max(essai["n_images"], 1)
    for etape, duree in essai["temps_etapes_s"].items():
        ligne[f"temps_{etape}_s"] = duree
    for cle in ("cpu", "gpu", "torch", "ultralytics"):
        ligne[cle] = essai["machine"][cle]

    ligne_finale = {}
    for colonne in COLONNES:
        valeur = ligne.get(colonne)
        if isinstance(valeur, float):
            valeur = round(valeur, 4)
        ligne_finale[colonne] = valeur
    return ligne_finale


def ajouter_a_la_synthese(ligne, chemin_synthese):
    """Ajoute une ligne à synthese.csv, sans risque de le vider.

    On relit les lignes existantes, on ajoute la nouvelle, et on réécrit tout le fichier
    avec les colonnes actuelles (`COLONNES`) : une colonne ajoutée depuis reste vide pour
    les anciennes lignes. L'écriture se fait dans un fichier temporaire, renommé seulement
    à la fin : si le script plante en route, l'ancien fichier reste intact.

    Parameters
    ----------
    ligne : dict
        Ligne rendue par `evaluer`.
    chemin_synthese : str
        Chemin du fichier CSV (créé s'il n'existe pas).
    """
    lignes = []
    if Path(chemin_synthese).exists():
        with open(chemin_synthese, newline="", encoding="utf-8") as f:
            lignes = list(csv.DictReader(f))
    lignes.append(ligne)

    temporaire = str(chemin_synthese) + ".tmp"
    with open(temporaire, "w", newline="", encoding="utf-8") as f:
        ecrivain = csv.DictWriter(f, fieldnames=COLONNES, extrasaction="ignore")
        ecrivain.writeheader()
        for ancienne in lignes:
            ecrivain.writerow(ancienne)
    # os.replace remplace le fichier d'un coup : jamais de fichier à moitié écrit
    os.replace(temporaire, chemin_synthese)


def main():
    parseur = argparse.ArgumentParser()
    parseur.add_argument("resultat")
    parseur.add_argument("--videos", default=str(Path(__file__).resolve().parent / "videos.yaml"))
    parseur.add_argument("--synthese", default=str(SYNTHESE))
    args = parseur.parse_args()

    ligne = evaluer(args.resultat, args.videos)
    with open(Path(args.resultat).with_suffix(".mesures.json"), "w", encoding="utf-8") as f:
        json.dump(ligne, f, indent=2)
        f.write("\n")  # fin de fichier propre (hook pre-commit)
    ajouter_a_la_synthese(ligne, args.synthese)

    resume = {}
    for cle in COLONNES_AFFICHEES:
        resume[cle] = ligne[cle]
    print(json.dumps(resume, ensure_ascii=False))


if __name__ == "__main__":
    main()
