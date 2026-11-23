"""Évalue un result.json contre la vérité terrain et ajoute une ligne à synthese.csv.

Exemple :
    python eval/evaluer.py eval/resultats/<essai>.json [--videos eval/videos.yaml]

Lit aussi <essai>.essai.json (temps, énergie, RAM, paramètres), écrit par run.py.
Écrit <essai>.mesures.json et ajoute une ligne à eval/resultats/synthese.csv.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from chargeurs import charger_ballon, charger_evenements, charger_gsr, lire_json  # noqa: E402
from mesures import (  # noqa: E402
    accord_equipes,
    mesures_suivi,
    part_hors_terrain,
    part_vitesses_aberrantes,
    taux_ballon,
)

SYNTHESE = Path(__file__).resolve().parent / "resultats" / "synthese.csv"

# Colonnes de synthese.csv, dans l'ordre
COLONNES = [
    "date",
    "nom",
    "video_id",
    "debut",
    "fin",
    "n_images",
    "resolution",
    "modele",
    "imgsz",
    "tuiles",
    "tracker",
    "conf",
    "marge_filtre_m",
    "k_equipes",
    "arbitre",
    "filtre_ballon",
    "repetitions",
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
    "ballon_n_images",
    "equipes_accord",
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
    "video_id",
    "debut",
    "fin",
    "n_images",
    "modele",
    "imgsz",
    "tuiles",
    "tracker",
    "conf",
    "marge_filtre_m",
    "k_equipes",
    "arbitre",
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
    "ballon_n_images",
    "equipes_accord",
    "temps_total_s",
    "energie_wh",
    "ram_max_go",
]


def lire_predictions(resultat, centre):
    """Range les objets du result.json par image, dans le repère de la vérité (centre).

    Parameters
    ----------
    resultat : dict
        Contenu du result.json.
    centre : np.ndarray
        Position (2,) du centre du terrain dans le repère de sortie (origine au coin).

    Returns
    -------
    dict
        Clés :
        - "joueurs" : {image: (ids, positions)}, sans les arbitres ;
        - "tous" : {image: (ids, positions)}, arbitres compris ;
        - "pistes" : {id: [(image, x, y), ...]}, pour les vitesses ;
        - "equipes" : {(image, id): "home" / "away" / None} ;
        - "ballon" : {image: position (2,)} ;
        - "positions" : liste de toutes les positions (arbitres compris).
    """
    joueurs = {}
    tous = {}
    pistes = {}
    equipes = {}
    ballon = {}
    positions = []
    for frame in resultat["frames"]:
        image = frame["frame_index"]
        ids_joueurs, pos_joueurs = [], []
        ids_tous, pos_tous = [], []
        for objet in frame["objects"]:
            position = np.array(objet["position_m"]) - centre
            if objet["type"] == "ball":
                ballon[image] = position
                continue
            piste = int(objet["id"].split("_")[1])
            ids_tous.append(piste)
            pos_tous.append(position)
            positions.append(position)
            pistes.setdefault(piste, []).append((image, position[0], position[1]))
            if objet["type"] == "player":
                ids_joueurs.append(piste)
                pos_joueurs.append(position)
                equipes[(image, piste)] = objet["team"]
        joueurs[image] = (
            np.array(ids_joueurs, dtype=int),
            np.array(pos_joueurs, dtype=float).reshape(-1, 2),
        )
        tous[image] = (
            np.array(ids_tous, dtype=int),
            np.array(pos_tous, dtype=float).reshape(-1, 2),
        )
    return {
        "joueurs": joueurs,
        "tous": tous,
        "pistes": pistes,
        "equipes": equipes,
        "ballon": ballon,
        "positions": positions,
    }


def ballon_aux_evenements(verite):
    """Position du ballon de la vérité, seulement aux images d'événements (passes, tirs...).

    Entre les événements, la position fournie est interpolée : on ne s'en sert pas.

    Parameters
    ----------
    verite : dict
        Section `verite` de eval/videos.yaml.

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
        if image in images_evenements and ballon["status"][k] != -1:
            positions[image] = (float(ballon["x_m"][k]), float(ballon["y_m"][k]))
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

    # Vérité terrain : positions GSR et équipe de chaque joueur
    gsr = charger_gsr(videos["verite"]["gsr_compact"], min(images), max(images) + 1)
    vt = {}
    equipe_vt = {}
    for image, lignes in gsr.items():
        vt[image] = (lignes[:, 1].astype(int), lignes[:, 9:11].astype(float))
        for ligne in lignes:
            equipe_vt[(image, int(ligne[1]))] = int(ligne[3])

    pred = lire_predictions(resultat, centre)
    mesures, apparies = mesures_suivi(vt, pred["joueurs"], images, fps)
    mesures_tous, _ = mesures_suivi(vt, pred["tous"], images, fps)
    taux, n_images_ballon = taux_ballon(
        pred["ballon"], ballon_aux_evenements(videos["verite"]), images
    )

    ligne = {}
    for cle in COLONNES_ESSAI:
        ligne[cle] = essai.get(cle)
    ligne["resolution"] = "x".join(str(v) for v in essai["resolution"])
    ligne.update(mesures)
    ligne["precision_avec_arbitres"] = mesures_tous["precision"]
    ligne["rappel_avec_arbitres"] = mesures_tous["rappel"]
    ligne["idf1_avec_arbitres"] = mesures_tous["idf1"]
    ligne["id_switch_par_min_avec_arbitres"] = mesures_tous["id_switch_par_min"]
    ligne["hors_terrain_pct"] = 100 * part_hors_terrain(pred["positions"], longueur, largeur)
    ligne["vitesses_sup_10ms_pct"] = 100 * part_vitesses_aberrantes(pred["pistes"], fps)
    ligne["ballon_taux_1m"] = taux
    ligne["ballon_n_images"] = n_images_ballon
    ligne["equipes_accord"] = accord_equipes(apparies, equipe_vt, pred["equipes"])
    ligne["pistes_arbitres"] = len(essai["equipes"]["pistes_arbitres"])
    ligne["filtre_ballon"] = essai.get("filtre_ballon", False)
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
    """Ajoute une ligne à synthese.csv (crée le fichier avec son en-tête s'il n'existe pas).

    Parameters
    ----------
    ligne : dict
        Ligne rendue par `evaluer`.
    chemin_synthese : str
        Chemin du fichier CSV.
    """
    nouveau = not Path(chemin_synthese).exists()
    with open(chemin_synthese, "a", newline="", encoding="utf-8") as f:
        ecrivain = csv.DictWriter(f, fieldnames=COLONNES)
        if nouveau:
            ecrivain.writeheader()
        ecrivain.writerow(ligne)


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
