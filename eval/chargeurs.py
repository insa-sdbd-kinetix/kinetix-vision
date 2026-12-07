"""Chargeurs de la vérité terrain SoccerTrack v2. Formats vérifiés : voir eval/README.md."""

import json

import ijson
import numpy as np

# Colonnes de la copie compacte du GSR (tableau float32)
GSR_COLONNES = ["image", "piste", "role", "equipe", "maillot", "bx", "by", "bw", "bh", "x_m", "y_m"]
ROLES = {"player": 0, "goalkeeper": 1, "referee": 2, "other": 3}
EQUIPES = {"left": 0, "right": 1}


def lire_json(chemin):
    """Lit un fichier JSON.

    Parameters
    ----------
    chemin : str or Path
        Chemin du fichier.

    Returns
    -------
    dict or list
        Contenu du fichier.
    """
    with open(chemin, encoding="utf-8") as f:
        return json.load(f)


def compacter_gsr(chemin_json):
    """Lit un GSR SoccerTrack v2 (2,7 Go) en flux et le résume en un tableau compact.

    Parameters
    ----------
    chemin_json : str
        Chemin du fichier GSR d'une mi-temps.

    Returns
    -------
    np.ndarray
        Tableau (n, 11) float32, colonnes `GSR_COLONNES`. `image` commence à 0 (comme le clip
        MOT), positions en mètres avec l'origine au centre du terrain.
    """
    lignes = []
    with open(chemin_json, "rb") as f:
        for annotation in ijson.items(f, "annotations.item", use_float=True):
            if annotation.get("supercategory") != "object":
                continue  # lignes du terrain, pas un joueur
            attributs = annotation["attributes"]
            boite = annotation["bbox_image"]
            terrain = annotation["bbox_pitch"]
            maillot = str(attributs.get("jersey", ""))
            if maillot.isdigit():
                numero = int(maillot)
            else:
                numero = -1
            # image_id = "3913" + numéro d'image sur 6 chiffres, qui commence à 1
            image = int(annotation["image_id"][-6:]) - 1
            lignes.append(
                [
                    image,
                    annotation["track_id"],
                    ROLES.get(attributs.get("role"), 3),
                    EQUIPES.get(attributs.get("team"), -1),
                    numero,
                    boite["x"],
                    boite["y"],
                    boite["w"],
                    boite["h"],
                    terrain["x_bottom_middle"],
                    terrain["y_bottom_middle"],
                ]
            )
    return np.array(lignes, dtype=np.float32)


def charger_gsr(chemin_npy, debut, fin):
    """Charge la copie compacte du GSR pour une plage d'images.

    Parameters
    ----------
    chemin_npy : str
        Chemin de la copie compacte (voir `compacter_gsr`).
    debut, fin : int
        Plage d'images, `fin` exclue.

    Returns
    -------
    dict
        {numéro d'image: lignes (k, 11) de cette image}.
    """
    gsr = np.load(chemin_npy)
    gsr = gsr[(gsr[:, 0] >= debut) & (gsr[:, 0] < fin)]
    par_image = {}
    for image in np.unique(gsr[:, 0]):
        par_image[int(image)] = gsr[gsr[:, 0] == image]
    return par_image


def charger_mot(chemin_txt):
    """Charge les boîtes MOT (format MOTChallenge).

    Parameters
    ----------
    chemin_txt : str
        Chemin du fichier MOT.

    Returns
    -------
    np.ndarray
        Tableau (n, 10) : image (commence à 0 dans ce dataset), id, x, y, largeur, hauteur,
        puis 4 colonnes inutilisées.
    """
    return np.loadtxt(chemin_txt, delimiter=",", ndmin=2)


def charger_ballon(chemin_npz):
    """Charge la trajectoire du ballon d'une mi-temps.

    Attention : c'est une reconstruction interpolée entre les événements annotés, pas une
    mesure image par image (fiche Hugging Face). `status` = -1 veut dire « pas de donnée ».
    Les autres valeurs (0 à 3) ne sont pas documentées.

    Parameters
    ----------
    chemin_npz : str
        Chemin du fichier `*_ball.npz`.

    Returns
    -------
    dict
        {"image", "x_m", "y_m", "status"} : un tableau par clé, une valeur par image.
        `image` commence à 0. Positions en mètres, origine au centre du terrain.
    """
    ballon = np.load(chemin_npz)
    return {
        "image": ballon["frame"].astype(int) - 1,
        "x_m": ballon["x"].astype(np.float32),
        "y_m": ballon["y"].astype(np.float32),
        "status": ballon["status"].astype(int),
    }


def charger_evenements(chemin_json, mi_temps=1):
    """Charge les événements ballon (passes, tirs...) d'une mi-temps.

    Parameters
    ----------
    chemin_json : str
        Chemin du fichier BAS (`*_12_class_events.json`).
    mi_temps : int, optional
        1 ou 2.

    Returns
    -------
    list of dict
        Les événements, chacun avec une clé `image` ajoutée (commence à 0).
    """
    actions = lire_json(chemin_json)["actions"]
    evenements = []
    for action in actions:
        if str(action.get("gameTime", "")).startswith(f"{mi_temps} "):
            evenement = dict(action)
            evenement["image"] = int(action["frame"]) - 1
            evenements.append(evenement)
    return evenements


def charger_points_calibration(chemin_json):
    """Charge les correspondances pixel <-> mètre fournies avec la calibration.

    Parameters
    ----------
    chemin_json : str
        Chemin du fichier `*_keypoints.json`. Les clés sont les points du terrain, par
        exemple "(52.5,34)", et les valeurs les pixels.

    Returns
    -------
    points_px : np.ndarray
        Points (n, 2) dans l'image, en pixels.
    points_m : np.ndarray
        Points (n, 2) sur le terrain, en mètres (origine au coin : 0..105, 0..68).
    """
    correspondances = lire_json(chemin_json)
    points_px = []
    points_m = []
    for cle, pixel in correspondances.items():
        x, y = cle.strip("()").split(",")
        points_m.append([float(x), float(y)])
        points_px.append(pixel)
    return np.array(points_px, dtype=float), np.array(points_m, dtype=float)


def infos_extrait(videos, video_id):
    """Rassemble ce qu'il faut savoir d'un extrait : sa plage d'images et la vérité de son match.

    Parameters
    ----------
    videos : dict
        Contenu de eval/videos.yaml.
    video_id : str
        Identifiant de l'extrait, par exemple "v1".

    Returns
    -------
    dict
        Clés de l'extrait (match, debut, fin, role) et de son match (source, mot, gsr_compact,
        ballon, evenements).
    """
    extrait = dict(videos["videos"][video_id])
    extrait.update(videos["matchs"][extrait["match"]])
    return extrait
