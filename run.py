"""Pipeline Kinetix : vidéo -> result.json, au format de sortie défini par l'équipe.

Exemple :
    python run.py donnees/soccertrack_v2/mot/clips/128057.mp4 --video-id v1 \
        --debut 400 --fin 1150 [--tracker botsort] [--modele ...] [--tuiles]

Écrit aussi <sortie>.essai.json (temps par étape, RAM, énergie, machine, paramètres),
<sortie>.analyse.json (statistiques et actions, voir analyser.py) et 3 captures annotées dans
eval/captures/. Les modules de vision/ ne lisent et n'écrivent pas de fichier : ils calculent.
"""

import argparse
import json
import os
import platform
import resource
import statistics
import subprocess
import sys
import time
import zlib
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import yaml

from analyser import analyser, ecrire_regard, reseau_actions, tableaux, trouver_actions
from vision.modules.actions.actions import sens_attaque
from vision.modules.actions.regard import charger_regard, regarder
from vision.modules.ballon import avis_joueurs as avis_des_joueurs
from vision.modules.ballon import jeu_en_cours
from vision.modules.ballon.ballon import (
    choisir_ballon,
    choisir_ballons,
    dans_zone,
    empiler_temps,
    fusionner_candidats,
    masquer_arrets,
    sur_un_joueur,
    trier_candidats,
    zone_a_fouiller,
)
from vision.modules.ballon.corners import chercher_corners, place_du_ballon
from vision.modules.ballon.mains import (
    avis_mains,
    ballons_tenus,
    charger_mains,
    pres_des_buts,
    pres_des_touches,
    vignettes_corps,
)
from vision.modules.ballon.touches import ballons_en_touche, lanceurs_reconnus
from vision.modules.ballon.verificateur import ECARTS, charger_verificateur, verifier
from vision.modules.equipes.equipes import (
    ARBITRE,
    descripteurs_maillots,
    etiqueter_equipes,
    gardiens,
    joueurs_pris_pour_arbitres,
    roles_et_equipes,
    sans_les_extremes,
)
from vision.modules.joueurs.joueurs import (
    classes_du_modele,
    detecter,
    detecter_tuiles,
    fusionner_classes,
    ids_ballon,
)
from vision.modules.suivi.apparence import charger_modele, decouper, decrire, recouvrements
from vision.modules.suivi.identites import combler_trous, identifier
from vision.modules.suivi.numeros import (
    attribuer_numeros,
    charger_lecteur,
    compter_nettes,
    decouper_dos,
    lire,
)
from vision.modules.suivi.suivi import creer_tracker, suivre
from vision.modules.terrain.camera import (
    ajuster_camera,
    boites_origine,
    position_camera,
    redresser_camera,
    redresser_image,
    table_camera,
    terrain_vers_image,
    zone_ballon,
)
from vision.modules.terrain.lignes import (
    caler_sur_image,
    calibrer,
    fond_video,
    raccorder,
    tourner_sur_image,
)
from vision.modules.terrain.stabilite import (
    amplitude,
    boites_vers_image,
    boites_vers_reference,
    fond_stable,
    suivre_camera,
)
from vision.modules.terrain.terrain import table_projection
from vision.modules.trajectoires.trajectoires import (
    dans_terrain,
    lisser_piste,
    pieds,
    positions_ballon,
    projeter,
)
from vision.modules.trajectoires.vol import hauteur_camera, place_camera, poser_au_sol, viser, vols

ETAPES = ["lecture", "detection", "projection_filtre", "suivi", "equipes", "ballon"]
# Réglages de `ballon.mains` qui ne sont pas ceux de `ballons_tenus`
HORS_MAINS = ("modele", "surface_m", "conf_sure", "lanceur")

# Méthodes de détection du ballon (`ballon.methode` dans la config, ou --ballon)
METHODES_BALLON = ["coco", "soccana", "kinetix"]

# Nom des 4 coins du terrain dans le JSON de sortie, en part de la longueur et de la largeur
COINS = {
    (0, 0): "top_left_corner",
    (1, 0): "top_right_corner",
    (0, 1): "bottom_left_corner",
    (1, 1): "bottom_right_corner",
}

# Couleur des boîtes sur les captures (BGR) : home en rouge, away en cyan, arbitre en jaune
COULEURS_CAPTURE = {"home": (0, 0, 255), "away": (255, 200, 0), None: (0, 255, 255)}


def lire_yaml(chemin):
    """Lit un fichier YAML.

    Parameters
    ----------
    chemin : str or Path
        Chemin du fichier.

    Returns
    -------
    dict
        Contenu du fichier.
    """
    with open(chemin, encoding="utf-8") as f:
        return yaml.safe_load(f)


def ecrire_json(donnees, chemin, indent=None):
    """Écrit des données dans un fichier JSON.

    Parameters
    ----------
    donnees : dict
        Données à écrire.
    chemin : str or Path
        Chemin du fichier.
    indent : int or None, optional
        Indentation (None = fichier compact).
    """
    with open(chemin, "w", encoding="utf-8") as f:
        json.dump(donnees, f, indent=indent)
        f.write("\n")  # fin de fichier propre (hook pre-commit)


def charger_config(chemin, match=None):
    """Lit la config du sport, puis celle du match (calibration).

    Parameters
    ----------
    chemin : str or Path
        Config du sport, par exemple configs/football.yaml.
    match : str or None, optional
        Identifiant du match ou nom de la vidéo. None = le match par défaut de la config.

    Returns
    -------
    dict
        Config complète. La config du match est lue dans <dossier de la config>/matchs/<match>.yaml
        ; sans ce fichier, la caméra est calibrée toute seule sur les lignes blanches (`auto`).
    """
    cfg = lire_yaml(chemin)
    if match is not None:
        cfg["match"] = str(match)
    fichier = Path(chemin).parent / "matchs" / f"{cfg['match']}.yaml"
    calibration = {"type": "auto"}
    if fichier.exists():
        calibration = lire_yaml(fichier)["calibration"]
    calibration.setdefault("table", f"donnees/cache/table_{cfg['match']}.npy")
    calibration.setdefault("camera", f"donnees/cache/camera_{cfg['match']}.json")
    # Caméra qui bouge : image pour laquelle vaut la calibration, et caméra calée sur elle
    calibration.setdefault("reference", f"donnees/cache/reference_{cfg['match']}.png")
    calee = Path(calibration["camera"]).with_suffix(".calee.json")
    if calee.exists():
        calibration["camera"] = str(calee)
    cfg["calibration"] = calibration
    return cfg


def cle_video(chemin_video):
    """Nom et taille du fichier : deux vidéos appelées match.mp4 n'ont pas la même caméra."""
    return f"{Path(chemin_video).stem}-{Path(chemin_video).stat().st_size}"


def signature(camera):
    """8 caractères propres à une caméra, pour ne pas relire un cache fait avec une autre."""
    return f"{zlib.crc32(json.dumps(camera['parametres']).encode()):08x}"


def match_de_la_video(chemin_video, chemin_config):
    """Match d'une vidéo : celui dont la config porte le début de son nom, sinon `cle_video`."""
    nom = cle_video(chemin_video)
    for fichier in sorted((Path(chemin_config).parent / "matchs").glob("*.yaml")):
        if nom.startswith(fichier.stem):
            return fichier.stem
    return nom


def lire_points(calibration, dimensions):
    """Points de calibration du match : (pixels (n, 2), mètres (n, 2)).

    `points` est une liste [x_m, y_m, colonne, ligne] écrite dans la config du match, ou un
    fichier JSON de SoccerTrack v2 {"(x, y)": [colonne, ligne]}.
    """
    points = calibration["points"]
    if isinstance(points, str):
        with open(points, encoding="utf-8") as f:
            points = json.load(f)
        lignes = [
            [*(float(v) for v in cle.strip("()").split(",")), *pixel]
            for cle, pixel in points.items()
        ]
    else:
        lignes = points
    lignes = np.array(lignes, dtype=float)
    dedans = (lignes[:, :2] >= 0).all(axis=1) & (lignes[:, :2] <= dimensions).all(axis=1)
    return lignes[dedans, 2:], lignes[dedans, :2]


def observer_joueurs(chemin_video, modele, cfg, n_images=15, carte=None):
    """Boîtes des personnes sur quelques images réparties dans la vidéo, à pleine résolution.

    Servent à la calibration automatique (les pieds) et à l'échelle de l'image (la taille, dans
    la vue redressée si `carte` n'est pas None).
    """
    video = cv2.VideoCapture(str(chemin_video))
    total = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    boites = [np.zeros((0, 4))]
    for numero in np.linspace(0, max(total - 2, 0), n_images).astype(int):
        video.set(cv2.CAP_PROP_POS_FRAMES, int(numero))
        lue, image = video.read()
        if not lue:
            continue
        image = redresser_image(image, carte)
        imgsz = min(multiple_de_32(image.shape[1]), cfg["detection"]["imgsz_max"])
        personnes = detecter(modele, image, imgsz, 0.4, classes=classes_du_modele(modele.names))
        boites.append(personnes["personnes"][:, :4])
    video.release()
    return np.concatenate(boites)


def multiple_de_32(taille):
    """Taille d'entrée de YOLO : multiple de 32 juste au-dessus."""
    return int(np.ceil(taille / 32) * 32)


def adapter_reglages(cfg, hauteur_joueur, largeur_image, fps):
    """Adapte à la vidéo les réglages en pixels et en images, mis au point sur SoccerTrack v2.

    Un ballon ou un joueur deux fois plus gros se déplace de deux fois plus de pixels ; à
    50 images/s il se déplace de deux fois moins par image, et une seconde compte deux fois
    plus d'images. Entre 0,7 et 1,4 fois la référence, rien ne change : la taille des joueurs
    varie déjà d'autant entre les 4 matchs de SoccerTrack v2.

    Parameters
    ----------
    cfg : dict
        Configuration du sport, modifiée sur place (section `reference` : hauteur médiane des
        joueurs, largeur et images par seconde des vidéos de mise au point).
    hauteur_joueur : float
        Hauteur médiane des joueurs dans la vidéo, en pixels.
    largeur_image : int
        Largeur de la vidéo, en pixels.
    fps : float
        Images par seconde de la vidéo.

    Returns
    -------
    dict
        `echelle` (1 = comme SoccerTrack v2) et `cadence` (1 = 25 images/s).
    """
    reference = cfg["reference"]
    echelle = hauteur_joueur / reference["hauteur_joueur_px"]
    if abs(np.log2(echelle)) < 0.5:  # entre 0,7 et 1,4 : comme les vidéos de référence
        echelle = 1.0
    cadence = fps / reference["fps"]
    detection, ballon, identites = cfg["detection"], cfg["ballon"], cfg["identites"]

    # Joueurs : même taille à l'entrée du détecteur que dans les vidéos d'entraînement
    # (à 10 % près), par paliers de racine de 2
    rapport = largeur_image / reference["largeur_px"] / echelle
    rapport = 2 ** (np.ceil(2 * np.log2(rapport) - 0.3) / 2)
    detection["imgsz"] = min(
        multiple_de_32(detection["imgsz"] * rapport - 16),
        multiple_de_32(1.5 * largeur_image),
        detection["imgsz_max"],
    )
    detecteur = ballon.get(ballon.get("methode", "coco")) or {}
    if detecteur.get("tuiles"):
        detecteur["tuiles"]["taille"] = multiple_de_32(
            round(detecteur["tuiles"]["taille"] * echelle / 32) * 32
        )

    def ajuster(section, cles, facteur, entier=False):
        for cle in cles:
            if section and section.get(cle) is not None:
                valeur = section[cle] * facteur
                section[cle] = max(1, round(valeur)) if entier else valeur

    ajuster(detecteur, ["pas_avis"], cadence, entier=True)
    vitesse = echelle / cadence
    trajectoire, ponts = ballon.get("trajectoire"), ballon.get("ponts")
    immobiles = ballon.get("immobiles")
    ajuster(trajectoire, ["v_max_px"], vitesse)
    ajuster(ponts, ["v_max_px", "v_lente_px"], vitesse)
    ajuster(ponts, ["rayon_px"], echelle)
    ajuster(immobiles, ["rayon_px"], echelle)
    ajuster(ballon.get("decor"), ["rayon_px"], echelle)
    ajuster(ballon["fouille"], ["rayon_px", "saut_px"], echelle)
    if ballon["fouille"]["pas"] > 1:
        ajuster(ballon["fouille"], ["pas"], cadence, entier=True)
    ajuster(ballon.get("dehors"), ["rayon_px"], echelle)
    ajuster(ballon.get("dehors"), ["fenetre"], cadence, entier=True)
    ajuster(ballon.get("decor"), ["fenetre", "fenetre_loin", "pas"], cadence, entier=True)
    ajuster(trajectoire, ["trou_max"], cadence, entier=True)
    ajuster(ballon.get("allers_retours"), ["loin_px", "fixe_px"], echelle)
    ajuster(ballon.get("allers_retours"), ["duree"], cadence, entier=True)
    ajuster(ponts, ["trou_max"], cadence, entier=True)
    ajuster(immobiles, ["fenetre"], cadence, entier=True)
    ajuster(ballon.get("incertain"), ["demi_fenetre", "court"], cadence, entier=True)
    ajuster(ballon.get("arrets"), ["demi_fenetre"], cadence, entier=True)
    avis_net = (ballon.get("avis_joueurs") or {}).get("net")
    ajuster(avis_net, ["rayon_px"], echelle)
    ajuster(avis_net, ["pas"], cadence, entier=True)
    ajuster(identites, ["marge_croisement", "morceau_min", "combler_max"], cadence, entier=True)
    ajuster(identites.get("apparence"), ["pas"], cadence, entier=True)
    return {"echelle": round(float(echelle), 3), "cadence": round(float(cadence), 3)}


def echelle_video(cfg, chemin_video, modele, carte=None):
    """Hauteur médiane des joueurs de la vidéo, en pixels, gardée en cache."""
    suffixe = "" if carte is None else "_" + cfg["calibration"]["signature"]
    cache = Path(f"donnees/cache/echelle_{cle_video(chemin_video)}{suffixe}.json")
    if cache.exists():
        with open(cache, encoding="utf-8") as f:
            return json.load(f)["hauteur_joueur_px"]
    boites = observer_joueurs(chemin_video, modele, cfg, n_images=8, carte=carte)
    if len(boites) < 20:
        return cfg["reference"]["hauteur_joueur_px"]
    hauteur = float(np.median(boites[:, 3]))
    cache.parent.mkdir(parents=True, exist_ok=True)
    hauteur = round(hauteur, 1)
    ecrire_json({"hauteur_joueur_px": hauteur}, cache)
    return hauteur


def trouver_camera(cfg, chemin_video, modele):
    """Caméra du match, d'après des points cliqués (`points`) ou les lignes blanches (`auto`).

    Parameters
    ----------
    cfg : dict
        Configuration du sport (sections `calibration` et `terrain`).
    chemin_video : str
        Vidéo de la caméra.
    modele : ultralytics.YOLO
        Détecteur des joueurs.

    Returns
    -------
    dict
        Caméra, voir `camera.ajuster_camera`. Gardée en cache (`calibration.camera`).
    """
    calibration = cfg["calibration"]
    cache = Path(calibration["camera"])
    if cache.exists():
        with open(cache, encoding="utf-8") as f:
            return json.load(f)
    dimensions = (cfg["terrain"]["longueur_m"], cfg["terrain"]["largeur_m"])
    if calibration["type"] == "points":
        points = lire_points(calibration, dimensions)
        camera = ajuster_camera(*points, calibration["taille"], dimensions)
    else:
        print("calibration automatique du terrain (une seule fois par caméra)...")
        fond = calibration.pop("fond", None)
        fond = fond_video(chemin_video) if fond is None else fond
        joueurs = observer_joueurs(chemin_video, modele, cfg)
        tailles = cfg["terrain"]["taille_joueurs_m"]
        camera = calibrer(fond, joueurs if len(joueurs) > 20 else None, dimensions, tailles)
        accord = camera["accord"] if camera else 0.0
        if accord < cfg["terrain"]["accord_min"]:
            raise ValueError(
                f"Lignes du terrain mal reconnues (accord {accord:.2f}). Donner au moins 6 points "
                f"dans configs/matchs/{cfg['match']}.yaml (type: points)."
            )
    cache.parent.mkdir(parents=True, exist_ok=True)
    ecrire_json(camera, cache, indent=2)
    return camera


def suivre_mouvement(cfg, args, fps, modele):
    """Suit la caméra si elle bouge, et cale alors la calibration sur le terrain stabilisé.

    L'image de référence est gardée en cache avec la caméra du match : la 2e mi-temps est ramenée à
    la même image que la 1re. Une caméra immobile ne change rien au reste du pipeline.

    Parameters
    ----------
    cfg : dict
        Configuration du sport ; `calibration.camera` devient la caméra calée si elle bouge.
    args : argparse.Namespace
        Arguments de la ligne de commande (`video`, `debut`, `fin`).
    fps : float
        Images par seconde de la vidéo.
    modele : ultralytics.YOLO
        Voir `trouver_camera`.

    Returns
    -------
    dict or None
        Voir `stabilite.suivre_camera`. None = caméra immobile.
    """
    reglages, calibration = cfg["terrain"].get("stabilite"), cfg["calibration"]
    if not reglages or calibration["type"] == "soccertrack_v2" or args.fin - args.debut < 2:
        return None
    chemin = Path(calibration["reference"])
    reference = cv2.imread(str(chemin)) if chemin.exists() else None
    if reference is None:
        video = cv2.VideoCapture(args.video)
        video.set(cv2.CAP_PROP_POS_FRAMES, args.debut)
        lue, reference = video.read()
        video.release()
        if not lue:
            return None
        chemin.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(chemin), reference)
    controles = np.linspace(args.debut, args.fin - 1, reglages["controles"]).astype(int)
    essai = suivre_camera(args.video, np.unique(controles), reference)
    if len(essai["images"]) < 0.7 * len(np.unique(controles)):
        print("ATTENTION : décor mal suivi, mouvements de la caméra non corrigés")
        return None
    if amplitude(essai).max() < reglages["seuil_px"]:
        return None
    print(f"caméra qui bouge (jusqu'à {amplitude(essai).max():.0f} px) : suivie sur le décor")
    pas = max(1, round(reglages["pas_s"] * fps))
    numeros = np.unique([*range(args.debut, args.fin, pas), args.fin - 1])
    mouvement = suivre_camera(args.video, numeros, reference)
    calee = Path(calibration["camera"])
    if calee.suffixes[-2:] != [".calee", ".json"]:
        calee = calee.with_suffix(".calee.json")
        fond = fond_stable(args.video, mouvement)
        if calibration["type"] == "points":
            camera = trouver_camera(cfg, args.video, modele)
            dimensions = (cfg["terrain"]["longueur_m"], cfg["terrain"]["largeur_m"])
            tournee = tourner_sur_image(fond, camera, dimensions)
            if tournee is None:
                print("lignes trop pâles pour recaler la caméra : calibration fournie gardée")
            else:
                camera = tournee
                for rayons in ((16, 10, 6, 4, 3), (6, 4, 3), (6, 4, 3)):
                    camera = caler_sur_image(fond, camera, dimensions, rayons)
                camera = raccorder(fond, camera, dimensions)
            ecrire_json(camera, calee, indent=2)
        else:
            calibration["fond"] = fond
        calibration["camera"] = str(calee)
    return mouvement


def charger_vue(cfg, chemin_video, modele):
    """Table pixel -> mètres et, pour une vidéo à plat très large, carte de la vue redressée.

    Avec une carte, tout le pipeline travaille dans la vue (`calibration.vue`) ; les boîtes
    reviennent dans les pixels de la vidéo à l'écriture du résultat (`construire_resultat`).

    Returns
    -------
    table : np.ndarray
        Table (h, w, 2) de la vue, voir `terrain.table_projection`.
    carte : np.ndarray or None
        Voir `camera.redresser_camera`.
    hauteur_joueur : float
        Hauteur médiane des joueurs dans la vue, en pixels.
    """
    if cfg["calibration"]["type"] == "soccertrack_v2":
        return charger_table(cfg), None, echelle_video(cfg, chemin_video, modele)
    camera = trouver_camera(cfg, chemin_video, modele)
    etirement_max = cfg["detection"]["etirement_max"]
    vue, carte = redresser_camera(camera, etirement_max)
    if carte is not None or cfg["calibration"]["type"] == "auto":
        cfg["calibration"]["signature"] = signature(vue)
    hauteur = echelle_video(cfg, chemin_video, modele, carte)
    if carte is not None:
        # Mêmes joueurs, mêmes réglages pour toutes les vidéos redressées
        zoom = max(1.0, cfg["detection"]["hauteur_vue_px"] / hauteur)
        vue, carte = redresser_camera(camera, etirement_max, zoom)
        hauteur *= zoom
        cfg["calibration"].update(vue=vue, signature=signature(vue))
    return table_camera(vue), carte, hauteur


def charger_table(cfg):
    """Charge la table pixel -> mètres, ou la calcule et la garde en cache la première fois.

    Parameters
    ----------
    cfg : dict
        Configuration du sport (section `calibration`).

    Returns
    -------
    np.ndarray
        Table (h, w, 2), voir `terrain.table_projection`.
    """
    calibration = cfg["calibration"]
    if calibration["type"] != "soccertrack_v2":
        return table_camera(trouver_camera(cfg, None, None))
    if Path(calibration["table"]).exists():
        return np.load(calibration["table"])

    homographie_inverse = np.load(calibration["homographie_terrain_vers_image"])
    carte = np.load(calibration["carte_distorsion"])
    table = table_projection(carte, np.linalg.inv(homographie_inverse))
    Path(calibration["table"]).parent.mkdir(parents=True, exist_ok=True)
    np.save(calibration["table"], table)
    return table


def lire_camera(cfg):
    """Modèle de caméra des images analysées, voir `camera.ajuster_camera`."""
    camera = cfg["calibration"].get("vue")
    if camera is None:
        with open(cfg["calibration"]["camera"], encoding="utf-8") as f:
            camera = json.load(f)
    return camera


def charger_zone_ballon(cfg, table):
    """Pixels où chercher le ballon, voir `camera.zone_ballon`.

    Avec la calibration fournie par SoccerTrack v2 (pas de modèle de caméra), seulement le terrain.
    """
    marge = cfg["ballon"].get("marge_m", cfg["filtre_hors_terrain"]["marge_m"])
    if cfg["calibration"]["type"] == "soccertrack_v2":
        return masque_terrain(table, cfg, marge)
    dimensions = (cfg["terrain"]["longueur_m"], cfg["terrain"]["largeur_m"])
    return zone_ballon(lire_camera(cfg), dimensions, cfg["ballon"]["hauteur_max_m"], marge)


def decrire_calibration(cfg):
    """Section `calibration` du JSON de sortie.

    `homography_matrix` va de l'image *corrigée de la distorsion* au terrain (repère coin) pour
    SoccerTrack v2 ; elle vaut None avec un modèle de caméra, décrit alors dans `camera` : un
    panoramique ne se ramène pas à une homographie.
    """
    calibration = cfg["calibration"]
    dimensions = np.array([cfg["terrain"]["longueur_m"], cfg["terrain"]["largeur_m"]])
    if calibration["type"] == "soccertrack_v2":
        matrice = np.linalg.inv(np.load(calibration["homographie_terrain_vers_image"])).tolist()
        pixels, metres = lire_points(calibration, dimensions)
        coins = {tuple(m): p.tolist() for p, m in zip(pixels, metres, strict=True)}
        methode, camera = "soccertrack_fournie", None
    else:
        with open(calibration["camera"], encoding="utf-8") as f:
            camera = json.load(f)
        matrice, methode = None, "camera_" + calibration["type"]
        metres = np.array(list(COINS)) * dimensions
        coins = {
            tuple(m): arrondir(p, 1)
            for p, m in zip(terrain_vers_image(metres, camera), metres, strict=True)
        }
    reperes = []
    for coin, nom in COINS.items():
        x, y = (float(v) for v in np.array(coin) * dimensions)
        reperes.append({"name": nom, "video_point_px": coins[(x, y)], "pitch_point_m": [x, y]})
    sortie = {"method": methode, "homography_matrix": matrice, "pitch_landmarks": reperes}
    if camera is not None:
        sortie["camera"] = camera
    return sortie


def filtre_terrain(boites, table, cfg, marge_m=None):
    """Garde les boîtes dont les pieds sont sur le terrain (à la marge de la config près).

    Parameters
    ----------
    boites : np.ndarray
        Boîtes (n, 5 ou plus) : x, y, largeur, hauteur, ...
    table : np.ndarray
        Table pixel -> mètres.
    cfg : dict
        Configuration du sport.
    marge_m : float, optional
        Marge en mètres ; par défaut `filtre_hors_terrain.marge_m`.

    Returns
    -------
    np.ndarray
        Booléens (n,).
    """
    positions = projeter(pieds(boites[:, :4]), table)
    return dans_terrain(
        positions,
        cfg["terrain"]["longueur_m"],
        cfg["terrain"]["largeur_m"],
        cfg["filtre_hors_terrain"]["marge_m"] if marge_m is None else marge_m,
    )


def chemin_cache(args, cfg):
    """Chemin du fichier de cache des détections pour cette vidéo, cet extrait et ce détecteur.

    Parameters
    ----------
    args : argparse.Namespace
        Arguments de la ligne de commande.
    cfg : dict
        Configuration du sport.

    Returns
    -------
    Path
        Par exemple donnees/cache/detections/128057_400-1150_yolo11n_2560.npz.
    """
    if args.tuiles:
        taille = "tuiles" + str(cfg["detection"]["tuiles"]["taille"])
    else:
        taille = str(args.imgsz)
    nom = f"{Path(args.video).stem}_{args.debut}-{args.fin}_{Path(args.modele).stem}_{taille}"
    # Avec un détecteur de ballon dédié, les ballons du cache ne viennent plus du même modèle
    if methode_ballon(cfg) != "coco":
        nom += f"_ballon-{methode_ballon(cfg)}"
        tuiles = cfg["ballon"][methode_ballon(cfg)].get("tuiles") or {}
        if tuiles.get("imgsz", tuiles.get("taille")) != tuiles.get("taille"):
            nom += f"-t{tuiles['taille']}x{tuiles['imgsz']}"
        # Détecteur de l'équipe : plusieurs versions de poids coexistent
        if not cfg["ballon"][methode_ballon(cfg)].get("depot"):
            for cle in ("fichier", "second", "verificateur"):
                if cfg["ballon"][methode_ballon(cfg)].get(cle):
                    nom += "-" + Path(cfg["ballon"][methode_ballon(cfg)][cle]).stem
        # Le seuil change les candidats gardés : un cache à 0.05 ne sert pas pour 0.01
        nom += f"-c{cfg['ballon'][methode_ballon(cfg)]['conf']:g}"
        if cfg["ballon"][methode_ballon(cfg)].get("avis", {}).get("decalage"):
            nom += f"-d{cfg['ballon'][methode_ballon(cfg)]['avis']['decalage']:g}"
        if modele_mains(cfg):
            nom += "-" + Path(modele_mains(cfg)).stem
        if cfg["ballon"]["fouille"]["pas"] > 1:
            nom += f"-p{cfg['ballon']['fouille']['pas']}"
    # Vue redressée et zone de recherche du ballon dépendent de la caméra trouvée
    if cfg.get("calibration", {}).get("signature"):
        nom += f"_cam{cfg['calibration']['signature']}"
    return Path("donnees/cache/detections") / f"{nom}.npz"


def charger_cache(chemin):
    """Charge les détections gardées en cache.

    Parameters
    ----------
    chemin : Path
        Fichier écrit par `sauver_cache`.

    Returns
    -------
    dict
        {numéro d'image: {"personnes": (n, 5), "ballons": (m, 5), "autres": (k, 5)}}.
        "autres" (arbitres, staff) est vide pour un cache d'un détecteur sans cette classe.
    """
    groupes = {"p": "personnes", "b": "ballons", "a": "autres", "t": "tenus"}
    cache = {}
    with np.load(chemin) as fichier:
        for cle in fichier.files:
            numero = int(cle[1:])
            cache.setdefault(numero, {"autres": np.zeros((0, 5), dtype=np.float32)})
            cache[numero][groupes[cle[0]]] = fichier[cle]
    return cache


def sauver_cache(cache, chemin):
    """Enregistre les détections de chaque image (clés p<numéro>, b<numéro>, a<numéro>).

    Parameters
    ----------
    cache : dict
        {numéro d'image: {"personnes": (n, 5), "ballons": (m, 5)}}.
    chemin : Path
        Fichier .npz à écrire.
    """
    tableaux = {}
    for numero, detections in cache.items():
        tableaux[f"p{numero}"] = detections["personnes"]
        tableaux[f"b{numero}"] = detections["ballons"]
        if len(detections.get("autres", [])):
            tableaux[f"a{numero}"] = detections["autres"]
        if "tenus" in detections:
            tableaux[f"t{numero}"] = detections["tenus"]
    chemin.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(chemin, **tableaux)


def lire_reglages(textes):
    """Convertit les réglages du suivi donnés en ligne de commande.

    Parameters
    ----------
    textes : list of str
        Par exemple ["track_buffer=90", "with_reid=True"].

    Returns
    -------
    dict
        Par exemple {"track_buffer": 90, "with_reid": True} (valeurs lues comme en YAML).
    """
    reglages = {}
    for texte in textes:
        cle, valeur = texte.split("=", 1)
        reglages[cle] = yaml.safe_load(valeur)
    return reglages


def reglages_suivi(args, cfg):
    """Réglages du tracker : ceux de la config, remplacés par ceux de la ligne de commande.

    Parameters
    ----------
    args : argparse.Namespace
        Arguments de la ligne de commande (`reglage_suivi`).
    cfg : dict
        Configuration du sport (`suivi.reglages`).

    Returns
    -------
    dict
        Par exemple {"new_track_thresh": 0.4}.
    """
    reglages = dict(cfg["suivi"].get("reglages") or {})
    reglages.update(lire_reglages(args.reglage_suivi))
    return reglages


def methode_ballon(cfg):
    """Méthode de détection du ballon de la config.

    Parameters
    ----------
    cfg : dict
        Configuration du sport (section `ballon`, facultative).

    Returns
    -------
    str
        "coco" (baseline, par défaut) ou "soccana".
    """
    return (cfg.get("ballon") or {}).get("methode", "coco")


def charger_detecteur_ballon(cfg):
    """Charge le détecteur de ballon dédié, en téléchargeant ses poids la première fois.

    Les poids vont dans `donnees/modeles/` (ignoré par Git), jamais dans le dépôt.

    Parameters
    ----------
    cfg : dict
        Configuration du sport (section `ballon`).

    Returns
    -------
    modeles : list of ultralytics.YOLO or None
        Le détecteur `fichier` et, s'il y en a un, le détecteur `second` (mêmes classes).
        None pour la méthode "coco" (le ballon vient alors du détecteur des personnes).
    classes : dict or None
        {"ballons": numéros des classes de ballon du modèle}.
    verificateur : torch.nn.Module or None
        Second avis `verificateur` sur chaque candidat, voir le module `ballon.verificateur`.
    """
    if methode_ballon(cfg) == "coco":
        return None, None, None
    from ultralytics import YOLO

    reglages = cfg["ballon"][methode_ballon(cfg)]
    chemin = Path(reglages["dossier"]) / reglages["fichier"]
    if not chemin.exists() and not reglages.get("depot"):
        raise FileNotFoundError(f"Poids du détecteur de ballon introuvables : {chemin}")
    if not chemin.exists():
        from huggingface_hub import hf_hub_download

        hf_hub_download(
            repo_id=reglages["depot"],
            filename=reglages["fichier"],
            revision=reglages.get("revision"),
            local_dir=reglages["dossier"],
        )
    modele = YOLO(str(chemin))
    ids = ids_ballon(modele.names)
    if not ids:
        raise ValueError(f"Aucune classe de ballon dans {chemin} : {modele.names}")
    modeles = [modele]
    if reglages.get("second"):
        modeles.append(YOLO(str(Path(reglages["dossier"]) / reglages["second"])))
    verificateur = None
    if reglages.get("verificateur"):
        verificateur = charger_verificateur(Path(reglages["dossier"]) / reglages["verificateur"])
    return modeles, {"ballons": ids}, verificateur


def filtre_joueur_ballon(cfg):
    """Réglages de `sur_un_joueur` : ceux du détecteur choisi, sinon ceux de `ballon`."""
    methode = methode_ballon(cfg)
    commun = cfg["ballon"].get("filtre_joueur", {})
    return cfg["ballon"].get(methode, {}).get("filtre_joueur", commun)


def ecarts_lus(cfg):
    """Écarts en images des voisines à lire : détecteur temporel et vérificateur de ballon."""
    if methode_ballon(cfg) == "coco":
        return ()
    reglages = cfg["ballon"][methode_ballon(cfg)]
    temporel = int(reglages.get("temporel", 0))
    ecarts = {-temporel, temporel}
    if reglages.get("verificateur") or modele_mains(cfg):
        ecarts |= set(ecarts_avis(cfg))
    return tuple(sorted(ecarts - {0}))


def modele_mains(cfg):
    """Fichier du réseau « le gardien tient le ballon », None s'il manque ou n'est pas demandé."""
    reglages = cfg["ballon"].get("mains")
    if not reglages or methode_ballon(cfg) == "coco" or not Path(reglages["modele"]).exists():
        return None
    return reglages["modele"]


def ecarts_avis(cfg):
    """Images regardées par le vérificateur, espacées comme à 25 images/s (`pas_avis`)."""
    pas = cfg["ballon"][methode_ballon(cfg)].get("pas_avis", 1)
    return [ecart * pas for ecart in ECARTS]


def reglages_avis(cfg):
    """Réglages de `verificateur.verifier` : la vignette suit la taille des tuiles."""
    reglages = cfg["ballon"][methode_ballon(cfg)]
    return {"cote": 2 * round(reglages["tuiles"]["taille"] / 10), **reglages.get("avis", {})}


def lire_images(video, debut, fin, ecarts=(), carte=None):
    """Lit les images de l'extrait, chacune avec ses voisines.

    Un détecteur temporel (voir `ballon.empiler_temps`) ou le vérificateur de ballon regardent
    aussi les images d'avant et d'après, même hors de l'extrait : un extrait découpé entre
    plusieurs processus donne ainsi le même résultat. Au bord de la vidéo, une voisine manquante
    est remplacée par l'image elle-même.

    Parameters
    ----------
    video : cv2.VideoCapture
        Vidéo ouverte, placée ici sur la première image utile.
    debut, fin : int
        Images [debut, fin).
    ecarts : sequence of int, optional
        Voisines voulues, par exemple (-2, 2).
    carte : np.ndarray or None, optional
        Voir `camera.redresser_camera`. None = images telles quelles.

    Yields
    ------
    numero : int
    image : np.ndarray
    voisines : dict
        {écart: image}.
    """
    avance, retard = max((0, *ecarts)), min((0, *ecarts))
    tampon = {}
    lue = max(debut + retard, 0)
    video.set(cv2.CAP_PROP_POS_FRAMES, lue)
    for numero in range(debut, fin):
        while lue <= numero + avance:
            ok, image = video.read()
            if not ok:
                break
            tampon[lue] = redresser_image(image, carte)
            lue += 1
        if numero not in tampon:
            return
        image = tampon[numero]
        yield numero, image, {ecart: tampon.get(numero + ecart, image) for ecart in ecarts}
        for ancienne in [n for n in tampon if n <= numero + retard]:
            del tampon[ancienne]


def chercher_ballons(lecteur, fouiller, reglages, connus=()):
    """Candidats ballon de chaque image, sans fouiller partout à chaque fois.

    Une image sur `pas` est fouillée en entier ; entre deux, on ne regarde que là où ces deux
    images ont vu un candidat (`ballon.zone_a_fouiller`).

    Parameters
    ----------
    lecteur : iterator
        Sortie de `lire_images`.
    fouiller : callable
        `fouiller(image, voisines, zone)` rend les candidats (n, 5) ; `zone` None = partout.
    reglages : dict
        `ballon.fouille` de la config : `pas` (1 = tout fouiller à chaque image), et les réglages
        de `zone_a_fouiller`.
    connus : container of int, optional
        Images déjà en cache : pas de recherche, candidats None.

    Yields
    ------
    numero : int
    image : np.ndarray
    voisines : dict
    candidats : np.ndarray or None
    """
    limites = {cle: valeur for cle, valeur in reglages.items() if cle != "pas"}
    attente, avant, derniere = [], None, None
    suivante = next(lecteur, None)
    while suivante is not None:
        (numero, image, voisines), suivante = suivante, next(lecteur, None)
        if numero in connus and not attente:  # sinon elle sortirait avant celles qui attendent
            yield numero, image, voisines, None
            continue
        entiere = avant is None or suivante is None or numero - derniere >= reglages["pas"]
        if not entiere:
            attente.append((numero, image, voisines))
            continue
        apres = fouiller(image, voisines, None)
        for n, im, v in attente:
            zone = zone_a_fouiller(avant, apres, im.shape[:2], **limites)
            yield n, im, v, fouiller(im, v, zone)
        yield numero, image, voisines, apres
        attente, avant, derniere = [], apres, numero


def masque_terrain(table, cfg, marge_m):
    """Pixels de l'image qui tombent sur le terrain, à `marge_m` mètres près.

    Parameters
    ----------
    table : np.ndarray
        Table (h, w, 2) pixel -> mètres.
    cfg : dict
        Configuration du sport.
    marge_m : float
        Marge autour des lignes, en mètres.

    Returns
    -------
    np.ndarray
        Booléens (h, w).
    """
    hauteur, largeur = table.shape[:2]
    garde = dans_terrain(
        table.reshape(-1, 2), cfg["terrain"]["longueur_m"], cfg["terrain"]["largeur_m"], marge_m
    )
    return garde.reshape(hauteur, largeur)


def zones_ballon_pose(table, cfg, coin_m=2.0):
    """Où un ballon en jeu peut être posé (h, w) : 2 = dans les lignes ou près d'un coin,
    1 = au bord, en attente de remise en jeu, 0 = plus loin, il est forcément en l'air."""
    dimensions = np.array([cfg["terrain"]["longueur_m"], cfg["terrain"]["largeur_m"]])
    au_coin = np.linalg.norm(np.minimum(np.abs(table), np.abs(dimensions - table)), axis=2)
    pose = masque_terrain(table, cfg, -cfg["ballon"]["retrait_pose_m"]) | (au_coin < coin_m)
    bord = masque_terrain(table, cfg, cfg["ballon"]["bord_m"])
    return np.where(pose, 2, np.where(bord, 1, 0)).astype(np.uint8)


def detecter_ballons(modeles, classes, image, cfg, voisines=None, masque=None):
    """Candidats ballon du détecteur dédié, sur des tuiles ou sur l'image entière.

    Parameters
    ----------
    modeles : list of ultralytics.YOLO
        Un ou deux détecteurs de ballon déjà chargés. Avec deux, voir `fusionner_candidats`.
    classes : dict
        {"ballons": numéros de classe}, voir `charger_detecteur_ballon`.
    image : np.ndarray
        Image BGR (h, w, 3).
    cfg : dict
        Configuration du sport (section `ballon`).
    voisines : dict or None, optional
        {écart: image} de `lire_images`, pour un détecteur temporel (`temporel` > 0).
    masque : np.ndarray or None, optional
        Zone utile (h, w), voir `masque_terrain` : les tuiles hors du terrain sont sautées.

    Returns
    -------
    np.ndarray
        Candidats (m, 5) : x, y, largeur, hauteur, confiance.
    """
    reglages = cfg["ballon"][methode_ballon(cfg)]
    if reglages.get("temporel") and voisines is not None:
        ecart = reglages["temporel"]
        image = empiler_temps(voisines[-ecart], image, voisines[ecart])
    tuiles = reglages.get("tuiles")
    candidats = []
    for modele in modeles:
        if tuiles:
            detections = detecter_tuiles(
                modele,
                image,
                tuiles["taille"],
                tuiles["recouvrement"],
                reglages["conf"],
                classes=classes,
                # imgsz > taille : la tuile est agrandie, le ballon paraît plus gros au modèle
                imgsz=tuiles.get("imgsz"),
                masque=masque,
                precision=reglages.get("precision"),
            )
        else:
            detections = detecter(
                modele, image, reglages["imgsz"], reglages["conf"], classes=classes
            )
        candidats.append(detections["ballons"])
    if len(candidats) == 1:
        return candidats[0]
    # Même objet à 8 px près pour un ballon de 10 px (tuiles de 320), en proportion sinon
    return fusionner_candidats(*candidats, rayon_px=(tuiles or {}).get("taille", 320) / 40)


def avis_actif(cfg):
    """L'avis des joueurs sur le ballon est-il demandé, et son réseau présent ?"""
    reglages = cfg["ballon"].get("avis_joueurs")
    return bool(reglages) and Path(reglages["modele"]).exists()


def situer_camera(images, cfg, table, fps):
    """Place au sol (2,) et hauteur de la caméra, en mètres. None sans aucun joueur."""
    if cfg["calibration"]["type"] != "soccertrack_v2":
        return position_camera(lire_camera(cfg))
    boites = np.concatenate([im["pistes"][:, :4] for im in images[:: round(fps)]])
    if len(boites) == 0:
        return None
    dimensions = (cfg["terrain"]["longueur_m"], cfg["terrain"]["largeur_m"])
    camera = place_camera(table, dimensions)
    return camera, hauteur_camera(boites, table, camera, dimensions)


def ecouter_joueurs(images, cfg, table, fps):
    """Candidats de chaque image, leur confiance corrigée d'après le placement des joueurs.

    Voir `vision/modules/ballon/avis_joueurs.py` et `jeu_en_cours.py` : en plein arrêt de jeu, un
    candidat est souvent une chaussure. Ajoute à `images` la clé `sol_candidats`, la
    place au sol (k, 2) en mètres des candidats en l'air (NaN pour les autres). `candidats_ballon`
    garde la confiance du détecteur : d'autres étapes ont leurs seuils dessus.

    Returns
    -------
    list of np.ndarray
        Candidats (k_t, 5). Sans deux équipes à l'image, ceux de `candidats_ballon`.
    """
    bruts = [im["candidats_ballon"] for im in images]
    dimensions = np.array([cfg["terrain"]["longueur_m"], cfg["terrain"]["largeur_m"]])
    pistes = np.concatenate([im["pistes"] for im in images])
    roles = np.concatenate([im["roles"] for im in images])
    rangs = np.repeat(np.arange(len(images)), [len(im["pistes"]) for im in images])
    garde = np.isin(roles, (0, 1))
    if len(np.unique(roles[garde])) < 2:
        return bruts
    ids, colonnes = np.unique(pistes[garde, 4].astype(int), return_inverse=True)
    positions = np.full((len(images), len(ids), 2), np.nan, np.float32)
    positions[rangs[garde], colonnes] = projeter(pieds(pistes[garde, :4]), table)
    # Équipe la plus fréquente de chaque joueur, puis le côté qu'elle attaque
    equipes = (np.bincount(colonnes, roles[garde]) / np.bincount(colonnes) > 0.5).astype(int)
    sens = sens_attaque(positions, equipes, dimensions[0])
    cotes = np.array([0 if sens[int(e)] > 0 else 1 for e in equipes])
    reglages = dict(cfg["ballon"]["avis_joueurs"])
    modele = avis_des_joueurs.charger_modele(reglages.pop("modele"))
    en_l_air = reglages.pop("en_l_air")
    net = reglages.pop("net")
    retrait = reglages.pop("arret")

    vue = situer_camera(images, cfg, table, fps)
    if vue is None:
        return bruts
    camera, hauteur = vue
    candidats = np.concatenate(bruts).astype(np.float32)
    coupes = np.cumsum([len(c) for c in bruts])[:-1]
    bas = pieds(candidats[:, :4])
    regard = viser(bas, table, camera, dimensions)
    places = avis_des_joueurs.places_possibles(*regard, camera, hauteur)
    places[:, 0] = projeter(bas, table)
    points = [p.reshape(-1, 2) for p in np.split(places, coupes)]
    notes = avis_des_joueurs.noter_candidats(modele, positions, cotes, points, fps, dimensions)
    pesees = avis_des_joueurs.peser_hauteurs(
        np.concatenate(notes).reshape(places.shape[:2]), en_l_air["part"], en_l_air["echelle_m"]
    )
    sol = avis_des_joueurs.place_retenue(pesees, places, en_l_air["marge"])

    # Un ballon de réserve, posé hors du terrain, est net lui aussi : celui-là doit perdre
    immobiles = avis_des_joueurs.reperer_immobiles(bruts, net["pas"], net["rayon_px"])
    bord = net["bord_m"]
    dehors = ((places[:, 0] < -bord) | (places[:, 0] > dimensions + bord)).any(axis=1)
    nets = (candidats[:, 4] > net["conf"]) & ~(np.concatenate(immobiles) & dehors)
    en_jeu = np.ones(len(images))
    arret = cfg.get("jeu_en_cours")
    if arret and Path(arret["modele"]).exists():
        notes_jeu = jeu_en_cours.noter_jeu(
            jeu_en_cours.charger_jeu(arret["modele"]), positions, cotes, fps, dimensions
        )
        en_jeu = jeu_en_cours.chance_de_jeu(
            notes_jeu, fps, arret["prudence"], arret["avant_s"], arret["apres_s"]
        )
    en_jeu = np.repeat(en_jeu, [len(c) for c in bruts])
    # À l'arrêt, le ballon posé pour la reprise est seul ; la chaussure est au bout d'un joueur
    pieds_joueurs = [
        avis_des_joueurs.reperer_pieds(c, im["pistes"], retrait["marge"])
        for c, im in zip(bruts, images, strict=True)
    ]
    seuls = (candidats[:, 4] > retrait["conf"]) & ~np.concatenate(pieds_joueurs)
    seuls &= ~(np.concatenate(immobiles) & dehors)
    nets |= seuls & (en_jeu < 0.5)
    candidats[:, 4] = avis_des_joueurs.corriger_confiances(
        candidats[:, 4],
        np.logaddexp.reduce(pesees, axis=1),
        **reglages,
        nets=nets,
        en_jeu=en_jeu,
        arret=np.where(seuls, 0.0, retrait["perte"]),
    )
    for im, place in zip(images, np.split(sol, coupes), strict=True):
        im["sol_candidats"] = place
    return np.split(candidats, coupes)


def rendre_confiances(trajectoire, numeros, bruts):
    """Trajectoire du ballon avec la confiance du détecteur, pas celle corrigée par l'avis."""
    rangs = {numero: k for k, numero in enumerate(numeros)}
    rendue = {}
    for t, (boite, devine) in trajectoire.items():
        candidats = bruts[rangs[t]]
        if not devine and len(candidats):
            ecarts = np.abs(candidats[:, :4] - boite[:4]).sum(axis=1)
            if ecarts.min() < 3:
                boite = np.r_[boite[:4], candidats[ecarts.argmin(), 4]]
        rendue[t] = (boite, devine)
    return rendue


def sol_ballon(avec_ballon, table):
    """Place au sol (n, 2) du ballon de chaque image, en mètres.

    Sous un ballon en l'air, c'est la place trouvée par `ecouter_joueurs`. Un ballon tenu, posé pour
    un corner ou une touche, ou relié en ligne droite garde la projection de son appui.
    """
    dessous = pieds(np.array([im["ballon"][:4] for im in avec_ballon]))
    appuis = np.array(
        [im.get("appui_ballon", d) for im, d in zip(avec_ballon, dessous, strict=True)]
    )
    au_sol = projeter(appuis, table).astype(float)
    for k, im in enumerate(avec_ballon):
        if "sol_candidats" not in im or im.get("ballon_interpole") or not len(im["sol_candidats"]):
            continue
        ecarts = np.abs(im["candidats_ballon"][:, :2] - im["ballon"][:2]).sum(axis=1)
        place = im["sol_candidats"][ecarts.argmin()]
        pose = np.abs(appuis[k] - dessous[k]).max() > 1
        if ecarts.min() < 3 and np.isfinite(place).all() and not pose:
            au_sol[k] = place
    return au_sol


def choisir_ballons_extrait(images, cfg, table, fps, avis_gardiens=None, avis_joueurs=None):
    """Choisit le ballon de chaque image à partir des candidats de tout l'extrait.

    Voir `ballon.choisir_ballons` (candidats immobiles retirés, trajectoire la plus
    cohérente, trous comblés par des ponts). Modifie `images` sur place : clés
    `ballon` et `ballon_interpole`.

    Parameters
    ----------
    images : list of dict
        Sortie de `une_passe`, avec la clé `candidats_ballon`.
    cfg : dict
        Configuration du sport (section `ballon`).
    table : np.ndarray
        Table pixel -> mètres (h, w, 2), origine au coin.
    fps : float
        Images par seconde.
    avis_gardiens : tuple of np.ndarray or None, optional
        Images, identifiants, boîtes et avis « il tient le ballon » des gardiens, voir
        `mains.ballons_tenus`. None = étape sautée.
    avis_joueurs : tuple of np.ndarray or None, optional
        Pareil pour les autres joueurs, voir `touches.lanceurs_reconnus`.
    """
    bruts = [im["candidats_ballon"] for im in images]
    candidats = ecouter_joueurs(images, cfg, table, fps) if avis_actif(cfg) else bruts
    numeros = [im["numero"] for im in images]
    joueurs = [im["pistes"] for im in images]
    zones = zones_ballon_pose(table, cfg)
    tries = trier_candidats(candidats, cfg["ballon"], zones)
    trajectoire = choisir_ballons(numeros, candidats, joueurs, cfg["ballon"], tries=tries)
    tenus = {}
    if avis_gardiens is not None:
        reglages = {c: v for c, v in cfg["ballon"]["mains"].items() if c not in HORS_MAINS}
        conf_sure = cfg["ballon"]["mains"]["conf_sure"]
        vus = {t: b for t, (b, devine) in trajectoire.items() if not devine and b[4] >= conf_sure}
        if avis_joueurs is not None and cfg["ballon"]["mains"].get("lanceur"):
            numeros_j, ids_j, boites_j, avis_j = avis_joueurs
            lanceur = (numeros_j, ids_j, boites_j, hors_touche(boites_j, table, cfg), avis_j)
            tenus = lanceurs_reconnus(*lanceur, vus, fps, **cfg["ballon"]["mains"]["lanceur"])
        tenus.update(ballons_tenus(*avis_gardiens, vus, fps, **reglages))
    if tenus:
        mains = {t: ballon for t, (ballon, _) in tenus.items()}
        trajectoire = choisir_ballons(
            numeros, candidats, joueurs, cfg["ballon"], tenus=mains, tries=tries
        )
    # Tenu dans les mains, le ballon est au-dessus des pieds du joueur, pas plus loin derrière
    appuis = {t: pieds(boite[None, :4])[0] for t, (boite, _) in trajectoire.items()}
    porteurs = {}
    for t, (ballon, porteur) in tenus.items():
        if t in appuis and np.abs(appuis[t] - pieds(ballon[None, :4])[0]).max() < porteur[3] / 3:
            appuis[t] = pieds(porteur[None])[0]
            porteurs[t] = porteur
    if cfg["ballon"].get("arrets") and trajectoire:
        dimensions = np.array([cfg["terrain"]["longueur_m"], cfg["terrain"]["largeur_m"]])
        rangs = [k for k, numero in enumerate(numeros) if numero in trajectoire]
        vus = [numeros[k] for k in rangs]
        au_sol = projeter(np.array([appuis[t] for t in vus]), table)
        positions = np.full((len(numeros), 2), np.nan)
        positions[rangs] = positions_ballon(vus, au_sol, fps, *dimensions)
        visibles = masquer_arrets(
            numeros, trajectoire, positions, dimensions, **cfg["ballon"]["arrets"]
        )
        # Le ballon tenu par un joueur n'est pas une fausse détection, même pendant un arrêt
        trajectoire = {t: v for t, v in trajectoire.items() if t in visibles or t in porteurs}
    if avis_actif(cfg):  # les étapes suivantes (corners, actions) ont leurs seuils sur le détecteur
        trajectoire = rendre_confiances(trajectoire, numeros, bruts)
    for im in images:
        if im["numero"] in trajectoire:
            im["ballon"], im["ballon_interpole"] = trajectoire[im["numero"]]
            im["appui_ballon"] = appuis[im["numero"]]
            if im["numero"] in porteurs:
                ici = np.flatnonzero((im["pistes"][:, :4] == porteurs[im["numero"]]).all(axis=1))
                im["porteur_ballon"] = int(im["pistes"][ici[0], 4]) if len(ici) else None


def hors_touche(boites, table, cfg):
    """Distance (n,) en mètres derrière la ligne de touche, négative dans le terrain."""
    y = projeter(pieds(boites[:, :4]), table)[:, 1]
    return np.maximum(-y, y - cfg["terrain"]["largeur_m"])


def poser_ballons_corners(images, cfg, table, fps):
    """Place le ballon au point de corner, du passage du tireur à la frappe.

    Voir `corners.chercher_corners`. Le ballon y est rarement détecté ; un autre objet suivi
    pendant ce temps est faux. Modifie `images` sur place, comme `choisir_ballons_extrait`.
    """
    reglages = dict(cfg["ballon"]["corners"])
    conf_sure = reglages.pop("conf_sure")
    bien_vu = np.full((len(images), 2), np.nan)
    joueurs, tailles = [], []
    for k, im in enumerate(images):
        pistes = im["pistes"][im["roles"] != ARBITRE]
        joueurs.append(projeter(pieds(pistes[:, :4]), table))
        if im["ballon"] is not None:
            tailles.append(im["ballon"][2:4])
            if im["ballon"][4] >= conf_sure and not im["ballon_interpole"]:
                bien_vu[k] = projeter(pieds(im["ballon"][None, :4]), table)[0]
    dimensions = (cfg["terrain"]["longueur_m"], cfg["terrain"]["largeur_m"])
    corners = chercher_corners(joueurs, bien_vu, dimensions, fps, **reglages)
    for debut, frappe, coin in corners:
        candidats = [im["candidats_ballon"] for im in images[debut:frappe]]
        x, y = place_du_ballon(candidats, table, coin, dimensions, reglages["rayon_m"])
        w, h = np.median(tailles, axis=0) if tailles else (10.0, 10.0)
        pose = np.array([x - w / 2, y - h / 2, w, h, 0.0])
        for im in images[debut:frappe]:
            au_coin = im["ballon"] is not None and (
                np.linalg.norm(projeter(pieds(im["ballon"][None, :4]), table)[0] - coin)
                <= reglages["rayon_m"]
            )
            if not au_coin:
                im["ballon"], im["ballon_interpole"] = pose, True
                im["appui_ballon"] = pieds(pose[None, :4])[0]
    return corners


def placer_ballons_touche(images, cfg, table, fps):
    """Met la position au sol du ballon d'une touche aux pieds du lanceur.

    Voir `touches.ballons_en_touche`. Modifie `images` sur place : clés `appui_ballon` et
    `porteur_ballon`.
    """
    ballons = {im["numero"]: im["ballon"] for im in images if im["ballon"] is not None}
    joueurs = [im["pistes"][im["roles"] != ARBITRE] for im in images]
    instants = [im["numero"] for im in images]
    numeros = np.concatenate([np.full(len(j), t) for j, t in zip(joueurs, instants, strict=True)])
    joueurs = np.concatenate(joueurs)
    hors_ligne = hors_touche(joueurs, table, cfg)
    lanceurs = ballons_en_touche(
        numeros, joueurs[:, 4], joueurs[:, :4], hors_ligne, ballons, fps, **cfg["ballon"]["touches"]
    )
    for im in images:
        if im["numero"] in lanceurs:
            lanceur = joueurs[lanceurs[im["numero"]]]
            im["appui_ballon"] = pieds(lanceur[None, :4])[0]
            im["porteur_ballon"] = int(lanceur[4])


def lire_avis(personnes, tenus):
    """Probabilité (n,) que chaque personne tienne le ballon, NaN si on ne l'a pas regardée."""
    avis = np.full(len(personnes), np.nan)
    if tenus is not None and len(tenus) and len(personnes):
        qui, ligne = np.nonzero((personnes[:, None, :4] == tenus[None, :, :4]).all(axis=2))
        avis[qui] = tenus[ligne, 4]
    return avis


def ajouter_pistes_comblees(images, numeros, ids, roles, pistes, reglages):
    """Ajoute aux images les joueurs perdus un court instant (index de détection -1).

    Parameters
    ----------
    images : list of dict
        Images de l'extrait ; `pistes` et `roles` sont complétés sur place.
    numeros, ids, roles : np.ndarray
        Image, identifiant et rôle (n,) de chaque détection suivie.
    pistes : np.ndarray
        Sorties (n, 7) du tracker, voir `suivi.suivre`.
    reglages : dict
        Section `identites` de la config (`combler_max`, en images).
    """
    joueurs = np.flatnonzero((roles != ARBITRE) & (ids >= 0))
    manquantes, origines, boites = combler_trous(
        numeros[joueurs], ids[joueurs], pistes[joueurs, :4], reglages["combler_max"]
    )
    origines = joueurs[origines]
    par_numero = {im["numero"]: im for im in images}
    for numero in np.unique(manquantes):
        lignes = manquantes == numero
        o = origines[lignes]
        ajout = np.column_stack([boites[lignes], ids[o], pistes[o, 5], np.full(len(o), -1)])
        im = par_numero[int(numero)]
        im["pistes"] = np.vstack([im["pistes"], ajout.astype(np.float32)])
        im["roles"] = np.concatenate([im["roles"], roles[o]])


def vignettes_joueurs(image, boites, recouvrement_max):
    """Vignettes des boîtes peu cachées d'une image, pour le modèle d'apparence.

    Parameters
    ----------
    image : np.ndarray
        Image BGR.
    boites : np.ndarray
        Boîtes (n, 4) : x, y, largeur, hauteur.
    recouvrement_max : float
        Part maximale de la boîte cachée par une voisine.

    Returns
    -------
    lignes : np.ndarray
        Rang des boîtes gardées.
    vignettes : list of np.ndarray
    """
    if len(boites) == 0:
        return np.zeros(0, dtype=int), []
    lignes = np.flatnonzero(recouvrements(boites) < recouvrement_max)
    return lignes, [decouper(image, boite) for boite in boites[lignes]]


def numeros_maillots(lectures, rangs, images, ids, roles, fps, cfg):
    """Numéro de maillot de chaque joueur, d'après toutes ses vignettes.

    Parameters
    ----------
    lectures : np.ndarray
        Tableau (v, 99) de `numeros.lire`.
    rangs, images, ids, roles : np.ndarray
        Vignette, image, identifiant et rôle (n,) de chaque détection.
    fps : float
        Images par seconde.
    cfg : dict
        Configuration du sport (section `identites`).

    Returns
    -------
    dict
        {identifiant: {"number": int, "confidence": float}}, joueurs assez lus seulement.
    """
    joueurs = (ids >= 0) & (roles != ARBITRE)
    if not joueurs.any():
        return {}
    noms, rang = np.unique(ids[joueurs], return_inverse=True)
    reglages, n = cfg["identites"]["numeros"], len(noms)
    votes = compter_nettes(lectures, rangs[joueurs], rang, n)
    equipes = np.array([np.bincount(roles[joueurs][rang == k]).argmax() for k in range(n)])
    debuts, fins = np.full(n, images.max()), np.zeros(n)
    np.minimum.at(debuts, rang, images[joueurs])
    np.maximum.at(fins, rang, images[joueurs])
    lus, accords = attribuer_numeros(
        votes, equipes, debuts, fins, reglages["minimum"], reglages["accord"], commun_max=fps
    )
    return {
        int(noms[k]): {"number": int(lus[k]), "confidence": round(float(accords[k]), 3)}
        for k in np.flatnonzero(lus)
    }


def detecter_images(args, cfg, modele, temps, cache, detecteur_ballon, carte, zone, table):
    """Lit l'extrait et détecte joueurs et ballons, image par image.

    Parameters
    ----------
    args, cfg, modele, cache, detecteur_ballon, carte
        Voir `une_passe`. Les images absentes de `cache` y sont ajoutées.
    temps : dict
        Temps de `lecture` et de `detection`, en secondes, complétés sur place.
    zone : np.ndarray
        Voir `charger_zone_ballon` : les tuiles du ballon hors de cette zone sont sautées.
    table : np.ndarray
        Table pixel -> mètres, pour regarder les mains des personnes proches des buts.

    Yields
    ------
    numero : int
    image : np.ndarray
    detections : dict
        "personnes" (n, 5), "ballons" (m, 5), "autres" (k, 5) et, avec `ballon.mains`,
        "tenus" (j, 5) : boîte d'une personne et probabilité qu'elle tienne le ballon.
    """
    classes = classes_du_modele(modele.names)
    video = cv2.VideoCapture(args.video)
    lecteur = lire_images(video, args.debut, args.fin, ecarts_lus(cfg), carte)
    modeles, classes_ballon, verificateur = detecteur_ballon or (None, None, None)
    mains = charger_mains(modele_mains(cfg)) if modele_mains(cfg) else None
    dimensions = (cfg["terrain"]["longueur_m"], cfg["terrain"]["largeur_m"])

    def fouiller(image, voisines, ou):
        t = time.perf_counter()
        utile = zone if ou is None else zone & ou
        candidats = detecter_ballons(modeles, classes_ballon, image, cfg, voisines, utile)
        temps["detection"] += time.perf_counter() - t
        return candidats

    if detecteur_ballon is None:
        images_lues = ((*lue, None) for lue in lecteur)
    else:
        images_lues = chercher_ballons(lecteur, fouiller, cfg["ballon"]["fouille"], cache or ())
    while True:
        t0, deja = time.perf_counter(), temps["detection"]
        suivant = next(images_lues, None)
        if suivant is None:
            break
        numero, image, voisines, ballons = suivant
        if (numero - args.debut) % max((args.fin - args.debut) // 10, 1) == 0:
            print(f"image {numero - args.debut} sur {args.fin - args.debut}", flush=True)

        t1 = time.perf_counter()
        t0 += temps["detection"] - deja  # la recherche du ballon n'est pas de la lecture
        if cache is not None and numero in cache:
            detections = cache[numero]
        elif args.tuiles:
            tuiles = cfg["detection"]["tuiles"]
            detections = detecter_tuiles(
                modele,
                image,
                tuiles["taille"],
                tuiles["recouvrement"],
                cfg["detection"]["conf"],
                classes=classes,
            )
        else:
            detections = detecter(
                modele, image, args.imgsz, cfg["detection"]["conf"], classes=classes
            )
        if ballons is not None:
            if verificateur is not None:
                vues = [voisines.get(ecart, image) for ecart in ecarts_avis(cfg)]
                ballons = verifier(verificateur, vues, ballons, **reglages_avis(cfg))
            detections["ballons"] = ballons
        if mains is not None and "tenus" not in detections:
            debout = np.concatenate(
                [detections["personnes"], detections.get("autres", np.zeros((0, 5)))]
            )
            places = projeter(pieds(debout[:, :4]), table)
            regardes = pres_des_buts(places, dimensions, cfg["ballon"]["mains"]["surface_m"])
            if cfg["ballon"].get("touches"):  # sans les « autres » : remplaçants, arbitre de touche
                places = places[: len(detections["personnes"])]
                regardes = np.union1d(regardes, pres_des_touches(places, dimensions))
            debout = debout[regardes].copy()
            vues = [voisines.get(ecart, image) for ecart in ecarts_avis(cfg)]
            debout[:, 4] = avis_mains(mains, vignettes_corps(vues, debout))
            detections["tenus"] = debout
        if cache is not None:
            cache[numero] = detections
        temps["lecture"] += t1 - t0
        temps["detection"] += time.perf_counter() - t1
        yield numero, image, detections
    video.release()


def decouper_extrait(debut, fin, processus, pas):
    """Morceaux [(debut, fin), ...] de tailles proches, un par processus.

    Chaque morceau commence sur une image fouillée en entier (une sur `pas`), comme sans découpage.
    """
    groupes = -(-(fin - debut) // pas)
    bords = [debut + pas * (groupes * k // processus) for k in range(processus)] + [fin]
    return [(a, b) for a, b in zip(bords, bords[1:], strict=False) if a < b]


def detecter_en_parallele(args, cfg):
    """Détections de l'extrait, réparties entre `args.processus` processus et toutes les cartes.

    Une image se détecte sans les autres : seuls la lecture et le modèle comptent. Un processus seul
    n'occupe la carte qu'à 60 %. Le suivi se fait ensuite en une fois, sur tout l'extrait.

    Un morceau en échec (mémoire de la carte prise par un autre programme, souvent) est refait une
    fois, seul. Les morceaux finis d'un essai interrompu sont repris.

    Returns
    -------
    dict
        Voir `charger_cache`.
    """
    import torch

    torch.cuda.empty_cache()  # mémoire de la recherche de l'échelle, rendue aux processus
    cartes = os.environ.get("CUDA_VISIBLE_DEVICES")
    cartes = cartes.split(",") if cartes else [str(k) for k in range(torch.cuda.device_count())]
    pas = cfg["ballon"]["fouille"]["pas"]
    lances = []
    for k, (debut, fin) in enumerate(decouper_extrait(args.debut, args.fin, args.processus, pas)):
        commande = [sys.executable, __file__, *sys.argv[1:], "--processus", "1"]
        commande += ["--debut", str(debut), "--fin", str(fin), "--detections-seules"]
        environnement = dict(os.environ)
        if cartes:
            environnement["CUDA_VISIBLE_DEVICES"] = cartes[k % len(cartes)]
        morceau = argparse.Namespace(**{**vars(args), "debut": debut, "fin": fin})
        chemin = chemin_cache(morceau, cfg)
        processus = None if chemin.exists() else subprocess.Popen(commande, env=environnement)
        lances.append((processus, commande, environnement, chemin))
    for processus, *_ in lances:
        if processus is not None:
            processus.wait()
    for processus, commande, environnement, _ in lances:
        if processus is not None and processus.returncode:
            print("détection : un morceau en échec, refait")
            if subprocess.run(commande, env=environnement).returncode:
                sys.exit("détection : morceau en échec deux fois de suite")
    detections = {}
    for *_, chemin in lances:
        detections.update(charger_cache(chemin))
    for *_, chemin in lances:
        chemin.unlink()
    return detections


def une_passe(
    args,
    cfg,
    modele,
    table,
    images_a_capturer,
    cache=None,
    detecteur_ballon=None,
    modele_apparence=None,
    carte=None,
    lecteur_numeros=None,
    fps=25.0,
    mouvement=None,
):
    """Fait passer toute la vidéo dans le pipeline, une fois.

    Trois temps : (1) lecture de la vidéo, détection, filtre hors terrain et couleur des
    maillots, image par image ; (2) équipe de chaque détection, par un k-means sur tout
    l'extrait ; (3) suivi avec l'équipe, rôles (gardiens, arbitres) et équipe lissée par piste.
    Le suivi vient après le k-means pour que le tracker évite de relier deux joueurs
    d'équipes différentes (journal du 17/12).

    Parameters
    ----------
    args : argparse.Namespace
        Arguments de la ligne de commande.
    cfg : dict
        Configuration du sport.
    modele : ultralytics.YOLO
        Détecteur déjà chargé.
    table : np.ndarray
        Table pixel -> mètres.
    images_a_capturer : set of int
        Numéros des images à garder pour les captures.
    cache : dict or None, optional
        Détections déjà calculées, {numéro d'image: détections}. Une image absente du cache
        passe dans YOLO, et ses détections y sont ajoutées. None = pas de cache.
    detecteur_ballon : tuple or None, optional
        (modèle, classes) du détecteur de ballon dédié, voir `charger_detecteur_ballon`.
        None = ballons du détecteur des personnes (méthode "coco").
    modele_apparence : torch.nn.Module or None, optional
        Modèle de `apparence.charger_modele`. None = pistes de ByteTrack telles quelles.
    carte : np.ndarray or None, optional
        Vue redressée, voir `charger_vue`. `table` et `cache` sont alors ceux de la vue.
    lecteur_numeros : torch.nn.Module or None, optional
        Modèle de `numeros.charger_lecteur`. None = numéros de maillot non lus.
    fps : float, optional
        Images par seconde de la vidéo.
    mouvement : dict or None, optional
        Voir `suivre_mouvement`. Les boîtes rendues sont alors dans l'image de référence.

    Returns
    -------
    images : list of dict
        Une entrée par image : pistes, rôles, ballon, nombre de détections.
    temps : dict
        Temps total de chaque étape, en secondes.
    infos_equipes : dict
        Taille des groupes, réglages, pistes d'arbitres, numéros de maillot.
    captures : dict
        {numéro d'image: image BGR}.
    """
    temps = {}
    for etape in ETAPES:
        temps[etape] = 0.0
    images = []
    captures = {}
    zone = charger_zone_ballon(cfg, table)
    # Apparence : une image sur quelques-unes suffit. `rangs` = ligne de chaque détection dans
    # `apparences`, -1 si elle n'a pas de vignette.
    apparences, autre, rangs, lectures, n_vignettes = [], [], [], [], 0
    reglages_apparence = cfg["identites"]["apparence"]

    for numero, image, detections in detecter_images(
        args, cfg, modele, temps, cache, detecteur_ballon, carte, zone, table
    ):
        t2 = time.perf_counter()
        # Joueurs et, avec le détecteur à 2 classes, arbitres et staff (« autres ») : suivis
        # ensemble, la classe sert ensuite de vote par piste (rôles_et_equipes)
        personnes, est_autre = fusionner_classes(
            detections["personnes"], detections.get("autres", np.zeros((0, 5)))
        )
        en_place = boites_vers_reference(personnes, mouvement, numero)
        garde = filtre_terrain(en_place, table, cfg)
        personnes, en_place, est_autre = personnes[garde], en_place[garde], est_autre[garde]

        t3 = time.perf_counter()
        descripteurs = descripteurs_maillots(image, personnes[:, :4])

        t4 = time.perf_counter()
        # Ballons hors du terrain et de l'air au-dessus retirés : sinon un ballon posé au bord
        # de la touche, bien visible, gagne sur toutes les images (vu sur V1 le 19/11).
        ballons = boites_vers_reference(detections["ballons"], mouvement, numero)
        ballons = ballons[dans_zone(ballons, zone)]
        if methode_ballon(cfg) == "coco":
            ballon = choisir_ballon(ballons)
        else:
            # Le ballon est choisi après la boucle, sur la trajectoire de tout l'extrait.
            # Ici on retire seulement les candidats posés sur le haut d'un joueur (réglage du
            # détecteur s'il en a un, sinon le réglage commun).
            filtre_joueur = filtre_joueur_ballon(cfg)
            ballons = ballons[~sur_un_joueur(ballons, en_place, **filtre_joueur)]
            ballon = None

        t5 = time.perf_counter()
        rangs_image = np.full(len(personnes), -1)
        if modele_apparence is not None and numero % reglages_apparence["pas"] == 0:
            lignes, vignettes = vignettes_joueurs(
                image, personnes[:, :4], reglages_apparence["recouvrement_max"]
            )
            rangs_image[lignes] = n_vignettes + np.arange(len(lignes))
            n_vignettes += len(lignes)
            descripteur, proba = decrire(modele_apparence, vignettes)
            apparences.append(descripteur)
            # Non-joueur si l'apparence ou la classe du détecteur le dit
            doute = 1 - reglages_apparence["confiance_classe"] * est_autre[lignes]
            autre.append(1 - (1 - proba) * doute)
            if lecteur_numeros is not None:
                dos = [decouper_dos(image, boite) for boite in personnes[lignes, :4]]
                lectures.append(lire(lecteur_numeros, dos))
        rangs.append(rangs_image)
        temps["suivi"] += time.perf_counter() - t5

        images.append(
            {
                "numero": numero,
                "personnes": en_place,
                "est_autre": est_autre,
                "descripteurs": descripteurs,
                "ballon": ballon,
                "ballon_interpole": False,
                "avis_mains": lire_avis(personnes, detections.get("tenus")),
                "candidats_ballon": ballons,
                "n_brut": len(detections["personnes"]),
                "n_filtre": len(personnes),
            }
        )
        if numero in images_a_capturer:
            captures[numero] = image
        temps["projection_filtre"] += t3 - t2
        temps["equipes"] += t4 - t3

    t0 = time.perf_counter()
    reglages_equipes = cfg["equipes"]
    est_autre = np.concatenate([im["est_autre"] for im in images])
    descripteurs = np.concatenate([im["descripteurs"] for im in images])
    dimensions = (cfg["terrain"]["longueur_m"], cfg["terrain"]["largeur_m"])
    numeros = np.concatenate([np.full(len(im["personnes"]), im["numero"]) for im in images])
    positions = projeter(pieds(np.concatenate([im["personnes"][:, :4] for im in images])), table)
    redevenus = joueurs_pris_pour_arbitres(
        numeros,
        est_autre,
        positions,
        descripteurs,
        dimensions,
        reglages_equipes["arbitres_max"],
        reglages_equipes["ecart_couleur_max"],
    )
    est_autre &= ~redevenus
    if n_vignettes:
        apparences, autre, rangs = map(np.concatenate, (apparences, autre, rangs))
        autre[rangs[redevenus & (rangs >= 0)]] = 0.0
    champ = sans_les_extremes(numeros, positions[:, 0], ~est_autre)
    etiquettes, marges, ecarts = etiqueter_equipes(descripteurs, ajuster=champ)
    # Étiquette passée au tracker : 0,5 (inconnue) pour les détections les moins sûres
    equipes_tracker = etiquettes.astype(np.float32)
    if len(marges):
        incertaines = marges < np.quantile(marges, reglages_equipes["part_incertaine"])
        equipes_tracker[incertaines] = 0.5
    temps["equipes"] += time.perf_counter() - t0

    t0 = time.perf_counter()
    tracker = creer_tracker(
        args.tracker, reglages_equipes["penalite_suivi"], **reglages_suivi(args, cfg)
    )
    debut = 0
    indices = []
    for im in images:
        fin = debut + len(im["personnes"])
        im["pistes"] = suivre(tracker, im["personnes"], equipes=equipes_tracker[debut:fin])
        indices.append(debut + im["pistes"][:, 6].astype(int))
        debut = fin
    temps["suivi"] += time.perf_counter() - t0

    t0 = time.perf_counter()
    indices = np.concatenate(indices)
    numeros = np.concatenate([np.full(len(im["pistes"]), im["numero"]) for im in images])
    pistes = np.concatenate([im["pistes"] for im in images])
    positions = projeter(pieds(pistes[:, :4]), table)
    ids_suivi = pistes[:, 4].astype(int)
    nouveaux_ids, roles = roles_et_equipes(
        numeros,
        ids_suivi,
        positions,
        etiquettes[indices],
        marges[indices],
        dimensions,
        reglages_equipes,
        autres=est_autre[indices],
        ecarts=ecarts[indices],
    )
    temps["equipes"] += time.perf_counter() - t0

    # Rôles et identités revus sur tout l'extrait, avec l'apparence des joueurs
    t0 = time.perf_counter()
    pistes_gardiens = gardiens(numeros, ids_suivi, positions, dimensions, est_autre[indices])
    est_gardien = np.isin(ids_suivi, list(pistes_gardiens))
    if n_vignettes:
        entrees = {
            "images": numeros,
            "ids": ids_suivi,
            "positions": positions,
            "boites": pistes[:, :4],
            "roles": roles,
            "gardiens": est_gardien,
            "apparences": apparences,
            "autre": autre,
            "rangs": rangs[indices],
            "fps": fps,
        }
        if args.sauver_suivi:
            np.savez_compressed(args.sauver_suivi, **entrees)
        nouveaux_ids, roles = identifier(
            **entrees,
            reglages=cfg["identites"],
            dimensions=dimensions,
            lectures=np.concatenate(lectures) if lectures else None,
        )
    maillots = {}
    if lectures:
        maillots = numeros_maillots(
            np.concatenate(lectures), rangs[indices], numeros, nouveaux_ids, roles, fps, cfg
        )
    debut = 0
    for im in images:
        fin = debut + len(im["pistes"])
        gardees = nouveaux_ids[debut:fin] >= 0  # -1 : deux boîtes pour le même joueur
        im["pistes"][:, 4] = nouveaux_ids[debut:fin]
        im["pistes"] = im["pistes"][gardees]
        im["roles"] = roles[debut:fin][gardees]
        debut = fin
    if n_vignettes:
        ajouter_pistes_comblees(images, numeros, nouveaux_ids, roles, pistes, cfg["identites"])
    temps["suivi"] += time.perf_counter() - t0

    # Ballon choisi sur la trajectoire de tout l'extrait, avec les pistes (repli sur le joueur)
    if methode_ballon(cfg) != "coco":
        t0 = time.perf_counter()
        avis_gardiens = avis_joueurs = None
        if modele_mains(cfg):
            avis = np.concatenate([im["avis_mains"] for im in images])[indices]
            g = est_gardien
            avis_gardiens = (numeros[g], ids_suivi[g], pistes[g, :4], avis[g])
            j = ~g & (roles != ARBITRE) & (nouveaux_ids >= 0)
            avis_joueurs = (numeros[j], nouveaux_ids[j], pistes[j, :4], avis[j])
        choisir_ballons_extrait(images, cfg, table, fps, avis_gardiens, avis_joueurs)
        if cfg["ballon"].get("corners"):
            poser_ballons_corners(images, cfg, table, fps)
        if cfg["ballon"].get("touches"):
            placer_ballons_touche(images, cfg, table, fps)
        temps["ballon"] += time.perf_counter() - t0

    pistes_arbitres = set()
    for im in images:
        pistes_arbitres.update(im["pistes"][im["roles"] == ARBITRE, 4].astype(int).tolist())
    infos_equipes = {
        "taille_groupes": np.bincount(etiquettes, minlength=2).tolist(),
        "reglages": dict(reglages_equipes),
        "classes_detecteur": classes_du_modele(modele.names),
        "pistes_arbitres": sorted(pistes_arbitres),
        "maillots": maillots,
    }
    return images, temps, infos_equipes, captures


def arrondir(valeurs, decimales):
    """Arrondit une liste de nombres (pour un JSON plus léger).

    Parameters
    ----------
    valeurs : iterable of float
        Nombres à arrondir.
    decimales : int
        Nombre de décimales.

    Returns
    -------
    list of float
    """
    return [round(float(v), decimales) for v in valeurs]


def nom_equipe(role):
    """Nom de l'équipe dans le JSON de sortie.

    Parameters
    ----------
    role : int or None
        0, 1, ARBITRE ou None.

    Returns
    -------
    str or None
        "home", "away", ou None pour un arbitre ou une piste inconnue.
    """
    if role == 0:
        return "home"
    if role == 1:
        return "away"
    return None


def construire_resultat(
    args, cfg, table, images, fps, resolution, carte=None, maillots=None, mouvement=None
):
    """Construit le JSON de sortie au format de l'équipe.

    Parameters
    ----------
    args : argparse.Namespace
        Arguments de la ligne de commande.
    cfg : dict
        Configuration du sport.
    table : np.ndarray
        Table pixel -> mètres.
    images : list of dict
        Sortie de `une_passe` (pistes et rôle de chaque piste).
    fps : float
        Images par seconde de la vidéo.
    resolution : tuple of int
        (largeur, hauteur) de la vidéo.
    carte : np.ndarray or None, optional
        Vue redressée où sont les boîtes, voir `charger_vue`.
    maillots : dict or None, optional
        Numéros de maillot, voir `numeros_maillots`.
    mouvement : dict or None, optional
        Voir `suivre_mouvement` : les boîtes reviennent à leur place dans la vidéo.

    Returns
    -------
    dict
        Résultat au format de sortie de l'équipe (metadata, calibration, frames), plus
        `shirt_numbers` : numéro de maillot des joueurs assez lus.
    """
    avec_ballon = [im for im in images if im["ballon"] is not None]
    if avec_ballon:
        numeros = [im["numero"] for im in avec_ballon]
        dimensions = (cfg["terrain"]["longueur_m"], cfg["terrain"]["largeur_m"])
        au_sol = positions_ballon(numeros, sol_ballon(avec_ballon, table), fps, *dimensions)
        position_ballon = dict(zip(numeros, au_sol, strict=True))
    frames = []
    for im in images:
        objets = []
        pistes = im["pistes"]
        positions = projeter(pieds(pistes[:, :4]), table)
        pistes = boites_origine(boites_vers_image(pistes, mouvement, im["numero"]), carte)
        for k in range(len(pistes)):
            x, y, w, h, piste, confiance, indice = pistes[k]
            role = int(im["roles"][k])
            type_objet = "referee" if role == ARBITRE else "player"
            equipe = nom_equipe(role)
            objets.append(
                {
                    "id": f"{type_objet}_{int(piste)}",
                    "type": type_objet,
                    "team": equipe,
                    "video_bbox_px": arrondir([x, y, w, h], 1),
                    "position_m": arrondir(positions[k], 3),
                    "confidence": round(float(confiance), 3),
                    "state": "interpolated" if indice < 0 else "detected",
                }
            )

        ballon = im["ballon"]
        if ballon is not None:
            ballon = boites_vers_image(ballon[None, :5], mouvement, im["numero"])
            ballon = boites_origine(ballon, carte)[0]
            objets.append(
                {
                    "id": "ball",
                    "type": "ball",
                    "team": None,
                    "video_bbox_px": arrondir(ballon[:4], 1),
                    "position_m": arrondir(position_ballon[im["numero"]], 3),
                    "confidence": round(float(ballon[4]), 3),
                    "state": "interpolated" if im.get("ballon_interpole") else "detected",
                }
            )
            if im.get("porteur_ballon") is not None:  # dans les mains du gardien ou du lanceur
                objets[-1]["held_by"] = f"player_{im['porteur_ballon']}"

        frames.append(
            {
                "frame_index": im["numero"],
                "timestamp_s": round(im["numero"] / fps, 3),
                "objects": objets,
            }
        )

    return {
        "metadata": {
            "video_id": args.video_id,
            "sport": cfg["sport"],
            "resolution": list(resolution),
            "fps": fps,
            "pitch_dimensions_m": {
                "length": cfg["terrain"]["longueur_m"],
                "width": cfg["terrain"]["largeur_m"],
            },
        },
        "calibration": decrire_calibration(cfg),
        "shirt_numbers": {f"player_{piste}": lu for piste, lu in (maillots or {}).items()},
        "frames": frames,
    }


def lisser_positions(resultat, duree_s):
    """Lisse les positions terrain de chaque piste du résultat (le ballon n'est pas touché).

    Modifie `resultat` sur place : seules les valeurs de `position_m` changent.

    Parameters
    ----------
    resultat : dict
        Résultat au format de l'équipe (voir `construire_resultat`).
    duree_s : float
        Durée de la fenêtre de lissage, en secondes. 0 = pas de lissage.
    """
    if duree_s <= 0:
        return
    fps = resultat["metadata"]["fps"]

    # On regroupe les objets par piste, dans l'ordre des images
    objets_par_piste = {}
    for frame in resultat["frames"]:
        for objet in frame["objects"]:
            if objet["type"] == "ball":
                continue
            piste = objet["id"].split("_")[-1]
            objets_par_piste.setdefault(piste, []).append((frame["frame_index"], objet))

    for objets in objets_par_piste.values():
        images = [image for image, _ in objets]
        positions = [objet["position_m"] for _, objet in objets]
        lissees = lisser_piste(images, positions, fps, duree_s)
        for k in range(len(objets)):
            objets[k][1]["position_m"] = arrondir(lissees[k], 3)


def ramener_au_sol(resultat, images, cfg, table):
    """Remet au-dessus du sol le ballon en l'air entre deux joueurs, voir `vol`.

    Modifie `resultat` sur place : seule la `position_m` du ballon change.

    Returns
    -------
    int
        Nombre de vols reconnus.
    """
    fps = resultat["metadata"]["fps"]
    dimensions = (cfg["terrain"]["longueur_m"], cfg["terrain"]["largeur_m"])
    vue = situer_camera(images, cfg, table, fps)
    if vue is None:
        return 0
    camera, hauteur = vue
    centres = np.full((len(images), 2), np.nan)
    for k, im in enumerate(images):
        if im["ballon"] is not None:
            centres[k] = im["ballon"][:2] + im["ballon"][2:4] / 2
    directions, pentes = viser(centres, table, camera, dimensions)
    t = tableaux(resultat)
    contacts = trouver_actions(t, fps, dimensions, cfg["actions"], reseau_actions(cfg))["contacts"]
    trouves = vols(
        t["ballon_m"],
        directions,
        pentes,
        contacts,
        t["positions"],
        camera,
        hauteur,
        fps,
        cfg["trajectoires"]["vols"],
    )
    posees = poser_au_sol(t["ballon_m"], trouves)
    for k, frame in enumerate(resultat["frames"]):
        for objet in frame["objects"]:
            if objet["type"] == "ball":
                objet["position_m"] = arrondir(posees[k], 3)
    return len(trouves)


def sauver_captures(captures, images, nom, dossier, mouvement=None):
    """Dessine les pistes sur quelques images et les enregistre en JPEG.

    Parameters
    ----------
    captures : dict
        {numéro d'image: image BGR}.
    images : list of dict
        Sortie de `une_passe`.
    nom : str
        Nom de l'essai (début du nom des fichiers).
    dossier : str
        Dossier de sortie.
    mouvement : dict or None, optional
        Voir `suivre_mouvement`.
    """
    par_numero = {}
    for im in images:
        par_numero[im["numero"]] = im

    for numero, image in captures.items():
        im = par_numero[numero]
        pistes = boites_vers_image(im["pistes"], mouvement, numero)
        for k in range(len(pistes)):
            x, y, w, h, piste, _, _ = pistes[k]
            couleur = COULEURS_CAPTURE[nom_equipe(int(im["roles"][k]))]
            cv2.rectangle(image, (int(x), int(y)), (int(x + w), int(y + h)), couleur, 3)
            cv2.putText(image, str(int(piste)), (int(x), int(y) - 4), 0, 0.8, couleur, 2)
        if im["ballon"] is not None:
            x, y, w, h = boites_vers_image(im["ballon"][None, :4], mouvement, numero)[0]
            centre = (int(x + w / 2), int(y + h / 2))
            cv2.circle(image, centre, 14, (255, 0, 255), 3)
        cv2.imwrite(str(Path(dossier) / f"{nom}_f{numero:05d}.jpg"), image)


def creer_mesure_energie():
    """Crée un tracker CodeCarbon hors ligne (aucun appel réseau).

    Returns
    -------
    codecarbon.OfflineEmissionsTracker or None
        None si CodeCarbon n'est pas disponible.
    """
    try:
        from codecarbon import OfflineEmissionsTracker
    except ImportError:
        return None
    return OfflineEmissionsTracker(
        country_iso_code="FRA", save_to_file=False, log_level="error", measure_power_secs=5
    )


def decrire_machine():
    """Décrit la machine et les versions, pour les noter avec chaque essai.

    Returns
    -------
    dict
        CPU, nombre de threads, RAM, GPU, système, versions de Python, torch et ultralytics.
    """
    import torch
    import ultralytics

    modele_cpu = ""
    with open("/proc/cpuinfo", encoding="utf-8") as f:
        for ligne in f:
            if ligne.startswith("model name"):
                modele_cpu = ligne.split(":", 1)[1].strip()
                break
    with open("/proc/meminfo", encoding="utf-8") as f:
        ram_ko = int(f.readline().split()[1])

    return {
        "cpu": modele_cpu,
        "threads": os.cpu_count(),
        "ram_totale_go": round(ram_ko / 1e6, 1),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "aucun",
        "systeme": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "ultralytics": ultralytics.__version__,
    }


def lire_arguments():
    """Lit les arguments de la ligne de commande.

    Returns
    -------
    argparse.Namespace
    """
    parseur = argparse.ArgumentParser()
    parseur.add_argument("video")
    parseur.add_argument("--sport", default="football")
    parseur.add_argument("--config", default="configs/football.yaml")
    parseur.add_argument("--match", default=None, help="match (configs/matchs/<match>.yaml)")
    parseur.add_argument("--video-id", default=None)
    parseur.add_argument("--debut", type=int, default=0)
    parseur.add_argument("--fin", type=int, default=None)
    parseur.add_argument("--modele", default=None)
    parseur.add_argument("--imgsz", type=int, default=None)
    parseur.add_argument("--tracker", default=None)
    parseur.add_argument("--tuiles", action="store_true", help="découpage en tuiles (SAHI)")
    parseur.add_argument("--repetitions", type=int, default=1)
    parseur.add_argument(
        "--ballon",
        default=None,
        choices=METHODES_BALLON,
        help="détection du ballon (remplace ballon.methode de la config)",
    )
    parseur.add_argument(
        "--ballon-tuile",
        type=int,
        default=None,
        help="côté des tuiles du détecteur de ballon, agrandies à ballon.<methode>.tuiles.imgsz",
    )
    parseur.add_argument(
        "--ballon-poids",
        nargs="+",
        default=None,
        help="poids d'un ou deux détecteurs de ballon (remplace fichier et second)",
    )
    parseur.add_argument(
        "--ballon-conf", type=float, default=None, help="seuil des candidats ballon"
    )
    parseur.add_argument(
        "--reglage-ballon",
        action="append",
        default=[],
        help="réglage de la section ballon, par exemple ponts.rayon_px=60 (répétable)",
    )
    parseur.add_argument(
        "--ballon-simple",
        action="store_true",
        help="trajectoire sur tout l'extrait, sans fenêtres ni ponts entre détections",
    )
    parseur.add_argument(
        "--reglage-suivi",
        action="append",
        default=[],
        help="réglage du tracker, par exemple track_buffer=90 (option répétable)",
    )
    parseur.add_argument(
        "--sauver-suivi", help="npz des pistes et apparences, pour entrainement/identites.py"
    )
    parseur.add_argument(
        "--cache-detections",
        action="store_true",
        help="réutilise les détections YOLO gardées dans donnees/cache/detections/",
    )
    parseur.add_argument(
        "--processus",
        type=int,
        default=1,
        help="processus de détection en parallèle, répartis sur les cartes (4 par RTX A4500)",
    )
    parseur.add_argument("--detections-seules", action="store_true", help=argparse.SUPPRESS)
    parseur.add_argument("--etiquette", default="", help="ajoutée au nom de l'essai")
    parseur.add_argument("--sortie", default=None)
    parseur.add_argument("--captures", default="eval/captures")
    return parseur.parse_args()


def regarder_contacts(resultat, video, reglages, fps):
    """Ajoute au résultat ce que l'image montre autour du ballon (clé `contact_scores`).

    Le ballon doit être connu sur tout l'extrait : la vidéo est donc relue. Sans les poids du
    réseau, rien n'est ajouté et les actions se lisent dans les trajectoires seules.

    Returns
    -------
    dict
        Temps et énergie de cette étape, pour le fichier de l'essai.
    """
    reseaux = charger_regard(reglages["regard"]["modele"])
    if reseaux is None:
        print(f"ATTENTION : {reglages['regard']['modele']} absent, actions moins justes")
        return {}
    energie = creer_mesure_energie()
    if energie is not None:
        energie.start()
    t0 = time.perf_counter()
    t = tableaux(resultat)
    resultat["contact_scores"] = ecrire_regard(regarder(reseaux, video, t, fps), t["images"])
    mesures = {"temps_regard_s": round(time.perf_counter() - t0, 2)}
    if energie is not None:
        energie.stop()
        mesures["energie_regard_wh"] = round(
            float(energie.final_emissions_data.energy_consumed) * 1000, 3
        )
    return mesures


def main():
    args = lire_arguments()
    if args.match is None:
        args.match = match_de_la_video(args.video, args.config)
    cfg = charger_config(args.config, args.match)

    # Les arguments de la ligne de commande remplacent la config
    if args.ballon is not None:
        cfg.setdefault("ballon", {})["methode"] = args.ballon
    if args.ballon_tuile is not None:
        cfg["ballon"][methode_ballon(cfg)]["tuiles"]["taille"] = args.ballon_tuile
    if args.ballon_poids is not None:
        premier, second = (args.ballon_poids + [None])[:2]
        cfg["ballon"][methode_ballon(cfg)].update(
            dossier=str(Path(premier).parent),
            fichier=Path(premier).name,
            second=second and str(Path(second).resolve()),
        )
    if args.ballon_conf is not None:
        cfg["ballon"][methode_ballon(cfg)]["conf"] = args.ballon_conf
    for cle, valeur in lire_reglages(args.reglage_ballon).items():
        *chemin, dernier = cle.split(".")
        section = cfg["ballon"]
        for nom in chemin:
            section = section.setdefault(nom, {})
        section[dernier] = valeur
    if args.ballon_simple:
        cfg["ballon"]["repli_joueur"] = None
        cfg["ballon"]["ponts"] = None
    if args.modele is None:
        args.modele = cfg["detection"]["modele"]
    if args.tracker is None:
        args.tracker = cfg["suivi"]["tracker"]
    if args.video_id is None:
        args.video_id = Path(args.video).stem

    video = cv2.VideoCapture(args.video)
    fps = video.get(cv2.CAP_PROP_FPS) or 25.0
    largeur = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
    hauteur = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if args.fin is None:
        args.fin = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    video.release()
    resolution = (largeur, hauteur)

    from ultralytics import YOLO

    t0 = time.perf_counter()
    modele = YOLO(args.modele)
    # Les processus de détection (`detections_seules`) relisent la caméra calée du cache
    mouvement = None if args.detections_seules else suivre_mouvement(cfg, args, fps, modele)
    table, carte, hauteur_joueur = charger_vue(cfg, args.video, modele)
    if mouvement is not None and carte is not None:  # les boîtes seront dans la vue redressée
        reference = cv2.imread(cfg["calibration"]["reference"])
        mouvement = suivre_camera(args.video, mouvement["images"], reference, carte)
    echelle = adapter_reglages(cfg, hauteur_joueur, table.shape[1], fps)
    if args.imgsz is None:
        args.imgsz = cfg["detection"]["imgsz"]

    # Nom de l'essai : vidéo, modèle, résolution, tracker, ballon
    if args.tuiles:
        taille = "tuiles" + str(cfg["detection"]["tuiles"]["taille"])
    else:
        taille = str(args.imgsz)
    nom = f"{args.video_id}_{Path(args.modele).stem}_{taille}_{args.tracker}"
    if methode_ballon(cfg) != "coco":
        nom += "_ballon-" + methode_ballon(cfg)
    if args.etiquette:
        nom += "_" + args.etiquette
    if args.sortie:
        sortie = Path(args.sortie)
    else:
        horodatage = datetime.now().strftime("%Y%m%d-%H%M")
        sortie = Path(f"eval/resultats/{nom}_{horodatage}.json")
    sortie.parent.mkdir(parents=True, exist_ok=True)
    Path(args.captures).mkdir(parents=True, exist_ok=True)

    detecteur_ballon = None
    if methode_ballon(cfg) != "coco":
        detecteur_ballon = charger_detecteur_ballon(cfg)
    if args.detections_seules:  # lancé par `detecter_en_parallele`
        cache, temps, zone = {}, dict.fromkeys(ETAPES, 0.0), charger_zone_ballon(cfg, table)
        for _ in detecter_images(
            args, cfg, modele, temps, cache, detecteur_ballon, carte, zone, table
        ):
            pass
        sauver_cache(cache, chemin_cache(args, cfg))
        return
    modele_apparence = None
    poids_apparence = Path(cfg["identites"]["apparence"]["modele"])
    if not cfg["identites"]["actif"]:
        print("identités : pistes de ByteTrack telles quelles")
    elif poids_apparence.exists():
        modele_apparence = charger_modele(poids_apparence)
    else:
        print(f"ATTENTION : {poids_apparence} absent, pistes de ByteTrack telles quelles")
    lecteur_numeros = None
    poids_numeros = Path(cfg["identites"]["numeros"]["modele"])
    if modele_apparence is not None and poids_numeros.exists():
        lecteur_numeros = charger_lecteur(poids_numeros)
    else:
        print(f"numéros de maillot non lus ({poids_numeros} absent ou identités coupées)")
    temps_chargement = time.perf_counter() - t0

    # Cache des détections : YOLO ne tourne qu'une fois par extrait, les essais de suivi
    # suivants relisent ses détections.
    cache = None
    detections_en_cache = False
    if args.cache_detections:
        cache = {}
        if chemin_cache(args, cfg).exists():
            cache = charger_cache(chemin_cache(args, cfg))
            detections_en_cache = True
    # Cache fait sans l'avis sur les mains des gardiens : il sera complété
    complet = detections_en_cache and not (
        modele_mains(cfg) and any("tenus" not in detections for detections in cache.values())
    )

    # 3 captures : à 15 %, 50 % et 85 % de l'extrait
    n_images = args.fin - args.debut
    images_a_capturer = set()
    for part in (0.15, 0.5, 0.85):
        images_a_capturer.add(args.debut + int(n_images * part))

    temps_par_repetition = []
    energies = []
    totaux = []
    for _ in range(args.repetitions):
        energie = creer_mesure_energie()
        if energie is not None:
            energie.start()
        t0 = time.perf_counter()
        en_parallele = args.processus > 1 and not detections_en_cache
        if en_parallele:
            cache = detecter_en_parallele(args, cfg)
        attente = time.perf_counter() - t0
        images, temps, infos_equipes, captures = une_passe(
            args,
            cfg,
            modele,
            table,
            images_a_capturer,
            cache,
            detecteur_ballon,
            modele_apparence,
            carte,
            lecteur_numeros,
            fps,
            mouvement,
        )
        temps["detection"] += attente
        totaux.append(time.perf_counter() - t0)
        if energie is not None:
            energie.stop()
            kwh = float(energie.final_emissions_data.energy_consumed)
            energies.append(kwh * 1000)
        temps_par_repetition.append(temps)

    if args.cache_detections and not complet:
        sauver_cache(cache, chemin_cache(args, cfg))

    resultat = construire_resultat(
        args, cfg, table, images, fps, resolution, carte, infos_equipes["maillots"], mouvement
    )
    lisser_positions(resultat, cfg["trajectoires"]["lissage_s"])
    regard = {}
    if "actions" in cfg:
        regard = regarder_contacts(resultat, args.video, cfg["actions"], fps)
        if "vols" in cfg["trajectoires"]:
            regard["ballon_vols"] = ramener_au_sol(resultat, images, cfg, table)
    ecrire_json(resultat, sortie)
    # Statistiques et actions : 2 s pour 4 minutes, sans relire la vidéo
    if "actions" in cfg and "statistiques" in cfg:
        ecrire_json(analyser(resultat, cfg), sortie.with_suffix(".analyse.json"))
    sauver_captures(captures, images, nom, args.captures, mouvement)

    # Médiane des répétitions pour chaque étape
    temps_etapes = {}
    for etape in ETAPES:
        valeurs = [t[etape] for t in temps_par_repetition]
        temps_etapes[etape] = round(statistics.median(valeurs), 2)
    if energies:
        energie_wh = round(statistics.median(energies), 3)
    else:
        energie_wh = None
    if args.tuiles:
        imgsz = None
    else:
        imgsz = args.imgsz

    essai = {
        "nom": nom,
        "date": datetime.now().isoformat(timespec="seconds"),
        "resultat": str(sortie),
        "video": args.video,
        "match": cfg["match"],
        "video_id": args.video_id,
        "debut": args.debut,
        "fin": args.fin,
        "n_images": len(images),
        "resolution": resolution,
        "adaptation": echelle,
        "vue_redressee": None if carte is None else [carte.shape[1], carte.shape[0]],
        "calibration": cfg["calibration"]["type"],
        "camera_bouge_px": 0.0 if mouvement is None else round(amplitude(mouvement).max(), 1),
        "modele": args.modele,
        "imgsz": imgsz,
        "tuiles": args.tuiles,
        "tracker": args.tracker,
        "conf": cfg["detection"]["conf"],
        "marge_filtre_m": cfg["filtre_hors_terrain"]["marge_m"],
        "k_equipes": 2,
        "filtre_ballon": True,  # ballons hors terrain retirés (depuis le 19/11 16 h)
        "methode_ballon": methode_ballon(cfg),
        "reglages_ballon": (cfg.get("ballon") or {}).get(methode_ballon(cfg)),
        "ballon_images": sum(1 for im in images if im["ballon"] is not None),
        "ballon_images_interpolees": sum(1 for im in images if im["ballon_interpole"]),
        "lissage_s": cfg["trajectoires"]["lissage_s"],
        "reglages_suivi": " ".join(
            f"{cle}={valeur}" for cle, valeur in reglages_suivi(args, cfg).items()
        ),
        # Détections relues dans le cache : le temps de détection ne compte pas YOLO
        "detections_en_cache": detections_en_cache,
        "repetitions": args.repetitions,
        "processus": args.processus,
        "temps_chargement_s": round(temps_chargement, 2),
        "temps_total_s": round(statistics.median(totaux), 2),
        "temps_total_s_reps": arrondir(totaux, 2),
        "temps_etapes_s": temps_etapes,
        "energie_wh": energie_wh,
        "energie_wh_reps": arrondir(energies, 3),
        **regard,
        # ru_maxrss est en kilo-octets sous Linux
        "ram_max_go": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2),
        "detections_brutes": sum(im["n_brut"] for im in images),
        "detections_apres_filtre": sum(im["n_filtre"] for im in images),
        "equipes": infos_equipes,
        "machine": decrire_machine(),
    }
    ecrire_json(essai, sortie.with_suffix(".essai.json"), indent=2)

    resume = {}
    for cle in ("nom", "temps_total_s", "temps_etapes_s", "energie_wh", "ram_max_go"):
        resume[cle] = essai[cle]
    print(json.dumps(resume, ensure_ascii=False))
    print(f"-> {sortie}")


if __name__ == "__main__":
    main()
