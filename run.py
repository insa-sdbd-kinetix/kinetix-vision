"""Pipeline Kinetix : vidéo -> result.json, au format de sortie défini par l'équipe.

Exemple :
    python run.py donnees/soccertrack_v2/mot/clips/128057.mp4 --video-id v1 \
        --debut 400 --fin 1150 [--tracker botsort] [--modele ...] [--tuiles]

Écrit aussi <sortie>.essai.json (temps par étape, RAM, énergie, machine, paramètres) et
3 captures annotées dans eval/captures/. C'est le seul fichier qui lit et écrit sur le disque :
les modules de vision/ ne font que des calculs.
"""

import argparse
import json
import os
import platform
import resource
import statistics
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import yaml

from vision.modules.ballon.ballon import (
    choisir_ballon,
    choisir_ballons,
    empiler_temps,
    sur_un_joueur,
)
from vision.modules.equipes.equipes import (
    ARBITRE,
    descripteurs_maillots,
    etiqueter_equipes,
    gardiens,
    roles_et_equipes,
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
from vision.modules.suivi.suivi import creer_tracker, suivre
from vision.modules.terrain.terrain import table_projection
from vision.modules.trajectoires.trajectoires import dans_terrain, lisser_piste, pieds, projeter

ETAPES = ["lecture", "detection", "projection_filtre", "suivi", "equipes", "ballon"]

# Méthodes de détection du ballon (`ballon.methode` dans la config, ou --ballon)
METHODES_BALLON = ["coco", "soccana", "kinetix"]

# Nom des 4 coins du terrain dans le JSON de sortie (clés du fichier de points de calibration)
COINS = {
    "(0,0)": "top_left_corner",
    "(105,0)": "top_right_corner",
    "(0,68)": "bottom_left_corner",
    "(105,68)": "bottom_right_corner",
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
        Identifiant du match. None = le match par défaut de la config (`match`).

    Returns
    -------
    dict
        Config complète. La config du match est lue dans <dossier de la config>/matchs/<match>.yaml.
    """
    cfg = lire_yaml(chemin)
    if match is not None:
        cfg["match"] = str(match)
    cfg_match = lire_yaml(Path(chemin).parent / "matchs" / f"{cfg['match']}.yaml")
    cfg["calibration"] = cfg_match["calibration"]
    return cfg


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
    if Path(calibration["table"]).exists():
        return np.load(calibration["table"])

    terrain_vers_image = np.load(calibration["homographie_terrain_vers_image"])
    image_vers_terrain = np.linalg.inv(terrain_vers_image)
    carte = np.load(calibration["carte_distorsion"])
    table = table_projection(carte, image_vers_terrain)
    Path(calibration["table"]).parent.mkdir(parents=True, exist_ok=True)
    np.save(calibration["table"], table)
    return table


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
            nom += "-" + Path(cfg["ballon"][methode_ballon(cfg)]["fichier"]).stem
        # Le seuil change les candidats gardés : un cache à 0.05 ne sert pas pour 0.01
        nom += f"-c{cfg['ballon'][methode_ballon(cfg)]['conf']:g}"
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
    groupes = {"p": "personnes", "b": "ballons", "a": "autres"}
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
    modele : ultralytics.YOLO or None
        None pour la méthode "coco" (le ballon vient alors du détecteur des personnes).
    classes : dict or None
        {"ballons": numéros des classes de ballon du modèle}.
    """
    if methode_ballon(cfg) == "coco":
        return None, None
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
    return modele, {"ballons": ids}


def filtre_joueur_ballon(cfg):
    """Réglages de `sur_un_joueur` : ceux du détecteur choisi, sinon ceux de `ballon`."""
    methode = methode_ballon(cfg)
    commun = cfg["ballon"].get("filtre_joueur", {})
    return cfg["ballon"].get(methode, {}).get("filtre_joueur", commun)


def ecart_temporel(cfg):
    """Écart en images entre les canaux du détecteur de ballon temporel (0 = pas temporel)."""
    if methode_ballon(cfg) == "coco":
        return 0
    return int(cfg["ballon"][methode_ballon(cfg)].get("temporel", 0))


def lire_images(video, debut, fin, ecart=0):
    """Lit les images de l'extrait, avec celles `ecart` images avant et après.

    Un détecteur temporel (voir `ballon.empiler_temps`) voit l'image d'avant et celle
    d'après : on lit donc `ecart` images d'avance. Au bord de l'extrait, l'image voisine
    manquante est remplacée par l'image elle-même.

    Parameters
    ----------
    video : cv2.VideoCapture
        Vidéo déjà placée sur l'image `debut`.
    debut, fin : int
        Images [debut, fin).
    ecart : int, optional

    Yields
    ------
    numero : int
    image, avant, apres : np.ndarray
    """
    tampon = {}
    lue = debut
    for numero in range(debut, fin):
        while lue <= min(numero + ecart, fin - 1):
            ok, image = video.read()
            if not ok:
                break
            tampon[lue] = image
            lue += 1
        if numero not in tampon:
            return
        image = tampon[numero]
        yield numero, image, tampon.get(numero - ecart, image), tampon.get(numero + ecart, image)
        tampon.pop(numero - ecart, None)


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


def detecter_ballons(modele, classes, image, cfg, voisins=None, masque=None):
    """Candidats ballon du détecteur dédié, sur des tuiles ou sur l'image entière.

    Parameters
    ----------
    modele : ultralytics.YOLO
        Détecteur de ballon déjà chargé.
    classes : dict
        {"ballons": numéros de classe}, voir `charger_detecteur_ballon`.
    image : np.ndarray
        Image BGR (h, w, 3).
    cfg : dict
        Configuration du sport (section `ballon`).
    voisins : tuple or None, optional
        (image d'avant, image d'après), pour un détecteur temporel (`temporel` > 0).
    masque : np.ndarray or None, optional
        Zone utile (h, w), voir `masque_terrain` : les tuiles hors du terrain sont sautées.

    Returns
    -------
    np.ndarray
        Candidats (m, 5) : x, y, largeur, hauteur, confiance.
    """
    reglages = cfg["ballon"][methode_ballon(cfg)]
    if reglages.get("temporel") and voisins is not None:
        image = empiler_temps(voisins[0], image, voisins[1])
    tuiles = reglages.get("tuiles")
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
        detections = detecter(modele, image, reglages["imgsz"], reglages["conf"], classes=classes)
    return detections["ballons"]


def choisir_ballons_extrait(images, cfg):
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
    """
    candidats = [im["candidats_ballon"] for im in images]
    numeros = [im["numero"] for im in images]
    joueurs = [im["pistes"] for im in images]
    trajectoire = choisir_ballons(numeros, candidats, joueurs, cfg["ballon"])
    for im in images:
        if im["numero"] in trajectoire:
            im["ballon"], im["ballon_interpole"] = trajectoire[im["numero"]]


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


def une_passe(
    args,
    cfg,
    modele,
    table,
    images_a_capturer,
    cache=None,
    detecteur_ballon=None,
    modele_apparence=None,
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

    Returns
    -------
    images : list of dict
        Une entrée par image : pistes, rôles, ballon, nombre de détections.
    temps : dict
        Temps total de chaque étape, en secondes.
    infos_equipes : dict
        Taille des groupes, réglages, pistes d'arbitres.
    captures : dict
        {numéro d'image: image BGR}.
    """
    temps = {}
    for etape in ETAPES:
        temps[etape] = 0.0
    images = []
    captures = {}
    # Apparence : une image sur quelques-unes suffit. `rangs` = ligne de chaque détection dans
    # `apparences`, -1 si elle n'a pas de vignette.
    apparences, autre, rangs, n_vignettes = [], [], [], 0
    reglages_apparence = cfg["identites"]["apparence"]
    classes = classes_du_modele(modele.names)

    video = cv2.VideoCapture(args.video)
    video.set(cv2.CAP_PROP_POS_FRAMES, args.debut)
    lecteur = lire_images(video, args.debut, args.fin, ecart_temporel(cfg))
    masque = None
    if detecteur_ballon is not None:
        # Tuiles ballon sautées hors du terrain : moins de calcul, mêmes candidats après le
        # filtre hors terrain (marge plus large que celle du filtre).
        masque = masque_terrain(table, cfg, cfg["ballon"].get("marge_tuiles_m", 5.0))
    while True:
        t0 = time.perf_counter()
        suivant = next(lecteur, None)
        if suivant is None:
            break
        numero, image, avant, apres = suivant

        t1 = time.perf_counter()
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
        if detecteur_ballon is not None and not (cache is not None and numero in cache):
            detections["ballons"] = detecter_ballons(
                *detecteur_ballon, image, cfg, voisins=(avant, apres), masque=masque
            )
        if cache is not None:
            cache[numero] = detections

        t2 = time.perf_counter()
        # Joueurs et, avec le détecteur à 2 classes, arbitres et staff (« autres ») : suivis
        # ensemble, la classe sert ensuite de vote par piste (rôles_et_equipes)
        personnes, est_autre = fusionner_classes(
            detections["personnes"], detections.get("autres", np.zeros((0, 5)))
        )
        garde = filtre_terrain(personnes, table, cfg)
        personnes, est_autre = personnes[garde], est_autre[garde]

        t3 = time.perf_counter()
        descripteurs = descripteurs_maillots(image, personnes[:, :4])

        t4 = time.perf_counter()
        # Même filtre hors terrain pour le ballon : sinon un ballon posé au bord de la touche,
        # immobile et bien visible, gagne sur toutes les images (vu sur V1 le 19/11).
        ballons = detections["ballons"]
        ballons = ballons[filtre_terrain(ballons, table, cfg, cfg["ballon"].get("marge_m"))]
        if methode_ballon(cfg) == "coco":
            ballon = choisir_ballon(ballons)
        else:
            # Le ballon est choisi après la boucle, sur la trajectoire de tout l'extrait.
            # Ici on retire seulement les candidats posés sur le haut d'un joueur (réglage du
            # détecteur s'il en a un, sinon le réglage commun).
            filtre_joueur = filtre_joueur_ballon(cfg)
            ballons = ballons[~sur_un_joueur(ballons, personnes, **filtre_joueur)]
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
        rangs.append(rangs_image)
        temps["suivi"] += time.perf_counter() - t5

        images.append(
            {
                "numero": numero,
                "personnes": personnes,
                "est_autre": est_autre,
                "descripteurs": descripteurs,
                "ballon": ballon,
                "ballon_interpole": False,
                "candidats_ballon": ballons,
                "n_brut": len(detections["personnes"]),
                "n_filtre": len(personnes),
            }
        )
        if numero in images_a_capturer:
            captures[numero] = image
        temps["lecture"] += t1 - t0
        temps["detection"] += t2 - t1
        temps["projection_filtre"] += t3 - t2
        temps["equipes"] += t4 - t3
    fps = video.get(cv2.CAP_PROP_FPS) or 25.0
    video.release()

    t0 = time.perf_counter()
    reglages_equipes = cfg["equipes"]
    est_autre = np.concatenate([im["est_autre"] for im in images])
    etiquettes, marges, ecarts = etiqueter_equipes(
        np.concatenate([im["descripteurs"] for im in images]), ajuster=~est_autre
    )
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
    dimensions = (cfg["terrain"]["longueur_m"], cfg["terrain"]["largeur_m"])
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
    if n_vignettes:
        pistes_gardiens = gardiens(numeros, ids_suivi, positions, dimensions)
        entrees = {
            "images": numeros,
            "ids": ids_suivi,
            "positions": positions,
            "boites": pistes[:, :4],
            "roles": roles,
            "gardiens": np.isin(ids_suivi, list(pistes_gardiens)),
            "apparences": np.concatenate(apparences),
            "autre": np.concatenate(autre),
            "rangs": np.concatenate(rangs)[indices],
            "fps": fps,
        }
        if args.sauver_suivi:
            np.savez_compressed(args.sauver_suivi, **entrees)
        nouveaux_ids, roles = identifier(**entrees, reglages=cfg["identites"])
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
        choisir_ballons_extrait(images, cfg)
        temps["ballon"] += time.perf_counter() - t0

    pistes_arbitres = set()
    for im in images:
        pistes_arbitres.update(im["pistes"][im["roles"] == ARBITRE, 4].astype(int).tolist())
    infos_equipes = {
        "taille_groupes": np.bincount(etiquettes, minlength=2).tolist(),
        "reglages": dict(reglages_equipes),
        "classes_detecteur": classes,
        "pistes_arbitres": sorted(pistes_arbitres),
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


def construire_resultat(args, cfg, table, images, fps, resolution):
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

    Returns
    -------
    dict
        Résultat au format de sortie de l'équipe (metadata, calibration, frames).
    """
    frames = []
    for im in images:
        objets = []
        pistes = im["pistes"]
        positions = projeter(pieds(pistes[:, :4]), table)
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
            position = projeter(pieds(ballon[None, :4]), table)[0]
            objets.append(
                {
                    "id": "ball",
                    "type": "ball",
                    "team": None,
                    "video_bbox_px": arrondir(ballon[:4], 1),
                    "position_m": arrondir(position, 3),
                    "confidence": round(float(ballon[4]), 3),
                    "state": "interpolated" if im.get("ballon_interpole") else "detected",
                }
            )

        frames.append(
            {
                "frame_index": im["numero"],
                "timestamp_s": round(im["numero"] / fps, 3),
                "objects": objets,
            }
        )

    calibration = cfg["calibration"]
    terrain_vers_image = np.load(calibration["homographie_terrain_vers_image"])
    with open(calibration["points"], encoding="utf-8") as f:
        points = json.load(f)
    reperes = []
    for cle, nom in COINS.items():
        x, y = cle.strip("()").split(",")
        reperes.append(
            {"name": nom, "video_point_px": points[cle], "pitch_point_m": [float(x), float(y)]}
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
        "calibration": {
            # Homographie de l'image *corrigée de la distorsion* vers le terrain (repère coin).
            # La projection utilise en plus la carte de distorsion de SoccerTrack v2.
            "homography_matrix": np.linalg.inv(terrain_vers_image).tolist(),
            "pitch_landmarks": reperes,
        },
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


def sauver_captures(captures, images, nom, dossier):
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
    """
    par_numero = {}
    for im in images:
        par_numero[im["numero"]] = im

    for numero, image in captures.items():
        im = par_numero[numero]
        for k in range(len(im["pistes"])):
            x, y, w, h, piste, _, _ = im["pistes"][k]
            couleur = COULEURS_CAPTURE[nom_equipe(int(im["roles"][k]))]
            cv2.rectangle(image, (int(x), int(y)), (int(x + w), int(y + h)), couleur, 3)
            cv2.putText(image, str(int(piste)), (int(x), int(y) - 4), 0, 0.8, couleur, 2)
        if im["ballon"] is not None:
            x, y, w, h = im["ballon"][:4]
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
        default=None,
        help="poids du détecteur de ballon (remplace ballon.<methode>.dossier/fichier)",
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
    parseur.add_argument("--etiquette", default="", help="ajoutée au nom de l'essai")
    parseur.add_argument("--sortie", default=None)
    parseur.add_argument("--captures", default="eval/captures")
    return parseur.parse_args()


def main():
    args = lire_arguments()
    cfg = charger_config(args.config, args.match)

    # Les arguments de la ligne de commande remplacent la config
    if args.ballon is not None:
        cfg.setdefault("ballon", {})["methode"] = args.ballon
    if args.ballon_tuile is not None:
        cfg["ballon"][methode_ballon(cfg)]["tuiles"]["taille"] = args.ballon_tuile
    if args.ballon_poids is not None:
        cfg["ballon"][methode_ballon(cfg)]["dossier"] = str(Path(args.ballon_poids).parent)
        cfg["ballon"][methode_ballon(cfg)]["fichier"] = Path(args.ballon_poids).name
    if args.ballon_conf is not None:
        cfg["ballon"][methode_ballon(cfg)]["conf"] = args.ballon_conf
    for cle, valeur in lire_reglages(args.reglage_ballon).items():
        *chemin, dernier = cle.split(".")
        section = cfg["ballon"]
        for nom in chemin:
            section = section.setdefault(nom, {})
        section[dernier] = valeur
    if args.ballon_simple:
        cfg["ballon"]["fenetre_images"] = None
        cfg["ballon"]["repli_joueur"] = None
        cfg["ballon"]["ponts"] = None
    if args.modele is None:
        args.modele = cfg["detection"]["modele"]
    if args.imgsz is None:
        args.imgsz = cfg["detection"]["imgsz"]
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

    from ultralytics import YOLO

    t0 = time.perf_counter()
    modele = YOLO(args.modele)
    detecteur_ballon = None
    if methode_ballon(cfg) != "coco":
        detecteur_ballon = charger_detecteur_ballon(cfg)
    modele_apparence = None
    poids_apparence = Path(cfg["identites"]["apparence"]["modele"])
    if not cfg["identites"]["actif"]:
        print("identités : pistes de ByteTrack telles quelles")
    elif poids_apparence.exists():
        modele_apparence = charger_modele(poids_apparence)
    else:
        print(f"ATTENTION : {poids_apparence} absent, pistes de ByteTrack telles quelles")
    table = charger_table(cfg)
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
        images, temps, infos_equipes, captures = une_passe(
            args, cfg, modele, table, images_a_capturer, cache, detecteur_ballon, modele_apparence
        )
        totaux.append(time.perf_counter() - t0)
        if energie is not None:
            energie.stop()
            kwh = float(energie.final_emissions_data.energy_consumed)
            energies.append(kwh * 1000)
        temps_par_repetition.append(temps)

    if cache is not None and not detections_en_cache:
        sauver_cache(cache, chemin_cache(args, cfg))

    resultat = construire_resultat(args, cfg, table, images, fps, resolution)
    lisser_positions(resultat, cfg["trajectoires"]["lissage_s"])
    ecrire_json(resultat, sortie)
    sauver_captures(captures, images, nom, args.captures)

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
        "temps_chargement_s": round(temps_chargement, 2),
        "temps_total_s": round(statistics.median(totaux), 2),
        "temps_total_s_reps": arrondir(totaux, 2),
        "temps_etapes_s": temps_etapes,
        "energie_wh": energie_wh,
        "energie_wh_reps": arrondir(energies, 3),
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
