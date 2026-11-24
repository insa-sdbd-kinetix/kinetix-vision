"""Calcul des mesures (voir CLAUDE.md, section Mesures).

Les fonctions prennent des dict et des tableaux numpy, et ne lisent aucun fichier.
Repère des positions : mètres, origine au centre du terrain (celui de la vérité GSR).
"""

import motmetrics as mm
import numpy as np
from scipy.optimize import linear_sum_assignment


def _asfarray(a, dtype=float):
    return np.asarray(a, dtype=dtype)


# motmetrics 1.4 utilise np.asfarray, qui n'existe plus dans NumPy 2
if not hasattr(np, "asfarray"):
    np.asfarray = _asfarray


def resumer_accumulateur(accumulateur, images, fps):
    """Calcule les mesures de suivi d'un accumulateur py-motmetrics rempli.

    Parameters
    ----------
    accumulateur : motmetrics.MOTAccumulator
        Accumulateur rempli image par image.
    images : list of int
        Images évaluées.
    fps : float
        Images par seconde, pour ramener les changements d'identifiant à la minute.

    Returns
    -------
    mesures : dict
        rappel, precision, idf1, id_switch, id_switch_par_min, fragmentations, mota.
    apparies : pandas.DataFrame
        Événements de type MATCH ou SWITCH : une ligne par paire (vérité, prédiction),
        colonnes OId (id vérité), HId (id prédit) et D (distance), indexées par image.
    """
    noms = ["recall", "precision", "idf1", "num_switches", "num_fragmentations", "mota"]
    resume = mm.metrics.create().compute(accumulateur, metrics=noms, name="essai")
    r = resume.iloc[0]
    minutes = len(images) / fps / 60
    mesures = {
        "rappel": float(r["recall"]),
        "precision": float(r["precision"]),
        "idf1": float(r["idf1"]),
        "id_switch": int(r["num_switches"]),
        "id_switch_par_min": float(r["num_switches"] / minutes),
        "fragmentations": int(r["num_fragmentations"]),
        "mota": float(r["mota"]),
    }
    evenements = accumulateur.mot_events
    apparies = evenements[evenements["Type"].isin(["MATCH", "SWITCH"])]
    return mesures, apparies


def mediane_et_p90(erreurs):
    """Médiane et 90e centile d'une liste d'erreurs (NaN si elle est vide).

    Parameters
    ----------
    erreurs : array_like
        Erreurs en mètres.

    Returns
    -------
    tuple of float
        (médiane, 90e centile).
    """
    erreurs = np.asarray(erreurs, dtype=float)
    if len(erreurs) == 0:
        return float("nan"), float("nan")
    return float(np.median(erreurs)), float(np.percentile(erreurs, 90))


def mesures_suivi_pixels(vt, pred, images, fps, iou_min=0.5):
    """Mesure la détection et le suivi avec py-motmetrics, en pixels.

    Une prédiction est correcte si sa boîte recouvre celle d'un joueur de la vérité avec
    une IoU (intersection sur union) d'au moins `iou_min`. C'est le protocole MOT habituel.

    Parameters
    ----------
    vt : dict
        Vérité terrain : {image: (ids (n,), boîtes (n, 4))}, boîtes x, y, largeur, hauteur.
    pred : dict
        Prédictions, même format que `vt`.
    images : list of int
        Images à évaluer.
    fps : float
        Images par seconde.
    iou_min : float, optional
        IoU minimale pour apparier une prédiction et un joueur.

    Returns
    -------
    mesures : dict
        Voir `resumer_accumulateur`.
    apparies : pandas.DataFrame
        Voir `resumer_accumulateur` (ici D = 1 - IoU).
    """
    accumulateur = mm.MOTAccumulator(auto_id=False)
    vide = (np.zeros(0, dtype=int), np.zeros((0, 4)))
    for image in images:
        ids_vt, boites_vt = vt.get(image, vide)
        ids_pred, boites_pred = pred.get(image, vide)
        # iou_matrix rend 1 - IoU, et NaN (pas d'appariement possible) au-delà de max_iou
        distances = mm.distances.iou_matrix(boites_vt, boites_pred, max_iou=1 - iou_min)
        accumulateur.update(list(ids_vt), list(ids_pred), distances, frameid=image)
    return resumer_accumulateur(accumulateur, images, fps)


def mesures_suivi(vt, pred, images, fps, seuil_m=2.0):
    """Mesure la détection et le suivi en mètres (ancien protocole, jusqu'au 23/11).

    Une prédiction est correcte si elle est à moins de `seuil_m` d'un joueur de la vérité.
    Remplacé par `mesures_suivi_pixels` : l'erreur de la calibration fournie (~1,3 m)
    faisait rater un tiers des joueurs même avec des boîtes parfaites.

    Parameters
    ----------
    vt : dict
        Vérité terrain : {image: (ids (n,), positions (n, 2))}.
    pred : dict
        Prédictions, même format que `vt`.
    images : list of int
        Images à évaluer.
    fps : float
        Images par seconde.
    seuil_m : float, optional
        Distance maximale pour apparier une prédiction et un joueur.

    Returns
    -------
    mesures : dict
        Voir `resumer_accumulateur`, plus erreur_pos_med_m et erreur_pos_p90_m.
    apparies : pandas.DataFrame
        Voir `resumer_accumulateur` (ici D = distance au carré).
    """
    accumulateur = mm.MOTAccumulator(auto_id=False)
    vide = (np.zeros(0, dtype=int), np.zeros((0, 2)))
    for image in images:
        ids_vt, positions_vt = vt.get(image, vide)
        ids_pred, positions_pred = pred.get(image, vide)
        distances = mm.distances.norm2squared_matrix(
            positions_vt, positions_pred, max_d2=seuil_m**2
        )
        accumulateur.update(list(ids_vt), list(ids_pred), distances, frameid=image)
    mesures, apparies = resumer_accumulateur(accumulateur, images, fps)
    # motmetrics stocke la distance au carré
    erreurs = np.sqrt(apparies["D"].to_numpy(dtype=float))
    mesures["erreur_pos_med_m"], mesures["erreur_pos_p90_m"] = mediane_et_p90(erreurs)
    return mesures, apparies


def correspondance_identifiants(positions_a, positions_b, images):
    """Relie les identifiants de deux vérités terrain qui ne partagent pas leurs numéros.

    Ici : les joueurs MOT (boîtes en pixels) et les joueurs GSR (positions en mètres).
    À chaque image, on apparie au mieux les positions (algorithme hongrois), puis chaque
    identifiant de `a` prend l'identifiant de `b` qu'on lui a associé le plus souvent.

    Parameters
    ----------
    positions_a, positions_b : dict
        {image: (ids (n,), positions (n, 2))}, positions en mètres dans le même repère.
    images : list of int
        Images à utiliser.

    Returns
    -------
    dict
        {id de a: id de b}.
    """
    votes = {}
    for image in images:
        if image not in positions_a or image not in positions_b:
            continue
        ids_a, pos_a = positions_a[image]
        ids_b, pos_b = positions_b[image]
        couts = np.linalg.norm(pos_a[:, None] - pos_b[None], axis=2)
        couts = np.nan_to_num(couts, nan=1e6)
        lignes, colonnes = linear_sum_assignment(couts)
        for i, j in zip(lignes, colonnes, strict=True):
            cle = (int(ids_a[i]), int(ids_b[j]))
            votes[cle] = votes.get(cle, 0) + 1

    correspondance = {}
    meilleur_score = {}
    for (id_a, id_b), score in votes.items():
        if score > meilleur_score.get(id_a, 0):
            meilleur_score[id_a] = score
            correspondance[id_a] = id_b
    return correspondance


def erreurs_position(apparies, positions_pred, positions_vt, correspondance):
    """Erreur de position en mètres de chaque paire appariée (sans seuil de distance).

    Parameters
    ----------
    apparies : pandas.DataFrame
        Paires rendues par `mesures_suivi_pixels` (OId = id MOT, HId = id prédit).
    positions_pred : dict
        {(image, id prédit): position (2,)} en mètres.
    positions_vt : dict
        {(image, id GSR): position (2,)} en mètres, même repère.
    correspondance : dict
        {id MOT: id GSR}, voir `correspondance_identifiants`.

    Returns
    -------
    np.ndarray
        Une erreur par paire dont les deux positions sont connues.
    """
    erreurs = []
    for (image, _), ligne in apparies.iterrows():
        id_gsr = correspondance.get(int(ligne["OId"]))
        predite = positions_pred.get((image, int(ligne["HId"])))
        vraie = positions_vt.get((image, id_gsr))
        if predite is None or vraie is None:
            continue
        erreur = np.linalg.norm(np.subtract(predite, vraie))
        if np.isfinite(erreur):
            erreurs.append(erreur)
    return np.array(erreurs)


def part_hors_terrain(positions, longueur, largeur, marge=2.0):
    """Part des positions à plus de `marge` mètres hors du terrain.

    Parameters
    ----------
    positions : array_like
        Positions (n, 2) en mètres, origine au centre du terrain.
    longueur, largeur : float
        Dimensions du terrain, en mètres.
    marge : float, optional
        Distance tolérée hors des lignes, en mètres.

    Returns
    -------
    float
        Part entre 0 et 1, ou NaN s'il n'y a aucune position.
    """
    positions = np.asarray(positions, dtype=float).reshape(-1, 2)
    if len(positions) == 0:
        return float("nan")
    dehors_x = np.abs(positions[:, 0]) > longueur / 2 + marge
    dehors_y = np.abs(positions[:, 1]) > largeur / 2 + marge
    return float((dehors_x | dehors_y).mean())


def part_vitesses_aberrantes(pistes, fps, seuil_ms=10.0):
    """Part des déplacements entre deux images consécutives plus rapides que `seuil_ms`.

    Parameters
    ----------
    pistes : dict
        {id: liste de (image, x, y)}, positions en mètres.
    fps : float
        Images par seconde.
    seuil_ms : float, optional
        Vitesse au-delà de laquelle un déplacement est aberrant, en m/s.

    Returns
    -------
    float
        Part entre 0 et 1, ou NaN s'il n'y a aucun déplacement.
    """
    n_pas = 0
    n_aberrants = 0
    for points in pistes.values():
        points = np.array(sorted(points), dtype=float)
        if len(points) < 2:
            continue
        consecutives = np.diff(points[:, 0]) == 1
        deplacements = np.diff(points[:, 1:3], axis=0)
        vitesses = np.hypot(deplacements[:, 0], deplacements[:, 1]) * fps
        n_pas += int(consecutives.sum())
        n_aberrants += int((vitesses[consecutives] > seuil_ms).sum())
    if n_pas == 0:
        return float("nan")
    return n_aberrants / n_pas


def taux_ballon(ballon_pred, ballon_vt, images, seuil_m=1.0):
    """Part des images annotées où le ballon prédit est à moins de `seuil_m` du vrai.

    Parameters
    ----------
    ballon_pred : dict
        {image: (x, y)} ballon prédit, en mètres.
    ballon_vt : dict
        {image: (x, y)} ballon de la vérité, seulement aux images annotées.
    images : list of int
        Images de l'extrait.
    seuil_m : float, optional
        Distance maximale, en mètres.

    Returns
    -------
    taux : float
        Part entre 0 et 1, ou NaN s'il n'y a aucune image annotée.
    n_images : int
        Nombre d'images annotées évaluées.
    """
    evaluees = [image for image in images if image in ballon_vt]
    if len(evaluees) == 0:
        return float("nan"), 0
    trouves = 0
    for image in evaluees:
        if image not in ballon_pred:
            continue
        ecart = np.subtract(ballon_pred[image], ballon_vt[image])
        if np.hypot(ecart[0], ecart[1]) < seuil_m:
            trouves += 1
    return trouves / len(evaluees), len(evaluees)


def accord_equipes(apparies, equipe_vt, equipe_pred):
    """Part des paires appariées où l'équipe prédite est la bonne.

    Les noms "home" / "away" ne correspondent pas forcément aux équipes 0 / 1 de la vérité :
    on garde la meilleure des deux correspondances.

    Parameters
    ----------
    apparies : pandas.DataFrame
        Paires rendues par `mesures_suivi`.
    equipe_vt : dict
        {(image, id vérité): 0 ou 1}.
    equipe_pred : dict
        {(image, id prédit): "home", "away" ou None}.

    Returns
    -------
    float
        Part entre 0 et 1, ou NaN s'il n'y a aucune paire utilisable.
    """
    n_paires = 0
    n_identiques = 0
    for (image, _), ligne in apparies.iterrows():
        equipe_vraie = equipe_vt.get((image, ligne["OId"]))
        equipe_predite = equipe_pred.get((image, ligne["HId"]))
        if equipe_vraie not in (0, 1) or equipe_predite not in ("home", "away"):
            continue
        n_paires += 1
        if equipe_vraie == int(equipe_predite == "home"):
            n_identiques += 1
    if n_paires == 0:
        return float("nan")
    accord = n_identiques / n_paires
    return float(max(accord, 1 - accord))
