"""Calcul des mesures (voir CLAUDE.md, section Mesures).

Les fonctions prennent des dict et des tableaux numpy, et ne lisent aucun fichier.
Repère des positions : mètres, origine au centre du terrain (celui de la vérité GSR).
"""

import motmetrics as mm
import numpy as np


def _asfarray(a, dtype=float):
    return np.asarray(a, dtype=dtype)


# motmetrics 1.4 utilise np.asfarray, qui n'existe plus dans NumPy 2
if not hasattr(np, "asfarray"):
    np.asfarray = _asfarray


def mesures_suivi(vt, pred, images, fps, seuil_m=2.0):
    """Mesure la détection et le suivi avec py-motmetrics, en mètres.

    Une prédiction est correcte si elle est à moins de `seuil_m` d'un joueur de la vérité.

    Parameters
    ----------
    vt : dict
        Vérité terrain : {image: (ids (n,), positions (n, 2))}.
    pred : dict
        Prédictions, même format que `vt`.
    images : list of int
        Images à évaluer.
    fps : float
        Images par seconde, pour ramener les changements d'identifiant à la minute.
    seuil_m : float, optional
        Distance maximale pour apparier une prédiction et un joueur.

    Returns
    -------
    mesures : dict
        rappel, precision, idf1, id_switch, id_switch_par_min, fragmentations, mota,
        erreur_pos_med_m, erreur_pos_p90_m.
    apparies : pandas.DataFrame
        Événements motmetrics de type MATCH ou SWITCH (une ligne par paire appariée).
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

    noms = ["recall", "precision", "idf1", "num_switches", "num_fragmentations", "mota"]
    resume = mm.metrics.create().compute(accumulateur, metrics=noms, name="essai")
    r = resume.iloc[0]

    evenements = accumulateur.mot_events
    apparies = evenements[evenements["Type"].isin(["MATCH", "SWITCH"])]
    # motmetrics stocke la distance au carré
    erreurs = np.sqrt(apparies["D"].to_numpy(dtype=float))
    if len(erreurs) > 0:
        erreur_mediane = float(np.median(erreurs))
        erreur_p90 = float(np.percentile(erreurs, 90))
    else:
        erreur_mediane = float("nan")
        erreur_p90 = float("nan")

    minutes = len(images) / fps / 60
    mesures = {
        "rappel": float(r["recall"]),
        "precision": float(r["precision"]),
        "idf1": float(r["idf1"]),
        "id_switch": int(r["num_switches"]),
        "id_switch_par_min": float(r["num_switches"] / minutes),
        "fragmentations": int(r["num_fragmentations"]),
        "mota": float(r["mota"]),
        "erreur_pos_med_m": erreur_mediane,
        "erreur_pos_p90_m": erreur_p90,
    }
    return mesures, apparies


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
