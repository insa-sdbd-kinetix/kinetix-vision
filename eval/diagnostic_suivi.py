"""D'où viennent les erreurs d'identité ? Pistes coupées ou échanges entre joueurs.

Usage :
    python eval/diagnostic_suivi.py <result.json> <verite_mot.txt> [...]

Chaque boîte prédite est appariée à un joueur de la vérité MOT (IoU ≥ 0,5). On compare l'IDF1
obtenu à deux plafonds :
- « recollé » : les pistes restent comme elles sont, mais on recolle au mieux les morceaux
  d'un même joueur (le mieux que peut faire un recollage après coup) ;
- « parfait » : chaque boîte porte le bon joueur (limite due à la détection seule).
"""

import json
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment


def apparier(vt, pred, iou_min=0.5):
    """Joueur de la vérité apparié à chaque boîte prédite, image par image.

    Parameters
    ----------
    vt, pred : np.ndarray
        Lignes (n, 6) : image, id, x, y, largeur, hauteur.
    iou_min : float, optional
        IoU minimale d'une paire.

    Returns
    -------
    np.ndarray
        Id vérité (n_pred,) de chaque ligne de `pred`, -1 si aucune.
    """
    trouve = np.full(len(pred), -1, dtype=int)
    par_image = {int(i): np.flatnonzero(vt[:, 0] == i) for i in np.unique(vt[:, 0])}
    ordre = np.argsort(pred[:, 0], kind="stable")
    groupes = np.split(ordre, np.flatnonzero(np.diff(pred[ordre, 0])) + 1)
    for lignes in groupes:
        verite = par_image.get(int(pred[lignes[0], 0]))
        if verite is None:
            continue
        a, b = vt[verite, 2:6], pred[lignes, 2:6]
        haut = np.maximum(a[:, None, :2], b[None, :, :2])
        bas = np.minimum(a[:, None, :2] + a[:, None, 2:], b[None, :, :2] + b[None, :, 2:])
        inter = np.clip(bas - haut, 0, None).prod(axis=2)
        union = a[:, 2:].prod(axis=1)[:, None] + b[:, 2:].prod(axis=1)[None] - inter
        iou = inter / union
        i, j = linear_sum_assignment(np.where(iou >= iou_min, -iou, 1.0))
        bons = iou[i, j] >= iou_min
        trouve[lignes[j[bons]]] = vt[verite[i[bons]], 1].astype(int)
    return trouve


def idf1(ids_vt, ids_pred, n_vt):
    """IDF1 à partir des paires (joueur, piste) de chaque boîte prédite (-1 : sans joueur)."""
    joueurs, pistes = np.unique(ids_vt[ids_vt >= 0]), np.unique(ids_pred)
    communs = np.zeros((len(joueurs), len(pistes)))
    bons = ids_vt >= 0
    np.add.at(
        communs,
        (np.searchsorted(joueurs, ids_vt[bons]), np.searchsorted(pistes, ids_pred[bons])),
        1,
    )
    i, j = linear_sum_assignment(-communs)
    return 2 * communs[i, j].sum() / (n_vt + len(ids_pred))


def changements(images, ids_vt, ids_pred):
    """Changements d'identifiant : la piste d'un joueur n'est plus celle vue juste avant."""
    ordre = np.lexsort((images, ids_vt))
    v, p = ids_vt[ordre], ids_pred[ordre]
    return int(((v[1:] == v[:-1]) & (v[1:] >= 0) & (p[1:] != p[:-1])).sum())


def recoller_oracle(ids_vt, ids_pred):
    """Donne à chaque piste l'id du joueur qu'elle suit le plus souvent."""
    resultat = ids_pred + 100000
    for piste in np.unique(ids_pred):
        dedans = ids_pred == piste
        joueurs = ids_vt[dedans]
        if (joueurs >= 0).any():
            resultat[dedans] = np.bincount(joueurs[joueurs >= 0]).argmax()
    return resultat


def lire_resultat(chemin):
    """Joueurs d'un result.json : lignes image, id, x, y, largeur, hauteur."""
    with open(chemin, encoding="utf-8") as f:
        resultat = json.load(f)
    return np.array(
        [
            [image["frame_index"], int(objet["id"].split("_")[-1]), *objet["video_bbox_px"]]
            for image in resultat["frames"]
            for objet in image["objects"]
            if objet["type"] == "player"
        ],
        dtype=float,
    )


def main():
    for chemin, chemin_vt in zip(sys.argv[1::2], sys.argv[2::2], strict=True):
        pred = lire_resultat(chemin)
        vt = np.loadtxt(chemin_vt, delimiter=",")
        vt = vt[np.isin(vt[:, 0], np.unique(pred[:, 0]))]
        ids_vt, ids_pred = apparier(vt, pred), pred[:, 1].astype(int)
        oracle = recoller_oracle(ids_vt, ids_pred)
        parfait = np.where(ids_vt >= 0, ids_vt, ids_pred + 100000)
        minutes = len(np.unique(vt[:, 0])) / 25 / 60
        melangees = sum(
            np.bincount(v).max() < 0.95 * len(v)
            for p in np.unique(ids_pred)
            if len(v := ids_vt[(ids_pred == p) & (ids_vt >= 0)])
        )
        print(chemin)
        print(
            f"  {len(np.unique(ids_pred))} pistes pour {len(np.unique(vt[:, 1]))} joueurs, "
            f"dont {melangees} suivent plusieurs joueurs"
        )
        for nom, ids in (("actuel", ids_pred), ("recollé", oracle), ("parfait", parfait)):
            n = changements(pred[:, 0], ids_vt, ids)
            print(f"  {nom:8s} IDF1 {idf1(ids_vt, ids, len(vt)):.3f}  chang./min {n / minutes:.1f}")


if __name__ == "__main__":
    main()
