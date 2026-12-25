"""Apprend la preuve que deux morceaux de piste sont le même joueur (régression logistique).

    python entrainement/identites.py <suivi.npz> <mot.txt> [<suivi.npz> <mot.txt> ...]

Les .npz viennent de `run.py --sauver-suivi`. Le score affiché est croisé : chaque match est
mesuré avec des coefficients appris sur les autres. Les coefficients imprimés à la fin, appris
sur tous les matchs, se copient dans `identites` de configs/football.yaml.
"""

import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import yaml

RACINE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(RACINE), str(RACINE / "eval")]

from diagnostic_suivi import apparier, changements, idf1  # noqa: E402

from vision.modules.suivi.identites import (  # noqa: E402
    attribuer,
    comparer,
    peser,
    preparer,
    rattacher,
    regrouper,
)

REGLAGES = yaml.safe_load((RACINE / "configs/football.yaml").read_text("utf-8"))["identites"]


def charger(chemins):
    """Morceaux d'un match et vrai joueur de chaque détection."""
    chemin, chemin_vt = chemins
    s = dict(np.load(chemin))
    vt = np.loadtxt(chemin_vt, delimiter=",")
    vt = vt[np.isin(vt[:, 0], np.unique(s["images"]))]
    vrais = apparier(vt, np.column_stack([s["images"], s["ids"], s["boites"]]))
    s["fps"] = float(s["fps"])
    _, pistes, j, morceaux, resume = preparer(**s, regl=REGLAGES)
    match = {"nom": Path(chemin).stem, "fps": s["fps"], "n_vt": len(vt), "resume": resume}
    match |= {"images": s["images"][j], "pistes": pistes[j], "vrais": vrais[j]}
    return match | {"morceaux": morceaux}


def paires(match):
    """Indices, réponse et poids des paires de morceaux dont on connaît le joueur."""
    m, vrais, morceaux = match["resume"], match["vrais"], match["morceaux"]
    n = len(m["debut"])
    joueur, purete = np.zeros(n, dtype=int), np.zeros(n)
    for k in range(n):
        compte = np.bincount(np.maximum(vrais[morceaux == k], 0).astype(int))
        joueur[k], purete[k] = compte.argmax(), compte.max() / compte.sum()
    connu = (purete > 0.8) & (joueur > 0)
    indices, possible = comparer(m, match["fps"])
    garde = possible & connu[:, None] & connu[None]
    poids = np.sqrt(np.minimum(m["longueur"][:, None], m["longueur"][None]))[garde]
    return indices[garde], (joueur[:, None] == joueur[None])[garde], poids / poids.sum()


def regression(x, y, poids, l2=1e-3, tours=25):
    """Régression logistique (Newton) ; rend les coefficients bruts et la constante."""
    moyenne, ecart = x.mean(axis=0), x.std(axis=0) + 1e-6
    z = np.column_stack([(x - moyenne) / ecart, np.ones(len(x))])
    b, poids = np.zeros(z.shape[1]), poids / poids.sum()
    for _ in range(tours):
        p = 1 / (1 + np.exp(-np.clip(z @ b, -30, 30)))
        gradient = z.T @ (poids * (p - y)) + l2 * b
        hessienne = (z * (poids * p * (1 - p))[:, None]).T @ z + l2 * np.eye(len(b))
        b -= np.linalg.solve(hessienne, gradient)
    coefficients = b[:-1] / ecart
    return coefficients, b[-1] - coefficients @ moyenne


def apprendre(donnees):
    x, y, poids = (np.concatenate(t) for t in zip(*donnees, strict=True))
    coefficients, constante = regression(x, y.astype(float), poids)
    return REGLAGES | {"coefficients": coefficients, "constante": constante}


def mesurer(match, reglages):
    m, fps = match["resume"], match["fps"]
    matrices = peser(m, fps, reglages)
    groupes = rattacher(regrouper(matrices, reglages), matrices, m["longueur"], fps, reglages)
    ids = attribuer(
        match["images"], match["pistes"], match["morceaux"], groupes, match["resume"]["debut"]
    )
    k, vrais = ids >= 0, match["vrais"]
    minutes = (match["images"].max() - match["images"].min() + 1) / match["fps"] / 60
    print(
        f"{match['nom']} : IDF1 {idf1(vrais[k], ids[k], match['n_vt']):.3f}, "
        f"{changements(match['images'][k], vrais[k], ids[k]) / minutes:.1f} chang./min, "
        f"{len(np.unique(ids[k]))} joueurs, rappel {(vrais[k] >= 0).sum() / match['n_vt']:.4f}, "
        f"précision {(vrais[k] >= 0).mean():.4f}",
        flush=True,
    )


def main():
    chemins = list(zip(sys.argv[1::2], sys.argv[2::2], strict=True))
    with Pool(min(4, len(chemins))) as groupe:
        matchs = groupe.map(charger, chemins)
    donnees = [paires(m) for m in matchs]
    if len(matchs) > 1:
        print("Score croisé (coefficients appris sur les autres matchs)")
        for k, match in enumerate(matchs):
            mesurer(match, apprendre(donnees[:k] + donnees[k + 1 :]))
    final = apprendre(donnees)
    print("  coefficients:", [round(float(c), 3) for c in final["coefficients"]])
    print("  constante:", round(float(final["constante"]), 3))


if __name__ == "__main__":
    main()
