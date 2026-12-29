"""Tuiles « ballon » tirées de nos propres trajectoires, sur les matchs d'entraînement (26/12).

Le ballon annoté de SoccerTrack v2 n'est sûr qu'aux images d'événements. Ici, l'étiquette vient
de la trajectoire : entre deux ballons très sûrs et proches, un candidat faible posé sur la ligne
qui les relie est un vrai ballon mal vu (loin de la caméra, flou). Un autre candidat, loin du ballon
sûr de la même image, est un faux. Un vérificateur donne son avis : s'il contredit l'étiquette,
l'exemple est jeté.

Lancer d'abord `run.py --cache-detections --detections-seules` sur la vidéo.

Exemple :
    python entrainement/tuiles_ballon_suivi.py 118575_2.mp4 cache.npz donnees/entrainement/suivi \
        --match 118575
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE))

from entrainement.jeu_ballon import boites_dans_tuile, lignes_yolo, placer_tuile  # noqa: E402
from entrainement.verificateur_ballon import (  # noqa: E402
    candidats_fixes,
    centres,
    refuser_reserves,
)

ECARTS = (-4, -2, 0, 2, 4)


def exemples_trajectoire(cache, sure=0.55, faible=0.3, loin=60.0, saut=90.0, portee=12):
    """Vrais et faux ballons d'un cache de détections, étiquetés par la trajectoire.

    Parameters
    ----------
    cache : dict
        {image: {"ballons": (n, 5)}}, boîtes et confiance.
    sure, faible : float, optional
        Un ballon est sûr au-dessus de `sure` si aucun autre candidat ne dépasse `faible`.
    loin : float, optional
        Distance au vrai ballon à partir de laquelle un candidat est faux, en pixels.
    saut : float, optional
        Écart maximal entre un ballon sûr et ses voisins à ±2 images, en pixels.
    portee : int, optional
        Images entre un ballon mal vu et les ballons sûrs qui l'encadrent, au plus.

    Returns
    -------
    vrais : np.ndarray
        (n, 7) : image, boîte, confiance, 1 si le ballon est mal vu.
    faux : np.ndarray
        (m, 6) : image, boîte, confiance.
    """
    fixes = candidats_fixes(cache)
    listes, surs = {}, {}
    for n, detections in cache.items():
        ballons = detections["ballons"]
        ballons = listes[n] = ballons[~(fixes[n] & (ballons[:, 4] >= faible))]
        ordre = np.argsort(-ballons[:, 4])
        if len(ballons) and ballons[ordre[0], 4] >= sure:
            points = centres(ballons)[ordre]
            seul = len(ballons) < 2 or ballons[ordre[1], 4] < faible
            if seul or np.ptp(points[:2], axis=0).max() < 8:
                surs[n] = points[0]
    vrais, faux = [], []
    for n, ballons in listes.items():
        if not len(ballons):
            continue
        points = centres(ballons)
        if n in surs:
            voisins = [surs[n + k] for k in (-2, -1, 1, 2) if n + k in surs]
            if len(voisins) < 2:
                continue
            if np.median(np.linalg.norm(np.array(voisins) - surs[n], axis=1)) >= saut:
                continue
            i = np.linalg.norm(points - surs[n], axis=1).argmin()
        else:
            avant = next((k for k in range(1, portee + 1) if n - k in surs), None)
            apres = next((k for k in range(1, portee + 1) if n + k in surs), None)
            if avant is None or apres is None:
                continue
            a, b = surs[n - avant], surs[n + apres]
            if np.linalg.norm(b - a) >= 60 * (avant + apres):
                continue
            ecarts = np.linalg.norm(points - (a + (b - a) * avant / (avant + apres)), axis=1)
            i = ecarts.argmin()
            if ecarts[i] >= 7:
                continue
        vrais.append((n, *ballons[i, :5], n not in surs))
        autres = (np.linalg.norm(points - points[i], axis=1) > loin) & (ballons[:, 4] >= 0.15)
        faux += [(n, *ballons[k, :5]) for k in np.flatnonzero(autres)]
    return np.array(vrais, float).reshape(-1, 7), np.array(faux, float).reshape(-1, 6)


def tirer(exemples, garder, n, rng, ecart=4):
    """Au plus `n` exemples de `garder` au hasard, un seul par groupe de `ecart` images."""
    vus, choisis = set(), []
    for i in rng.permutation(np.flatnonzero(garder)):
        groupe = int(exemples[i, 0]) // ecart
        if groupe not in vus and len(choisis) < n:
            vus.add(groupe)
            choisis.append(i)
    return exemples[choisis]


def choisir(vrais, faux, lointain, rng):
    """Mélange d'une tranche de 15 min : surtout des ballons lointains ou mal vus, et des faux."""
    mal_vu, confiance = vrais[:, 6] == 1, vrais[:, 5]
    vrais_choisis = [
        tirer(vrais, lointain & mal_vu, 500, rng),
        tirer(vrais, lointain & ~mal_vu & (confiance < 0.85), 350, rng),
        tirer(vrais, lointain & ~mal_vu & (confiance >= 0.85), 150, rng),
        tirer(vrais, ~lointain & mal_vu, 350, rng),
        tirer(vrais, ~lointain & ~mal_vu, 250, rng),
    ]
    faux_choisis = [
        tirer(faux, faux[:, 5] >= 0.4, 250, rng),
        tirer(faux, faux[:, 5] < 0.4, 250, rng),
    ]
    return np.concatenate(vrais_choisis), np.concatenate(faux_choisis)


def ambigu(boites, cible, x0, y0, taille, conf_min=0.3, rayon=12.0):
    """Vrai si un autre candidat fort est dans la tuile : peut-être un ballon de réserve."""
    points = centres(boites)
    autre = np.linalg.norm(points - (cible[:2] + cible[2:4] / 2), axis=1) > rayon
    dedans = ((points > (x0, y0)) & (points < (x0 + taille, y0 + taille))).all(axis=1)
    return bool((autre & dedans & (boites[:, 4] >= conf_min)).any())


def ecrire_tuiles(chemin, vrais, faux, cache, avis, sortie, taille, rng):
    """Écrit les tuiles que le vérificateur ne contredit pas ; rend leur nombre."""
    ballon = {int(ligne[0]): ligne[1:5] for ligne in vrais}
    exemples = sorted(
        [(int(e[0]), e[1:5], True) for e in vrais] + [(int(e[0]), e[1:5], False) for e in faux],
        key=lambda e: e[0],
    )
    for nom in ("images", "labels"):
        (Path(sortie) / nom / "train").mkdir(parents=True, exist_ok=True)
    video = cv2.VideoCapture(str(chemin))
    images, lue, ecrites = {}, 0, 0
    for numero, boite, est_vrai in exemples:
        if numero + ECARTS[0] - lue > 250:
            lue, images = numero + ECARTS[0], {}
            video.set(cv2.CAP_PROP_POS_FRAMES, lue)
        while lue <= numero + ECARTS[-1] and video.grab():
            if lue >= numero + ECARTS[0]:
                images[lue] = video.retrieve()[1]
            lue += 1
        images = {n: image for n, image in images.items() if n >= numero + ECARTS[0]}
        if numero not in images:
            continue
        image = images[numero]
        note = avis([images.get(numero + e, image) for e in ECARTS], boite)
        if note < 0.5 if est_vrai else note >= 0.4:
            continue
        hauteur, largeur = image.shape[:2]
        x0, y0 = placer_tuile(boite, taille, largeur, hauteur, rng)
        candidats = cache[numero]["ballons"]
        if numero in ballon:  # le vrai ballon peut tomber dans la tuile d'un faux
            ecarts = np.linalg.norm(candidats[:, :2] - ballon[numero][:2], axis=1)
            candidats = candidats[ecarts >= 12]
        if ambigu(candidats, boite, x0, y0, taille):
            continue
        boites = boites_dans_tuile([ballon[numero]] if numero in ballon else [], x0, y0, taille)
        nom = f"{Path(chemin).stem}_{numero:06d}_{int(boite[0])}_{'v' if est_vrai else 'f'}"
        tuile = image[y0 : y0 + taille, x0 : x0 + taille]
        cv2.imwrite(
            str(Path(sortie) / "images/train" / f"{nom}.jpg"), tuile, [cv2.IMWRITE_JPEG_QUALITY, 95]
        )
        etiquette = Path(sortie) / "labels/train" / f"{nom}.txt"
        etiquette.write_text("\n".join(lignes_yolo(boites, taille)))
        ecrites += 1
    video.release()
    return ecrites


def main():
    parseur = argparse.ArgumentParser(description=__doc__)
    parseur.add_argument("video", help="mi-temps complète ou clip d'un match d'entraînement")
    parseur.add_argument("cache", help=".npz écrit par run.py --cache-detections")
    parseur.add_argument("sortie")
    parseur.add_argument("--match", required=True)
    parseur.add_argument("--config", default="configs/football.yaml")
    parseur.add_argument("--verificateur", default="donnees/modeles/ballon_kinetix/verificateur.pt")
    parseur.add_argument("--taille", type=int, default=320)
    parseur.add_argument("--lointain-m", type=float, default=12.0, help="depuis la touche du fond")
    args = parseur.parse_args()
    refuser_reserves([args.match, Path(args.video).stem])

    from run import charger_cache, charger_config, charger_vue
    from vision.modules.ballon.verificateur import (
        charger_verificateur,
        donner_avis,
        vignettes_ballon,
    )
    from vision.modules.trajectoires.trajectoires import pieds, projeter

    cfg = charger_config(args.config, args.match)
    table, _, _ = charger_vue(cfg, args.video, "donnees/modeles/joueurs_kinetix/best.pt")
    modele = charger_verificateur(args.verificateur)
    cache = charger_cache(args.cache)
    vrais, faux = exemples_trajectoire(cache)
    # Hors de la table (nan) : ballon en l'air devant le fond, compté comme lointain
    lointain = ~(projeter(pieds(vrais[:, 1:5]), table)[:, 1] >= args.lointain_m)
    rng = np.random.default_rng(0)
    vrais, faux = choisir(vrais, faux, lointain, rng)

    def avis(images, boite):
        return donner_avis(modele, vignettes_ballon(images, np.r_[boite, 1.0][None]))[0]

    n = ecrire_tuiles(args.video, vrais, faux, cache, avis, args.sortie, args.taille, rng)
    print(f"{Path(args.video).stem} : {n} tuiles sur {len(vrais)} vrais et {len(faux)} faux tirés")


if __name__ == "__main__":
    main()
