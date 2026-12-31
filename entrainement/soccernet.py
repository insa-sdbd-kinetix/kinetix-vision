"""Matchs SoccerNet (FOOTPASS), vus comme par notre caméra, pour apprendre les actions (31/12).

51 matchs entiers aux actions publiées : place de chaque joueur à 25 images par seconde, et chaque
action avec son auteur (environ 1 100 tirs, 1 270 contres, 285 tacles).

    Ochin et al. (2026), FOOTPASS, Computer Vision and Image Understanding 269, 104790.
    Annotations CC BY-NC 4.0, positions sous accord de confidentialité SoccerNet : usage non
    commercial, aucun partage. Garder à part les poids appris dessus.

Le ballon n'est pas fourni. `refaire_ballon` le reconstitue : au pied de l'auteur à chaque action,
et entre deux actions il est conduit, il roule ou il vole. Essai du 31/12 sur nos matchs : 1,1 m
d'écart médian avec le ballon suivi dans la vidéo. Les positions passent ensuite par la même caméra
simulée que celles de `matchs_publics.py`.

    pip install h5py
    python entrainement/soccernet.py train_tactical_data.h5 dossier/ --graine 0

`dossier` est celui de nos matchs annotés : rangés avec les matchs publics, ils aident moins.

**Jamais essayé sur les vrais fichiers** (accès demandé le 31/12) : le format vient du code public
de FOOTPASS, https://github.com/JeremieOchin/FOOTPASS.
"""

import argparse
import sys
import zlib
from pathlib import Path

import numpy as np

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE))

from entrainement.actions_match import auteurs_connus, cibles  # noqa: E402
from entrainement.matchs_publics import DIMENSIONS, simuler  # noqa: E402
from vision.modules.actions.actions import taille_pres_du_ballon  # noqa: E402
from vision.modules.actions.reseau import FPS, GENRES, preparer  # noqa: E402
from vision.modules.trajectoires.vol import PESANTEUR  # noqa: E402

# Colonnes d'une mi-temps : une ligne par joueur et par image
IMAGE, JOUEUR, EQUIPE, X, Y, ACTION = 0, 1, 2, 5, 6, 13
ACTIONS = {
    1: "DRIVE",
    2: "PASS",
    3: "CROSS",
    4: "THROW IN",
    5: "SHOT",
    6: "HEADER",
    7: "PLAYER SUCCESSFUL TACKLE",
    8: "BALL PLAYER BLOCK",
}
NON_ANNOTES = ("sortie", "long")
FREIN = 0.35  # par seconde, ballon qui roule
PASSE_MAX_S = 6.0  # au-delà, le jeu s'est arrêté entre les deux actions
CONDUITE_MAX_S = 12.0
VITESSE_MAX = 45.0  # m/s, au-delà les deux actions ne se suivent pas
LONGUE_M = 28.0  # une passe plus longue est supposée en l'air


def lire_mi_temps(table):
    """Une mi-temps du fichier : places en mètres, équipes et contacts.

    Parameters
    ----------
    table : np.ndarray
        (lignes, 14), places entre 0 et 1, équipe 0 à gauche.

    Returns
    -------
    tuple
        places (n, m, 2), NaN si le joueur est absent ; équipes (m,) ; [(image, rang, nom), ...].
    """
    images = table[:, IMAGE].astype(int) - int(table[:, IMAGE].min())
    noms, rangs = np.unique(table[:, JOUEUR], return_inverse=True)
    places = np.full((images.max() + 1, len(noms), 2), np.nan)
    places[images, rangs] = table[:, [X, Y]] * DIMENSIONS
    equipes = np.zeros(len(noms), int)
    equipes[rangs] = table[:, EQUIPE].astype(int)
    lignes = np.flatnonzero(table[:, ACTION] > 0)
    contacts = {
        int(images[k]): (int(rangs[k]), ACTIONS[int(table[k, ACTION])])
        for k in lignes
        if np.isfinite(table[k, [X, Y]]).all()
    }
    return places, equipes, [(image, *contacts[image]) for image in sorted(contacts)]


def trajet(depart, arrivee, n, en_l_air=False):
    """Ballon (n, 3) d'un point à l'autre : au sol il freine, en l'air il suit la pesanteur."""
    t = np.arange(n) / FPS
    duree = max(t[-1], 1 / FPS)
    if en_l_air:
        part, z = t / duree, PESANTEUR / 2 * t * (duree - t)
    else:
        part, z = np.expm1(-FREIN * t) / np.expm1(-FREIN * duree), np.zeros(n)
    return np.c_[depart + (arrivee - depart) * part[:, None], z]


def conduire(pas, hasard):
    """Ballon (n, 3) devant un joueur de places `pas` (n, 2), poussé à chaque foulée."""
    vitesse = np.gradient(pas, axis=0) * FPS
    allure = np.hypot(*vitesse.T)
    foulee = (np.arange(len(pas)) / FPS * hasard.uniform(1.0, 1.8)) % 1
    devant = 0.35 + (0.12 * allure + 0.1) * (1 - (2 * foulee - 1) ** 2)
    places = pas + vitesse * (devant / np.maximum(allure, 0.5))[:, None]
    return np.c_[places, np.zeros(len(pas))]


def refaire_ballon(places, contacts, sens, hasard):
    """Ballon d'une mi-temps, reconstitué depuis les seules actions.

    Parameters
    ----------
    places : np.ndarray
        (n, m, 2) en mètres.
    contacts : list of tuple
        (image, rang du joueur, nom de l'action), dans l'ordre, une action par image.
    sens : np.ndarray
        (m,) 1 si l'équipe du joueur attaque vers la droite, -1 sinon.

    Returns
    -------
    np.ndarray
        (n, 4) : x, y, z, jeu en cours, comme le demande `matchs_publics.simuler`.
    """
    n = len(places)
    ballon = np.full((n, 4), np.nan)
    ballon[:, 3] = 0

    def pied(image, joueur):
        elan = places[min(image + 6, n - 1), joueur] - places[max(image - 6, 0), joueur]
        allure = np.hypot(*elan)
        cote = elan / allure if allure > 0.3 else hasard.normal(0, 0.7, 2)
        return places[image, joueur] + cote * hasard.uniform(0.3, 0.8)

    def ecrire(debut, morceau):
        morceau = morceau[: n - debut]
        ballon[debut : debut + len(morceau)] = np.c_[morceau, np.ones(len(morceau))]

    contacts = [c for c in contacts if np.isfinite(places[c[0], c[1]]).all()]
    for rang, (debut, joueur, nom) in enumerate(contacts):
        depart = pied(debut, joueur)
        fin, suivant, ensuite = contacts[rang + 1] if rang + 1 < len(contacts) else (n, None, None)
        images = fin - debut + 1
        duree = (fin - debut) / FPS
        if suivant == joueur and nom != "SHOT" and duree < CONDUITE_MAX_S:
            pas = places[debut : fin + 1, joueur]
            if np.isfinite(pas).all():
                ecrire(debut, conduire(pas, hasard))
                continue
        if suivant is not None and ensuite != "THROW IN" and duree < PASSE_MAX_S:
            arrivee = pied(fin, suivant)
            loin = np.hypot(*(arrivee - depart))
            if loin / duree < VITESSE_MAX:
                en_l_air = ensuite == "HEADER" or nom == "CROSS" or loin > LONGUE_M
                en_l_air = en_l_air and 0.5 < duree < 4
                recu = debut + int(max(loin / hasard.uniform(8, 13), 0.4) * FPS)
                attente = places[recu : fin + 1, suivant]
                if en_l_air or duree < 1 or loin / duree > 7 or not np.isfinite(attente).all():
                    ecrire(debut, trajet(depart, arrivee, images, en_l_air))
                else:  # passe arrivée bien avant l'action suivante : le receveur l'a déjà
                    ecrire(debut, trajet(depart, attente[0], recu - debut + 1))
                    ecrire(recu, conduire(attente, hasard))
                continue
        # Le jeu s'arrête ensuite : le ballon part au but, en touche ou n'importe où
        vitesse = hasard.uniform(8, 16)
        if nom == "SHOT":
            but = DIMENSIONS[0] + 1 if sens[joueur] > 0 else -1.0
            arrivee = np.array([but, DIMENSIONS[1] / 2 + hasard.normal(0, 4.5)])
            vitesse = hasard.uniform(16, 26)
        elif ensuite == "THROW IN":
            arrivee = pied(fin, suivant)
        else:
            arrivee = depart + hasard.normal(0, 14, 2)
        duree = max(int(np.hypot(*(arrivee - depart)) / vitesse * FPS), 8)
        ecrire(debut, trajet(depart, arrivee, duree + 1, nom == "CROSS")[: fin - debut])

    # Pendant un arrêt, `simuler` part de la place de la reprise
    connues = np.flatnonzero(np.isfinite(ballon[:, 0]))
    if len(connues):
        perdues = np.flatnonzero(np.isnan(ballon[:, 0]))
        reprise = np.minimum(np.searchsorted(connues, perdues), len(connues) - 1)
        ballon[perdues, :3] = ballon[connues[reprise], :3]
    return ballon


def preparer_mi_temps(table, hasard):
    """Entrées et réponses d'une mi-temps, comme `actions_match.preparer_match`."""
    places, equipes, contacts = lire_mi_temps(table)
    n = len(places)
    ballon = refaire_ballon(places, contacts, np.where(equipes == 0, 1, -1), hasard)
    t = {**simuler(ballon, places, hasard), "equipes": equipes}
    taille = taille_pres_du_ballon(t["boites"], t["ballon_px"])
    entrees = preparer(t, {0: 1, 1: -1}, taille, DIMENSIONS)
    notes = cibles([{"image": image, "label": nom} for image, _, nom in contacts], n)
    notes[:, [list(GENRES).index(genre) for genre in NON_ANNOTES]] = np.nan
    return {
        **dict(zip(("joueurs", "ballon", "distances"), entrees, strict=True)),
        "cibles": notes,
        "auteurs": auteurs_connus([(image, joueur) for image, joueur, _ in contacts], n),
    }


def main():
    import h5py  # seulement ici : le service n'en a pas besoin

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("positions", type=Path, help="fichier .h5 des positions")
    parser.add_argument("dossier", type=Path)
    parser.add_argument("--graine", type=int, default=0, help="une autre caméra, d'autres pertes")
    args = parser.parse_args()
    args.dossier.mkdir(parents=True, exist_ok=True)
    with h5py.File(args.positions, "r") as fichier:
        for nom in fichier:
            hasard = np.random.default_rng([args.graine, zlib.crc32(nom.encode())])
            exemple = preparer_mi_temps(fichier[nom][:].astype(float), hasard)
            np.savez_compressed(args.dossier / f"{nom}_{args.graine}.npz", **exemple)


if __name__ == "__main__":
    main()
