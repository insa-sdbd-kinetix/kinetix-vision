"""Matchs publics de Bundesliga, vus comme par notre caméra, pour apprendre les actions (25/12).

Nos vidéos d'entraînement n'ont que 37 tirs. Le jeu IDSSE donne 7 matchs entiers d'autres équipes et
d'autres stades : joueurs et ballon à 25 images par seconde, ballon en 3D, actions avec leur auteur.

    Bassek et al. (2025), An integrated dataset of spatiotemporal and event data in elite soccer,
    Scientific Data 12, 195. Données : Deutsche Fußball Liga, CC BY 4.0.

Il n'y a pas de vidéo, et ces positions sont presque parfaites. Le réseau d'actions doit apprendre
sur ce qu'il lira en service : `simuler` les fait donc passer par une caméra panoramique placée au
hasard au bord du terrain, projette au sol un ballon en l'air (comme `run.py`), et perd le ballon
aussi souvent que nos analyses.

    python entrainement/matchs_publics.py idsse/ J03WMX publics/ --graine 0
"""

import argparse
import re
import sys
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path

import numpy as np

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE))

from entrainement.actions_match import auteurs_connus, cibles  # noqa: E402
from vision.modules.actions.actions import taille_pres_du_ballon  # noqa: E402
from vision.modules.actions.reseau import FPS, GENRES, preparer  # noqa: E402

DIMENSIONS = (105.0, 68.0)  # les 7 matchs
# Jeu arrêté puis repris : ces actions portent leur propre nom dans SoccerTrack v2
REMISES = {
    "ThrowIn": "THROW IN",
    "FreeKick": "FREE KICK",
    "CornerKick": "FREE KICK",
    "GoalKick": "FREE KICK",
}
NON_ANNOTES = ("conduite", "defense")  # absents ou définis autrement : rien à en apprendre


def secondes(texte):
    """Date du jeu de données, en secondes."""
    return datetime.fromisoformat(texte.replace("Z", "+00:00")).timestamp()


def lire_positions(chemin):
    """Positions d'un match, par mi-temps.

    Returns
    -------
    dict
        {mi-temps: {"debut": secondes, "ballon": (n, 4) x, y, z et jeu en cours,
        "joueurs": {identifiant: (équipe, (n, 2))}}}, origine au coin du terrain.
    """
    mi_temps = {1: {"joueurs": {}}, 2: {"joueurs": {}}}
    blocs = Path(chemin).read_text(encoding="utf-8").split("<FrameSet ")[1:]
    lus = []
    for bloc in blocs:
        tete = dict(re.findall(r'(\w+)="([^"]*)"', bloc[: bloc.index(">")]))
        if tete["TeamId"] == "referee":
            continue
        motif = r'<Frame N="(\d+)" T="[^"]*" X="([^"]*)" Y="([^"]*)"'
        if tete["TeamId"] == "BALL":
            motif += r' Z="([^"]*)".*?BallStatus="(\d)"'
        ici = mi_temps[1 if tete["GameSection"] == "firstHalf" else 2]
        valeurs = np.array(re.findall(motif, bloc), float)
        if tete["TeamId"] == "BALL":
            ici["debut"] = secondes(re.search(r' T="([^"]*)"', bloc).group(1))
            ici["premiere"] = int(valeurs[0, 0])
            ici["ballon"] = valeurs[:, 1:] + [DIMENSIONS[0] / 2, DIMENSIONS[1] / 2, 0, 0]
        else:
            lus.append((ici, tete["PersonId"], tete["TeamId"], valeurs))
    for ici, joueur, equipe, valeurs in lus:
        places = np.full((len(ici["ballon"]), 2), np.nan)
        images = valeurs[:, 0].astype(int) - ici["premiere"]
        dedans = (images >= 0) & (images < len(places))
        places[images[dedans]] = valeurs[dedans, 1:3] + np.array(DIMENSIONS) / 2
        ici["joueurs"][joueur] = (equipe, places)
    return mi_temps


def nom_action(action):
    """Nom SoccerTrack v2 et auteur d'une action, (None, auteur) si elle n'a pas d'équivalent."""
    jouee = next((x for x in action.iter() if x.tag == "Play"), None)
    if action.tag == "ShotAtGoal":
        return "SHOT", action.get("Player")
    if jouee is not None:
        if action.tag in REMISES:
            return REMISES[action.tag], jouee.get("Player")
        if any(x.tag == "Cross" for x in jouee.iter()):
            return "CROSS", jouee.get("Player")
        return "HIGH PASS" if jouee.get("Height") == "high" else "PASS", jouee.get("Player")
    if action.tag == "OtherBallAction" and action.get("DefensiveClearance") == "true":
        return "PASS", action.get("Player")
    return None, action.get("Player") or action.get("Winner")


def lire_actions(chemin):
    """Actions [(secondes, nom ou None, joueur), ...] et équipe de gauche de chaque mi-temps."""
    actions, a_gauche = [], {}
    for evenement in ET.parse(chemin).getroot().iter("Event"):
        if not len(evenement):
            continue
        action, date = evenement[0], secondes(evenement.get("EventTime"))
        if action.tag == "KickOff" and action.get("GameSection"):
            a_gauche[1 if action.get("GameSection") == "firstHalf" else 2] = action.get("TeamLeft")
        avec_ballon = ("ShotAtGoal", "OtherBallAction", "TacklingGame", "BallClaiming")
        if action.tag in avec_ballon or any(x.tag == "Play" for x in action.iter()):
            actions.append((date, *nom_action(action)))
    return sorted(actions, key=lambda a: a[0]), a_gauche


def caler(actions, ballon, joueurs):
    """Image du contact de chaque action : les dates saisies à la main ont environ 1 s d'erreur.

    Le contact est l'image où le ballon est près de l'auteur et change de vitesse. Le retard moyen
    du match est retiré d'abord.

    Parameters
    ----------
    actions : list of tuple
        (image approchée, nom ou None, rang du joueur ou None).
    ballon : np.ndarray
        (n, 3) en mètres.
    joueurs : np.ndarray
        (n, m, 2) en mètres.

    Returns
    -------
    list of tuple
        (image, nom ou None, rang ou None) : None quand le contact n'a pas été retrouvé.
    """
    n = len(ballon)
    vitesse = np.gradient(ballon, axis=0) * FPS
    choc = np.zeros(n)
    choc[4:-4] = np.linalg.norm(vitesse[7:-1] - vitesse[1:-7], axis=1)

    def contact(image, joueur, duree_s, prix):
        debut = max(int(image - duree_s * FPS), 0)
        fin = min(int(image + duree_s * FPS) + 1, n)
        if fin - debut < 3:
            return None, np.inf
        ecarts = np.linalg.norm(ballon[debut:fin, :2] - joueurs[debut:fin, joueur], axis=1)
        ecarts = np.nan_to_num(ecarts, nan=99.0)
        note = np.minimum(choc[debut:fin], 10) / 5 - ecarts
        meilleur = int(np.argmax(note - prix * np.abs(np.arange(debut, fin) - image) / FPS))
        return debut + meilleur, ecarts[meilleur]

    essais = [(i, *contact(i, j, 3.0, 0.3)) for i, nom, j in actions if nom and j is not None]
    retards = [trouvee - image for image, trouvee, ecart in essais if ecart < 1.5]
    retard = np.median(retards) if retards else 0.0
    calees = []
    for image, nom, joueur in actions:
        trouvee, ecart = None, np.inf
        if joueur is not None:
            large = nom == "SHOT"  # rares : on cherche plus loin
            trouvee, ecart = contact(image + retard, joueur, *((3.0, 0.7) if large else (1.5, 1.0)))
        if ecart < (3.5 if nom == "SHOT" else 2.5):
            calees.append((trouvee, nom, joueur))
        else:
            calees.append((int(image + retard), None, None))
    return calees


def camera(hauteur, recul, x, focale):
    """Panorama cylindrique au bord du terrain : (mètres -> pixels, pixels -> sol)."""

    def vers_image(places, z):
        dx, dy = places[..., 0] - x, DIMENSIONS[1] + recul - places[..., 1]
        v = focale * (hauteur - z) / np.hypot(dx, dy)
        return np.stack([focale * (np.arctan2(dx, dy) + 1.5), v], -1)

    def vers_sol(pixels):
        angle = pixels[..., 0] / focale - 1.5
        rayon = focale * hauteur / np.maximum(pixels[..., 1], 1e-3)
        y = DIMENSIONS[1] + recul - rayon * np.cos(angle)
        return np.stack([x + rayon * np.sin(angle), y], -1)

    return vers_image, vers_sol


def bruit_lent(hasard, forme, duree):
    """Bruit d'écart type 1 qui varie lentement, sur `duree` images."""
    somme = np.cumsum(hasard.normal(0, 1, (forme[0] + duree, *forme[1:])), axis=0)
    return (somme[duree:] - somme[:-duree]) / np.sqrt(duree)


def simuler(ballon, joueurs, hasard):
    """Ce que `analyser.tableaux` donnerait de ces positions, vues par une caméra au hasard.

    Parameters
    ----------
    ballon : np.ndarray
        (n, 4) : x, y, z, jeu en cours.
    joueurs : np.ndarray
        (n, m, 2), NaN si le joueur n'est pas sur le terrain.

    Returns
    -------
    dict
        `boites`, `positions`, `ballon_px`, `ballon_m`, `confiances`, `interpole`.
    """
    n, m = joueurs.shape[:2]
    au_sol, z, jeu = ballon[:, :2], ballon[:, 2], ballon[:, 3] > 0
    hauteur, recul, x = hasard.uniform((10, 12, 45), (20, 32, 60))
    vers_image, vers_sol = camera(hauteur, recul, x, hasard.uniform(1100, 1700))
    pieds = vers_image(joueurs, 0.0)
    hauteurs = pieds[..., 1] - vers_image(joueurs, hasard.normal(1.8, 0.06, m))[..., 1]
    hauteurs = hauteurs * (1 + 0.03 * bruit_lent(hasard, (n, m), 9))
    largeurs = hauteurs * np.clip(0.42 + 0.09 * bruit_lent(hasard, (n, m), 15), 0.25, 0.8)
    pieds = pieds + bruit_lent(hasard, (n, m, 2), 7) * hauteurs[..., None] * 0.02
    centre = vers_image(au_sol, z + 0.11)
    centre = centre + hasard.normal(0, 0.012, (n, 2)) * np.nanmedian(hauteurs, axis=1)[:, None]

    # Ballon perdu : plus souvent en l'air, frappé fort ou devant le but. Nos analyses : 16 % des
    # images au moment d'une passe, 45 % juste après un tir
    vitesse = np.r_[0, np.linalg.norm(np.diff(au_sol, axis=0), axis=1)] * FPS
    du_bout = np.minimum(au_sol[:, 0], DIMENSIONS[0] - au_sol[:, 0])
    du_but = np.hypot(du_bout, au_sol[:, 1] - DIMENSIONS[1] / 2)
    risque = np.where((z > 3) | (vitesse > 17), 3.5, 0.7) * np.where(du_but < 20, 1.8, 1.0)
    risque = risque / 300 * hasard.uniform(0.5, 1.6)
    vu = np.ones(n, bool)
    for t in np.flatnonzero(hasard.random(n) < risque):
        vu[t : t + int(np.clip(hasard.lognormal(3.3, 0.9), 2, 300))] = False

    # Jeu arrêté : le ballon finit sa course, disparaît, puis est posé avant la reprise
    bords = np.flatnonzero(np.diff(np.r_[1, jeu.astype(int), 1]))
    for debut, fin in zip(bords[::2], bords[1::2], strict=True):
        suite = int(min(hasard.exponential(20), fin - debut)) if hasard.random() < 0.7 else 0
        dernier = max(debut - 1, 0)
        pas = (au_sol[dernier] - au_sol[max(debut - 4, 0)]) / 3
        k = np.arange(suite)
        roule = au_sol[dernier] + pas * ((1 - 0.97 ** (k + 1)) / 0.03)[:, None]
        centre[debut : debut + suite] = vers_image(roule, np.maximum(z[dernier] - 0.1 * k, 0))
        vu[debut + suite : fin] = False
        if hasard.random() < 0.65 and fin < n:
            pose = int(min(hasard.exponential(90), fin - debut - suite))
            places = au_sol[fin] + hasard.normal(0, 0.05, (pose, 2))
            centre[fin - pose : fin] = vers_image(places, np.zeros(pose))
            vu[fin - pose : fin] = True

    for t in np.flatnonzero(hasard.random(n) < 1 / 2500):  # un pied ou une tête pris pour le ballon
        ici, joueur = slice(t, t + hasard.integers(8, 60)), hasard.integers(m)
        centre[ici] = pieds[ici, joueur]
        centre[ici, 1] -= hauteurs[ici, joueur] * hasard.choice([0.0, 0.95])
        vu[ici] = np.isfinite(centre[ici, 0])
    vu &= centre[:, 1] > 2
    interpole = np.zeros(n, bool)
    for t in np.flatnonzero(hasard.random(n) < 0.02):
        k = hasard.integers(1, 5)
        if 0 < t < n - k and vu[t - 1 : t + k + 1].all():
            part = np.arange(1, k + 1)[:, None] / (k + 1)
            centre[t : t + k] = centre[t - 1] * (1 - part) + centre[t + k] * part
            interpole[t : t + k] = True
    centre[~vu] = np.nan
    confiances = 0.93 - hasard.exponential(0.05, n)
    confiances -= (hasard.random(n) < 0.12) * hasard.uniform(0, 0.8, n)
    confiances = np.where(vu & ~interpole, np.clip(confiances, 0.05, 0.94), 0.0)

    haut = np.stack([pieds[..., 0] - largeurs / 2, pieds[..., 1] - hauteurs], -1)
    boites = np.concatenate([haut, largeurs[..., None], hauteurs[..., None]], -1)
    for t in np.flatnonzero(hasard.random(n) < m / 2200):  # joueur caché un moment
        boites[t : t + hasard.integers(3, 80), hasard.integers(m)] = np.nan
    return {
        "boites": boites,
        "positions": vers_sol(np.where(np.isfinite(boites[..., :1]), pieds, np.nan)),
        "ballon_px": centre,
        "ballon_m": vers_sol(centre),
        "confiances": confiances,
        "interpole": interpole,
    }


def sorties(ballon):
    """Images où le jeu s'arrête avec le ballon sur une ligne ou derrière."""
    x, y, jeu = ballon[:, 0], ballon[:, 1], ballon[:, 3] > 0
    bord = (x < 0.3) | (x > DIMENSIONS[0] - 0.3) | (y < 0.3) | (y > DIMENSIONS[1] - 0.3)
    return np.flatnonzero(jeu[:-1] & ~jeu[1:] & bord[1:])


def preparer_mi_temps(positions, actions, gauche, hasard):
    """Entrées et réponses d'une mi-temps, comme `actions_match.preparer_match`.

    Une note inconnue vaut NaN : genre non annoté, ou moment d'une action qu'on n'a pas su dater.
    """
    ballon, n = positions["ballon"], len(positions["ballon"])
    noms = list(positions["joueurs"])
    equipes = np.array([0 if positions["joueurs"][j][0] == gauche else 1 for j in noms])
    joueurs = np.stack([positions["joueurs"][j][1] for j in noms], 1)
    rangs = {joueur: k for k, joueur in enumerate(noms)}
    ici = [((t - positions["debut"]) * FPS, nom, rangs.get(j)) for t, nom, j in actions]
    ici = caler([a for a in ici if 0 <= a[0] < n], ballon[:, :3], joueurs)
    ici = [a for a in ici if 0 <= a[0] < n]
    t = {**simuler(ballon, joueurs, hasard), "equipes": equipes}
    taille = taille_pres_du_ballon(t["boites"], t["ballon_px"])
    entrees = preparer(t, {0: 1, 1: -1}, taille, DIMENSIONS)
    connues = [{"image": image, "label": nom} for image, nom, _ in ici if nom]
    connues += [{"image": int(image), "label": "OUT"} for image in sorties(ballon)]
    notes = cibles(connues, n)
    notes[:, [list(GENRES).index(genre) for genre in NON_ANNOTES]] = np.nan
    for image, nom, _ in ici:
        if nom is None:
            autour = slice(max(image - 30, 0), image + 30)
            notes[autour] = np.where(notes[autour] > 0.01, notes[autour], np.nan)
    return {
        **dict(zip(("joueurs", "ballon", "distances"), entrees, strict=True)),
        "cibles": notes,
        "auteurs": auteurs_connus([(image, j) for image, nom, j in ici if nom], n),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("idsse", type=Path, help="dossier des fichiers XML du jeu IDSSE")
    parser.add_argument("match", help="identifiant du match, par exemple J03WMX")
    parser.add_argument("dossier", type=Path)
    parser.add_argument("--graine", type=int, default=0, help="une autre caméra, d'autres pertes")
    args = parser.parse_args()
    mi_temps = lire_positions(next(args.idsse.glob(f"DFL_04*{args.match}.xml")))
    actions, a_gauche = lire_actions(next(args.idsse.glob(f"DFL_03*{args.match}.xml")))
    args.dossier.mkdir(parents=True, exist_ok=True)
    for k, positions in mi_temps.items():
        hasard = np.random.default_rng([args.graine, k, *args.match.encode()])
        exemple = preparer_mi_temps(positions, actions, a_gauche[k], hasard)
        np.savez_compressed(args.dossier / f"{args.match}_{k}_{args.graine}.npz", **exemple)


if __name__ == "__main__":
    main()
