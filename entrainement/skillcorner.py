"""Matchs publics SkillCorner, vus comme par notre caméra, pour apprendre les actions (31/12).

20 matchs entiers de la ligue australienne 2024/2025 : positions à 10 images par seconde, tirées de
la retransmission, et chaque possession avec son joueur et sa fin (passe, tir, dégagement, arrêt du
jeu). Avec les 7 matchs de `matchs_publics.py`, ils complètent nos quelques vidéos.

    SkillCorner Open Data, https://github.com/SkillCorner/opendata, licence MIT.

Les positions passent par la même caméra simulée que celles de `matchs_publics.py`. Conduites,
défenses et centres ne sont pas annotés comme dans SoccerTrack v2 : leurs notes sont NaN.

    python entrainement/skillcorner.py opendata/ 1886347 publics/ --graine 0

Fichiers attendus dans le dossier, pour le match 1886347 : `1886347_match.json`,
`1886347_tracking_extrapolated.jsonl`, `1886347_dynamic_events.csv`, `1886347_phases_of_play.csv`.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE))

from entrainement.actions_match import auteurs_connus, cibles  # noqa: E402
from entrainement.matchs_publics import DIMENSIONS, simuler  # noqa: E402
from vision.modules.actions.actions import taille_pres_du_ballon  # noqa: E402
from vision.modules.actions.reseau import FPS, GENRES, preparer  # noqa: E402

CADENCE = FPS / 10  # nos images pour une des leurs
NON_ANNOTES = ("conduite", "defense", "centre")
DEVINE_MAX = 15  # au-delà de 1,5 s, un ballon deviné par SkillCorner est tenu pour perdu
ARRET_S = 8  # le ballon franchit la ligne au plus tard 8 s après la dernière touche


def lire_match(dossier, match):
    """Feuille de match et positions de chaque mi-temps, en mètres, origine au coin du terrain.

    Returns
    -------
    dict
        {mi-temps: {"premiere": numéro d'image, "ballon": (n, 4) x, y, z et vu,
        "joueurs": {identifiant: (n, 2)}, "equipes": {identifiant: équipe}, "gauche": équipe}}.
    """
    feuille = json.loads((dossier / f"{match}_match.json").read_text(encoding="utf-8"))
    equipes = {j["id"]: j["team_id"] for j in feuille["players"]}
    echelle = np.array(DIMENSIONS) / (feuille["pitch_length"], feuille["pitch_width"])
    centre = np.array(DIMENSIONS) / 2
    images = {1: [], 2: []}
    chemin = dossier / f"{match}_tracking_extrapolated.jsonl"
    for ligne in chemin.read_text(encoding="utf-8").splitlines():
        image = json.loads(ligne)
        if image.get("period") in images:
            images[image["period"]].append(image)
    mi_temps = {}
    for periode, liste in images.items():
        premiere = liste[0]["frame"]
        n = liste[-1]["frame"] - premiere + 1
        ballon, joueurs = np.full((n, 4), np.nan), {}
        for image in liste:
            k, b = image["frame"] - premiere, image["ball_data"]
            if b.get("x") is not None:
                place = np.array([b["x"], b["y"]]) * echelle + centre
                ballon[k] = (*place, b["z"] or 0, bool(b["is_detected"]))
            for joueur in image["player_data"]:
                if joueur["player_id"] in equipes:
                    places = joueurs.setdefault(joueur["player_id"], np.full((n, 2), np.nan))
                    places[k] = np.array([joueur["x"], joueur["y"]]) * echelle + centre
        cote = feuille["home_team_side"][periode - 1]
        a_gauche = "home_team" if cote == "left_to_right" else "away_team"
        mi_temps[periode] = {
            "premiere": premiere,
            "ballon": ballon,
            "joueurs": joueurs,
            "equipes": equipes,
            "gauche": feuille[a_gauche]["id"],
        }
    return mi_temps


def lire_possessions(dossier, match):
    """Possessions des joueurs dans l'ordre, et phases de jeu : une liste de dict par fichier."""

    def lire(nom):
        with open(dossier / f"{match}_{nom}.csv", encoding="utf-8", newline="") as fichier:
            return list(csv.DictReader(fichier))

    possessions = [e for e in lire("dynamic_events") if e["event_type"] == "player_possession"]
    possessions.sort(key=lambda e: (int(e["period"]), int(e["frame_start"])))
    return possessions, lire("phases_of_play")


def a_notre_cadence(places, trou_max):
    """Suite de 10 à 25 images par seconde ; les trous de `trou_max` images au plus sont bouchés."""
    instants = np.arange(int(len(places) * CADENCE)) / CADENCE
    resultat = np.full((len(instants), places.shape[1]), np.nan)
    connus = np.flatnonzero(np.isfinite(places[:, 0]))
    if len(connus) < 4:
        return resultat
    resultat = PchipInterpolator(connus, places[connus], extrapolate=False)(instants)
    avant = np.maximum(np.searchsorted(connus, instants, "right") - 1, 0)
    apres = np.minimum(avant + 1, len(connus) - 1)
    loin = connus[apres] - connus[avant] > trou_max + 1
    resultat[loin & (instants != connus[avant])] = np.nan
    return resultat


def sans_ballon_devine(ballon):
    """Ballon (n, 3), effacé là où SkillCorner l'a deviné longtemps."""
    resultat = ballon[:, :3].copy()
    devine = np.isfinite(ballon[:, 0]) & (ballon[:, 3] == 0)
    bords = np.flatnonzero(np.diff(np.r_[0, devine.astype(int), 0]))
    for debut, fin in zip(bords[::2], bords[1::2], strict=True):
        if fin - debut > DEVINE_MAX:
            resultat[debut + 5 : fin - 5] = np.nan
    return resultat


def nom_de_fin(possession):
    """Nom SoccerTrack v2 de ce qui finit une possession, None sans équivalent."""
    if possession["end_type"] == "pass":
        if possession["high_pass"] == "True":
            return "HIGH PASS"
        return "HEADER" if possession["is_header"] == "True" else "PASS"
    return {"clearance": "PASS", "shot": "SHOT"}.get(possession["end_type"])


def lire_actions(possessions, phases, mi_temps):
    """Actions d'une mi-temps, dans la cadence de SkillCorner.

    Parameters
    ----------
    possessions, phases : list of dict
        Sorties de `lire_possessions`, pour cette mi-temps seulement.
    mi_temps : dict
        Voir `lire_match`.

    Returns
    -------
    dict
        `actions` [(image, nom ou None, rang du joueur ou None)], `sorties` [image],
        `flous` [(début, fin, "sortie" ou "tout")] où l'annotation ne dit pas quand,
        `jeu` (n,) vrai quand le jeu est en cours.
    """
    premiere, ballon = mi_temps["premiere"], mi_temps["ballon"][:, :2]
    rangs = {joueur: k for k, joueur in enumerate(mi_temps["joueurs"])}
    n, largeur = len(ballon), DIMENSIONS[1]
    dehors = (ballon < 0).any(axis=1) | (ballon > DIMENSIONS).any(axis=1)
    jeu = np.ones(int(n * CADENCE), bool)
    actions, sorties, flous = [], [], []
    debuts = [int(p["frame_start"]) - premiere for p in phases]
    fins = [int(p["frame_end"]) - premiere for p in phases]
    for possession, suivante in zip(possessions, [*possessions[1:], None], strict=True):
        fin = int(possession["frame_end"]) - premiere
        nom = nom_de_fin(possession)
        actions.append((fin, nom, rangs.get(int(possession["player_id"])) if nom else None))
        arret = possession["game_interruption_after"]
        if not arret:
            continue
        suite = int(suivante["frame_start"]) - premiere if suivante else min(fin + 600, n - 1)
        reprise = min([d for d in debuts if fin + 10 < d < suite], default=suite)
        limite = min(fin + ARRET_S * 10, suite)
        passees = fin + np.flatnonzero(dehors[fin:limite])
        if arret.startswith(("throw_in", "goal_kick", "corner")) and len(passees):
            arrete = int(passees[0])
            sorties.append(arrete)
        else:  # faute, hors-jeu, ou ligne franchie sans qu'on la voie
            arrete = min([f for f in fins if f >= fin], default=fin + 10)
            flous.append((fin, limite, "sortie"))
        dernier = int(arrete * CADENCE)
        jeu[dernier + 1 : max(int(reprise * CADENCE), dernier + 2)] = False

    joueurs = np.stack(list(mi_temps["joueurs"].values()), 1)
    equipes = np.array([mi_temps["equipes"][j] for j in mi_temps["joueurs"]])
    for possession in possessions:
        debut, genre = int(possession["frame_start"]) - premiere, possession["start_type"]
        if genre.startswith("throw_in"):
            # La possession commence à la réception ; la touche part du dernier ballon sur la ligne
            avant = np.arange(max(debut - 45, 0), debut + 1)
            y = ballon[avant, 1]
            sur_ligne = avant[np.nan_to_num(np.minimum(y, largeur - y), nan=99.0) < 1.2]
            if not len(sur_ligne):
                flous.append((max(debut - 45, 0), debut, "tout"))
                continue
            image, equipe = int(sur_ligne[-1]), int(possession["team_id"])
            siens = equipes == equipe
            if possession["game_interruption_before"].endswith("_against"):
                siens = ~siens
            ecarts = np.linalg.norm(joueurs[image] - ballon[image], axis=1)
            ecarts = np.where(siens & np.isfinite(ecarts), ecarts, 99.0)
            lanceur = int(ecarts.argmin())
            actions.append((image, "THROW IN", lanceur if ecarts[lanceur] < 3 else None))
        elif genre.startswith(("free_kick", "goal_kick", "corner")):
            flous.append((max(debut - 45, 0), debut, "tout"))
        elif genre == "unknown":
            flous.append((max(debut - 10, 0), debut + 10, "tout"))
    return {"actions": actions, "sorties": sorties, "flous": flous, "jeu": jeu}


def noter(lues, n):
    """Réponses (n, genres) de `actions_match.cibles`, NaN là où l'annotation ne dit rien."""
    genres = list(GENRES)
    connues = [
        {"image": int(round(image * CADENCE)), "label": nom} for image, nom, _ in lues["actions"]
    ]
    connues = [a for a in connues if a["label"]]
    connues += [{"image": int(image * CADENCE), "label": "OUT"} for image in lues["sorties"]]
    notes = cibles([a for a in connues if 0 <= a["image"] < n], n)
    notes[:, [genres.index(genre) for genre in NON_ANNOTES]] = np.nan
    sortie = genres.index("sortie")
    autres = [k for k in range(len(genres)) if k != sortie]
    zones = [
        (round(image * CADENCE) - 30, round(image * CADENCE) + 30, autres)
        for image, nom, _ in lues["actions"]
        if nom is None
    ]
    zones += [
        (int(debut * CADENCE), int(fin * CADENCE), [sortie] if quoi == "sortie" else autres)
        for debut, fin, quoi in lues["flous"]
    ]
    for debut, fin, colonnes in zones:
        morceau = notes[max(debut, 0) : fin, colonnes]
        notes[max(debut, 0) : fin, colonnes] = np.where(morceau > 0.01, morceau, np.nan)
    return notes


def preparer_mi_temps(mi_temps, possessions, phases, hasard):
    """Entrées et réponses d'une mi-temps, comme `actions_match.preparer_match`."""
    lues = lire_actions(possessions, phases, mi_temps)
    n = len(lues["jeu"])
    ballon = np.c_[a_notre_cadence(sans_ballon_devine(mi_temps["ballon"]), 5), lues["jeu"]]
    joueurs = np.stack([a_notre_cadence(p, 20) for p in mi_temps["joueurs"].values()], 1)
    equipes = [mi_temps["equipes"][j] for j in mi_temps["joueurs"]]
    equipes = np.array([0 if equipe == mi_temps["gauche"] else 1 for equipe in equipes])
    t = {**simuler(ballon, joueurs, hasard), "equipes": equipes}
    taille = taille_pres_du_ballon(t["boites"], t["ballon_px"])
    entrees = preparer(t, {0: 1, 1: -1}, taille, DIMENSIONS)
    contacts = [(int(round(i * CADENCE)), j) for i, nom, j in lues["actions"] if nom]
    return {
        **dict(zip(("joueurs", "ballon", "distances"), entrees, strict=True)),
        "cibles": noter(lues, n),
        "auteurs": auteurs_connus([c for c in contacts if 0 <= c[0] < n], n),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("opendata", type=Path, help="dossier des fichiers SkillCorner")
    parser.add_argument("match", help="identifiant du match, par exemple 1886347")
    parser.add_argument("dossier", type=Path)
    parser.add_argument("--graine", type=int, default=0, help="une autre caméra, d'autres pertes")
    args = parser.parse_args()
    possessions, phases = lire_possessions(args.opendata, args.match)
    args.dossier.mkdir(parents=True, exist_ok=True)
    for k, mi_temps in lire_match(args.opendata, args.match).items():
        ici = [[e for e in liste if int(e["period"]) == k] for liste in (possessions, phases)]
        hasard = np.random.default_rng([args.graine, k, int(args.match)])
        exemple = preparer_mi_temps(mi_temps, *ici, hasard)
        np.savez_compressed(args.dossier / f"{args.match}_{k}_{args.graine}.npz", **exemple)


if __name__ == "__main__":
    main()
