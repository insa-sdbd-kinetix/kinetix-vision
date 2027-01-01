"""Mesure les statistiques et les actions contre la vérité de SoccerTrack v2.

    python eval/evaluer_actions.py eval/resultats/<essai c1>.json [<essai c2>.json ...]

- Actions (`bas/`) : une passe trouvée est juste si une passe annotée (ou un centre, un tir, une
  touche, un coup franc, une tête) tombe à moins de 1 s, une seule fois chacune. Puis, parmi les
  justes : bonne équipe, bon joueur, bon résultat (réussie ou non).
- Possession : équipe qui a le ballon, image par image, entre deux actions de la même équipe.
- Sorties : le ballon franchit une ligne. Les fautes, notées OUT elles aussi, sont à part.
- Récupérations : première action d'une équipe après l'autre, à 2 s près.
- Forme du bloc (`gsr/`) : écart moyen de largeur, de profondeur et de hauteur de la défense.
- Ballon inventé : images d'arrêt de jeu où un ballon est montré sur le terrain, loin de l'endroit
  de la sortie et de celui de la reprise. C'est un maximum : un joueur peut rapporter le ballon.
- Physique (`gsr/`) : distance et vitesse de chaque joueur, sur les images où il est suivi.

Sans fichier GSR pour le match, le joueur et la physique ne sont pas mesurés.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analyser import lire_arrets, reseau_actions, tableaux, trouver_actions  # noqa: E402
from eval.chargeurs import charger_ballon, charger_evenements  # noqa: E402
from vision.modules.actions.actions import PERSONNE, equipe_en_possession  # noqa: E402
from vision.modules.statistiques.statistiques import (  # noqa: E402
    forme,
    lisser,
    trouver_gardien,
    vitesses,
)

LANCERS = ("PASS", "HIGH PASS", "CROSS", "SHOT", "FREE KICK", "THROW IN", "HEADER", "GOAL")
COTES = {"left": 0, "right": 1}


def apparier(trouves, vrais, tolerance):
    """Paires (i, j) d'instants à `tolerance` images près, les plus proches d'abord."""
    candidats = []
    for i, a in enumerate(trouves):
        for j, b in enumerate(vrais):
            if abs(a - b) <= tolerance:
                candidats.append((abs(a - b), i, j))
    pris_i, pris_j, paires = set(), set(), []
    for _, i, j in sorted(candidats):
        if i not in pris_i and j not in pris_j:
            pris_i.add(i)
            pris_j.add(j)
            paires.append((i, j))
    return paires


def positions_gsr(chemin, images, centre):
    """Positions (n, k, 2) des joueurs GSR, origine au coin, équipe (k,) et leurs numéros."""
    gsr = np.load(chemin, mmap_mode="r")
    gsr = np.array(gsr[(gsr[:, 0] >= images[0]) & (gsr[:, 0] <= images[-1])][:, [0, 1, 3, 9, 10]])
    numeros = np.unique(gsr[:, 1]).astype(int)
    colonnes = np.searchsorted(numeros, gsr[:, 1].astype(int))
    lignes = np.searchsorted(images, gsr[:, 0].astype(int))
    positions = np.full((len(images), len(numeros), 2), np.nan)
    positions[lignes, colonnes] = gsr[:, 3:] + centre
    equipes = np.zeros(len(numeros), dtype=int)
    equipes[colonnes] = gsr[:, 2].astype(int)
    return positions, equipes, numeros


def joueurs_des_actions(evenements, chemin_ballon, chemin_gsr, centre):
    """Numéro GSR de chaque joueur annoté : le plus souvent le plus proche du ballon.

    Les actions et le GSR ne donnent pas le même numéro aux joueurs. Mi-temps entière.
    """
    ballon = charger_ballon(chemin_ballon)
    rang = {int(image): k for k, image in enumerate(ballon["image"])}
    gsr = np.load(chemin_gsr, mmap_mode="r")
    gsr = np.array(gsr[:, [0, 1, 9, 10]])
    gsr = gsr[np.argsort(gsr[:, 0], kind="stable")]
    votes = {}
    for evenement in evenements:
        k = rang.get(evenement["image"])
        if k is None or "player_id" not in evenement or ballon["status"][k] == -1:
            continue
        place = np.array([ballon["x_m"][k], ballon["y_m"][k]])
        debut, fin = np.searchsorted(gsr[:, 0], [evenement["image"], evenement["image"] + 1])
        if fin == debut or not np.isfinite(place).all():
            continue
        proche = np.linalg.norm(gsr[debut:fin, 2:] - place, axis=1).argmin()
        cle = (evenement["player_id"], int(gsr[debut + proche, 1]))
        votes[cle] = votes.get(cle, 0) + 1
    joueurs = sorted({joueur for joueur, _ in votes})
    numeros = sorted({numero for _, numero in votes})
    comptes = np.array([[votes.get((a, b), 0) for b in numeros] for a in joueurs])
    lignes, colonnes = linear_sum_assignment(-comptes)
    return {joueurs[i]: numeros[j] for i, j in zip(lignes, colonnes, strict=True)}


def relier(positions, vraies, seuil_m=4.0):
    """Colonne GSR (n, m) de chacun de nos joueurs, image par image, -1 si aucun à `seuil_m`."""
    liens = np.full(positions.shape[:2], -1)
    for t in range(len(positions)):
        nous = np.flatnonzero(np.isfinite(positions[t, :, 0]))
        eux = np.flatnonzero(np.isfinite(vraies[t, :, 0]))
        ecarts = np.linalg.norm(positions[t, nous][:, None] - vraies[t, eux][None], axis=2)
        i, j = linear_sum_assignment(np.minimum(ecarts, 1.5 * seuil_m))
        bons = ecarts[i, j] < seuil_m
        liens[t, nous[i[bons]]] = eux[j[bons]]
    return liens


def mesurer_physique(positions, vraies, liens, fps, reglages):
    """Écart de distance (%) et de vitesse de pointe (m/s), médiane et maximum sur les joueurs."""
    v_nous = vitesses(lisser(positions, fps, reglages["lissage_s"]), fps)
    v_vraies = vitesses(lisser(vraies, fps, reglages["lissage_s"]), fps)
    ecarts_distance, ecarts_pointe = [], []
    for joueur in range(vraies.shape[1]):
        images, colonnes = np.nonzero(liens == joueur)
        a, b = v_nous[images, colonnes], v_vraies[images, joueur]
        connues = np.isfinite(a) & np.isfinite(b)
        if connues.sum() < 0.3 * len(positions):
            continue
        a, b = a[connues], b[connues]
        ecarts_distance.append(abs(a.sum() / b.sum() - 1) * 100)
        ecarts_pointe.append(abs(np.percentile(a, 99.5) - np.percentile(b, 99.5)))
    return {
        "joueurs_mesures": len(ecarts_distance),
        "distance_ecart_med_pct": round(float(np.median(ecarts_distance)), 1),
        "distance_ecart_max_pct": round(float(np.max(ecarts_distance)), 1),
        "vitesse_pointe_ecart_med_ms": round(float(np.median(ecarts_pointe)), 2),
        # Tous nos joueurs, reliés ou non : une identité qui saute donne une vitesse impossible
        "vitesse_max_ms": round(float(np.nanmax(v_nous)), 1),
        "vitesse_max_vraie_ms": round(float(np.nanmax(v_vraies)), 1),
        "distance_totale_part": round(float(np.nansum(v_nous) / np.nansum(v_vraies)), 3),
    }


def mesurer_formes(t, notre, sens, vraies, equipes_vraies, vraie, fps, longueur):
    """Écart moyen (m) de largeur, profondeur et hauteur de défense, avec et sans ballon."""
    cles = ("average_width_m", "average_depth_m", "defensive_line_m")
    ecarts = {cle: [] for cle in cles}
    for equipe in (0, 1):
        s = sens[equipe]
        cote = 0 if s > 0 else 1
        for possession in (0, 1):  # sans, avec le ballon
            formes = []
            for positions, equipes, numero, au_ballon in (
                (t["positions"], t["equipes"], equipe, notre),
                (vraies, equipes_vraies, cote, vraie),
            ):
                colonnes = np.flatnonzero(equipes == numero)
                gardien = trouver_gardien(positions, colonnes, s, longueur)
                champ = [j for j in colonnes.tolist() if j != gardien]
                qui = cote if possession else 1 - cote
                formes.append(forme(lisser(positions, fps), champ, s, longueur, au_ballon == qui))
            if None not in formes:
                for cle in cles:
                    ecarts[cle].append(abs(formes[0][cle] - formes[1][cle]))
    noms = ("largeur_bloc_ecart_m", "profondeur_bloc_ecart_m", "defense_ecart_m")
    return {nom: round(float(np.mean(ecarts[cle])), 1) for nom, cle in zip(noms, cles, strict=True)}


def recuperations_vraies(evenements):
    """Images où une équipe joue le ballon juste après l'autre, sans sortie entre les deux."""
    return [
        apres["image"]
        for avant, apres in zip(evenements, evenements[1:], strict=False)
        if "OUT" not in (avant["label"], apres["label"]) and avant["team"] != apres["team"]
    ]


def sorties_vraies(evenements):
    """Événements OUT où le ballon franchit une ligne.

    SoccerTrack v2 note aussi OUT quand l'arbitre arrête le jeu : si un coup franc suit, le ballon
    est à 16 m des lignes (médiane de 104 cas). C'est une faute, pas une sortie.
    """
    suivants = [*evenements[1:], {"label": None}]
    return [
        e
        for e, suivant in zip(evenements, suivants, strict=True)
        if e["label"] == "OUT" and suivant["label"] != "FREE KICK"
    ]


def possession_vraie(evenements, n, fps):
    """Équipe annotée (n,) : connue entre deux actions proches de la même équipe, sans sortie."""
    resultat = np.full(n, PERSONNE)
    precedent = None
    for evenement in evenements:
        if evenement["label"] == "OUT":
            precedent = None
            continue
        image, equipe = evenement["image"], COTES[evenement["team"]]
        if precedent and precedent[1] == equipe and image - precedent[0] < 10 * fps:
            resultat[precedent[0] : min(image, n)] = equipe
        precedent = (image, equipe)
    return resultat


def ballon_invente(positions, evenements, vraies, fps, dimensions, loin_m=10.0):
    """Ballon montré pendant les arrêts de jeu, loin de la sortie et de la reprise.

    Parameters
    ----------
    positions : dict
        {image: (x, y)} du ballon montré, en mètres, origine au coin.
    evenements : list of dict
        Événements annotés (`image`, `label`), dans l'ordre, images du clip.
    vraies : dict
        {image: (x, y)} du ballon annoté, en mètres, origine au coin.
    fps : float
        Images par seconde.
    dimensions : tuple of float
        Longueur et largeur du terrain, en mètres.
    loin_m : float, optional
        Distance au-delà de laquelle le ballon montré n'est pas celui du match.

    Returns
    -------
    tuple of int
        Images d'arrêt (à plus de 1 s de la sortie et de la reprise), et images où le ballon
        montré est inventé.
    """
    arret = inventees = 0
    for sortie, reprise in zip(evenements, evenements[1:], strict=False):
        debut, fin = sortie["image"], reprise["image"]
        lieux = [vraies[i] for i in (debut, fin) if i in vraies]
        if sortie["label"] not in ("OUT", "GOAL") or fin - debut <= 4 * fps or not lieux:
            continue
        for image in range(debut + round(fps), fin - round(fps)):
            arret += 1
            if image not in positions:
                continue
            place = np.asarray(positions[image])
            dedans = (place >= 0).all() and (place <= dimensions).all()
            inventees += bool(dedans and np.linalg.norm(place - lieux, axis=1).min() > loin_m)
    return arret, inventees


def evaluer(resultat, verite, cfg, tolerance_s=1.0):
    """Toutes les mesures d'un résultat.

    Parameters
    ----------
    resultat : dict
        Contenu du result.json, sur le clip entier.
    verite : dict
        Chemins `evenements`, `ballon` et, si possible, `gsr_compact` (voir `eval/videos.yaml`).
        `mi_temps` (1 par défaut) et `debut_clip` : mi-temps et image où commence le clip.
    cfg : dict
        Config du sport.

    Returns
    -------
    dict
    """
    meta = resultat["metadata"]
    fps = meta["fps"]
    dimensions = (meta["pitch_dimensions_m"]["length"], meta["pitch_dimensions_m"]["width"])
    centre = np.array(dimensions) / 2
    t = tableaux(resultat)
    n = len(t["images"])
    _, en_jeu = lire_arrets(t, fps, dimensions, cfg)
    jeu = trouver_actions(t, fps, dimensions, cfg["actions"], reseau_actions(cfg), en_jeu)
    evenements = charger_evenements(verite["evenements"], verite.get("mi_temps", 1))
    debut = verite.get("debut_clip", 0)
    dans_extrait = [
        {**e, "image": e["image"] - debut} for e in evenements if 0 <= e["image"] - debut < n
    ]
    lancers = [e for e in dans_extrait if e["label"] in LANCERS]
    passes = [a for a in jeu["actions"] if a["type"] in ("passe", "tir")]
    paires = apparier(
        [a["image"] for a in passes], [e["image"] for e in lancers], tolerance_s * fps
    )

    # Nos équipes 0 et 1 contre gauche et droite : le sens d'attaque le dit
    cote = {equipe: 0 if sens > 0 else 1 for equipe, sens in jeu["sens"].items()}
    precision = len(paires) / max(len(passes), 1)
    rappel = len(paires) / max(len(lancers), 1)
    mesures = {
        "passes_vraies": len(lancers),
        "passes_trouvees": len(passes),
        "passes_precision": round(precision, 3),
        "passes_rappel": round(rappel, 3),
        "passes_f1": round(2 * precision * rappel / max(precision + rappel, 1e-9), 3),
    }
    bonnes_equipes = [cote[passes[i]["equipe"]] == COTES[lancers[j]["team"]] for i, j in paires]
    mesures["passes_bonne_equipe"] = round(float(np.mean(bonnes_equipes)), 3)

    # Réussite : l'action suivante est-elle à la même équipe ?
    suivantes = {}
    for avant, apres in zip(dans_extrait, dans_extrait[1:], strict=False):
        suivantes[avant["image"]] = apres["label"] != "OUT" and apres["team"] == avant["team"]
    reussites = [
        passes[i]["reussie"] == suivantes[lancers[j]["image"]]
        for i, j in paires
        if passes[i]["type"] == "passe" and lancers[j]["image"] in suivantes
    ]
    mesures["passes_bon_resultat"] = round(float(np.mean(reussites)), 3)

    vraie = possession_vraie(dans_extrait, n, fps)
    notre = equipe_en_possession(jeu["contacts"], t["equipes"], n, fps)
    notre = np.array([cote[e] if e >= 0 else PERSONNE for e in notre])
    deux = (vraie >= 0) & (notre >= 0)
    mesures["possession_juste"] = round(float((vraie[deux] == notre[deux]).mean()), 3)
    mesures["possession_connue"] = round(float(deux.sum() / max((vraie >= 0).sum(), 1)), 3)
    mesures["possession_gauche_vraie"] = round(float((vraie[deux] == 0).mean()), 3)
    mesures["possession_gauche"] = round(float((notre[deux] == 0).mean()), 3)

    ballon = charger_ballon(verite["ballon"])
    vus = ballon["status"] != -1
    places = np.column_stack([ballon["x_m"], ballon["y_m"]]) + centre
    # Clip coupé en plein arrêt : seules ses images comptent
    decales = [{**e, "image": int(np.clip(e["image"] - debut, 0, n))} for e in evenements]
    arret, inventees = ballon_invente(
        {
            f["frame_index"]: o["position_m"]
            for f in resultat["frames"]
            for o in f["objects"]
            if o["type"] == "ball"
        },
        decales,
        dict(zip((ballon["image"][vus] - debut).tolist(), places[vus], strict=True)),
        fps,
        dimensions,
    )
    mesures["ballon_invente"] = round(inventees / max(arret, 1), 3)
    mesures["ballon_invente_images"] = f"{inventees} sur {arret} images d'arrêt"

    siennes = [a["image"] for a in jeu["actions"] if a["type"] == "recuperation"]
    vraies_recup = recuperations_vraies(dans_extrait)
    justes = len(apparier(siennes, vraies_recup, 2 * tolerance_s * fps))
    mesures["recuperations_precision"] = round(justes / max(len(siennes), 1), 3)
    mesures["recuperations_rappel"] = round(justes / max(len(vraies_recup), 1), 3)

    comptes = [("tir", ("SHOT", "GOAL")), ("but", ("GOAL",))]
    comptes += [("sortie", ()), ("touche", ("THROW IN",)), ("coup_franc", ("FREE KICK",))]
    noms = {"coup_franc": "coups_francs"}
    for type_, etiquettes in comptes:
        siens = [a for a in jeu["actions"] if type_ in (a["type"], a.get("remise"))]
        vrais = [e for e in dans_extrait if e["label"] in etiquettes]
        if type_ == "sortie":
            vrais = sorties_vraies(dans_extrait)
        justes = 0
        for camp in (
            (None,) if type_ == "sortie" else (0, 1)
        ):  # un tir donné à l'autre équipe est faux
            ici = [a["image"] for a in siens if camp is None or cote[a["equipe"]] == camp]
            la = [e["image"] for e in vrais if camp is None or COTES[e["team"]] == camp]
            justes += len(apparier(ici, la, 2 * tolerance_s * fps))
        mesures[noms.get(type_, f"{type_}s")] = (
            f"{justes} justes, {len(siens)} trouvés, {len(vrais)} vrais"
        )

    if verite.get("gsr_compact") and Path(verite["gsr_compact"]).exists():
        images = t["images"]
        vraies, equipes_vraies, numeros = positions_gsr(verite["gsr_compact"], images, centre)
        liens = relier(t["positions"], vraies)
        numero_de = joueurs_des_actions(evenements, verite["ballon"], verite["gsr_compact"], centre)
        bons = []
        for i, j in paires:
            numero = numero_de.get(lancers[j].get("player_id"))
            if numero is None or numero not in numeros or passes[i]["joueur"] is None:
                continue
            autour = slice(max(0, passes[i]["image"] - 12), passes[i]["image"] + 13)
            vus = liens[autour, passes[i]["joueur"]]
            vus = vus[vus >= 0]
            bons.append(len(vus) > 0 and numeros[np.bincount(vus).argmax()] == numero)
        mesures["passes_bon_joueur"] = round(float(np.mean(bons)), 3)
        mesures |= mesurer_formes(
            t, notre, jeu["sens"], vraies, equipes_vraies, vraie, fps, dimensions[0]
        )
        mesures |= mesurer_physique(t["positions"], vraies, liens, fps, cfg["statistiques"])
    return mesures


def main():
    """Mesure chaque résultat et affiche les tableaux."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("resultats", nargs="+")
    parser.add_argument("--config", default="configs/football.yaml")
    parser.add_argument("--videos", default="eval/videos.yaml")
    parser.add_argument("--sortie", help="json où écrire les mesures")
    args = parser.parse_args()
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    with open(args.videos, encoding="utf-8") as f:
        videos = yaml.safe_load(f)
    toutes = {}
    for chemin in args.resultats:
        with open(chemin, encoding="utf-8") as f:
            resultat = json.load(f)
        nom = resultat["metadata"]["video_id"]
        match = videos["videos"][nom]["match"] if nom in videos["videos"] else nom.lstrip("m")
        toutes[nom] = evaluer(resultat, videos["matchs"][match], cfg)
        print(f"## {nom}")
        for cle, valeur in toutes[nom].items():
            print(f"{cle:30s} {valeur}")
    if args.sortie:
        with open(args.sortie, "w", encoding="utf-8") as f:
            json.dump(toutes, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
