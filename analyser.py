"""Analyse de match à partir d'un result.json : statistiques des joueurs, des équipes et actions.

    python analyser.py eval/resultats/<essai>.json [--rapport rapport.html] [--csv]

Ne relit pas la vidéo : quelques secondes par extrait. Écrit à côté du résultat un
`<essai>.analyse.json` (format décrit dans README.md, « Analyse de match »), avec --rapport une
page web autonome, avec --csv deux tables à ouvrir dans un tableur.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import yaml

from vision.modules.actions.actions import (
    actions,
    avec_touches,
    ballon_sur,
    cassures,
    distances_ballon,
    equipe_en_possession,
    possessions,
    sens_attaque,
    taille_pres_du_ballon,
    touches_possibles,
)
from vision.modules.actions.arrets import avec_arrets, coups_arretes
from vision.modules.actions.reseau import GENRES, charger_reseau, lire_actions
from vision.modules.ballon.jeu_en_cours import chance_de_jeu, charger_jeu, noter_jeu
from vision.modules.ballon.touches import lancers, ramasses
from vision.modules.statistiques.statistiques import (
    avec_ballon,
    carte_presence,
    forme,
    lisser,
    part_possession,
    physique,
    reseau_de_passes,
    resumer_passes,
    territoire,
    trouver_gardien,
    vitesses,
)

EQUIPES = ("home", "away")
MODELE_RAPPORT = Path(__file__).parent / "vision/modules/statistiques/rapport.html"
TYPES = {
    "passe": "pass",
    "tir": "shot",
    "but": "goal",
    "conduite": "carry",
    "recuperation": "recovery",
    "sortie": "ball_out",
}
REMISES = {
    "touche": "throw_in",
    "corner": "corner",
    "coup_franc": "free_kick",
    "six_metres": "goal_kick",
}


def tableaux(resultat):
    """Range les joueurs et le ballon du result.json en tableaux, une ligne par image.

    Returns
    -------
    dict
        `images` (n,), `ids` (m,), `equipes` (m,) 0 ou 1, `boites` (n, m, 4), `positions`
        (n, m, 2), `ballon_px` (n, 2) centre, `ballon_m` (n, 2), `confiances` (n,), `mains` (n,)
        rang du joueur qui a le ballon dans les mains, -1 sinon, `interpole` (n,) ballon déduit et
        non vu. Joueurs seulement, sans les arbitres. NaN où l'objet est absent. `regard` : notes
        de l'image, voir `lire_regard`.
    """
    images = resultat["frames"]
    numeros = np.array([image["frame_index"] for image in images])
    votes = {}
    for image in images:
        for objet in image["objects"]:
            if objet["type"] == "player" and objet["team"] in EQUIPES:
                votes.setdefault(objet["id"], [0, 0])[EQUIPES.index(objet["team"])] += 1
    ids = sorted(votes, key=lambda nom: (int(nom.split("_")[-1]), nom))
    rang = {nom: k for k, nom in enumerate(ids)}
    n, m = len(images), len(ids)
    boites = np.full((n, m, 4), np.nan)
    positions = np.full((n, m, 2), np.nan)
    ballon_px = np.full((n, 2), np.nan)
    ballon_m = np.full((n, 2), np.nan)
    confiances = np.zeros(n)
    mains = np.full(n, -1)
    interpole = np.zeros(n, dtype=bool)
    for t, image in enumerate(images):
        for objet in image["objects"]:
            x, y, largeur, hauteur = objet["video_bbox_px"]
            if objet["type"] == "ball":
                ballon_px[t] = x + largeur / 2, y + hauteur / 2
                ballon_m[t] = objet["position_m"]
                confiances[t] = objet["confidence"] or 0.0
                mains[t] = rang.get(objet.get("held_by"), -1)
                interpole[t] = objet["state"] != "detected"
            elif objet["id"] in rang and objet["type"] == "player":
                boites[t, rang[objet["id"]]] = x, y, largeur, hauteur
                positions[t, rang[objet["id"]]] = objet["position_m"]
    return {
        "images": numeros,
        "ids": ids,
        "equipes": np.array([int(np.argmax(votes[nom])) for nom in ids], dtype=int),
        "boites": boites,
        "positions": positions,
        "ballon_px": ballon_px,
        "ballon_m": ballon_m,
        "confiances": confiances,
        "mains": mains,
        "interpole": interpole,
        "regard": lire_regard(resultat.get("contact_scores"), numeros),
    }


def ecrire_regard(notes, images):
    """Sortie de `regard.regarder` au format du result.json, clé `contact_scores`."""
    return {
        "frames": images[notes["images"]].tolist(),
        "labels": list(GENRES),
        "scores": np.round(notes["genres"], 3).tolist(),
        "away": np.round(notes["equipe"], 3).tolist(),
    }


def lire_regard(notes, numeros):
    """Notes (n, GENRES) et chance (n,) de l'équipe 1, pour les images `numeros` de la vidéo.

    None si la vidéo n'a pas été regardée : ancien résultat, ou poids absents.
    """
    if not notes or notes["labels"] != list(GENRES):
        return None
    images = np.array(notes["frames"], float)
    if len(images) > 1:  # une note vaut pour l'image regardée et la suivante
        images += np.median(np.diff(images)) / 4
    colonnes = np.column_stack([notes["scores"], notes["away"]])
    lues = np.column_stack([np.interp(numeros, images, c) for c in colonnes.T])
    return lues[:, :-1], lues[:, -1]


def reseau_actions(cfg):
    """Réseau qui trouve les passes, ou None si ses poids ne sont pas sur ce poste."""
    chemin = Path(cfg["actions"]["reseau"]["modele"])
    return charger_reseau(chemin) if chemin.exists() else None


def lire_arrets(t, fps, dimensions, cfg):
    """Dit, d'après les joueurs, quand le jeu est en cours : voir `ballon/jeu_en_cours.py`.

    Returns
    -------
    tuple
        Note (n,) de chaque image, négative pendant un arrêt, et chance (n,) que le jeu soit en
        cours ou sur le point de reprendre. (None, None) sans les poids ou sans deux équipes.
    """
    reglages = cfg.get("jeu_en_cours")
    if not reglages or not Path(reglages["modele"]).exists() or len(set(t["equipes"])) < 2:
        return None, None
    sens = sens_attaque(t["positions"], t["equipes"], dimensions[0])
    cotes = np.array([0 if sens[int(equipe)] > 0 else 1 for equipe in t["equipes"]])
    modele = charger_jeu(reglages["modele"])
    notes = noter_jeu(modele, t["positions"], cotes, fps, dimensions)
    marges = (reglages["prudence"], reglages["avant_s"], reglages["apres_s"])
    return notes, chance_de_jeu(notes, fps, *marges)


def trouver_actions(t, fps, dimensions, reglages, reseau=None, en_jeu=None):
    """Possessions et actions de l'extrait, voir `vision/modules/actions`.

    `reseau` (`charger_reseau`) trouve les passes. Sans lui, elles se déduisent des possessions.
    `possessions` dit quel joueur a le ballon et combien de temps ; `contacts`, qui le touche. Les
    contacts sont plus sûrs : ils donnent la possession des équipes. `en_jeu` : voir `lire_arrets`.
    """
    vu = ballon_sur(t["confiances"], reglages["confiance_part"])
    taille = taille_pres_du_ballon(t["boites"], t["ballon_px"])
    # Vitesse en tailles par image : ramenée à 25 images par seconde, comme les réglages
    cassure = cassures(t["ballon_px"], taille, max(3, round(0.2 * fps))) * fps / 25
    distances = distances_ballon(t["boites"], t["ballon_px"])
    touches = lancers(t["mains"], t["positions"], dimensions[1], fps)
    vu &= ~ramasses(t["mains"], t["positions"], dimensions[1], touches)
    liste = possessions(distances, cassure, vu, t["equipes"], t["positions"], fps, reglages)
    touches = touches_possibles(touches, liste, fps, reglages["remises"]["delai_touche_s"])
    sens = sens_attaque(t["positions"], t["equipes"], dimensions[0])
    liste = avec_touches(liste, touches)
    contacts, lances, tirs, refuses, note_sortie = liste, None, (), (), None
    if reseau is not None:
        contacts, lances, tirs, refuses, note_sortie = lire_actions(
            reseau, t, sens, taille, dimensions, fps, reglages["reseau"], en_jeu
        )
        contacts = avec_touches(contacts, touches)
    arretes = coups_arretes(
        contacts,
        t["ballon_m"],
        t["positions"],
        t["equipes"],
        sens,
        dimensions,
        fps,
        reglages["remises"],
    )
    arretes = [a for a in arretes if not any(abs(fin - a[1]) <= fps for _, fin, _ in touches)]
    liste, contacts = (avec_arrets(suite, arretes, fps) for suite in (liste, contacts))
    if lances is not None:
        lances = lances | set(touches) | {(fin, fin, joueur) for _, fin, joueur, _ in arretes}
    trouvees = actions(
        contacts,
        t["equipes"],
        t["positions"],
        t["ballon_m"],
        vu,
        sens,
        dimensions,
        fps,
        reglages,
        touches,
        lances,
        tirs,
        refuses,
        arretes,
        note_sortie,
    )
    return {
        "vu": vu,
        "possessions": liste,
        "contacts": contacts,
        "sens": sens,
        "actions": trouvees,
    }


def point(position):
    """Position [x, y] arrondie, ou None si elle est inconnue."""
    if position is None or not np.isfinite(position).all():
        return None
    return [round(float(v), 2) for v in position]


def decrire_action(action, t, fps):
    """Action au format de sortie."""
    image = int(t["images"][action["image"]])
    sortie = {
        "type": TYPES[action["type"]],
        "frame_index": image,
        "timestamp_s": round(image / fps, 2),
        "end_frame_index": int(t["images"][action["image_fin"]]),
        "team": EQUIPES[action["equipe"]] if "equipe" in action else None,
        "player": None if action.get("joueur") is None else t["ids"][action["joueur"]],
        "position_m": point(action["depart"]),
        "end_position_m": point(action.get("arrivee")),
    }
    if action["type"] == "passe":
        receveur = action["receveur"]
        sortie["receiver"] = None if receveur is None else t["ids"][receveur]
        sortie["completed"] = action["reussie"]
        sortie["set_piece"] = REMISES.get(action["remise"])
        sortie["cross"] = action["centre"]
        sortie["progressive"] = action["progressive"]
        sortie["opponents_bypassed"] = action["elimines"]
        pression = action["pression_m"]
        sortie["nearest_opponent_m"] = None if pression is None else round(pression, 1)
    if action["type"] == "tir":
        sortie["inferred"] = action.get("deduit", False)
    if "longueur_m" in action and np.isfinite(action["longueur_m"]):
        sortie["length_m"] = round(action["longueur_m"], 1)
    return sortie


def morceaux_possession(au_ballon, images):
    """Suites d'images où la même équipe a le ballon, au format de sortie."""
    bords = np.flatnonzero(np.diff(au_ballon)) + 1
    resultat = []
    for groupe in np.split(np.arange(len(au_ballon)), bords):
        if len(groupe) and au_ballon[groupe[0]] >= 0:
            resultat.append(
                {
                    "team": EQUIPES[au_ballon[groupe[0]]],
                    "start_frame": int(images[groupe[0]]),
                    "end_frame": int(images[groupe[-1]]),
                }
            )
    return resultat


def analyser(resultat, cfg):
    """Analyse complète d'un result.json.

    Parameters
    ----------
    resultat : dict
        Contenu du result.json.
    cfg : dict
        Config du sport, sections `actions` et `statistiques`.

    Returns
    -------
    dict
        `metadata`, `teams`, `players`, `events`, `possession`, `on_ball`.
    """
    meta = resultat["metadata"]
    fps = meta["fps"]
    dimensions = (meta["pitch_dimensions_m"]["length"], meta["pitch_dimensions_m"]["width"])
    reglages = cfg["statistiques"]
    t = tableaux(resultat)
    notes_jeu, en_jeu = lire_arrets(t, fps, dimensions, cfg)
    jeu = trouver_actions(t, fps, dimensions, cfg["actions"], reseau_actions(cfg), en_jeu)
    lissees = lisser(t["positions"], fps, reglages["lissage_s"])
    toutes_vitesses = vitesses(lissees, fps)
    au_ballon = equipe_en_possession(jeu["contacts"], t["equipes"], len(t["images"]), fps)
    parts = part_possession(au_ballon)

    maillots = resultat.get("shirt_numbers", {})
    presence = np.isfinite(t["positions"][..., 0]).sum(axis=0) / fps
    joueurs = []
    for j, nom in enumerate(t["ids"]):
        bilan = physique(lissees[:, j], toutes_vitesses[:, j], fps, reglages)
        if bilan is None or presence[j] < reglages["presence_min_s"]:
            continue
        ballon = avec_ballon(j, jeu["possessions"], jeu["actions"], t["equipes"], fps)
        carte = carte_presence(lissees[:, j], dimensions, fps)
        joueurs.append(
            {
                "id": nom,
                "team": EQUIPES[t["equipes"][j]],
                "shirt_number": maillots.get(nom, {}).get("number"),
                **bilan,
                **ballon,
                "heatmap_s": carte,
            }
        )

    equipes = {}
    for equipe, nom in enumerate(EQUIPES):
        colonnes = np.flatnonzero(t["equipes"] == equipe)
        if len(colonnes) == 0:
            continue
        sens = jeu["sens"][equipe]
        gardien = trouver_gardien(t["positions"], colonnes, sens, dimensions[0])
        champ = [j for j in colonnes.tolist() if j != gardien]
        siennes = [a for a in jeu["actions"] if a.get("equipe") == equipe]
        passes = [a for a in siennes if a["type"] == "passe"]
        reseau = reseau_de_passes(jeu["actions"], set(colonnes.tolist()))
        equipes[nom] = {
            "attacks_towards": "right" if sens > 0 else "left",
            "possession": parts[equipe],
            **resumer_passes(passes),
            "set_pieces": {
                nom_anglais: sum(a["remise"] == genre for a in passes)
                for genre, nom_anglais in REMISES.items()
            },
            "goals": sum(a["type"] == "but" for a in siennes),
            "shots": sum(a["type"] == "tir" for a in siennes),
            "shots_inferred": sum(a.get("deduit", False) for a in siennes),
            "balls_recovered": sum(a["type"] == "recuperation" for a in siennes),
            "distance_m": round(sum(f["distance_m"] for f in joueurs if f["team"] == nom), 1),
            "sprints": sum(f["sprints"] for f in joueurs if f["team"] == nom),
            "ball_territory": territoire(t["ballon_m"], jeu["vu"], sens, dimensions[0]),
            "shape_with_ball": forme(lissees, champ, sens, dimensions[0], au_ballon == equipe),
            "shape_without_ball": forme(
                lissees, champ, sens, dimensions[0], au_ballon == 1 - equipe
            ),
            "goalkeeper": None if gardien is None else t["ids"][gardien],
            "pass_network": [
                {"from": t["ids"][a], "to": t["ids"][b], "count": nombre} for a, b, nombre in reseau
            ],
        }
    return {
        "metadata": {
            **meta,
            "duration_s": round(len(t["images"]) / fps, 1),
            "playing_time_s": None
            if notes_jeu is None
            else round(float((notes_jeu > 0).sum()) / fps, 1),
            "ball_seen": round(float(jeu["vu"].mean()), 3),
            "possession_known": round(float((au_ballon >= 0).mean()), 3),
        },
        "teams": equipes,
        "players": joueurs,
        "events": [decrire_action(a, t, fps) for a in jeu["actions"]],
        "possession": morceaux_possession(au_ballon, t["images"]),
        "on_ball": [
            {
                "player": t["ids"][j],
                "start_frame": int(t["images"][debut]),
                "end_frame": int(t["images"][fin]),
            }
            for debut, fin, j in jeu["possessions"]
        ],
    }


def ecrire_rapport(analyse, chemin):
    """Écrit la page web du rapport : le modèle, avec l'analyse à l'intérieur."""
    donnees = json.dumps(analyse, ensure_ascii=False).replace("</", "<\\/")
    page = MODELE_RAPPORT.read_text(encoding="utf-8").replace('"__ANALYSE__"', donnees)
    Path(chemin).write_text(page, encoding="utf-8")


def ecrire_csv(lignes, chemin):
    """Écrit une table pour tableur : séparateur « ; » et virgule décimale, comme Excel en français.

    Les colonnes qui ne tiennent pas dans une case (carte de présence) sont laissées de côté, les
    positions prennent deux colonnes.
    """
    plates = []
    for ligne in lignes:
        plate = {}
        for cle, valeur in ligne.items():
            if cle.endswith("position_m"):
                plate[cle + "_x"], plate[cle + "_y"] = valeur or (None, None)
            elif not isinstance(valeur, list):
                plate[cle] = valeur
        plates.append(plate)
    colonnes = list(dict.fromkeys(cle for plate in plates for cle in plate))
    with open(chemin, "w", encoding="utf-8-sig", newline="") as f:
        table = csv.DictWriter(f, colonnes, delimiter=";")
        table.writeheader()
        for plate in plates:
            table.writerow(
                {
                    cle: str(v).replace(".", ",") if isinstance(v, float) else v
                    for cle, v in plate.items()
                }
            )


def main():
    """Lit le résultat, écrit l'analyse et affiche un résumé."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("resultat", help="result.json écrit par run.py")
    parser.add_argument("--sortie", help="par défaut : <resultat>.analyse.json")
    parser.add_argument("--rapport", help="page web à écrire")
    parser.add_argument("--csv", action="store_true", help="tables joueurs et actions pour tableur")
    parser.add_argument("--config", default="configs/football.yaml")
    args = parser.parse_args()
    with open(args.resultat, encoding="utf-8") as f:
        resultat = json.load(f)
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    analyse = analyser(resultat, cfg)
    sortie = args.sortie or Path(args.resultat).with_suffix(".analyse.json")
    with open(sortie, "w", encoding="utf-8") as f:
        json.dump(analyse, f, ensure_ascii=False)
    for nom, equipe in analyse["teams"].items():
        print(
            f"{nom} : possession {equipe['possession']}, passes {equipe['passes_completed']}"
            f"/{equipe['passes']}, tirs {equipe['shots']}, distance {equipe['distance_m']:.0f} m"
        )
    print(f"-> {sortie}")
    if args.csv:
        for cle, nom in (("players", "joueurs"), ("events", "actions")):
            table = Path(sortie).with_suffix(f".{nom}.csv")
            ecrire_csv(analyse[cle], table)
            print(f"-> {table}")
    if args.rapport:
        ecrire_rapport(analyse, args.rapport)
        print(f"-> {args.rapport}")


if __name__ == "__main__":
    main()
