"""Benchmark : fait tourner le modèle sur les vidéos d'un dossier et range les mesures en tableau.

    python eval/benchmark.py <dossier de vidéos> [--sortie donnees/benchmark] [--refaire]

Pour chaque vidéo (.mp4, .avi, .mov, .mkv, .h264) :

1. `run.py` puis `analyser.py`, dans `<sortie>/<nom de la vidéo>/` ; un résultat déjà là est
   repris tel quel (`--refaire` pour tout recalculer) ;
2. la vidéo est-elle jamais vue ? Réservée à la mesure (`reserves` de `eval/videos.yaml`), match
   d'entraînement du split officiel, ou inconnue du dépôt ;
3. comparaison à la vérité trouvée, s'il y en a une :
   - `<nom>.txt` posé à côté de la vidéo : boîtes MOT, joueurs et ballon (piste 22) façon TeamTrack,
     ou joueurs seuls façon SoccerTrack v2 (pas de piste 0) ;
   - `<nom>.ballon.txt` à côté de la vidéo : « image x y » du ballon en pixels (Alfheim) ;
   - vidéo d'un match de `eval/videos.yaml` (nom qui commence par l'identifiant, clip MOT entier
     depuis l'image 0) : boîtes MOT, vérité ballon au pixel (`eval/verite_ballon/`) et actions
     annotées, pour les fichiers présents sous `donnees/`.

Sans vérité, la ligne n'a que les indicateurs (joueurs par image, ballon montré, passes...) :
on juge alors à l'œil avec `tester.py`.

Écrit `benchmark.md` (deux tableaux lisibles), `benchmark.csv` (une ligne par vidéo, pour un
tableur) et `benchmark.json` (toutes les mesures) dans le dossier de sortie.
"""

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE))
from eval.chargeurs import lire_json  # noqa: E402

EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv", ".h264")
# Split officiel du SoccerTrack Challenge 2025 (entrainement/jeu_joueurs.py)
MATCHS_ENTRAINEMENT = ("117092", "118575", "118576", "118577", "118578", "128058")
PREFIXES_TEAMTRACK = ("F_20200220_1_", "F_20220220_1_")
# Ce que le modèle a vu de chaque source (entrainement/README.md et eval/journal.md, lu le 29/12),
# du début de nom le plus précis au plus large
STATUTS = [
    ("128057_2", "oui : 2e mi-temps jamais apprise (1re vue par le ballon)"),
    ("132831_2", "oui : 2e mi-temps jamais apprise (1re vue par le ballon)"),
    ("128057", "en partie : clip jamais appris, reste du match vu (ballon)"),
    ("132831", "en partie : clip jamais appris, reste du match vu (ballon)"),
    ("117093", "en partie : validation (réglages)"),
    ("132877", "en partie : validation (réglages)"),
    ("alfheim_", "oui : caméra et match jamais vus"),
    ("issia_", "oui : caméra et match jamais vus"),
]

# (clé, titre) des colonnes, dans l'ordre du tableau
INDICATEURS = [
    ("video", "Vidéo"),
    ("duree_s", "Durée (s)"),
    ("jamais_vue", "Jamais vue"),
    ("verite", "Vérité"),
    ("temps_s", "Calcul (s)"),
    ("energie_wh", "Énergie (Wh)"),
    ("joueurs_par_image", "Joueurs / image"),
    ("identites", "Identités"),
    ("ballon_montre", "Ballon montré"),
    ("passes", "Passes"),
    ("possession_bleus", "Possession bleus"),
    ("tirs", "Tirs"),
    ("buts", "Buts"),
]
MESURES = [
    ("video", "Vidéo"),
    ("joueurs_rappel", "Joueurs rappel"),
    ("joueurs_precision", "Joueurs précision"),
    ("idf1", "IDF1"),
    ("id_switch_par_min", "Chgts d'ID / min"),
    ("equipes_accord", "Accord équipes"),
    ("sol_rappel", "Joueurs à < 2 m"),
    ("sol_precision", "Précision à 2 m"),
    ("sol_erreur_med_m", "Erreur sol (m)"),
    ("sol_recalage", "Recalage sol"),
    ("ballon_images", "Images ballon"),
    ("ballon_juste", "Ballon juste"),
    ("ballon_faux", "Ballon faux"),
    ("ballon_absent", "Ballon absent"),
    ("ballon_precision", "Ballon précision"),
    ("passes_f1", "Passes F1"),
    ("possession_juste", "Possession juste"),
    ("tirs_justes", "Tirs"),
    ("touches_justes", "Touches"),
    ("remarques", "Remarques"),
]
# Colonnes en part (0 à 1), écrites en % dans benchmark.md
PARTS = {
    "ballon_montre",
    "possession_bleus",
    "joueurs_rappel",
    "joueurs_precision",
    "idf1",
    "equipes_accord",
    "sol_rappel",
    "sol_precision",
    "ballon_juste",
    "ballon_faux",
    "ballon_absent",
    "ballon_precision",
    "passes_f1",
    "possession_juste",
}


def videos_du_dossier(dossier):
    """Vidéos du dossier, par ordre alphabétique (pas les sous-dossiers)."""
    return sorted(p for p in Path(dossier).iterdir() if p.suffix.lower() in EXTENSIONS)


def statut_vue(nom, reserves):
    """Dit si le modèle a pu apprendre sur cette vidéo, d'après son nom.

    Parameters
    ----------
    nom : str
        Nom de la vidéo sans extension.
    reserves : list of str
        Débuts de nom des vidéos de mesure (`reserves` de `eval/videos.yaml`).

    Returns
    -------
    str
    """
    for debut, statut in STATUTS:
        if nom.startswith(debut):
            return statut
    if nom.startswith(MATCHS_ENTRAINEMENT):
        return "NON : match d'entraînement"
    if nom.startswith(PREFIXES_TEAMTRACK):
        if nom.startswith(tuple(reserves)):
            return "en partie : clip de mesure, mêmes matchs que l'entraînement"
        return "NON ? clip TeamTrack, peut-être appris"
    if nom.startswith(tuple(reserves)):
        return "oui (réservée)"
    return "oui ? inconnue du dépôt"


def match_connu(nom, matchs):
    """Identifiant du match de `eval/videos.yaml` par lequel commence le nom, sinon None."""
    for match in sorted(matchs, key=len, reverse=True):
        if nom.startswith(str(match)):
            return str(match)
    return None


def chercher_verites(video, matchs, racine=RACINE):
    """Vérités disponibles pour une vidéo.

    Parameters
    ----------
    video : Path
        Chemin de la vidéo.
    matchs : dict
        Section `matchs` de `eval/videos.yaml`.
    racine : Path
        Dossier du dépôt (les chemins de `videos.yaml` sont relatifs à lui).

    Returns
    -------
    dict
        Clés possibles : `mot` (Path), `ballon` (Path, image x y), `positions` (Path, mètres),
        `match` (identifiant), `match_mot` (Path), `match_gsr` (Path), `match_actions` (dict de
        `videos.yaml`).
    """
    verites = {}
    mot = video.with_name(video.stem + ".txt")
    if mot.exists():
        verites["mot"] = mot
    ballon = video.with_name(video.stem + ".ballon.txt")
    if ballon.exists():
        verites["ballon"] = ballon
    positions = video.with_name(video.stem + ".positions.txt")
    if positions.exists():
        verites["positions"] = positions
    match = match_connu(video.stem, matchs)
    if match is not None:
        verites["match"] = match
        fiche = matchs[match]
        if "mot" not in verites and fiche.get("mot") and (racine / fiche["mot"]).exists():
            verites["match_mot"] = racine / fiche["mot"]
        if fiche.get("gsr_compact") and (racine / fiche["gsr_compact"]).exists():
            verites["match_gsr"] = racine / fiche["gsr_compact"]
            verites["match_debut"] = fiche.get("debut_clip", 0)
        if all(
            fiche.get(cle) and (racine / fiche[cle]).exists() for cle in ("evenements", "ballon")
        ):
            verites["match_actions"] = {
                cle: str(racine / valeur)
                if cle in ("evenements", "ballon", "gsr_compact")
                else valeur
                for cle, valeur in fiche.items()
            }
    return verites


def indicateurs(resultat, analyse, essai):
    """Ce qu'on sait d'une vidéo sans vérité : comptes du modèle, temps et énergie.

    Parameters
    ----------
    resultat : dict
        result.json de `run.py`.
    analyse : dict or None
        Sortie de `analyser.py`.
    essai : dict or None
        `<resultat>.essai.json` de `run.py`.

    Returns
    -------
    dict
    """
    images = resultat["frames"]
    n = max(len(images), 1)
    joueurs = [[o["id"] for o in f["objects"] if o["type"] == "player"] for f in images]
    ballon = sum(any(o["type"] == "ball" for o in f["objects"]) for f in images)
    ligne = {
        "duree_s": round(len(images) / resultat["metadata"]["fps"], 1),
        "joueurs_par_image": round(sum(map(len, joueurs)) / n, 1),
        "identites": len({nom for noms in joueurs for nom in noms}),
        "ballon_montre": round(ballon / n, 3),
    }
    if essai:
        ligne["temps_s"] = essai.get("temps_total_s")
        ligne["energie_wh"] = essai.get("energie_wh")
    if analyse:
        bleus, oranges = analyse["teams"]["home"], analyse["teams"]["away"]
        ligne["passes"] = bleus["passes"] + oranges["passes"]
        ligne["possession_bleus"] = bleus["possession"]
        ligne["tirs"] = bleus["shots"] + oranges["shots"]
        ligne["buts"] = bleus["goals"] + oranges["goals"]
    return ligne


def ballon_en_parts(justes, faux, absents):
    """Parts des images de la vérité : ballon juste, ailleurs, absent ; et précision."""
    n = justes + faux + absents
    if n == 0:
        return {}
    return {
        "ballon_images": n,
        "ballon_juste": round(justes / n, 3),
        "ballon_faux": round(faux / n, 3),
        "ballon_absent": round(absents / n, 3),
        "ballon_precision": round(justes / (justes + faux), 3) if justes + faux else None,
    }


def depuis_parts(mesures):
    """Colonnes ballon tirées de `evaluer_externe.mesurer_ballon` (déjà en parts)."""
    if not mesures.get("ballon_images"):
        return {}
    juste, faux = mesures["ballon_juste"], mesures["ballon_faux"]
    return {
        "ballon_images": mesures["ballon_images"],
        "ballon_juste": round(juste, 3),
        "ballon_faux": round(faux, 3),
        "ballon_absent": round(mesures["ballon_absent"], 3),
        "ballon_precision": round(juste / (juste + faux), 3) if juste + faux else None,
    }


def mesures_suivi(mesures):
    """Colonnes du tableau tirées des mesures de suivi de `evaluer_externe`."""
    noms = {
        "rappel": "joueurs_rappel",
        "precision": "joueurs_precision",
        "idf1": "idf1",
        "id_switch_par_min": "id_switch_par_min",
        "equipes_accord": "equipes_accord",
    }
    return {
        nouveau: round(float(mesures[cle]), 3) for cle, nouveau in noms.items() if cle in mesures
    }


def positions_predites(resultat):
    """Joueurs du résultat : {image: (ids (n,), positions (n, 2))}, mètres, origine au coin."""
    pred = {}
    for frame in resultat["frames"]:
        joueurs = [o for o in frame["objects"] if o["type"] == "player"]
        ids = np.array([int(o["id"].split("_")[1]) for o in joueurs], dtype=int)
        positions = np.array([o["position_m"] for o in joueurs], dtype=float).reshape(-1, 2)
        pred[frame["frame_index"]] = (ids, positions)
    return pred


def lire_positions(chemin):
    """Vérité « image piste x y » en mètres (origine au coin) écrite par `preparer_benchmark.py`.

    Returns
    -------
    tuple of (dict, bool, bool)
        {image: (ids, positions)} ; vérité complète (les deux équipes) ; horloge à recaler (ZXY).
    """
    with open(chemin, encoding="utf-8") as f:
        entete = f.readline()
    lignes = np.loadtxt(chemin, ndmin=2)
    verite = {}
    for image in np.unique(lignes[:, 0]).astype(int):
        ici = lignes[lignes[:, 0] == image]
        verite[int(image)] = (ici[:, 1].astype(int), ici[:, 2:4])
    return verite, "une_equipe" not in entete, "recaler" in entete


def positions_du_gsr(chemin, resultat, debut=0):
    """Vérité GSR (tous les joueurs, mètres) aux images du résultat, comme `vt` de `mesures`."""
    from eval.evaluer_actions import positions_gsr

    meta = resultat["metadata"]["pitch_dimensions_m"]
    centre = np.array([meta["length"], meta["width"]]) / 2
    images = np.array([frame["frame_index"] for frame in resultat["frames"]])
    positions, _, numeros = positions_gsr(chemin, images + debut, centre)
    verite = {}
    for rang, image in enumerate(images):
        vus = ~np.isnan(positions[rang, :, 0])
        verite[int(image)] = (numeros[vus], positions[rang, vus])
    return verite, True, False


def tourner(verite, symetrie, dimensions):
    """Vérité dans un autre sens du terrain : `x`, `y`, `xy` (demi-tour) ou `aucune`."""
    longueur, largeur = dimensions
    sortie = {}
    for image, (ids, positions) in verite.items():
        p = positions.copy()
        if "x" in symetrie:
            p[:, 0] = longueur - p[:, 0]
        if "y" in symetrie:
            p[:, 1] = largeur - p[:, 1]
        sortie[image] = (ids, p)
    return sortie


def part_trouvee(verite, pred, decalage, seuil_m=2.0, pas=5):
    """Part des joueurs de la vérité retrouvés à moins de `seuil_m`, et leur écart moyen (rapide).

    Returns
    -------
    tuple of float
        (part trouvée, - écart moyen des trouvés) : à comparer tel quel, le plus grand gagne.
    """
    trouves = total = 0
    ecart = 0.0
    for image in sorted(verite)[::pas]:
        ids, positions = verite[image]
        _, predites = pred.get(image + decalage, (None, np.zeros((0, 2))))
        total += len(positions)
        if len(positions) and len(predites):
            ecarts = np.linalg.norm(positions[:, None] - predites[None], axis=2)
            proches = ecarts.min(axis=1)
            trouves += int((proches <= seuil_m).sum())
            ecart += float(proches[proches <= seuil_m].sum())
    return trouves / max(total, 1), -ecart / max(trouves, 1)


def mesurer_sol(resultat, verite, complete, recaler, seuil_m=2.0):
    """Joueurs en mètres contre une vérité au sol (capteurs ZXY ou GSR).

    Le sens du terrain n'est pas forcément le même que celui de notre calibration : on garde le
    sens (sur 4) où le plus de joueurs sont retrouvés. Avec `recaler` (horloge des capteurs à part
    de celle de la vidéo), on cherche aussi le décalage, à ±2 s.

    Returns
    -------
    dict
        `sol_rappel`, `sol_erreur_med_m`, `sol_recalage` ; avec une vérité complète, aussi
        `sol_precision` et `sol_idf1`.
    """
    from eval.mesures import mesures_suivi

    meta = resultat["metadata"]
    dimensions = (meta["pitch_dimensions_m"]["length"], meta["pitch_dimensions_m"]["width"])
    pred = positions_predites(resultat)
    fps = meta["fps"]
    decalages = range(-int(2 * fps), int(2 * fps) + 1) if recaler else [0]
    essais = {
        (sens, d): part_trouvee(tourner(verite, sens, dimensions), pred, d)
        for sens in ("aucune", "x", "y", "xy")
        for d in decalages
    }
    sens, decalage = max(essais, key=essais.get)
    tournee = tourner(verite, sens, dimensions)
    decalee = {image + decalage: valeur for image, valeur in tournee.items()}
    images = sorted(set(decalee) & set(pred))
    mesures, _ = mesures_suivi(decalee, pred, images, fps, seuil_m)
    ligne = {
        "sol_rappel": round(mesures["rappel"], 3),
        "sol_erreur_med_m": round(mesures["erreur_pos_med_m"], 2),
        "sol_recalage": f"sens {sens}, {decalage / fps:+.2f} s",
    }
    if complete:
        ligne["sol_precision"] = round(mesures["precision"], 3)
        ligne["sol_idf1"] = round(mesures["idf1"], 3)
    return ligne


def comparer_verites(resultat, verites, cfg):
    """Mesures du résultat contre chaque vérité trouvée.

    Returns
    -------
    tuple of (dict, list of str, list of str)
        Colonnes du tableau, noms des vérités utilisées, remarques (erreurs comprises).
    """
    from eval import evaluer_externe, verite_pixel

    ligne, utilisees, remarques = {}, [], []

    def essayer(nom, calcul):
        try:
            calcul()
            utilisees.append(nom)
        except Exception as erreur:  # une vérité cassée ne doit pas arrêter le benchmark
            remarques.append(f"{nom} : {type(erreur).__name__} {erreur}")

    def par_mot():
        mot = evaluer_externe.lire_mot(verites["mot"])
        if 0 in mot[:, 1]:  # TeamTrack (pistes 0 à 21, ballon 22), comme evaluer_externe.py
            mesures = evaluer_externe.evaluer_mot(resultat, mot, 20.0)
            ligne.update(depuis_parts(mesures))
        else:
            mesures = evaluer_externe.evaluer_soccertrack(resultat, mot)
        ligne.update(mesures_suivi(mesures))

    def par_mot_du_match():
        mot = evaluer_externe.lire_mot(verites["match_mot"])
        ligne.update(mesures_suivi(evaluer_externe.evaluer_soccertrack(resultat, mot)))

    def par_ballon():
        lignes = np.loadtxt(verites["ballon"], ndmin=2)
        images = {frame["frame_index"] for frame in resultat["frames"]}
        verite = {int(image): (x, y) for image, x, y in lignes if int(image) in images}
        mesures = evaluer_externe.mesurer_ballon(
            verite, evaluer_externe.centres_ballon(resultat), 20.0
        )
        ligne.update(depuis_parts(mesures))

    def par_pixel():
        verite = verite_pixel.charger_verite(verites["match"])
        if not verite:
            raise FileNotFoundError("pas de vérité au pixel pour ce match")
        bilan = verite_pixel.comparer(verite, verite_pixel.ballons_du_resultat(resultat))
        ligne.update(ballon_en_parts(bilan["justes"], bilan["faux"], bilan["manques"]))

    def par_actions():
        from eval import evaluer_actions

        mesures = evaluer_actions.evaluer(resultat, verites["match_actions"], cfg)
        for cle in ("passes_f1", "possession_juste"):
            if cle in mesures:
                ligne[cle] = mesures[cle]
        ligne["tirs_justes"] = mesures.get("tirs")
        ligne["touches_justes"] = mesures.get("touches")

    if "mot" in verites:
        essayer("MOT", par_mot)
    elif "match_mot" in verites:
        essayer("MOT du match", par_mot_du_match)
    if "ballon" in verites:
        essayer("ballon (image x y)", par_ballon)
    elif "match" in verites and verite_pixel.charger_verite(verites["match"]):
        essayer("ballon au pixel", par_pixel)

    def par_positions():
        ligne.update(mesurer_sol(resultat, *lire_positions(verites["positions"])))

    def par_gsr():
        verite = positions_du_gsr(verites["match_gsr"], resultat, verites.get("match_debut", 0))
        ligne.update(mesurer_sol(resultat, *verite))

    if "positions" in verites:
        essayer("positions au sol", par_positions)
    elif "match_gsr" in verites:
        essayer("positions GSR", par_gsr)
    if "match_actions" in verites:
        essayer("actions", par_actions)
    if "match" in verites and not utilisees:
        remarques.append(
            f"match {verites['match']} connu, mais ses fichiers manquent sous donnees/"
        )
    return ligne, utilisees, remarques


def lancer(*commande):
    """Lance une étape dans le même Python, depuis la racine du dépôt ; True si elle réussit."""
    return subprocess.run([sys.executable, *map(str, commande)], cwd=RACINE).returncode == 0


def calculer(video, dossier, refaire, processus):
    """Résultat de `run.py` et analyse d'une vidéo, recalculés seulement s'il le faut.

    Returns
    -------
    str or None
        None si tout va bien, sinon l'étape qui a échoué.
    """
    dossier.mkdir(parents=True, exist_ok=True)
    resultat = dossier / "resultat.json"
    if refaire or not resultat.exists():
        commande = ["run.py", video.resolve(), "--sortie", resultat.resolve()]
        if not lancer(*commande, "--processus", processus):
            return "run.py"
    if refaire or not resultat.with_suffix(".analyse.json").exists():
        if not lancer("analyser.py", resultat.resolve()):
            return "analyser.py"
    return None


def lire_si_present(chemin):
    """Contenu d'un JSON, ou None s'il n'existe pas."""
    return lire_json(chemin) if Path(chemin).exists() else None


def texte(cle, valeur):
    """Valeur d'une case de benchmark.md."""
    if valeur is None or valeur == "":
        return "–"
    if cle in PARTS and isinstance(valeur, int | float):
        return f"{100 * valeur:.0f} %"
    return str(valeur).replace("|", "/")


def tableau_markdown(lignes, colonnes):
    """Tableau Markdown des lignes, une colonne par (clé, titre)."""
    sortie = [
        "| " + " | ".join(titre for _, titre in colonnes) + " |",
        "|" + "---|" * len(colonnes),
    ]
    for ligne in lignes:
        sortie.append("| " + " | ".join(texte(cle, ligne.get(cle)) for cle, _ in colonnes) + " |")
    return "\n".join(sortie)


def ecrire(lignes, dossier):
    """Écrit benchmark.md, benchmark.csv et benchmark.json dans le dossier."""
    dossier = Path(dossier)
    dossier.mkdir(parents=True, exist_ok=True)
    md = [
        "# Benchmark",
        "",
        "## Indicateurs (toutes les vidéos)",
        "",
        tableau_markdown(lignes, INDICATEURS),
        "",
        "## Comparaison à la vérité (vidéos annotées)",
        "",
        tableau_markdown([ligne for ligne in lignes if ligne.get("verite") != "aucune"], MESURES),
        "",
        "Ballon : parts des images annotées. Juste = à moins de 12 px (vérité au pixel) ou 20 px",
        "(MOT, image x y) ; faux = ballon montré ailleurs ; absent = pas de ballon montré.",
        "",
    ]
    (dossier / "benchmark.md").write_text("\n".join(md), encoding="utf-8")
    cles = list(dict.fromkeys(cle for cle, _ in INDICATEURS + MESURES))
    with open(dossier / "benchmark.csv", "w", encoding="utf-8", newline="") as f:
        ecrivain = csv.DictWriter(f, fieldnames=cles, extrasaction="ignore")
        ecrivain.writeheader()
        ecrivain.writerows(lignes)
    texte_json = json.dumps(lignes, ensure_ascii=False, indent=2) + "\n"
    (dossier / "benchmark.json").write_text(texte_json, encoding="utf-8")


def main():
    parseur = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parseur.add_argument("dossier", help="dossier des vidéos à tester")
    parseur.add_argument("--sortie", default="donnees/benchmark", help="dossier des résultats")
    parseur.add_argument(
        "--refaire", action="store_true", help="recalcule même les résultats déjà là"
    )
    parseur.add_argument("--config", default="configs/football.yaml")
    parseur.add_argument("--videos", default="eval/videos.yaml")
    args = parseur.parse_args()

    from tester import processus_conseilles

    cfg = yaml.safe_load((RACINE / args.config).read_text(encoding="utf-8"))
    fiche_videos = yaml.safe_load((RACINE / args.videos).read_text(encoding="utf-8"))
    videos = videos_du_dossier(args.dossier)
    if not videos:
        sys.exit(f"Aucune vidéo ({', '.join(EXTENSIONS)}) dans {args.dossier}")
    sortie = Path(args.sortie)
    processus = processus_conseilles()

    lignes = []
    for numero, video in enumerate(videos, 1):
        print(f"\n[{numero}/{len(videos)}] {video.name}", flush=True)
        ligne = {
            "video": video.stem,
            "jamais_vue": statut_vue(video.stem, fiche_videos["reserves"]),
        }
        dossier = sortie / video.stem
        echec = calculer(video, dossier, args.refaire, processus)
        if echec:
            lignes.append(ligne | {"verite": "aucune", "remarques": f"échec de {echec}"})
            ecrire(lignes, sortie)
            continue
        resultat = lire_json(dossier / "resultat.json")
        ligne |= indicateurs(
            resultat,
            lire_si_present(dossier / "resultat.analyse.json"),
            lire_si_present(dossier / "resultat.essai.json"),
        )
        verites = chercher_verites(video, fiche_videos["matchs"])
        mesures, utilisees, remarques = comparer_verites(resultat, verites, cfg)
        ligne |= mesures
        ligne["verite"] = ", ".join(utilisees) or "aucune"
        ligne["remarques"] = " ; ".join(remarques)
        lignes.append(ligne)
        ecrire(lignes, sortie)  # à chaque vidéo : rien de perdu si le calcul s'arrête

    print("\n" + (sortie / "benchmark.md").read_text(encoding="utf-8"))
    print(f"Tableaux dans {sortie} : benchmark.md, benchmark.csv, benchmark.json")


if __name__ == "__main__":
    main()
