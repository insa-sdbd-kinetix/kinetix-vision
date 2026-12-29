"""Benchmark des actions sur des matchs jamais vus : SkillCorner Open Data, sans vidéo (29/12).

SkillCorner publie 20 matchs d'A-League 2024/2025 (licence MIT, github.com/SkillCorner/opendata,
à citer) : joueurs et ballon à 10 images par seconde, tirés de la vidéo télé, et les possessions de
chaque joueur, qui disent comment elles commencent et finissent (passe, tir, récupération, touche,
corner...). Il n'y a pas de vidéo : on mesure seulement la recherche des actions (`analyser.py`,
réseau `actions_v5.pt` et règles), comme `entrainement/matchs_publics.py` pour IDSSE. Les
positions passent par une caméra panoramique simulée au bord du terrain, qui perd le ballon aussi
souvent que nos analyses (`matchs_publics.simuler`), puis par `analyser.trouver_actions`.

Plusieurs extraits de quelques minutes par match (`--extraits`, `--minutes`), ou le match entier
(`--entier`). La télé quitte le terrain pendant les ralentis, presque toujours jeu arrêté : ces
trous sont comblés (joueurs interpolés, ballon perdu) et rien n'y est compté. Les touches ne sont
pas mesurées : sans vidéo, on ne voit pas les mains du lanceur. Les noms des joueurs ne sont
jamais lus ni écrits : seulement leur identifiant et leur équipe.

    python eval/actions_skillcorner.py                       # 20 matchs, 3 extraits de 4 min
    python eval/actions_skillcorner.py --matchs 2017461 --extraits 2 --minutes 3

Écrit `actions_skillcorner.md`, `.csv` et `.json` dans `--sortie` (une ligne par extrait et une
ligne « total »).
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
from analyser import reseau_actions, trouver_actions  # noqa: E402
from eval.evaluer_actions import apparier  # noqa: E402
from vision.modules.actions.actions import PERSONNE, equipe_en_possession  # noqa: E402

DEPOT = "SkillCorner/opendata/master/data"
BRUT = f"https://raw.githubusercontent.com/{DEPOT}"
LFS = f"https://media.githubusercontent.com/media/{DEPOT}"
FPS_SOURCE = 10.0
FPS = 25.0  # cadence de nos analyses et du réseau d'actions
RECUPERATIONS = ("recovery", "pass_interception")
SORTIES = ("throw_in", "corner", "goal_kick")
COLONNES = [
    ("extrait", "Extrait"),
    ("trous", "Trous"),
    ("passes", "Passes (justes / trouvées / vraies)"),
    ("passes_f1", "Passes F1"),
    ("passes_bonne_equipe", "Bonne équipe"),
    ("possession_juste", "Possession juste"),
    ("possession_connue", "Possession connue"),
    ("recuperations", "Récupérations"),
    ("tirs", "Tirs"),
    ("buts", "Buts"),
    ("sorties", "Sorties"),
]
PARTS = {"trous", "passes_f1", "passes_bonne_equipe", "possession_juste", "possession_connue"}


def telecharger(url, sortie):
    """Télécharge avec curl, une seule fois."""
    sortie = Path(sortie)
    if not (sortie.exists() and sortie.stat().st_size > 1000):
        sortie.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["curl", "-sSfL", "--retry", "3", "-o", str(sortie), url], check=True)
    return sortie


def fichiers_du_match(match, dossier):
    """Fiche, possessions et suivi d'un match, téléchargés dans `dossier` au besoin."""
    chemin = f"matches/{match}/{match}"
    return (
        telecharger(f"{BRUT}/{chemin}_match.json", dossier / f"{match}_match.json"),
        telecharger(f"{BRUT}/{chemin}_dynamic_events.csv", dossier / f"{match}_dynamic_events.csv"),
        telecharger(
            f"{LFS}/{chemin}_tracking_extrapolated.jsonl", dossier / f"{match}_suivi.jsonl"
        ),
    )


def lire_fiche(chemin):
    """Dimensions du terrain et équipe de chaque joueur : 0 à domicile, 1 à l'extérieur."""
    fiche = json.loads(Path(chemin).read_text(encoding="utf-8"))
    domicile = fiche["home_team"]["id"]
    equipes = {joueur["id"]: int(joueur["team_id"] != domicile) for joueur in fiche["players"]}
    return (float(fiche["pitch_length"]), float(fiche["pitch_width"])), equipes, domicile


def lire_suivi(chemin, dimensions):
    """Images de jeu du suivi, en mètres, origine au coin (SkillCorner : origine au centre).

    Returns
    -------
    dict
        `images` (k,) numéros à 10 im/s, `periodes` (k,), `ballon` (k, 3), `ids` (m,), `joueurs`
        (k, m, 2), `groupes` (k,) équipe en possession (0 domicile, 1 extérieur, -1 aucune),
        `trous` (k,) image sans terrain (ralenti, gros plan) : joueurs et ballon comblés.
    """
    images, periodes, ballon, vus, groupes = [], [], [], [], []
    with open(chemin, encoding="utf-8") as f:
        for ligne in f:
            image = json.loads(ligne)
            if image["period"] is None:
                continue
            images.append(image["frame"])
            periodes.append(image["period"])
            b = image["ball_data"]
            groupes.append({"home team": 0, "away team": 1}.get(image["possession"]["group"], -1))
            ballon.append([np.nan if b[c] is None else b[c] for c in ("x", "y", "z")])
            vus.append({j["player_id"]: (j["x"], j["y"]) for j in image["player_data"]})
    ids = sorted({j for vu in vus for j in vu})
    colonne = {j: k for k, j in enumerate(ids)}
    joueurs = np.full((len(images), len(ids), 2), np.nan)
    for t, vu in enumerate(vus):
        for j, position in vu.items():
            joueurs[t, colonne[j]] = position
    decalage = np.array(dimensions) / 2
    ballon = np.array(ballon, dtype=float)
    ballon[:, :2] += decalage
    joueurs += decalage
    trous = (np.isfinite(joueurs[..., 0]).sum(axis=1) < 18) | ~np.isfinite(ballon[:, 0])
    return {
        "images": np.array(images),
        "periodes": np.array(periodes),
        "ballon": combler(ballon, trous),
        "ids": ids,
        "joueurs": combler(joueurs, trous),
        "groupes": np.array(groupes),
        "trous": trous,
    }


def combler(valeurs, trous):
    """Valeurs (k, ...) interpolées dans les trous, entre deux valeurs connues d'une colonne."""
    valeurs = valeurs.copy()
    plat = valeurs.reshape(len(valeurs), -1)
    for colonne in plat.T:
        connues = np.flatnonzero(np.isfinite(colonne))
        if len(connues) < 2:
            continue
        a_combler = np.flatnonzero(trous)
        a_combler = a_combler[(a_combler > connues[0]) & (a_combler < connues[-1])]
        colonne[a_combler] = np.interp(a_combler, connues, colonne[connues])
    return valeurs


def lire_possessions(chemin, domicile):
    """Possessions des joueurs, dans l'ordre : dicts `debut`, `fin` (images à 10 im/s), `equipe`,
    `debut_type`, `fin_type`, `arret_apres`."""
    possessions = []
    with open(chemin, encoding="utf-8") as f:
        for rang in csv.DictReader(f):
            if rang["event_type"] != "player_possession":
                continue
            possessions.append(
                {
                    "debut": int(float(rang["frame_start"])),
                    "fin": int(float(rang["frame_end"])),
                    "equipe": int(int(float(rang["team_id"])) != domicile),
                    "debut_type": rang["start_type"],
                    "fin_type": rang["end_type"],
                    "arret_apres": rang["game_interruption_after"],
                }
            )
    return sorted(possessions, key=lambda p: p["debut"])


def jeu_en_cours(images, possessions):
    """Jeu en cours (k,) : faux entre une possession suivie d'un arrêt et la possession suivante."""
    jeu = np.ones(len(images), dtype=bool)
    for avant, apres in zip(possessions, possessions[1:], strict=False):
        if avant["arret_apres"]:
            jeu[(images > avant["fin"]) & (images < apres["debut"])] = False
    return jeu


def debuts_extraits(images, periodes, trous, nombre, longueur):
    """Premières images (10 im/s) de `nombre` extraits de `longueur` images, chacun entier dans une
    période : les deux périodes coupées en parts égales, l'extrait de chaque part qui a le moins de
    trous."""
    debuts = []
    par_periode = [nombre - nombre // 2, nombre // 2]
    for periode, combien in zip((1, 2), par_periode, strict=True):
        ici = np.flatnonzero(periodes == periode)
        if combien == 0 or len(ici) < longueur:
            continue
        cumul = np.r_[0, np.cumsum(trous[ici])]
        manque = cumul[longueur:] - cumul[:-longueur]  # trous de l'extrait qui commence là
        bornes = np.linspace(0, len(manque), combien + 1).astype(int)
        fin = 0
        for a, b in zip(bornes, bornes[1:], strict=False):
            a = max(a, fin)
            if a >= b:
                continue
            depart = a + int(np.argmin(manque[a:b]))
            debuts.append(int(images[ici[depart]]))
            fin = depart + longueur
    return debuts


def a_25_images(valeurs, debut, n):
    """Valeurs (k, ...) à 10 im/s, dès l'indice `debut`, interpolées sur n images à 25 im/s."""
    temps = np.arange(n) * FPS_SOURCE / FPS
    gauche = np.floor(temps).astype(int)
    poids = (temps - gauche).reshape(-1, *([1] * (valeurs.ndim - 1)))
    a, b = valeurs[debut + gauche], valeurs[np.minimum(debut + gauche + 1, len(valeurs) - 1)]
    return a * (1 - poids) + b * poids


def extrait(suivi, jeu, possessions, equipes_joueurs, debut_image, n):
    """Tableaux d'un extrait à 25 im/s, et sa vérité (images à 25 im/s depuis le début).

    Returns
    -------
    tuple
        ballon (n, 4) x, y, z, jeu ; joueurs (n, m, 2) ; équipes (m,) ; ids (m,) ; vérité (dict).
    """
    debut = int(np.searchsorted(suivi["images"], debut_image))
    ballon = a_25_images(suivi["ballon"], debut, n)
    ballon[:, 2] = np.nan_to_num(ballon[:, 2])
    en_cours = a_25_images(jeu.astype(float), debut, n) > 0.5
    joueurs = a_25_images(suivi["joueurs"], debut, n)
    trous = a_25_images(suivi["trous"].astype(float), debut, n) > 0
    en_cours &= ~trous
    presents = np.isfinite(joueurs[..., 0]).any(axis=0)
    ids = [j for j, ici in zip(suivi["ids"], presents, strict=True) if ici]
    joueurs = joueurs[:, presents]
    equipes = np.array([equipes_joueurs.get(j, 0) for j in ids], dtype=int)

    def image(source):
        return int(round((source - debut_image) * FPS / FPS_SOURCE))

    verite = {cle: [] for cle in ("passe", "tir", "but", "recuperation", "sortie")}
    for p in possessions:
        debut_p, fin_p = image(p["debut"]), image(p["fin"])
        if fin_p < 0 or debut_p >= n:
            continue
        if 0 <= fin_p < n and p["fin_type"] in ("pass", "shot"):
            verite["passe" if p["fin_type"] == "pass" else "tir"].append((fin_p, p["equipe"]))
            if p["fin_type"] == "shot" and p["arret_apres"] == "goal_for":
                verite["but"].append((fin_p, p["equipe"]))
        if 0 <= debut_p < n and p["debut_type"] in RECUPERATIONS:
            verite["recuperation"].append((debut_p, p["equipe"]))
        if 0 <= fin_p < n and p["arret_apres"].startswith(SORTIES):
            verite["sortie"].append((fin_p, None))
    proche = np.minimum(debut + np.round(np.arange(n) * FPS_SOURCE / FPS).astype(int), len(jeu) - 1)
    verite["possession"] = np.where(trous, PERSONNE, suivi["groupes"][proche])
    verite["trous"] = trous
    return np.column_stack([ballon, en_cours]), joueurs, equipes, ids, verite


def comparer(trouvees, vraies, tolerance, avec_equipe=True):
    """Instants (image, équipe) trouvés contre vrais : justes, et justes avec la bonne équipe."""
    paires = apparier([a for a, _ in trouvees], [b for b, _ in vraies], tolerance)
    bonnes = [trouvees[i][1] == vraies[j][1] for i, j in paires] if avec_equipe else []
    return len(paires), bonnes


def f1(justes, trouvees, vraies):
    precision, rappel = justes / max(trouvees, 1), justes / max(vraies, 1)
    return round(2 * precision * rappel / max(precision + rappel, 1e-9), 3)


def part(a, b):
    return round(a / b, 3) if b else None


def mesurer(actions, possessions_trouvees, equipes, verite, n):
    """Mesures d'un extrait, comme `evaluer_actions.evaluer` (1 s de tolérance, 2 s hors passes).

    Rien n'est compté à moins d'une seconde d'un trou : ni action vraie, ni action trouvée.
    """
    trous = verite["trous"]
    pres_d_un_trou = np.convolve(trous, np.ones(2 * int(FPS) + 1), "same") > 0

    def hors_trous(liste):
        return [(image, equipe) for image, equipe in liste if not pres_d_un_trou[min(image, n - 1)]]

    def instants(*types):
        return hors_trous(
            (a["image"], a.get("equipe"))
            for a in actions
            if a["type"] in types or a.get("remise") in types
        )

    ligne, comptes = {"trous": round(float(trous.mean()), 3)}, {}
    passes, vraies = instants("passe"), hors_trous(verite["passe"])
    justes, bonnes = comparer(passes, vraies, FPS)
    comptes["passes"] = (justes, len(passes), len(vraies))
    comptes["equipe_passes"] = (sum(bonnes), len(bonnes))
    ligne["passes_f1"] = f1(*comptes["passes"])
    ligne["passes_bonne_equipe"] = part(*comptes["equipe_passes"])
    for cle, type_, equipe in (
        ("recuperations", "recuperation", True),
        ("tirs", "tir", True),
        ("buts", "but", True),
        ("sorties", "sortie", False),
    ):
        siennes, vraies = instants(type_), hors_trous(verite[type_])
        justes, bonnes = comparer(siennes, vraies, 2 * FPS, equipe)
        if equipe:
            justes = sum(bonnes)  # une action donnée à l'autre équipe est fausse
        comptes[cle] = (justes, len(siennes), len(vraies))
    notre = equipe_en_possession(possessions_trouvees, equipes, n, FPS)
    vraie = verite["possession"]
    deux = (vraie >= 0) & (notre >= 0)
    comptes["possession"] = (int((vraie[deux] == notre[deux]).sum()), int(deux.sum()))
    comptes["possession_vraie"] = (int(deux.sum()), int((vraie >= 0).sum()))
    ligne["possession_juste"] = part(*comptes["possession"])
    ligne["possession_connue"] = part(*comptes["possession_vraie"])
    return ligne, comptes


def nom_extrait(suivi, debut, n):
    """« 2e mi-temps, 58e min (4 min) » : minute de jeu au début de l'extrait."""
    periode = int(suivi["periodes"][np.searchsorted(suivi["images"], debut)])
    premiere = suivi["images"][suivi["periodes"] == periode][0]
    minute = (debut - premiere) / FPS_SOURCE / 60 + 45 * (periode - 1)
    rang = "1re" if periode == 1 else f"{periode}e"
    return f"{rang} mi-temps, {minute:.0f}e min ({n / FPS / 60:.0f} min)"


def texte_comptes(justes, trouvees, vraies):
    return f"{justes} / {trouvees} / {vraies}"


def analyser_extrait(suivi, jeu, possessions, equipes_joueurs, debut_image, n, cfg, reseau, graine):
    """Caméra simulée, recherche des actions et mesures d'un extrait."""
    from entrainement.matchs_publics import simuler

    ballon, joueurs, equipes, ids, verite = extrait(
        suivi, jeu, possessions, equipes_joueurs, debut_image, n
    )
    hasard = np.random.default_rng([graine, debut_image])
    t = simuler(ballon, joueurs, hasard)
    t |= {
        "images": np.arange(n),
        "ids": [f"player_{j}" for j in ids],
        "equipes": equipes,
        "mains": np.full(n, -1),
    }
    dimensions = (105.0, 68.0)
    jeu_trouve = trouver_actions(t, FPS, dimensions, cfg["actions"], reseau)
    return mesurer(jeu_trouve["actions"], jeu_trouve["possessions"], equipes, verite, n)


def ecrire(lignes, dossier):
    """Écrit le tableau en Markdown, CSV et JSON."""
    dossier.mkdir(parents=True, exist_ok=True)

    def case(cle, valeur):
        if valeur is None:
            return "–"
        if cle in PARTS:
            return f"{100 * valeur:.0f} %"
        return str(valeur)

    md = [
        "# Actions sur SkillCorner Open Data (sans vidéo, caméra simulée)",
        "",
        "Comptes : justes / trouvées / vraies. Tolérance 1 s pour les passes, 2 s sinon ; une",
        "action donnée à l'autre équipe est fausse (sauf les sorties). Trous : part de",
        "l'extrait sans terrain à la télé (ralentis), jeu arrêté, rien n'y est compté.",
        "",
        "| " + " | ".join(titre for _, titre in COLONNES) + " |",
        "|" + "---|" * len(COLONNES),
    ]
    md += ["| " + " | ".join(case(c, ligne.get(c)) for c, _ in COLONNES) + " |" for ligne in lignes]
    (dossier / "actions_skillcorner.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    with open(dossier / "actions_skillcorner.csv", "w", encoding="utf-8", newline="") as f:
        ecrivain = csv.DictWriter(f, fieldnames=[c for c, _ in COLONNES], extrasaction="ignore")
        ecrivain.writeheader()
        ecrivain.writerows(lignes)
    texte = json.dumps(lignes, ensure_ascii=False, indent=2) + "\n"
    (dossier / "actions_skillcorner.json").write_text(texte, encoding="utf-8")


RAPPORTS = {
    "passes_bonne_equipe": "equipe_passes",
    "possession_juste": "possession",
    "possession_connue": "possession_vraie",
}


def textes(comptes):
    """Comptes « justes / trouvées / vraies » des actions, pour le tableau."""
    return {cle: texte_comptes(*v) for cle, v in comptes.items() if len(v) == 3}


def total(lignes_comptes, lignes):
    """Ligne « total » : comptes additionnés, parts recalculées sur l'ensemble."""
    somme = {}
    for comptes in lignes_comptes:
        for cle, valeurs in comptes.items():
            ancien = somme.get(cle, (0,) * len(valeurs))
            somme[cle] = tuple(a + b for a, b in zip(ancien, valeurs, strict=True))
    ligne = textes(somme) | {"passes_f1": f1(*somme["passes"])}
    ligne |= {cle: part(*somme[source]) for cle, source in RAPPORTS.items()}
    ligne["trous"] = round(float(np.mean([ligne["trous"] for ligne in lignes])), 3)
    return ligne


def main():
    parseur = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parseur.add_argument(
        "--matchs", nargs="*", help="identifiants (défaut : les 20 de matches.json)"
    )
    parseur.add_argument("--extraits", type=int, default=3, help="extraits par match")
    parseur.add_argument("--minutes", type=float, default=4.0, help="durée d'un extrait")
    parseur.add_argument("--entier", action="store_true", help="les deux périodes entières")
    parseur.add_argument("--graine", type=int, default=0, help="une autre caméra simulée")
    parseur.add_argument("--donnees", default=str(RACINE / "donnees/externes/skillcorner"))
    parseur.add_argument("--sortie", default=str(RACINE / "donnees/benchmark/actions_skillcorner"))
    parseur.add_argument("--config", default=str(RACINE / "configs/football.yaml"))
    args = parseur.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    modele = Path(cfg["actions"]["reseau"]["modele"])
    cfg["actions"]["reseau"]["modele"] = str(modele if modele.is_absolute() else RACINE / modele)
    reseau = reseau_actions(cfg)
    if reseau is None:
        print("actions_v5.pt absent : actions trouvées par les règles seules")
    donnees = Path(args.donnees)
    matchs = args.matchs
    if not matchs:
        index = json.loads(
            telecharger(f"{BRUT}/matches.json", donnees / "matches.json").read_text()
        )
        matchs = [str(m["id"]) for m in index]

    lignes, comptes = [], []
    for match in matchs:
        fiche, evenements, suivi_brut = fichiers_du_match(match, donnees / match)
        dimensions, equipes_joueurs, domicile = lire_fiche(fiche)
        suivi = lire_suivi(suivi_brut, dimensions)
        possessions = lire_possessions(evenements, domicile)
        jeu = jeu_en_cours(suivi["images"], possessions)
        if args.entier:
            morceaux = []
            for periode in (1, 2):
                ici = suivi["images"][suivi["periodes"] == periode]
                morceaux.append((int(ici[0]), int(len(ici) * FPS / FPS_SOURCE)))
        else:
            longueur = int(args.minutes * 60 * FPS_SOURCE)
            debuts = debuts_extraits(
                suivi["images"], suivi["periodes"], suivi["trous"], args.extraits, longueur
            )
            morceaux = [(d, int(args.minutes * 60 * FPS)) for d in debuts]
        for debut, n in morceaux:
            ligne, compte = analyser_extrait(
                suivi, jeu, possessions, equipes_joueurs, debut, n, cfg, reseau, args.graine
            )
            ligne = {"extrait": f"{match} {nom_extrait(suivi, debut, n)}"} | ligne
            ligne |= textes(compte)
            lignes.append(ligne)
            comptes.append(compte)
            print(ligne, flush=True)
            ecrire(lignes, Path(args.sortie))
    lignes.append({"extrait": "**total**"} | total(comptes, lignes))
    ecrire(lignes, Path(args.sortie))
    print((Path(args.sortie) / "actions_skillcorner.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
