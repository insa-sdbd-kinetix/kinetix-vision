"""Vérité ballon au pixel, annotée à la main sur des images tirées au hasard (SCRUM-203).

La position du ballon de SoccerTrack v2 n'est fiable qu'aux événements, à 1-2 m près : elle
ne départage plus nos détecteurs. `entrainement/planches_verite.py` dessine des planches de
candidats ; une personne note pour chaque image le numéro du candidat qui est le ballon
(`eval/verite_ballon/notes_<match>.txt`). Ce module transforme ces notes en positions en
pixels (`eval/verite_ballon/<match>.json`) et compare un résultat du pipeline à ces positions.

Limite : une image n'entre dans la vérité que si la personne a trouvé le ballon, presque
toujours parmi les candidats d'au moins un détecteur. Le rappel mesuré ici est donc optimiste ;
la précision (le ballon rendu est-il le bon ?) est fiable.

Exemples :
    python eval/verite_pixel.py construire --match 128057 \
        --candidats donnees/verite_pixel/128057/candidats.json
    python eval/verite_pixel.py resultat eval/resultats/<essai>.json --match 128057
"""

import argparse
import json
from pathlib import Path

import numpy as np

DOSSIER = Path(__file__).resolve().parent / "verite_ballon"
ZONE = (500, 250)  # zone dessinée autour du ballon SoccerTrack (voir planches_verite.py)
TOLERANCE_PX = 12.0  # un ballon fait 6 à 20 pixels selon la distance à la caméra


def lire_notes(chemin):
    """Lit les notes d'annotation.

    Chaque ligne : `image k` (candidat k est le ballon), `image 0` (ballon non trouvé) ou
    `image M x y` (ballon vu dans la zone en (x, y), sans candidat).

    Returns
    -------
    dict
        {image: int (numéro de candidat, 0 = non trouvé) ou (x, y) dans la zone}.
    """
    notes = {}
    for ligne in Path(chemin).read_text(encoding="utf-8").splitlines():
        morceaux = ligne.split("#")[0].split()
        if not morceaux:
            continue
        image = int(morceaux[0])
        if morceaux[1] == "M":
            notes[image] = (float(morceaux[2]), float(morceaux[3]))
        else:
            notes[image] = int(morceaux[1])
    return notes


def construire_verite(notes, fiches):
    """Positions du ballon en pixels à partir des notes et des candidats des planches.

    Parameters
    ----------
    notes : dict
        Rendu par `lire_notes`.
    fiches : list of dict
        `images` de candidats.json : {"image", "gsr_px", "candidats": [{"x", "y", ...}]}.

    Returns
    -------
    dict
        {image: [x, y]} pour les images où le ballon a été trouvé.
    """
    verite = {}
    for fiche in fiches:
        note = notes.get(fiche["image"], 0)
        if isinstance(note, tuple):
            x0 = round(fiche["gsr_px"][0] - ZONE[0] / 2)
            y0 = round(fiche["gsr_px"][1] - ZONE[1] / 2)
            verite[fiche["image"]] = [x0 + note[0], y0 + note[1]]
        elif note > 0:
            candidat = fiche["candidats"][note - 1]
            verite[fiche["image"]] = [round(candidat["x"], 1), round(candidat["y"], 1)]
    return verite


def comparer(verite, ballons, tolerance=TOLERANCE_PX):
    """Compare un ballon par image à la vérité au pixel.

    Parameters
    ----------
    verite : dict
        {image: (x, y)} en pixels.
    ballons : dict
        {image: (x, y)} : centre du ballon rendu ; image absente = pas de ballon.
    tolerance : float
        Distance maximale en pixels pour compter le ballon juste.

    Returns
    -------
    dict
        n_images, justes, faux (ballon ailleurs), manques (pas de ballon), et les taux.
    """
    justes = faux = manques = 0
    for image, (x, y) in verite.items():
        if image not in ballons:
            manques += 1
        elif np.hypot(ballons[image][0] - x, ballons[image][1] - y) <= tolerance:
            justes += 1
        else:
            faux += 1
    n = len(verite)
    rendus = justes + faux
    return {
        "n_images": n,
        "justes": justes,
        "faux": faux,
        "manques": manques,
        "taux_juste": round(justes / n, 4) if n else None,
        "precision": round(justes / rendus, 4) if rendus else None,
    }


def ballons_du_resultat(resultat, etats=("detected", "interpolated")):
    """Centre du ballon de chaque image d'un result.json.

    Returns
    -------
    dict
        {frame_index: (x, y)} pour les images qui ont un objet `ball` dans `etats`.
    """
    ballons = {}
    for frame in resultat["frames"]:
        for objet in frame["objects"]:
            if objet["type"] == "ball" and objet.get("state", "detected") in etats:
                x, y, w, h = objet["video_bbox_px"]
                ballons[frame["frame_index"]] = (x + w / 2, y + h / 2)
    return ballons


def charger_verite(match, dossier=DOSSIER):
    """Vérité au pixel d'un match, tous lots réunis : {image: (x, y)}.

    Lots : `<match>.json` (1er tirage), puis `<match>_<lot>.json`.
    """
    verite = {}
    for chemin in sorted(Path(dossier).glob(f"{match}*.json")):
        brut = json.loads(chemin.read_text(encoding="utf-8"))
        verite.update({int(k): tuple(v) for k, v in brut["ballon_px"].items()})
    return verite


def main():
    parseur = argparse.ArgumentParser()
    sous = parseur.add_subparsers(dest="action", required=True)
    construire = sous.add_parser("construire")
    construire.add_argument("--match", required=True)
    construire.add_argument("--candidats", required=True)
    construire.add_argument("--lot", default="", help="suffixe du lot (vide = 1er tirage)")
    resultat = sous.add_parser("resultat")
    resultat.add_argument("chemin")
    resultat.add_argument("--match", required=True)
    args = parseur.parse_args()

    if args.action == "construire":
        suffixe = f"_{args.lot}" if args.lot else ""
        notes = lire_notes(DOSSIER / f"notes_{args.match}{suffixe}.txt")
        fiches = json.loads(Path(args.candidats).read_text(encoding="utf-8"))["images"]
        verite = construire_verite(notes, fiches)
        sortie = DOSSIER / f"{args.match}{suffixe}.json"
        contenu = {
            "match": args.match,
            "images_tirees": len(fiches),
            "note": "positions du ballon en pixels (centre), annotées à la main sur planches",
            "ballon_px": {str(k): v for k, v in sorted(verite.items())},
        }
        texte = json.dumps(contenu, indent=1, ensure_ascii=False) + "\n"
        sortie.write_text(texte, encoding="utf-8")
        print(len(verite), "images avec ballon sur", len(fiches), "->", sortie)
    else:
        donnees = json.loads(Path(args.chemin).read_text(encoding="utf-8"))
        verite = charger_verite(args.match)
        bilan = {
            "tous": comparer(verite, ballons_du_resultat(donnees)),
            "detectes": comparer(verite, ballons_du_resultat(donnees, ("detected",))),
        }
        print(json.dumps(bilan))


if __name__ == "__main__":
    main()
