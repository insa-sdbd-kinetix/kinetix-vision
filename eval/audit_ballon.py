"""Audit du ballon rendu par le pipeline, image par image, à l'œil (SCRUM-203).

La vérité au pixel (`verite_pixel.py`) ne contient que des images où le ballon a été trouvé
autour de la position SoccerTrack : elle compte peu d'images où le ballon est caché ou
interpolé. Ici, on part du résultat du pipeline : pour des images tirées au hasard sur tout
le clip, et d'autres tirées parmi les images interpolées ou sans ballon, on dessine une
vignette autour du ballon rendu (crochets magenta) avec les candidats de détecteurs à faible
seuil (crochets cyan numérotés). Une personne note ensuite chaque image :

- `P` : le ballon rendu est le bon ;
- `k` : le ballon est le candidat k ;
- `M x y` : ballon vu en (x, y), valeurs lues sur les règles de la vignette ;
- `0` : ballon absent de la vignette (le ballon rendu, s'il y en a un, est faux) ;
- `?` : impossible à dire (image exclue).

`comparer` relit ces notes pour un autre résultat du même clip : la position vraie est
connue pour P, k et M ; pour 0, on sait seulement que le ballon n'est pas dans la vignette.

Exemples :
    python eval/audit_ballon.py planches --resultat eval/resultats/<essai>.json \
        --match 128057 --detecteur v3s=donnees/modeles/essais/v3s_e6.pt --sortie <dossier>
    python eval/audit_ballon.py comparer <dossier> eval/resultats/<autre essai>.json
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

VIGNETTE = (480, 240)  # largeur, hauteur de la zone découpée, en pixels d'origine
ECHELLE = 2  # agrandissement à l'affichage
COLONNES, LIGNES = 2, 4
REGLE = 30  # largeur des règles graduées, en pixels affichés
TOLERANCE_PX = 12.0
N_CANDIDATS = 9


def ballons_du_resultat(resultat):
    """{image: (x, y, état)} du ballon rendu (centre de la boîte)."""
    ballons = {}
    for frame in resultat["frames"]:
        for objet in frame["objects"]:
            if objet["type"] == "ball":
                x, y, w, h = objet["video_bbox_px"]
                ballons[frame["frame_index"]] = (x + w / 2, y + h / 2, objet["state"])
    return ballons


def tirer_images(ballons, images, n_hasard, n_trous, graine):
    """Images au hasard sur tout le clip, plus des images interpolées ou sans ballon."""
    rng = np.random.default_rng(graine)
    images = np.asarray(sorted(images))
    hasard = set(rng.choice(images, min(n_hasard, len(images)), replace=False).tolist())
    trous = [i for i in images if i not in hasard and ballons.get(i, (0, 0, "x"))[2] != "detected"]
    if trous:
        hasard |= set(rng.choice(trous, min(n_trous, len(trous)), replace=False).tolist())
    return sorted(int(i) for i in hasard)


def centre_vignette(image, ballons):
    """Ballon rendu, sinon le dernier ballon connu (avant, puis après)."""
    if image in ballons:
        return ballons[image][:2]
    connues = np.array(sorted(ballons))
    if len(connues) == 0:
        return None
    k = int(np.argmin(np.abs(connues - image)))
    return ballons[int(connues[k])][:2]


def fusionner(candidats, rayon=6.0):
    """Regroupe les candidats proches (x, y, conf, nom), le plus confiant d'abord."""
    groupes = []
    for x, y, conf, nom in sorted(candidats, key=lambda c: -c[2]):
        for g in groupes:
            if np.hypot(g["x"] - x, g["y"] - y) < rayon:
                g["noms"].append(nom)
                break
        else:
            groupes.append({"x": float(x), "y": float(y), "conf": float(conf), "noms": [nom]})
    return groupes


def crochets(image, cx, cy, demi, couleur, epaisseur=2):
    """Coins d'un carré autour de (cx, cy) : le centre reste visible."""
    bras = max(demi // 2, 3)
    for sx in (-1, 1):
        for sy in (-1, 1):
            x, y = int(cx + sx * demi), int(cy + sy * demi)
            cv2.line(image, (x, y), (x - sx * bras, y), couleur, epaisseur)
            cv2.line(image, (x, y), (x, y - sy * bras), couleur, epaisseur)


def dessiner(image, numero, etat, origine, point, groupes):
    """Vignette agrandie, règles graduées, ballon rendu et candidats."""
    x0, y0 = origine
    w, h = VIGNETTE
    zone = image[y0 : y0 + h, x0 : x0 + w]
    zone = cv2.resize(zone, (w * ECHELLE, h * ECHELLE), interpolation=cv2.INTER_CUBIC)
    toile = np.full((h * ECHELLE + REGLE, w * ECHELLE + REGLE, 3), 40, np.uint8)
    toile[REGLE:, REGLE:] = zone
    for v in range(0, w * ECHELLE, 60):
        cv2.line(toile, (REGLE + v, REGLE - 6), (REGLE + v, REGLE), (255, 255, 255), 1)
        if v % 120 == 0:
            cv2.putText(toile, str(v), (REGLE + v + 2, 12), 0, 0.35, (255, 255, 255), 1)
    for v in range(0, h * ECHELLE, 60):
        cv2.line(toile, (REGLE - 6, REGLE + v), (REGLE, REGLE + v), (255, 255, 255), 1)
        if v % 120 == 0:
            cv2.putText(toile, str(v), (1, REGLE + v + 12), 0, 0.35, (255, 255, 255), 1)
    for k, g in enumerate(groupes, start=1):
        cx = REGLE + (g["x"] - x0) * ECHELLE
        cy = REGLE + (g["y"] - y0) * ECHELLE
        crochets(toile, cx, cy, 14, (255, 255, 0), 1)
        cv2.putText(toile, str(k), (int(cx + 14), int(cy - 14)), 0, 0.6, (255, 255, 0), 2)
    if point is not None:
        cx = REGLE + (point[0] - x0) * ECHELLE
        cy = REGLE + (point[1] - y0) * ECHELLE
        crochets(toile, cx, cy, 22, (255, 0, 255), 2)
    cv2.putText(
        toile, f"{numero} {etat}", (REGLE + 4, toile.shape[0] - 8), 0, 0.7, (0, 255, 255), 2
    )
    return toile


def planches(args):
    from ultralytics import YOLO

    from vision.modules.joueurs.joueurs import detecter_tuiles, ids_ballon

    resultat = json.loads(Path(args.resultat).read_text(encoding="utf-8"))
    ballons = ballons_du_resultat(resultat)
    images = [f["frame_index"] for f in resultat["frames"]]
    tirees = tirer_images(ballons, images, args.n_hasard, args.n_trous, args.graine)
    detecteurs = []
    for texte in args.detecteur:
        nom, chemin = texte.split("=", 1)
        modele = YOLO(chemin)
        detecteurs.append((nom, modele, ids_ballon(modele.names)))

    sortie = Path(args.sortie)
    sortie.mkdir(parents=True, exist_ok=True)
    video = cv2.VideoCapture(args.video)
    fiches, vignettes = [], []
    numero = 0
    voulues = set(tirees)
    while numero <= tirees[-1] and video.grab():
        if numero in voulues:
            image = video.retrieve()[1]
            hauteur, largeur = image.shape[:2]
            centre = centre_vignette(numero, ballons) or (largeur / 2, hauteur / 2)
            x0 = int(np.clip(centre[0] - VIGNETTE[0] / 2, 0, largeur - VIGNETTE[0]))
            y0 = int(np.clip(centre[1] - VIGNETTE[1] / 2, 0, hauteur - VIGNETTE[1]))
            zone = image[y0 : y0 + VIGNETTE[1], x0 : x0 + VIGNETTE[0]]
            candidats = []
            for nom, modele, ids in detecteurs:
                boites = detecter_tuiles(
                    modele, zone, 320, 0.3, args.conf, classes={"b": ids}, imgsz=640
                )["b"]
                for x, y, w, h, conf in boites[:, :5]:
                    candidats.append((x0 + x + w / 2, y0 + y + h / 2, conf, nom))
            groupes = fusionner(candidats)[:N_CANDIDATS]
            rendu = ballons.get(numero)
            point = rendu[:2] if rendu else None
            etat = rendu[2] if rendu else "absent"
            vignettes.append(dessiner(image, numero, etat, (x0, y0), point, groupes))
            fiches.append(
                {
                    "image": numero,
                    "origine": [x0, y0],
                    "ballon_rendu": None if point is None else [float(point[0]), float(point[1])],
                    "etat": etat,
                    "candidats": groupes,
                }
            )
        numero += 1
    video.release()

    par_planche = COLONNES * LIGNES
    for k in range(0, len(vignettes), par_planche):
        lot = vignettes[k : k + par_planche]
        lot += [np.zeros_like(vignettes[0])] * (par_planche - len(lot))
        rangs = [np.hstack(lot[r * COLONNES : (r + 1) * COLONNES]) for r in range(LIGNES)]
        cv2.imwrite(str(sortie / f"audit_{k // par_planche:02d}.jpg"), np.vstack(rangs))
    (sortie / "fiches.json").write_text(
        json.dumps({"resultat": args.resultat, "images": fiches}, indent=1) + "\n",
        encoding="utf-8",
    )
    print(len(fiches), "images ->", sortie)


def lire_notes(chemin):
    """{image: "P" | k | (x, y) affichés | 0 | None} ; `?` donne None."""
    notes = {}
    for ligne in Path(chemin).read_text(encoding="utf-8").splitlines():
        morceaux = ligne.split("#")[0].split()
        if not morceaux:
            continue
        image, code = int(morceaux[0]), morceaux[1]
        if code == "P":
            notes[image] = "P"
        elif code == "M":
            notes[image] = (float(morceaux[2]), float(morceaux[3]))
        elif code == "?":
            notes[image] = None
        else:
            notes[image] = int(code)
    return notes


def verite_audit(dossier):
    """{image: (x, y) vrai, ou "absent" (pas dans la vignette)}, à partir des notes."""
    fiches = json.loads((Path(dossier) / "fiches.json").read_text(encoding="utf-8"))["images"]
    notes = lire_notes(Path(dossier) / "notes.txt")
    verite = {}
    for fiche in fiches:
        note = notes.get(fiche["image"])
        x0, y0 = fiche["origine"]
        if note is None:
            continue
        if note == "P":
            verite[fiche["image"]] = tuple(fiche["ballon_rendu"])
        elif isinstance(note, tuple):
            x = x0 + note[0] / ECHELLE
            y = y0 + note[1] / ECHELLE
            verite[fiche["image"]] = (x, y)
        elif note == 0:
            verite[fiche["image"]] = ("absent", x0, y0)
        else:
            c = fiche["candidats"][note - 1]
            verite[fiche["image"]] = (c["x"], c["y"])
    return verite


def comparer_audit(verite, ballons, tolerance=TOLERANCE_PX):
    """Compte les images justes, fausses et manquées d'un résultat sur l'audit.

    Returns
    -------
    dict
        justes, faux (ballon rendu ailleurs), manques (ballon visible, rien de rendu),
        vides_justes (ni ballon visible dans la vignette ni ballon rendu dedans), n.
    """
    compte = {"justes": 0, "faux": 0, "manques": 0, "inconnus": 0, "n": len(verite)}
    for image, vrai in verite.items():
        rendu = ballons.get(image)
        if vrai[0] == "absent":
            _, x0, y0 = vrai
            if rendu is None:
                compte["inconnus"] += 1
                continue
            dedans = x0 <= rendu[0] < x0 + VIGNETTE[0] and y0 <= rendu[1] < y0 + VIGNETTE[1]
            compte["faux" if dedans else "inconnus"] += 1
            continue
        if rendu is None:
            compte["manques"] += 1
        elif np.hypot(rendu[0] - vrai[0], rendu[1] - vrai[1]) <= tolerance:
            compte["justes"] += 1
        else:
            compte["faux"] += 1
    connus = compte["justes"] + compte["faux"] + compte["manques"]
    compte["taux_juste"] = round(compte["justes"] / max(connus, 1), 4)
    return compte


def main():
    parseur = argparse.ArgumentParser()
    sous = parseur.add_subparsers(dest="action", required=True)
    p = sous.add_parser("planches")
    p.add_argument("--resultat", required=True)
    p.add_argument("--video", required=True)
    p.add_argument("--detecteur", action="append", required=True, help="nom=poids.pt")
    p.add_argument("--n-hasard", type=int, default=60)
    p.add_argument("--n-trous", type=int, default=30)
    p.add_argument("--graine", type=int, default=0)
    p.add_argument("--conf", type=float, default=0.01)
    p.add_argument("--sortie", required=True)
    c = sous.add_parser("comparer")
    c.add_argument("dossier")
    c.add_argument("resultats", nargs="+")
    args = parseur.parse_args()
    if args.action == "planches":
        planches(args)
        return
    verite = verite_audit(args.dossier)
    for chemin in args.resultats:
        resultat = json.loads(Path(chemin).read_text(encoding="utf-8"))
        print(Path(chemin).name, comparer_audit(verite, ballons_du_resultat(resultat)))


if __name__ == "__main__":
    main()
