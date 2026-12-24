"""Vidéo de contrôle à partir d'un result.json : image annotée en haut, terrain 2D en bas.

Exemple :
    python eval/rendu_video.py eval/resultats/<essai>.json [--verite] [--sortie x.mp4]

--verite ajoute sur le terrain les positions GSR (points gris) pour comparer.
--analyse ajoute le porteur du ballon, les passes et la possession (voir analyser.py).
La vidéo contient des images du dataset : elle reste dans donnees/rendus/ (ignoré par Git),
on ne la diffuse pas.
"""

import argparse
import sys
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import yaml

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE))
from eval.chargeurs import charger_gsr, infos_extrait, lire_json  # noqa: E402

# Couleurs (BGR)
# Mêmes couleurs que dans le rapport : équipe A en bleu, équipe B en orange (ordre BGR)
COULEURS_EQUIPES = {"home": (255, 150, 60), "away": (40, 120, 255), None: (200, 200, 200)}
COULEUR_ARBITRE = (0, 230, 255)
COULEUR_BALLON = (255, 0, 255)
COULEUR_VERITE = (150, 150, 150)
BLANC = (235, 235, 235)
VERT = (40, 110, 40)

LARGEUR_VIDEO = 1920  # largeur de la vidéo produite, en pixels
ECHELLE = 12  # pixels par mètre sur le terrain 2D
MARGE = 40  # pixels autour du terrain
TRAINE = 25  # longueur de la traîne sur le terrain, en images (1 s)
NOMS_EQUIPES = {"home": "Equipe A", "away": "Equipe B"}  # police d'OpenCV sans accents
NOMS_ACTIONS = {
    "pass": "passe",
    "shot": "TIR",
    "goal": "BUT",
    "recovery": "recuperation",
    "ball_out": "sortie",
}
NOMS_REMISES = {"throw_in": "touche", "corner": "corner", "goal_kick": "6 metres"}


def couleur_objet(objet):
    """Couleur d'un objet du result.json.

    Parameters
    ----------
    objet : dict
        Objet d'une frame (joueur, arbitre ou ballon).

    Returns
    -------
    tuple of int
        Couleur BGR.
    """
    if objet["type"] == "ball":
        return COULEUR_BALLON
    if objet["type"] == "referee":
        return COULEUR_ARBITRE
    return COULEURS_EQUIPES.get(objet["team"], COULEURS_EQUIPES[None])


def vers_pixels(x_m, y_m):
    """Position terrain (mètres, origine au coin) -> pixel du dessin du terrain.

    Parameters
    ----------
    x_m, y_m : float
        Position en mètres.

    Returns
    -------
    tuple of int
        (colonne, ligne) dans l'image du terrain.
    """
    return int(MARGE + x_m * ECHELLE), int(MARGE + y_m * ECHELLE)


def dessiner_terrain(longueur, largeur):
    """Dessine un terrain vert avec ses lignes principales.

    Parameters
    ----------
    longueur, largeur : float
        Dimensions du terrain, en mètres.

    Returns
    -------
    np.ndarray
        Image BGR du terrain.
    """
    hauteur_px = int(largeur * ECHELLE) + 2 * MARGE
    largeur_px = int(longueur * ECHELLE) + 2 * MARGE
    terrain = np.full((hauteur_px, largeur_px, 3), VERT, dtype=np.uint8)

    cv2.rectangle(terrain, vers_pixels(0, 0), vers_pixels(longueur, largeur), BLANC, 2)
    cv2.line(terrain, vers_pixels(longueur / 2, 0), vers_pixels(longueur / 2, largeur), BLANC, 2)
    rayon_rond_central = int(9.15 * ECHELLE)
    cv2.circle(terrain, vers_pixels(longueur / 2, largeur / 2), rayon_rond_central, BLANC, 2)

    # Surfaces de réparation (16,5 x 40,32 m) et de but (5,5 x 18,32 m), des deux côtés
    for ligne_de_but, sens in ((0, 1), (longueur, -1)):
        for profondeur, largeur_surface in ((16.5, 40.32), (5.5, 18.32)):
            y0 = (largeur - largeur_surface) / 2
            coin_1 = vers_pixels(ligne_de_but, y0)
            coin_2 = vers_pixels(ligne_de_but + sens * profondeur, y0 + largeur_surface)
            cv2.rectangle(terrain, coin_1, coin_2, BLANC, 2)
    return terrain


def ecrire_texte(image, texte, position, taille=0.5, couleur=(255, 255, 255)):
    """Écrit une ligne de texte, coin bas gauche en `position`."""
    cv2.putText(image, texte, position, cv2.FONT_HERSHEY_SIMPLEX, taille, couleur, 1, cv2.LINE_AA)


def dessiner_actions(terrain, analyse, numero, fps):
    """Flèche des passes et des tirs des 2 dernières secondes, pointillé absent si ratée."""
    for action in analyse["events"]:
        age = numero - action["frame_index"]
        if not 0 <= age <= 2 * fps or action["type"] not in ("pass", "shot"):
            continue
        couleur = COULEURS_EQUIPES[action["team"]]
        depart = vers_pixels(*action["position_m"])
        if action["type"] == "shot":
            cv2.circle(terrain, depart, 16, BLANC, 3, cv2.LINE_AA)
        elif numero >= action["end_frame_index"] or age > 0.4 * fps:
            epaisseur = 3 if action["completed"] else 1
            arrivee = vers_pixels(*action["end_position_m"])
            cv2.arrowedLine(terrain, depart, arrivee, couleur, epaisseur, cv2.LINE_AA, 0, 0.05)


def nom_court(identifiant, maillots):
    """Numéro de maillot s'il a été lu, sinon « ? » et l'identifiant du suivi."""
    if identifiant in maillots:
        return str(maillots[identifiant]["number"])
    return f"?{identifiant.split('_')[-1]}"


def dessiner_bilan(bas, analyse, numero, fps, maillots):
    """Possession et passes depuis le début (à gauche), dernières actions (à droite)."""
    images = {"home": 0, "away": 0}
    for morceau in analyse["possession"]:
        duree = min(numero, morceau["end_frame"]) - morceau["start_frame"] + 1
        images[morceau["team"]] += max(duree, 0)
    passees = [e for e in analyse["events"] if e["frame_index"] <= numero]
    total = max(sum(images.values()), 1)
    for rang, equipe in enumerate(("home", "away")):
        y, couleur = 60 + 150 * rang, COULEURS_EQUIPES[equipe]
        passes = [e for e in passees if e["type"] == "pass" and e["team"] == equipe]
        reussies = sum(e["completed"] for e in passes)
        part = images[equipe] / total
        ecrire_texte(bas, NOMS_EQUIPES[equipe], (20, y), 0.7, couleur)
        ecrire_texte(bas, f"possession {part:.0%}", (20, y + 30))
        cv2.rectangle(bas, (20, y + 40), (20 + int(230 * part), y + 52), couleur, -1)
        ecrire_texte(bas, f"passes {reussies}/{len(passes)}", (20, y + 78))
    notees = [e for e in passees if e["type"] in NOMS_ACTIONS][-12:]
    for rang, action in enumerate(reversed(notees)):
        secondes = action["frame_index"] / fps
        nom = NOMS_REMISES.get(action.get("set_piece")) or NOMS_ACTIONS[action["type"]]
        texte = f"{int(secondes // 60)}:{int(secondes % 60):02d} {nom}"
        if action["type"] == "pass":
            texte += f" {nom_court(action['player'], maillots)} > "
            texte += nom_court(action["receiver"], maillots) if action["receiver"] else "dehors"
            texte += "" if action["completed"] else " (ratee)"
        elif action["player"]:
            texte += f" {nom_court(action['player'], maillots)}"
        couleur = COULEURS_EQUIPES[action["team"]]
        ecrire_texte(bas, texte, (bas.shape[1] - 270, 60 + 28 * rang), 0.5, couleur)


def main():
    parseur = argparse.ArgumentParser()
    parseur.add_argument("resultat")
    parseur.add_argument("--video", help="vidéo source (par défaut : celle de eval/videos.yaml)")
    parseur.add_argument("--verite", action="store_true", help="ajoute les positions GSR")
    parseur.add_argument("--analyse", help="<essai>.analyse.json : actions et possession")
    parseur.add_argument("--fin", type=int, help="nombre d'images à rendre (défaut : toutes)")
    parseur.add_argument("--sortie")
    args = parseur.parse_args()

    resultat = lire_json(args.resultat)
    metadata = resultat["metadata"]
    longueur = metadata["pitch_dimensions_m"]["length"]
    largeur = metadata["pitch_dimensions_m"]["width"]
    with open(RACINE / "eval/videos.yaml", encoding="utf-8") as f:
        videos = yaml.safe_load(f)
    # Un match hors de eval/videos.yaml se rend avec --video, sans --verite
    extrait = None
    if args.verite or not args.video:
        extrait = infos_extrait(videos, metadata["video_id"])
    chemin_video = args.video or str(RACINE / extrait["source"])
    if args.sortie:
        sortie = Path(args.sortie)
    else:
        sortie = RACINE / "donnees/rendus" / (Path(args.resultat).stem + ".mp4")
    sortie.parent.mkdir(parents=True, exist_ok=True)

    analyse = lire_json(args.analyse) if args.analyse else None
    porteurs = {}  # {image: joueur qui a le ballon}
    for possession in analyse["on_ball"] if analyse else []:
        for numero in range(possession["start_frame"], possession["end_frame"] + 1):
            porteurs[numero] = possession["player"]

    maillots = resultat.get("shirt_numbers", {})
    frames = resultat["frames"][: args.fin]
    debut = frames[0]["frame_index"]
    fin = frames[-1]["frame_index"] + 1
    gsr = {}
    if args.verite:
        gsr = charger_gsr(str(RACINE / extrait["gsr_compact"]), debut, fin)

    fond = dessiner_terrain(longueur, largeur)
    video = cv2.VideoCapture(chemin_video)
    largeur_source = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
    hauteur_source = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
    echelle_video = LARGEUR_VIDEO / largeur_source
    # Les encodeurs vidéo veulent des dimensions paires
    hauteur_haut = int(round(hauteur_source * echelle_video / 2)) * 2
    hauteur_bas = fond.shape[0] + fond.shape[0] % 2
    ecrivain = cv2.VideoWriter(
        str(sortie),
        cv2.VideoWriter_fourcc(*"mp4v"),
        metadata["fps"],
        (LARGEUR_VIDEO, hauteur_haut + hauteur_bas),
    )

    traines = {}  # {id: dernières positions sur le dessin du terrain}
    video.set(cv2.CAP_PROP_POS_FRAMES, debut)
    for frame in frames:
        ok, image = video.read()
        if not ok:
            break
        numero = frame["frame_index"]
        haut = cv2.resize(image, (LARGEUR_VIDEO, hauteur_haut), interpolation=cv2.INTER_AREA)
        bas = np.zeros((hauteur_bas, LARGEUR_VIDEO, 3), dtype=np.uint8)
        terrain = fond.copy()

        # Vérité GSR en gris (repère centre -> repère coin)
        if numero in gsr:
            for x, y in gsr[numero][:, 9:11]:
                point = vers_pixels(x + longueur / 2, y + largeur / 2)
                cv2.circle(terrain, point, 7, COULEUR_VERITE, -1)

        vus = set()
        for objet in frame["objects"]:
            couleur = couleur_objet(objet)
            est_ballon = objet["type"] == "ball"

            # Boîte sur l'image du match
            x, y, w, h = np.array(objet["video_bbox_px"]) * echelle_video
            cv2.rectangle(haut, (int(x), int(y)), (int(x + w), int(y + h)), couleur, 1)
            porte = porteurs.get(numero) == objet["id"]
            if porte:
                pieds = (int(x + w / 2), int(y + h))
                cv2.ellipse(haut, pieds, (int(w), int(w / 2)), 0, 0, 360, BLANC, 2, cv2.LINE_AA)
            numero_piste = nom_court(objet["id"], maillots)
            if not est_ballon:
                cv2.putText(
                    haut,
                    numero_piste,
                    (int(x), int(y) - 2),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.35,
                    couleur,
                    1,
                )

            # Point et traîne sur le terrain
            position = objet.get("position_m")
            if position is None or not np.all(np.isfinite(position)):
                continue
            vus.add(objet["id"])
            if objet["id"] not in traines:
                traines[objet["id"]] = deque(maxlen=TRAINE)
            traine = traines[objet["id"]]
            traine.append(vers_pixels(position[0], position[1]))
            if len(traine) > 1:
                cv2.polylines(terrain, [np.array(traine, dtype=np.int32)], False, couleur, 1)
            if est_ballon:
                rayon = 5
            else:
                rayon = 8
            cv2.circle(terrain, traine[-1], rayon, couleur, -1)
            cv2.circle(terrain, traine[-1], rayon, (0, 0, 0), 1)
            if porte:
                cv2.circle(terrain, traine[-1], 13, BLANC, 2, cv2.LINE_AA)
            if not est_ballon:
                position_texte = (traine[-1][0] + 9, traine[-1][1] - 6)
                cv2.putText(
                    terrain,
                    numero_piste,
                    position_texte,
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.4,
                    (255, 255, 255),
                    1,
                )

        # Piste perdue : on efface sa traîne
        for identifiant in list(traines):
            if identifiant not in vus:
                del traines[identifiant]

        if analyse:
            dessiner_actions(terrain, analyse, numero, metadata["fps"])
            dessiner_bilan(bas, analyse, numero, metadata["fps"], maillots)
        x0 = (LARGEUR_VIDEO - terrain.shape[1]) // 2
        bas[: terrain.shape[0], x0 : x0 + terrain.shape[1]] = terrain
        legende = f"{metadata['video_id']}  image {numero}  t={numero / metadata['fps']:.1f}s  "
        legende += "bleu/orange = equipes, jaune = arbitre, magenta = ballon"
        if gsr:
            legende += ", gris = verite GSR"
        cv2.putText(
            bas,
            legende,
            (10, hauteur_bas - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
        )
        ecrivain.write(np.vstack([haut, bas]))

    video.release()
    ecrivain.release()
    print(sortie)


if __name__ == "__main__":
    main()
