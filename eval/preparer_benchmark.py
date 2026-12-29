"""Prépare des vidéos jamais vues pour `eval/benchmark.py`, avec leur vérité au bon format (29/12).

Deux sources, en plus des deuxièmes mi-temps de SoccerTrack v2 (`eval/telecharger_benchmark.sh`) :

- `alfheim` : Alfheim (Simula), matchs Tromsø – Strømsgodset (2013-11-03) et Tromsø – Anzhi
  (2013-11-07). Panorama fixe de tout le terrain, 4450 x 2000, 25 im/s, en segments de 3 s ;
  positions des joueurs de Tromsø au capteur ZXY (20 Hz, mètres, origine au coin). Autre
  installation de caméras que le match contre Tottenham déjà regardé. Recherche non commerciale
  seulement ; interdit de réidentifier les joueurs ou d'établir des profils de joueurs ou de clubs.
  Écrit `<nom>.mp4` et `<nom>.positions.txt` (« image piste x y », une seule équipe).
- `issia` : ISSIA-CNR Soccer (recherche non commerciale en traitement vidéo, citer D'Orazio et al.,
  2009), 6 caméras fixes Full HD à 25 im/s, chacune sur une partie du terrain. Ballon corrigé et
  calibration d'ISSIA-3D (Gutiérrez-Pérez et Agudo, 2025, github.com/mguti97/SoccerNet-v3D).
  Vérifié le 29/12 : la vérité tombe sur le ballon sans décalage d'images, et les vidéos des
  caméras 2 et 6 sont retournées (elles sont remises à l'endroit ici). Écrit `issia_cam<k>.mp4`,
  `issia_cam<k>.ballon.txt` et `configs/matchs/issia_cam<k>.yaml` (points de calibration
  projetés avec la caméra d'ISSIA-3D : sans eux, `run.py` refuse ces vues partielles).

Exemples (sur le serveur, depuis la racine du dépôt) :
    python eval/preparer_benchmark.py alfheim 2013-11-03 --nom alfheim_stromsgodset_1 \
        --sortie donnees/benchmark_videos --debut-s 180 --minutes 10
    python eval/preparer_benchmark.py issia donnees/externes/issia --sortie donnees/benchmark_videos
"""

import argparse
import csv
import json
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np

RACINE = Path(__file__).resolve().parents[1]
ALFHEIM = "https://datasets.simula.no/downloads/alfheim"
ZXY = {"2013-11-03": "tromso_stromsgodset", "2013-11-07": "tromso_anji"}
IMAGES_PAR_SEGMENT = 75  # 3 s à 25 im/s (fiche d'Alfheim, vérifié avec ffprobe)
FPS_ALFHEIM = 25.0
ECART_MAX_S = 0.15  # position ZXY gardée si un relevé est à moins de 0,15 s de l'image
MARGE_M = 3.0  # positions hors du terrain plus loin que ça (banc, échauffement) écartées
CAMERAS_RETOURNEES = (2, 6)  # README d'ISSIA-3D, vérifié sur les vidéos le 29/12
TERRAIN = (105.0, 68.0)
# datasets.simula.no n'envoie pas ce certificat intermédiaire : Windows le retrouve seul, curl sous
# Linux non (erreur 60, vérifié le 29/12). Il est contrôlé par la racine Sectigo R46 de certifi.
INTERMEDIAIRE = "http://crt.sectigo.com/SectigoPublicServerAuthenticationCADVR36.crt"


def outil_ffmpeg():
    """Chemin de ffmpeg : celui du système, sinon celui de `imageio-ffmpeg`."""
    chemin = shutil.which("ffmpeg")
    if chemin:
        return chemin
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        sys.exit("ffmpeg introuvable : installer ffmpeg, ou `pip install imageio-ffmpeg`.")


def certificats(dossier=RACINE / "donnees/cache"):
    """Autorités de certifi plus l'intermédiaire que datasets.simula.no oublie d'envoyer."""
    import ssl

    import certifi

    chemin = Path(dossier) / "autorites_simula.pem"
    if not chemin.exists():
        der = subprocess.run(
            ["curl", "-sSfL", "--retry", "3", INTERMEDIAIRE], check=True, capture_output=True
        ).stdout
        chemin.parent.mkdir(parents=True, exist_ok=True)
        texte = Path(certifi.where()).read_text(encoding="ascii")
        chemin.write_text(texte + "\n" + ssl.DER_cert_to_PEM_cert(der), encoding="ascii")
    return chemin


def curl(url, *options):
    """Commande curl ; pour Alfheim, avec la chaîne de certificats complétée."""
    commande = ["curl", "-sSfL", "--retry", "3", *options]
    if url.startswith(ALFHEIM):
        commande += ["--cacert", str(certificats())]
    return [*commande, url]


def telecharger(url, sortie):
    """Télécharge avec curl, une seule fois."""
    sortie = Path(sortie)
    if sortie.exists() and sortie.stat().st_size > 0:
        return sortie
    sortie.parent.mkdir(parents=True, exist_ok=True)
    partiel = sortie.with_name(sortie.name + ".partiel")
    subprocess.run(curl(url, "-o", str(partiel)), check=True)
    partiel.rename(sortie)
    return sortie


def heure_segment(nom):
    """Heure de début d'un segment d'Alfheim, d'après son nom (`0035_2013-11-03 18:01:12.79`)."""
    date = re.search(r"_(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)\.(\d+)", nom)
    if date is None:
        raise ValueError(f"nom de segment inattendu : {nom}")
    secondes = float("0." + date.group(2))
    return datetime.strptime(date.group(1), "%Y-%m-%d %H:%M:%S").timestamp() + secondes


def segments_alfheim(match, mi_temps):
    """Noms des segments du panorama d'une mi-temps, dans l'ordre."""
    moitie = "First%20Half" if mi_temps == 1 else "Second%20Half"
    page = subprocess.run(
        curl(f"{ALFHEIM}/{match}/{moitie}/panorama/"), check=True, capture_output=True, text=True
    ).stdout
    noms = sorted(set(re.findall(r"\d{4}_\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d+\.h264", page)))
    return [f"{ALFHEIM}/{match}/{moitie}/panorama/{nom.replace(' ', '%20')}" for nom in noms], noms


def heures_images(noms):
    """Heure de chaque image, segment par segment (les segments ne durent pas exactement 3 s)."""
    return np.concatenate(
        [heure_segment(nom) + np.arange(IMAGES_PAR_SEGMENT) / FPS_ALFHEIM for nom in noms]
    )


def lire_zxy(chemin):
    """Relevés ZXY : {capteur: (heures (n,), positions (n, 2))}, triés par heure."""
    par_capteur = {}
    with open(chemin, encoding="utf-8") as f:
        for ligne in csv.reader(f):
            if len(ligne) < 4:
                continue
            texte = ligne[0].strip('"')
            format_ = "%Y-%m-%d %H:%M:%S.%f" if "." in texte else "%Y-%m-%d %H:%M:%S"
            heure = datetime.strptime(texte, format_).timestamp()
            par_capteur.setdefault(int(ligne[1]), []).append(
                (heure, float(ligne[2]), float(ligne[3]))
            )
    zxy = {}
    for capteur, releves in par_capteur.items():
        releves = np.array(sorted(releves))
        zxy[capteur] = (releves[:, 0], releves[:, 1:])
    return zxy


def positions_aux_images(zxy, heures, terrain=TERRAIN, marge=MARGE_M, ecart_max=ECART_MAX_S):
    """Position de chaque capteur à chaque image, interpolée entre les relevés.

    Returns
    -------
    np.ndarray
        Lignes (image, capteur, x, y), images à partir de 0.
    """
    lignes = []
    for capteur, (temps, positions) in sorted(zxy.items()):
        proche = np.abs(temps[np.clip(np.searchsorted(temps, heures), 0, len(temps) - 1)] - heures)
        avant = np.abs(
            temps[np.clip(np.searchsorted(temps, heures) - 1, 0, len(temps) - 1)] - heures
        )
        valide = np.minimum(proche, avant) <= ecart_max
        x = np.interp(heures, temps, positions[:, 0])
        y = np.interp(heures, temps, positions[:, 1])
        dedans = (x > -marge) & (x < terrain[0] + marge) & (y > -marge) & (y < terrain[1] + marge)
        for image in np.flatnonzero(valide & dedans):
            lignes.append((image, capteur, x[image], y[image]))
    return np.array(lignes, dtype=float).reshape(-1, 4)


def ecrire_positions(chemin, lignes, entete):
    """Écrit la vérité « image piste x y » (mètres, origine au coin), triée par image."""
    lignes = lignes[np.lexsort((lignes[:, 1], lignes[:, 0]))]
    np.savetxt(chemin, lignes, fmt=["%d", "%d", "%.3f", "%.3f"], header=entete)


def preparer_alfheim(args):
    """Panorama d'un extrait d'Alfheim et positions ZXY des joueurs de Tromsø."""
    urls, noms = segments_alfheim(args.match, args.mi_temps)
    premier = int(args.debut_s // 3)
    nombre = int(args.minutes * 60 // 3)
    urls, noms = urls[premier : premier + nombre], noms[premier : premier + nombre]
    if not urls:
        sys.exit(f"Aucun segment après {args.debut_s} s dans cette mi-temps.")
    sortie = Path(args.sortie)
    sortie.mkdir(parents=True, exist_ok=True)
    cache = RACINE / "donnees/externes/alfheim" / args.match
    moitie = "first" if args.mi_temps == 1 else "second"
    zxy_url = f"{ALFHEIM}/{args.match}/zxy/{args.match}_{ZXY[args.match]}_{moitie}.csv"
    zxy = lire_zxy(telecharger(zxy_url, cache / Path(zxy_url).name))

    video = sortie / f"{args.nom}.mp4"
    with tempfile.TemporaryDirectory() as dossier:
        brut = Path(dossier) / "panorama.h264"
        with open(brut, "wb") as f:
            for numero, (url, nom) in enumerate(zip(urls, noms, strict=True), 1):
                print(f"\rsegment {numero}/{len(urls)}", end="", flush=True)
                f.write(telecharger(url, cache / "panorama" / nom.replace(":", "-")).read_bytes())
        print()
        commande = [outil_ffmpeg(), "-nostdin", "-y", "-loglevel", "error"]
        commande += ["-framerate", str(FPS_ALFHEIM), "-i", str(brut), "-c", "copy", str(video)]
        subprocess.run(commande, check=True)

    lignes = positions_aux_images(zxy, heures_images(noms))
    entete = (
        f"une_equipe recaler | Alfheim {args.match}, mi-temps {args.mi_temps}, depuis {noms[0]} : "
        "joueurs de Tromsø au capteur ZXY, mètres, origine au coin (image piste x y)"
    )
    ecrire_positions(sortie / f"{args.nom}.positions.txt", lignes, entete)
    print(f"{video} : {len(noms) * IMAGES_PAR_SEGMENT} images, {len(lignes)} positions")


def projeter(camera, points):
    """Points du terrain (n, 3) en pixels, caméra d'ISSIA-3D (format SoccerNet).

    Repère de SoccerNet : origine au centre du terrain, z vers le bas.

    Returns
    -------
    tuple of np.ndarray
        Pixels (n, 2) et profondeur (n,) : un point derrière la caméra a une profondeur négative.
    """
    focales = (camera["x_focal_length"], camera["y_focal_length"])
    centre = camera["principal_point"]
    k = np.array([[focales[0], 0, centre[0]], [0, focales[1], centre[1]], [0, 0, 1]])
    r = np.array(camera["rotation_matrix"])
    q = (k @ r @ (np.asarray(points, float) - np.array(camera["position_meters"])).T).T
    return q[:, :2] / q[:, 2:3], q[:, 2]


def points_calibration(camera, taille, pas=(7.5, 6.8), terrain=TERRAIN):
    """Points [x_m, y_m, colonne, ligne] visibles dans l'image, pour `configs/matchs/`.

    Une grille sur tout le terrain, projetée avec la caméra d'ISSIA-3D ; mètres ramenés à
    l'origine au coin, comme ailleurs dans le dépôt. Une caméra de l'autre côté du terrain (y < 0
    dans le repère de SoccerNet : caméras 2, 4 et 6) voit le terrain tourné d'un demi-tour :
    sans cela, `ajuster_camera` se trompe de 13 à 28 px ; avec, 0,04 px (essai du 29/12).
    """
    longueur, largeur = terrain
    xs = np.arange(-longueur / 2, longueur / 2 + 1e-6, pas[0])
    ys = np.arange(-largeur / 2, largeur / 2 + 1e-6, pas[1])
    grille = np.array([(x, y, 0.0) for x in xs for y in ys])
    pixels, profondeur = projeter(camera, grille)
    visibles = (
        (profondeur > 0)
        & (pixels[:, 0] >= 0)
        & (pixels[:, 0] < taille[0])
        & (pixels[:, 1] >= 0)
        & (pixels[:, 1] < taille[1])
    )
    metres = grille[visibles, :2] + np.array([longueur / 2, largeur / 2])
    if camera["position_meters"][1] < 0:
        metres = np.array([longueur, largeur]) - metres
    return [
        [round(float(x), 2), round(float(y), 2), round(float(c), 1), round(float(lg), 1)]
        for (x, y), (c, lg) in zip(metres, pixels[visibles], strict=True)
    ]


def ballon_issia(chemin_csv, camera):
    """Lignes (image, x, y) du ballon d'une caméra dans ISSIA-3D.csv."""
    with open(chemin_csv, encoding="utf-8") as f:
        lignes = [
            (int(rang["frame"]), float(rang[f"x_cam{camera}"]), float(rang[f"y_cam{camera}"]))
            for rang in csv.DictReader(f)
            if rang.get(f"x_cam{camera}")
        ]
    return np.array(lignes, dtype=float).reshape(-1, 3)


def taille_video(chemin):
    """(largeur, hauteur) d'une vidéo."""
    import cv2

    video = cv2.VideoCapture(str(chemin))
    taille = (int(video.get(cv2.CAP_PROP_FRAME_WIDTH)), int(video.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    video.release()
    return taille


def preparer_issia(args):
    """Vidéos, vérité ballon et config de calibration des 6 caméras d'ISSIA."""
    source = Path(args.source)
    calibration = json.loads((source / "issia_calibration.json").read_text(encoding="utf-8"))
    sortie = Path(args.sortie)
    sortie.mkdir(parents=True, exist_ok=True)
    matchs = Path(args.configs)
    matchs.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(source / "Sequences.zip") as archive, tempfile.TemporaryDirectory() as tmp:
        for fiche in archive.infolist():
            camera = int(re.search(r"ID-(\d)", fiche.filename).group(1))
            nom = f"issia_cam{camera}"
            brut = Path(archive.extract(fiche, tmp))
            commande = [outil_ffmpeg(), "-nostdin", "-y", "-loglevel", "error", "-i", str(brut)]
            if camera in CAMERAS_RETOURNEES:
                commande += ["-vf", "hflip"]
            commande += ["-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p"]
            subprocess.run([*commande, str(sortie / f"{nom}.mp4")], check=True)
            brut.unlink()
            taille = taille_video(sortie / f"{nom}.mp4")
            ballon = ballon_issia(source / "ISSIA-3D.csv", camera)
            np.savetxt(sortie / f"{nom}.ballon.txt", ballon, fmt=["%d", "%.1f", "%.1f"])
            points = points_calibration(calibration[f"cam{camera}"], taille)
            texte = (
                f"# ISSIA-CNR, caméra {camera} : points projetés avec la calibration d'ISSIA-3D\n"
                "# (eval/preparer_benchmark.py). Vue partielle : pas de calibration automatique.\n"
                "calibration:\n  type: points\n"
                f"  taille: [{taille[0]}, {taille[1]}]\n"
                f"  points: {json.dumps(points)}\n"
            )
            (matchs / f"{nom}.yaml").write_text(texte, encoding="utf-8")
            print(f"{nom} : {len(ballon)} ballons annotés, {len(points)} points de calibration")


def main():
    parseur = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sous = parseur.add_subparsers(dest="source_", required=True)
    alfheim = sous.add_parser("alfheim", help="extrait d'un match d'Alfheim et positions ZXY")
    alfheim.add_argument("match", choices=sorted(ZXY))
    alfheim.add_argument("--nom", required=True, help="nom de la vidéo écrite")
    alfheim.add_argument("--sortie", default="donnees/benchmark_videos")
    alfheim.add_argument("--mi-temps", type=int, choices=(1, 2), default=1)
    alfheim.add_argument("--debut-s", type=float, default=180.0, help="début dans la mi-temps")
    alfheim.add_argument("--minutes", type=float, default=10.0)
    issia = sous.add_parser("issia", help="6 caméras d'ISSIA, vérité ballon d'ISSIA-3D")
    issia.add_argument(
        "source", help="dossier avec Sequences.zip, ISSIA-3D.csv, issia_calibration.json"
    )
    issia.add_argument("--sortie", default="donnees/benchmark_videos")
    issia.add_argument("--configs", default=str(RACINE / "configs/matchs"), help="configs des vues")
    args = parseur.parse_args()
    if args.source_ == "alfheim":
        preparer_alfheim(args)
    else:
        preparer_issia(args)


if __name__ == "__main__":
    main()
