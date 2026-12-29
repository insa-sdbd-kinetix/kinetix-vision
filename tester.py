"""Teste le modèle sur une vidéo : une commande, un dossier avec tout ce qu'il faut regarder.

    python tester.py ma_video.mp4

Écrit dans `donnees/tests/<nom de la vidéo>/` :

- `video.mp4` : la vidéo avec les joueurs, les équipes, le ballon et les actions dessinés ;
- `rapport.html` : le rapport du match, à ouvrir dans un navigateur ;
- `bilan.txt` : le résumé en six lignes, affiché aussi à la fin.

Conditions : caméra fixe qui voit tout le terrain. Sans vérité annotée, on ne peut pas calculer de
pourcentage d'erreurs sur une nouvelle vidéo : on juge à l'œil, et avec les repères du bilan.
"""

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

from eval.chargeurs import lire_json


def bilan(resultat, analyse):
    """Résumé court d'un match.

    Parameters
    ----------
    resultat : dict
        result.json de `run.py`.
    analyse : dict
        Sortie de `analyser.py`.

    Returns
    -------
    list of str
        Une ligne par information.
    """
    images = resultat["frames"]
    joueurs = [[o["id"] for o in f["objects"] if o["type"] == "player"] for f in images]
    ballon = sum(any(o["type"] == "ball" for o in f["objects"]) for f in images)
    n = max(len(images), 1)
    bleus, oranges = analyse["teams"]["home"], analyse["teams"]["away"]

    def compte(cle):
        return f"{bleus[cle] + oranges[cle]} (bleus {bleus[cle]}, oranges {oranges[cle]})"

    def part(valeur):
        return "?" if valeur is None else f"{100 * valeur:.0f} %"

    identites = len({nom for noms in joueurs for nom in noms})
    reussies = bleus["passes_completed"] + oranges["passes_completed"]
    deduits = bleus["shots_inferred"] + oranges["shots_inferred"]
    return [
        f"Joueurs : {sum(map(len, joueurs)) / n:.1f} par image, {identites} identités "
        "(attendu : 22 et 22, sans remplacement)",
        f"Ballon : montré sur {part(ballon / n)} des images",
        f"Passes : {compte('passes')}, dont {reussies} réussies",
        f"Possession : bleus {part(bleus['possession'])}, oranges {part(oranges['possession'])}",
        f"Tirs : {compte('shots')}, dont {deduits} déduits de la suite du jeu",
        f"Buts : {compte('goals')}",
    ]


def processus_conseilles():
    """4 processus de détection par carte graphique, si le processeur suit ; 1 sans carte."""
    import torch

    return max(1, min(4 * torch.cuda.device_count(), (os.cpu_count() or 1) // 3))


def lancer(*commande):
    """Lance une étape dans le même Python ; s'arrête à la première qui échoue."""
    if subprocess.run([sys.executable, *map(str, commande)]).returncode:
        sys.exit(f"échec de l'étape : {commande[0]}")


def main():
    parseur = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parseur.add_argument("video")
    parseur.add_argument("--dossier", default="donnees/tests", help="où créer le dossier du test")
    args = parseur.parse_args()

    video = Path(args.video)
    dossier = Path(args.dossier) / video.stem
    dossier.mkdir(parents=True, exist_ok=True)
    chemin, analyse = dossier / "resultat.json", dossier / "resultat.analyse.json"
    processus = processus_conseilles()
    lancer("run.py", video, "--sortie", chemin, "--captures", dossier, "--processus", processus)
    lancer("analyser.py", chemin, "--rapport", dossier / "rapport.html")
    brut = dossier / "video_brute.mp4"
    lancer(
        "eval/rendu_video.py",
        chemin,
        "--video",
        video,
        "--analyse",
        analyse,
        "--sortie",
        brut,
        "--zoom",
    )
    if shutil.which("ffmpeg"):  # H.264 : lisible par les navigateurs et les téléphones
        commande = ["ffmpeg", "-nostdin", "-y", "-loglevel", "error", "-i", str(brut)]
        commande += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "25"]
        commande += ["-pix_fmt", "yuv420p", "-movflags", "+faststart", str(dossier / "video.mp4")]
        if subprocess.run(commande).returncode == 0:
            brut.unlink()

    lignes = bilan(lire_json(chemin), lire_json(analyse))
    (dossier / "bilan.txt").write_text("\n".join(lignes) + "\n", encoding="utf-8")
    print("\n".join(["", *lignes, "", f"À regarder dans {dossier} : video.mp4 et rapport.html"]))


if __name__ == "__main__":
    main()
