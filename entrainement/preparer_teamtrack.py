"""Prépare les clips de foot de TeamTrack pour `jeu_joueurs.py` et `jeu_ballon.py` (24/12).

TeamTrack (licence MIT) : autre caméra que SoccerTrack v2, image 6500 x 1000. Pistes 0 à 21 =
joueurs, piste 22 = ballon. Ses boîtes sont plus larges que celles de SoccerTrack v2 : on garde la
boîte du détecteur actuel quand elle correspond à un joueur annoté, sinon la boîte annotée
resserrée du rapport médian observé sur le clip.

Entrée : <dossier>/<clip>.mp4 et <clip>.txt (format MOT, images à partir de 0).
Sortie : <sortie>/<clip>.txt (joueurs), <sortie>/ballon/<clip>.txt (« image x y w h »),
<sortie>/clips/<clip>.mp4 (lien), lisibles par `jeu_joueurs.py --mot <sortie>`.

Exemple :
    python entrainement/preparer_teamtrack.py /tmp/teamtrack /tmp/tt_mot F_20200220_1_0030_0060
"""

import argparse
from pathlib import Path

import cv2
import numpy as np

PISTE_BALLON = 22


def matrice_iou(a, b):
    """IoU de chaque boîte de a (n, 4) avec chaque boîte de b (m, 4)."""
    haut = np.maximum(a[:, None, :2], b[None, :, :2])
    bas = np.minimum(a[:, None, :2] + a[:, None, 2:], b[None, :, :2] + b[None, :, 2:])
    commun = np.clip(bas - haut, 0, None).prod(axis=2)
    return commun / (a[:, 2:].prod(axis=1)[:, None] + b[:, 2:].prod(axis=1)[None] - commun)


def resserrer(annotees, detectees, iou_min=0.3):
    """Boîtes annotées remplacées par la détection qui leur correspond.

    Returns
    -------
    boites : np.ndarray
        (n, 4), les annotées sans détection sont inchangées.
    trouvees : np.ndarray
        Booléens (n,).
    """
    boites = np.array(annotees, dtype=float).reshape(-1, 4)
    trouvees = np.zeros(len(boites), dtype=bool)
    if len(boites) == 0 or len(detectees) == 0:
        return boites, trouvees
    iou = matrice_iou(boites, np.asarray(detectees, dtype=float))
    for _ in range(min(iou.shape)):
        i, j = np.unravel_index(iou.argmax(), iou.shape)
        if iou[i, j] < iou_min:
            break
        boites[i] = detectees[j]
        trouvees[i] = True
        iou[i], iou[:, j] = 0, 0
    return boites, trouvees


def reduire(boites, rapport):
    """Boîtes réduites autour de leur centre : rapport (largeur, hauteur)."""
    taille = boites[:, 2:4] * rapport
    return np.column_stack([boites[:, :2] + (boites[:, 2:4] - taille) / 2, taille])


def main():
    parseur = argparse.ArgumentParser(description=__doc__)
    parseur.add_argument("dossier")
    parseur.add_argument("sortie")
    parseur.add_argument("clips", nargs="+")
    parseur.add_argument("--modele", default="donnees/modeles/joueurs_kinetix/best.pt")
    parseur.add_argument("--imgsz", type=int, default=5120)
    parseur.add_argument("--pas", type=int, default=10)
    args = parseur.parse_args()
    from ultralytics import YOLO

    modele = YOLO(args.modele)
    dossier, sortie = Path(args.dossier), Path(args.sortie)
    (sortie / "clips").mkdir(parents=True, exist_ok=True)
    (sortie / "ballon").mkdir(exist_ok=True)
    for clip in args.clips:
        mot = np.loadtxt(dossier / f"{clip}.txt", delimiter=",", ndmin=2)
        ballon = mot[mot[:, 1] == PISTE_BALLON]
        np.savetxt(sortie / "ballon" / f"{clip}.txt", ballon[:, [0, 2, 3, 4, 5]], fmt="%g")
        lien = sortie / "clips" / f"{clip}.mp4"
        if not lien.exists():
            lien.symlink_to((dossier / f"{clip}.mp4").resolve())
        video = cv2.VideoCapture(str(dossier / f"{clip}.mp4"))
        lignes, sures, rapports = [], [], []
        numero = 0
        while video.grab():
            if numero % args.pas == 0:
                image = video.retrieve()[1]
                vues = modele.predict(
                    image, imgsz=args.imgsz, conf=0.2, classes=[0], half=True, verbose=False
                )[0]
                xyxy = vues.boxes.xyxy.cpu().numpy()
                vues = np.column_stack([xyxy[:, :2], xyxy[:, 2:] - xyxy[:, :2]])
                joueurs = mot[(mot[:, 0] == numero) & (mot[:, 1] != PISTE_BALLON)]
                boites, trouvees = resserrer(joueurs[:, 2:6], vues)
                rapports.append(boites[trouvees, 2:4] / joueurs[trouvees, 4:6])
                for piste, boite in zip(joueurs[:, 1], boites, strict=True):
                    lignes.append([numero, piste, *boite])
                sures.append(trouvees)
            numero += 1
        video.release()
        lignes, sures = np.array(lignes), np.concatenate(sures)
        rapport = np.median(np.concatenate(rapports), axis=0)
        lignes[~sures, 2:6] = reduire(lignes[~sures, 2:6], rapport)
        np.savetxt(sortie / f"{clip}.txt", lignes, fmt="%g", delimiter=",")
        print(clip, f"trouvées {sures.mean():.3f}", "rapport", rapport.round(2), flush=True)


if __name__ == "__main__":
    main()
