"""Modèle d'apparence : reconnaître un joueur parmi ses coéquipiers, et un non-joueur.

Trois commandes :
    python entrainement/apparence_joueurs.py extraire <detecteur.pt> <match> [...]
    python entrainement/apparence_joueurs.py entrainer <sortie.pt> <options> <match> [...]
    python entrainement/apparence_joueurs.py mesurer <poids.pt> <match> [...]

Vignettes de 64 x 128 px, une image sur 10 : boîtes MOT peu cachées (les joueurs) et détections
loin de toute boîte MOT (arbitres, staff, remplaçants, ramasseurs : la vérité ne contient que les
joueurs). ResNet18 ImageNet affiné avec deux têtes : quel joueur (~22 par match), joueur ou non.
Options, séparées par des virgules : `triplet` (éloigne les joueurs d'un même match qui se
ressemblent), `teinte` (permute les couleurs d'un match entier), `r50` (ResNet50), `base`.
La mesure se fait sur des matchs jamais vus.
"""

import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vision.modules.suivi.apparence import (  # noqa: E402
    ModeleApparence,
    decouper,
    normaliser,
    recouvrements,
)

DOSSIER = Path("donnees/entrainement/apparence")
MOT = Path("donnees/soccertrack_v2/mot")
PAS = 10
CONTROLE = ("117093", "132877")


def loin_de_la_verite(boites, verite):
    """Boîtes (n, 4) qui ne touchent presque aucune boîte MOT (m, 4)."""
    toutes = np.vstack([boites, verite])
    haut = np.maximum(boites[:, None, :2], toutes[None, len(boites) :, :2])
    bas = np.minimum(
        boites[:, None, :2] + boites[:, None, 2:],
        toutes[None, len(boites) :, :2] + toutes[None, len(boites) :, 2:],
    )
    part = np.clip(bas - haut, 0, None).prod(axis=2) / boites[:, 2:].prod(axis=1)[:, None]
    return part.max(axis=1, initial=0) < 0.1


def extraire(match, detecteur):
    vt = np.loadtxt(MOT / f"{match}.txt", delimiter=",")
    video = cv2.VideoCapture(str(MOT / "clips" / f"{match}.mp4"))
    vignettes, infos, numero = [], [], 0
    while video.grab():
        if numero % PAS == 0:
            image = video.retrieve()[1]
            lignes = vt[vt[:, 0] == numero]
            if len(lignes) > 1:
                for ligne in lignes[recouvrements(lignes[:, 2:6]) < 0.2]:
                    vignettes.append(decouper(image, ligne[2:6]))
                    infos.append([numero, ligne[1]])
                r = detecteur(image, imgsz=2560, conf=0.4, quantize=16, verbose=False)[0]
                b = r.boxes.xyxy.cpu().numpy()
                b[:, 2:] -= b[:, :2]
                for boite in b[loin_de_la_verite(b, lignes[:, 2:6])]:
                    vignettes.append(decouper(image, boite))
                    infos.append([numero, -1])
        numero += 1
    DOSSIER.mkdir(parents=True, exist_ok=True)
    infos = np.array(infos, int)
    np.savez(DOSSIER / f"{match}.npz", vignettes=np.array(vignettes), infos=infos)
    print(match, (infos[:, 1] > 0).sum(), "joueurs,", (infos[:, 1] < 0).sum(), "autres", flush=True)


def augmenter(lot):
    """Miroir, décalage, lumière, flou et cache au hasard."""
    n, appareil = len(lot), lot.device
    miroir = torch.rand(n, device=appareil) < 0.5
    lot[miroir] = lot[miroir].flip(3)
    theta = torch.eye(2, 3, device=appareil).repeat(n, 1, 1)
    theta[:, :, :2] *= 1 + (torch.rand(n, 1, 1, device=appareil) - 0.5) * 0.3
    theta[:, :, 2] = (torch.rand(n, 2, device=appareil) - 0.5) * 0.2
    grille = nn.functional.affine_grid(theta, lot.shape, align_corners=False)
    lot = nn.functional.grid_sample(lot, grille, align_corners=False, padding_mode="border")
    lot = lot * (1 + (torch.rand(n, 1, 1, 1, device=appareil) - 0.5) * 0.4)
    if torch.rand(1) < 0.3:
        petit = nn.functional.interpolate(lot, scale_factor=0.5, mode="bilinear")
        lot = nn.functional.interpolate(petit, size=lot.shape[2:], mode="bilinear")
    # Un coéquipier cache souvent le bas ou un côté
    for k in torch.nonzero(torch.rand(n) < 0.3)[:, 0].tolist():
        y, x = int(torch.randint(32, 110, (1,))), int(torch.randint(0, 40, (1,)))
        lot[k, :, y : y + 40, x : x + 24] = 0
    return lot


def permuter_couleurs(vignettes, matchs):
    """Même permutation des canaux pour tout un match : maillots de couleurs jamais vues."""
    vignettes = vignettes.clone()
    for match in matchs.unique():
        if torch.rand(1) < 0.5:
            ici = matchs == match
            vignettes[ici] = vignettes[ici][..., torch.randperm(3, device=vignettes.device)]
    return vignettes


def perte_triplet(desc, joueurs, matchs, marge=0.3):
    """Le plus proche des autres joueurs du match doit rester plus loin que soi-même."""
    proches = desc @ desc.T
    meme = joueurs[:, None] == joueurs[None]
    autres = (matchs[:, None] == matchs[None]) & ~meme
    pire_soi = torch.where(meme, proches, 9).min(dim=1).values
    pire_autre = torch.where(autres, proches, -9).max(dim=1).values
    return torch.relu(marge + pire_autre - pire_soi).mean()


def evaluer(modele, vignettes, taille=512):
    """Descripteurs normalisés et probabilité « pas un joueur »."""
    modele.eval()
    desc, autre = [], []
    with torch.inference_mode(), torch.autocast("cuda"):
        for k in range(0, len(vignettes), taille):
            d, a = modele(normaliser(torch.from_numpy(vignettes[k : k + taille]).cuda()))
            desc.append(nn.functional.normalize(d.float()).cpu())
            autre.append(torch.sigmoid(a.float()).cpu())
    return torch.cat(desc).numpy(), torch.cat(autre).numpy()


def separation(desc, images, ids, fps=25, duree_s=5):
    """Morceaux de 5 s : le bon joueur est-il le plus ressemblant, 20 s plus tard ?"""
    temps = images // (fps * duree_s)
    cles = np.unique(np.c_[ids, temps], axis=0)
    moyennes = np.array([desc[(ids == i) & (temps == t)].mean(axis=0) for i, t in cles])
    moyennes /= np.linalg.norm(moyennes, axis=1, keepdims=True)
    rangs = []
    for k, (i, t) in enumerate(cles):
        candidats = np.flatnonzero(cles[:, 1] == t + 20 // duree_s)
        if i in cles[candidats, 0]:
            ordre = cles[candidats[np.argsort(-(moyennes[candidats] @ moyennes[k]))], 0]
            rangs.append(int(np.flatnonzero(ordre == i)[0]))
    return (np.array(rangs) == 0).mean(), (np.array(rangs) < 3).mean()


def mesurer(modele, matchs):
    for match in matchs:
        d = np.load(DOSSIER / f"{match}.npz")
        infos, joueur = d["infos"], d["infos"][:, 1] > 0
        desc, autre = evaluer(modele, d["vignettes"])
        un, trois = separation(desc[joueur], infos[joueur, 0], infos[joueur, 1])
        print(
            f"  {match} : bon joueur 1er {un:.3f}, dans les 3 premiers {trois:.3f} ; "
            f"joueurs pris pour un autre {(autre[joueur] > 0.5).mean():.3f}, "
            f"autres reconnus {(autre[~joueur] > 0.5).mean():.3f}",
            flush=True,
        )


def entrainer(sortie, options, matchs, epoques=12, taille_lot=256):
    vignettes, cibles, origines, n = [], [], [], 0
    for rang, match in enumerate(matchs):
        d = np.load(DOSSIER / f"{match}.npz")
        joueurs, rangs = np.unique(d["infos"][:, 1], return_inverse=True)
        a_un_autre = int(joueurs[0] < 0)
        vignettes.append(d["vignettes"])
        cibles.append(np.where(d["infos"][:, 1] < 0, -1, rangs - a_un_autre + n))
        origines.append(np.full(len(rangs), rang))
        n += len(joueurs) - a_un_autre
    x = torch.from_numpy(np.concatenate(vignettes)).cuda()
    y = torch.from_numpy(np.concatenate(cibles)).cuda()
    m = torch.from_numpy(np.concatenate(origines)).cuda()
    print(options, len(x), "vignettes,", n, "joueurs", int((y < 0).sum()), "autres", flush=True)
    torch.manual_seed(0)
    reseau = "resnet50" if "r50" in options else "resnet18"
    modele = ModeleApparence(n, reseau, poids="IMAGENET1K_V1").cuda()
    pas = epoques * (len(x) // taille_lot)
    optim = torch.optim.AdamW(modele.parameters(), lr=3e-4, weight_decay=0.05)
    rythme = torch.optim.lr_scheduler.OneCycleLR(optim, 1e-3, total_steps=pas)
    perte_id = nn.CrossEntropyLoss(label_smoothing=0.1, ignore_index=-1)
    perte_autre = nn.BCEWithLogitsLoss()
    for epoque in range(epoques):
        modele.train()
        t0, somme, lots = time.time(), 0.0, torch.randperm(len(x), device="cuda")
        for k in range(len(x) // taille_lot):
            i = lots[k * taille_lot : (k + 1) * taille_lot]
            lot = permuter_couleurs(x[i], m[i]) if "teinte" in options else x[i]
            with torch.autocast("cuda"):
                desc, autre = modele(augmenter(normaliser(lot)))
                perte = perte_id(modele.identite(desc), y[i])
                perte = perte + perte_autre(autre, (y[i] < 0).float())
            if "triplet" in options:
                j = y[i] >= 0
                unite = nn.functional.normalize(desc[j].float())
                perte = perte + perte_triplet(unite, y[i][j], m[i][j])
            optim.zero_grad()
            perte.backward()
            optim.step()
            rythme.step()
            somme += perte.item()
        print(f"époque {epoque + 1} perte {somme / (k + 1):.3f} {time.time() - t0:.0f} s")
        if epoque % 4 == 3:
            mesurer(modele, CONTROLE)
            sauve = {"poids": modele.state_dict(), "n": n, "reseau": reseau}
            torch.save(sauve, sortie)


def main():
    commande, premier, *reste = sys.argv[1:]
    if commande == "extraire":
        from ultralytics import YOLO

        detecteur = YOLO(premier)
        for match in reste:
            extraire(match, detecteur)
    elif commande == "entrainer":
        entrainer(premier, reste[0].split(","), reste[1:])
    else:
        sauve = torch.load(premier, weights_only=True)
        modele = ModeleApparence(sauve["n"], sauve["reseau"])
        modele.load_state_dict(sauve["poids"])
        mesurer(modele.cuda(), reste)


if __name__ == "__main__":
    main()
