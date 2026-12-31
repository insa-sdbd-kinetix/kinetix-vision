"""Entraîne le réseau qui regarde l'image autour du ballon (31/12), voir actions/regard.py.

Comme `actions_match.py`, il apprend sur les résultats de `run.py`, avec leurs erreurs : l'image est
prise là où notre pipeline voit le ballon. Les réponses sont les actions annotées de SoccerTrack v2.

    python entrainement/regard_contacts.py preparer 118576.json 118576 1 events.json mt1.mp4 r/
    python entrainement/regard_contacts.py entrainer r/ controle.pt --sans 118576
    python entrainement/regard_contacts.py assembler regard_v1.pt g0.pt g1.pt

Les images préparées sont un peu plus larges que celles du réseau, pour pouvoir les décaler. Elles
viennent des vidéos du jeu de données : elles restent sur le disque, hors de Git.
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE))

from analyser import tableaux  # noqa: E402
from entrainement.actions_match import cibles, perte  # noqa: E402
from entrainement.verificateur_ballon import refuser_reserves  # noqa: E402
from eval.chargeurs import charger_evenements  # noqa: E402
from vision.modules.actions.actions import sens_attaque  # noqa: E402
from vision.modules.actions.regard import (  # noqa: E402
    COTE,
    FENETRE,
    VOISINS,
    Regard,
    cadrer,
    decouper,
    dessiner,
)
from vision.modules.actions.reseau import GENRES  # noqa: E402

LARGE = 224  # côté des images préparées, à la même échelle que celles du réseau
PAS = 2  # une image sur deux, à 25 images par seconde
LOT = 12


def equipe_annotee(evenements, sens, n):
    """Équipe (n,) qui fait l'action, 0 ou 1 comme dans le résultat, -1 ailleurs."""
    gauche = 0 if sens[0] > 0 else 1
    equipes = np.full(n, -1)
    for evenement in evenements:
        if evenement["label"] != "OUT":
            image = evenement["image"]
            camp = gauche if evenement["team"] == "left" else 1 - gauche
            equipes[max(image - 2, 0) : image + 3] = camp
    return equipes


def preparer(resultat, evenements, video):
    """Images autour du ballon, boîtes des joueurs proches et réponses, une image sur deux."""
    t = tableaux(resultat)
    n = len(t["images"])
    sens = sens_attaque(t["positions"], t["equipes"], 105.0)
    centres, cotes = cadrer(t, 25.0)
    cotes = cotes * LARGE / COTE
    rangs = np.arange(0, n, PAS)
    boites = np.full((len(rangs), VOISINS, 4), np.nan, np.float32)
    camps = np.zeros((len(rangs), VOISINS), int)
    codes = []
    lecture = cv2.VideoCapture(str(video))
    lecture.set(cv2.CAP_PROP_POS_FRAMES, int(t["images"][0]))
    for k, i in enumerate(rangs):
        lue, image = lecture.read()
        lecture.grab()
        carre = decouper(image, centres[i], cotes[i], LARGE) if lue else np.zeros((LARGE, LARGE, 3))
        codes.append(cv2.imencode(".jpg", carre, [cv2.IMWRITE_JPEG_QUALITY, 88])[1])
        ici = t["boites"][i]
        ecarts = np.abs(ici[:, :2] + ici[:, 2:] / 2 - centres[i]).max(axis=1)
        proches = np.argsort(np.nan_to_num(ecarts, nan=np.inf))[:VOISINS]
        zoom = LARGE / cotes[i]
        boites[k, : len(proches), :2] = (ici[proches, :2] - centres[i]) * zoom + LARGE / 2
        boites[k, : len(proches), 2:] = ici[proches, 2:] * zoom
        camps[k, : len(proches)] = t["equipes"][proches]
    lecture.release()
    notes = np.pad(cibles(evenements, n), [(0, n % PAS), (0, 0)])
    vus = np.isfinite(t["ballon_px"][:, 0]) & ~t["interpole"]
    return {
        "jpeg": np.concatenate(codes),
        "fins": np.cumsum([len(code) for code in codes]),
        "boites": boites,
        "camps": camps,
        "vus": vus[rangs],
        "genres": notes.reshape(-1, PAS, len(GENRES)).max(axis=1),
        "equipe": equipe_annotee(evenements, sens, n)[rangs],
    }


def exemple(match, debut, hasard):
    """Une fenêtre de `match` : images, couches, genres, équipe.

    Peu de matchs : l'image est zoomée, décalée, retournée, plus claire ou plus sombre, et les deux
    équipes sont échangées une fois sur deux.
    """
    images = np.zeros((FENETRE, COTE, COTE, 3), np.uint8)
    couches = np.zeros((FENETRE, 3, COTE // 2, COTE // 2), np.uint8)
    genres = np.zeros((FENETRE, len(GENRES)), np.float32)
    equipe = np.full(FENETRE, -1)
    cote = COTE * np.exp(hasard.uniform(-0.18, 0.18))
    ballon = np.full(2, LARGE / 2)
    centre = ballon + hasard.uniform(-10, 10, 2)
    echange, miroir = hasard.random(2) < 0.5
    contraste, clarte = hasard.uniform(0.7, 1.35), hasard.uniform(-25, 25)
    fins = match["fins"]
    for k, i in enumerate(range(debut, min(debut + FENETRE, len(fins)))):
        code = match["jpeg"][fins[i - 1] if i else 0 : fins[i]]
        images[k] = decouper(cv2.imdecode(code, cv2.IMREAD_COLOR), centre, cote)
        camps = match["camps"][i] ^ int(echange)
        vu = ballon if match["vus"][i] else None
        couches[k] = dessiner(match["boites"][i], camps, centre, cote, vu)
        genres[k] = match["genres"][i]
        equipe[k] = match["equipe"][i]
    if echange:
        equipe = np.where(equipe >= 0, 1 - equipe, equipe)
    if miroir:
        images, couches = images[:, :, ::-1], couches[..., ::-1]
    images = np.clip(images * np.float32(contraste) + np.float32(clarte), 0, 255).astype(np.uint8)
    return images, couches.copy(), genres, equipe


class Fenetres(torch.utils.data.Dataset):
    """`nombre` fenêtres tirées au hasard, les longs extraits plus souvent."""

    def __init__(self, matchs, nombre, graine):
        self.matchs, self.nombre, self.graine = matchs, nombre, graine
        durees = np.array([len(m["fins"]) for m in matchs], float)
        self.chances = durees / durees.sum()

    def __len__(self):
        return self.nombre

    def __getitem__(self, rang):
        hasard = np.random.default_rng([self.graine, rang])
        match = self.matchs[hasard.choice(len(self.matchs), p=self.chances)]
        debut = hasard.integers(0, max(len(match["fins"]) - FENETRE, 1))
        return exemple(match, int(debut), hasard)


def entrainer(
    dossier, sortie, sans=(), pas=4000, graine=0, depart="IMAGENET1K_V1", fils=14, lot=LOT
):
    """Apprend sur tous les extraits préparés, sauf ceux des matchs `sans`. 20 min sur une A4500.

    Le réseau gardé est la moyenne glissante des poids, moins sensible aux derniers pas.
    """
    chemins = [c for c in sorted(dossier.glob("*.npz")) if not c.stem.startswith(tuple(sans))]
    refuser_reserves([c.stem for c in chemins])
    matchs = [dict(np.load(c)) for c in chemins]
    print(f"{len(matchs)} extraits, {sum(len(m['fins']) for m in matchs) / 750:.0f} min")
    torch.manual_seed(graine)
    appareil = "cuda" if torch.cuda.is_available() else "cpu"
    reseau, moyenne = Regard(depart).to(appareil), Regard().to(appareil)
    moyenne.load_state_dict(reseau.state_dict())
    base = list(reseau.base.parameters())
    tete = [p for nom, p in reseau.named_parameters() if not nom.startswith("base.")]
    vitesses = [3e-4, 1e-3]  # la base connaît déjà les images, la tête part de zéro
    groupes = [{"params": p, "lr": v} for p, v in zip((base, tete), vitesses, strict=True)]
    optimiseur = torch.optim.AdamW(groupes, weight_decay=0.05)
    rythme = torch.optim.lr_scheduler.OneCycleLR(
        optimiseur, vitesses, total_steps=pas, pct_start=0.08
    )
    echelle = torch.amp.GradScaler(appareil, enabled=appareil == "cuda")
    lots = torch.utils.data.DataLoader(
        Fenetres(matchs, pas * lot, graine), lot, num_workers=fils, pin_memory=appareil == "cuda"
    )
    for k, donnees in enumerate(lots, 1):
        images, couches, genres, equipe = (x.to(appareil, non_blocking=True) for x in donnees)
        with torch.autocast(appareil, enabled=appareil == "cuda"):
            notes, camp = reseau(images, couches)
        connue = equipe >= 0
        cout = perte(notes.float(), genres)
        if connue.any():
            cout = cout + F.binary_cross_entropy_with_logits(
                camp.float()[connue], equipe[connue].float()
            )
        optimiseur.zero_grad(set_to_none=True)
        echelle.scale(cout).backward()
        echelle.unscale_(optimiseur)
        torch.nn.utils.clip_grad_norm_(reseau.parameters(), 1.0)
        echelle.step(optimiseur)
        echelle.update()
        rythme.step()
        with torch.no_grad():
            suite = zip(moyenne.state_dict().values(), reseau.state_dict().values(), strict=True)
            for garde, nouveau in suite:
                if garde.dtype.is_floating_point and k > 200:
                    garde.lerp_(nouveau, 0.005)
                else:
                    garde.copy_(nouveau)
        if k % 100 == 0:
            print(f"pas {k}, perte {cout.item():.3f}", flush=True)
        if k % 1000 == 0 or k == pas:
            torch.save({nom: v.cpu() for nom, v in moyenne.state_dict().items()}, sortie)


def assembler(sortie, reseaux):
    """Réunit des réseaux entraînés à part : leurs notes seront moyennées."""
    poids = [torch.load(c, map_location="cpu", weights_only=True) for c in reseaux]
    demi = [{n: v.half() if v.is_floating_point() else v for n, v in p.items()} for p in poids]
    torch.save(demi, sortie)  # moitié moins lourd, mêmes notes


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sous = parser.add_subparsers(dest="etape", required=True)
    e = sous.add_parser("preparer")
    e.add_argument("resultat", type=Path)
    e.add_argument("match")
    e.add_argument("mi_temps", type=int, choices=(1, 2))
    e.add_argument("evenements", type=Path)
    e.add_argument("video", type=Path, help="celle du résultat")
    e.add_argument("dossier", type=Path)
    e.add_argument("--debut", type=int, default=0, help="image de la mi-temps où commence la vidéo")
    e = sous.add_parser("entrainer")
    e.add_argument("dossier", type=Path)
    e.add_argument("sortie", type=Path)
    e.add_argument("--sans", nargs="*", default=[], help="matchs laissés de côté, pour contrôler")
    e.add_argument("--pas", type=int, default=4000)
    e.add_argument("--graine", type=int, default=0)
    e = sous.add_parser("assembler")
    e.add_argument("sortie", type=Path)
    e.add_argument("reseaux", type=Path, nargs="+")
    args = parser.parse_args()
    if args.etape == "entrainer":
        entrainer(args.dossier, args.sortie, args.sans, args.pas, args.graine)
        return
    if args.etape == "assembler":
        assembler(args.sortie, args.reseaux)
        return
    refuser_reserves([args.match])
    resultat = json.loads(args.resultat.read_text(encoding="utf-8"))
    debut = args.debut + resultat["frames"][0]["frame_index"]
    evenements = charger_evenements(args.evenements, args.mi_temps)
    evenements = [{**e, "image": e["image"] - debut} for e in evenements]
    dernier = len(resultat["frames"])
    evenements = [e for e in evenements if 0 <= e["image"] < dernier]
    args.dossier.mkdir(parents=True, exist_ok=True)
    nom = f"{args.match}_{args.mi_temps}_{args.resultat.stem}.npz"
    np.savez(args.dossier / nom, **preparer(resultat, evenements, args.video))


if __name__ == "__main__":
    main()
