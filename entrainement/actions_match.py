"""Entraîne le réseau qui dit qui touche le ballon (25/12), voir vision/modules/actions/reseau.py.

Il apprend sur les résultats de `run.py`, avec leurs erreurs (ballon perdu, identité changée), et
non sur des trajectoires parfaites : c'est ce qu'il lira en service. Les réponses sont les actions
annotées de SoccerTrack v2. Deux étapes :

1. `preparer` lit un résultat et les actions du même moment ;
2. `entrainer` apprend, sans les vidéos de mesure. Peu de matchs : terrain retourné, équipes
   échangées, ballon et joueurs effacés quelques instants.

    python entrainement/actions_match.py preparer 118576.json 118576 1 118576_events.json a/
    python entrainement/actions_match.py entrainer a/ actions.pt --sans 118576
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE))

from analyser import tableaux  # noqa: E402
from entrainement.verificateur_ballon import refuser_reserves  # noqa: E402
from eval.chargeurs import charger_evenements  # noqa: E402
from vision.modules.actions.actions import sens_attaque, taille_pres_du_ballon  # noqa: E402
from vision.modules.actions.reseau import (  # noqa: E402
    FENETRE,
    GENRES,
    ReseauActions,
    fenetre,
    preparer,
)

# Part de chaque genre dans la perte, dans l'ordre de GENRES
PARTS = (1.0, 0.5, 0.5, 0.3, 0.5, 0.3, 0.3, 0.3)
LOT = 32


def cibles(evenements, n, largeur=4.0):
    """Note à apprendre (n, GENRES) : 1 à l'image de l'action, en cloche autour."""
    notes = np.zeros((n, len(GENRES)), np.float32)
    for k, etiquettes in enumerate(GENRES.values()):
        for evenement in evenements:
            if evenement["label"] in etiquettes:
                images = np.arange(max(evenement["image"] - 15, 0), min(evenement["image"] + 16, n))
                cloche = np.exp(-0.5 * ((images - evenement["image"]) / largeur) ** 2)
                notes[images, k] = np.maximum(notes[images, k], cloche)
    return notes


def auteurs(evenements, distances, cotes, portee=1.5):
    """Rang (n,) du joueur qui fait chaque action, -1 ailleurs.

    Les annotations donnent l'équipe, pas le joueur : c'est le plus proche du ballon dans la bonne
    équipe, s'il est à moins de `portee` tailles de joueur.
    """
    rangs = np.full(len(distances), -1)
    for evenement in evenements:
        if evenement["label"] == "OUT":
            continue
        t = evenement["image"]
        ecarts = np.minimum(distances[max(t - 4, 0) : t + 5], 9.0).mean(axis=0)
        ecarts = np.where(cotes == evenement["team"], ecarts, np.inf)
        if len(ecarts) and ecarts.min() < portee:
            rangs[max(t - 2, 0) : t + 3] = ecarts.argmin()
    return rangs


def preparer_match(resultat, evenements):
    """Entrées et réponses d'un résultat de `run.py` à 25 images par seconde."""
    t = tableaux(resultat)
    terrain = resultat["metadata"]["pitch_dimensions_m"]
    dimensions = (terrain["length"], terrain["width"])
    sens = sens_attaque(t["positions"], t["equipes"], dimensions[0])
    taille = taille_pres_du_ballon(t["boites"], t["ballon_px"])
    joueurs, ballon, distances = preparer(t, sens, taille, dimensions)
    n = len(ballon)
    debut = t["images"][0]
    ici = [{**e, "image": e["image"] - debut} for e in evenements]
    ici = [e for e in ici if 0 <= e["image"] < n]
    # « left » : équipe qui défend à gauche, donc attaque vers la droite
    cotes = np.array(["left" if sens[int(e)] > 0 else "right" for e in t["equipes"]])
    return {
        "joueurs": joueurs,
        "ballon": ballon,
        "distances": distances,
        "cibles": cibles(ici, n),
        "auteurs": auteurs(ici, distances, cotes),
    }


def augmenter(x, y, hasard):
    """Terrain retourné, équipes échangées, ballon ou joueur effacé, bruit. Modifie sur place."""
    if hasard.random() < 0.5:  # gauche et droite, sens d'attaque compris
        x[..., [2, 4, 6, 8, 11]] *= -1
        y[:, [3, 5, 7, 9]] *= -1
    if hasard.random() < 0.5:  # haut et bas du terrain, sans toucher aux hauteurs dans l'image
        x[..., [5, 7]] *= -1
        y[:, [4, 10]] *= -1
    if hasard.random() < 0.5:
        x[..., 10] *= -1
    for _ in range(hasard.integers(0, 3)):
        debut = hasard.integers(0, FENETRE)
        trou = slice(debut, debut + hasard.integers(3, 40))
        y[trou] = 0
        x[trou, :, :6] = 0
    for _ in range(hasard.integers(0, 3)):
        debut = hasard.integers(0, FENETRE)
        x[debut : debut + hasard.integers(5, 80), hasard.integers(0, x.shape[1])] = 0
    y[:, 3:] += hasard.normal(0, 0.02, y[:, 3:].shape)
    x[..., :10] += hasard.normal(0, 0.02, x[..., :10].shape) * x[..., -1:]


def exemple(match, hasard):
    """Une fenêtre au hasard : entrées, cibles et rang de l'auteur parmi les voisins."""
    n = len(match["ballon"])
    debut = int(hasard.integers(0, max(n - FENETRE, 1)))
    x, y, rangs = fenetre(match["joueurs"], match["ballon"], match["distances"], debut)
    augmenter(x, y, hasard)
    notes = np.zeros((FENETRE, len(GENRES)), np.float32)
    ici = match["cibles"][debut : debut + FENETRE]
    notes[: len(ici)] = ici
    qui = np.full(FENETRE, -1)
    egal = match["auteurs"][debut : debut + FENETRE, None] == rangs[None]
    qui[: len(ici)] = np.where(egal.any(axis=1), egal.argmax(axis=1), -1)
    qui[x[np.arange(FENETRE), qui, -1] == 0] = -1  # auteur effacé : rien à apprendre
    return x, y, notes, qui


def perte(sorties, notes):
    """Perte focale des sommets (CenterNet) : une image voisine d'une action coûte peu."""
    p = sorties.sigmoid().clamp(1e-5, 1 - 1e-5)
    sommet = (notes >= 0.999).float()
    cout = sommet * (1 - p) ** 2 * p.log()
    cout = cout + (1 - sommet) * (1 - notes) ** 4 * p**2 * (1 - p).log()
    par_genre = -cout.sum((0, 1)) / sommet.sum((0, 1)).clamp(min=1)
    return (par_genre * torch.tensor(PARTS, device=p.device)).sum()


def entrainer(dossier, sortie, sans=(), pas=600, graine=0):
    """Apprend sur tous les matchs préparés, sauf ceux de `sans`."""
    chemins = [c for c in sorted(dossier.glob("*.npz")) if not c.stem.startswith(tuple(sans))]
    refuser_reserves([c.stem for c in chemins])
    matchs = [dict(np.load(c)) for c in chemins]
    longueurs = np.array([len(m["ballon"]) for m in matchs], float)
    print(f"{len(matchs)} extraits, {longueurs.sum() / 1500:.0f} min")
    appareil = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(graine)
    hasard = np.random.default_rng(graine)
    reseau, moyenne = ReseauActions().to(appareil), ReseauActions().to(appareil)
    moyenne.load_state_dict(reseau.state_dict())
    optimiseur = torch.optim.AdamW(reseau.parameters(), 2e-3, weight_decay=0.05)
    rythme = torch.optim.lr_scheduler.OneCycleLR(optimiseur, 2e-3, total_steps=pas, pct_start=0.1)
    for k in range(1, pas + 1):
        choix = hasard.choice(len(matchs), LOT, p=longueurs / longueurs.sum())
        lot = zip(*(exemple(matchs[i], hasard) for i in choix), strict=True)
        x, y, notes, qui = (torch.from_numpy(np.stack(v)).to(appareil) for v in lot)
        genres, parts = reseau(x, y)
        cout = perte(genres, notes)
        cout = cout + 0.5 * F.cross_entropy(parts.flatten(0, 1), qui.flatten(), ignore_index=-1)
        optimiseur.zero_grad()
        cout.backward()
        torch.nn.utils.clip_grad_norm_(reseau.parameters(), 1.0)
        optimiseur.step()
        rythme.step()
        with torch.no_grad():  # moyenne glissante des poids : plus stable avec peu de matchs
            for lent, vif in zip(moyenne.parameters(), reseau.parameters(), strict=True):
                lent.lerp_(vif, 0.01 if k > 100 else 1.0)
        if k % 100 == 0:
            print(k, f"perte {cout.item():.3f}", flush=True)
    torch.save(moyenne.state_dict(), sortie)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sous = parser.add_subparsers(dest="etape", required=True)
    e = sous.add_parser("preparer")
    e.add_argument("resultat", type=Path)
    e.add_argument("match")
    e.add_argument("mi_temps", type=int, choices=(1, 2))
    e.add_argument("evenements", type=Path)
    e.add_argument("dossier", type=Path)
    e.add_argument("--debut", type=int, default=0, help="image de la mi-temps où commence la vidéo")
    e = sous.add_parser("entrainer")
    e.add_argument("dossier", type=Path)
    e.add_argument("sortie", type=Path)
    e.add_argument("--sans", nargs="*", default=[], help="matchs laissés de côté, pour contrôler")
    e.add_argument("--pas", type=int, default=600)
    e.add_argument("--graine", type=int, default=0)
    args = parser.parse_args()
    if args.etape == "entrainer":
        entrainer(args.dossier, args.sortie, args.sans, args.pas, args.graine)
        return
    refuser_reserves([args.match])
    resultat = json.loads(args.resultat.read_text(encoding="utf-8"))
    evenements = charger_evenements(args.evenements, args.mi_temps)
    evenements = [{**e, "image": e["image"] - args.debut} for e in evenements]
    args.dossier.mkdir(parents=True, exist_ok=True)
    nom = f"{args.match}_{args.mi_temps}_{args.resultat.stem}.npz"
    np.savez_compressed(args.dossier / nom, **preparer_match(resultat, evenements))


if __name__ == "__main__":
    main()
