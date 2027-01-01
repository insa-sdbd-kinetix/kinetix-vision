"""Apprend à deviner où est le ballon en regardant seulement les joueurs (01/01).

Le réseau de `vision/modules/ballon/avis_joueurs.py` n'a besoin que de positions : il s'apprend donc
sur des matchs publics suivis en entier, sans aucune de nos vidéos. Sources lues par `preparer` :

- `idsse` : 7 matchs de Bundesliga (voir `matchs_publics.py`), CC BY 4.0 ;
- `skillcorner` : 20 matchs de la ligue australienne (voir `skillcorner.py`), licence MIT ;
- `metrica` : 3 matchs anonymes, https://github.com/metrica-sports/sample-data, source à citer.

    python entrainement/ballon_devine.py preparer idsse idsse/ J03WMX devine/
    python entrainement/ballon_devine.py preparer metrica metrica/ 1 devine/
    python entrainement/ballon_devine.py entrainer devine/ devin_v1.pt --sans J03WR9 M2 2017461
    python entrainement/ballon_devine.py jeu devine/ devin_v1.pt jeu_v1.pt --sans J03WR9

La commande `jeu` apprend le réseau de `vision/modules/ballon/jeu_en_cours.py` (le jeu est-il en
cours ou arrêté ?) à partir de celui du ballon, sur IDSSE seulement : c'est la seule source où
chaque image est annotée « ballon en jeu » ou non.

Les positions publiques sont presque parfaites, celles de nos analyses non : `exemple` les fait
trembler, en efface des morceaux et retourne le terrain.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE))

from vision.modules.ballon.avis_joueurs import (  # noqa: E402
    DIMENSIONS,
    FENETRE,
    PLACES,
    Devin,
    choisir_places,
    log_densite,
    mesurer,
)
from vision.modules.ballon.jeu_en_cours import Jeu  # noqa: E402

MARGE = 3  # m : un ballon sorti plus loin est ramené là


def ecrire(chemin, positions, equipes, ballon, vu, pas):
    """Enregistre une mi-temps à 5 images par seconde, une image sur `pas`."""
    np.savez_compressed(
        chemin,
        positions=positions[::pas].astype(np.float32),
        equipes=np.asarray(equipes),
        ballon=ballon[::pas, :2].astype(np.float32),
        vu=vu[::pas],
    )


def lire_idsse(dossier, match):
    """Mi-temps d'un match IDSSE : (numéro, positions, équipes, ballon, ballon en jeu), à 25/s."""
    from entrainement.matchs_publics import lire_actions, lire_positions

    _, a_gauche = lire_actions(next(dossier.glob(f"DFL_03*{match}.xml")))
    for numero, p in lire_positions(next(dossier.glob(f"DFL_04*{match}.xml"))).items():
        joueurs = list(p["joueurs"].values())
        equipes = [0 if equipe == a_gauche[numero] else 1 for equipe, _ in joueurs]
        positions = np.stack([places for _, places in joueurs], axis=1)
        yield numero, positions, equipes, p["ballon"], p["ballon"][:, 3] > 0


def lire_skillcorner(dossier, match):
    """Mi-temps d'un match SkillCorner, à 10/s ; un ballon deviné par eux ne compte pas."""
    from entrainement.skillcorner import lire_match

    for numero, p in lire_match(dossier, match).items():
        equipes = [0 if p["equipes"][j] == p["gauche"] else 1 for j in p["joueurs"]]
        positions = np.stack(list(p["joueurs"].values()), axis=1)
        ballon = p["ballon"]
        yield numero, positions, equipes, ballon, np.isfinite(ballon[:, 0]) & (ballon[:, 3] > 0)


def lire_metrica(dossier, match):
    """Mi-temps d'un match Metrica (1 et 2 : CSV, 3 : format EPTS), à 25/s."""
    if match in ("1", "2"):
        tables = []
        for cote in ("Home", "Away"):
            chemin = dossier / f"g{match}_RawTrackingData_{cote}_Team.csv"
            tables.append(np.genfromtxt(chemin, delimiter=",", skip_header=3))
        periodes, ballon = tables[0][:, 0], tables[0][:, -2:]
        camps = [t[:, 3:-2].reshape(len(t), -1, 2) for t in tables]
    else:
        lignes = (dossier / f"Sample_Game_{match}_tracking.txt").read_text().split()
        actions = json.loads((dossier / f"Sample_Game_{match}_events.json").read_text())["data"]
        reprise = min(a["start"]["frame"] for a in actions if a["period"] == 2)
        images = np.array([int(ligne.split(":")[0]) for ligne in lignes])
        periodes = np.where(images < reprise - 25, 1, 2)
        joueurs = [[p.split(",") for p in ligne.split(":")[1].split(";")] for ligne in lignes]
        joueurs = np.array(joueurs, dtype=float)
        ballon = np.array([ligne.split(":")[2].split(",") for ligne in lignes], dtype=float)
        camps = [joueurs[:, :11], joueurs[:, 11:]]
    equipes = np.repeat([0, 1], [c.shape[1] for c in camps])
    positions = np.concatenate(camps, axis=1) * DIMENSIONS
    ballon = ballon[:, :2] * DIMENSIONS
    for numero in (1, 2):
        ici = periodes == numero
        joues = np.isfinite(positions[ici][..., 0]).mean(axis=0) > 0.02
        places, siens = positions[ici][:, joues], equipes[joues]
        debut = [np.nanmean(places[:200, siens == k, 0]) for k in (0, 1)]
        siens = siens if debut[0] < debut[1] else 1 - siens  # 0 : à gauche au coup d'envoi
        yield numero, places, siens, ballon[ici], np.isfinite(ballon[ici][:, 0])


SOURCES = {
    "idsse": (lire_idsse, 5),
    "skillcorner": (lire_skillcorner, 2),
    "metrica": (lire_metrica, 5),
}


def charger(chemin):
    """Une mi-temps préparée ; le ballon sorti est ramené au bord du terrain."""
    donnees = dict(np.load(chemin))
    donnees["ballon"] = donnees["ballon"].clip(-MARGE, DIMENSIONS + MARGE)
    return donnees


def exemple(mi_temps, hasard):
    """Une fenêtre au hasard, abîmée comme le sont nos positions, et la place du ballon.

    Returns
    -------
    tuple of np.ndarray
        Mesures, présences, positions (FENETRE, PLACES, 2), ballon (FENETRE, 2) et ballon connu.
    """
    debut = hasard.integers(0, len(mi_temps["positions"]) - FENETRE)
    ici = slice(debut, debut + FENETRE)
    places, cotes = choisir_places(mi_temps["positions"][ici], mi_temps["equipes"])
    ballon, vu = mi_temps["ballon"][ici].copy(), mi_temps["vu"][ici]
    derive = np.cumsum(hasard.normal(0, 0.07, places.shape), axis=0)
    places = places + derive - derive.mean(axis=0) + hasard.normal(0, 0.06, places.shape)
    for _ in range(hasard.poisson(3)):  # joueur perdu quelques secondes
        t = hasard.integers(FENETRE)
        places[t : t + hasard.integers(2, 25), hasard.integers(PLACES)] = np.nan
    if hasard.random() < 0.2:
        places[:, hasard.integers(PLACES)] = np.nan
    if hasard.random() < 0.5:
        places[..., 0] = DIMENSIONS[0] - places[..., 0]
        ballon[:, 0] = DIMENSIONS[0] - ballon[:, 0]
        cotes = 1 - cotes
    if hasard.random() < 0.5:
        places[..., 1] = DIMENSIONS[1] - places[..., 1]
        ballon[:, 1] = DIMENSIONS[1] - ballon[:, 1]
    places = places.astype(np.float32)
    connu = vu & np.isfinite(ballon[:, 0])
    return (*mesurer(places, cotes), places, np.nan_to_num(ballon), connu)


class Exemples(torch.utils.data.Dataset):
    """`n` exemples tirés au hasard, toujours les mêmes pour une graine."""

    def __init__(self, matchs, n, graine):
        durees = np.array([len(m["positions"]) for m in matchs], float)
        self.matchs, self.n, self.graine = matchs, n, graine
        self.parts = durees / durees.sum()

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        hasard = np.random.default_rng([self.graine, i])
        return exemple(self.matchs[hasard.choice(len(self.matchs), p=self.parts)], hasard)


@torch.no_grad()
def juger(modele, matchs, appareil, n=384):
    """Écart de la place devinée et log de la densité au vrai ballon, sur des matchs retirés."""
    modele.eval()
    ecarts, densites = [], []
    for lot in torch.utils.data.DataLoader(Exemples(matchs, n, 9), 32):
        mesures, presents, places, ballon, connu = (x.to(appareil) for x in lot)
        bosses = modele(mesures, presents)
        plus_forte = bosses[0].argmax(dim=-1)[..., None, None].expand(-1, -1, 1, 2)
        devine = (torch.nan_to_num(places) + bosses[1]).gather(2, plus_forte)[:, :, 0]
        ecarts.append((devine - ballon).norm(dim=-1)[connu])
        densites.append(log_densite(bosses, places, ballon)[connu])
    modele.train()
    ecarts, densite = torch.cat(ecarts), torch.cat(densites).mean().item()
    return (
        f"écart médian {ecarts.median().item():.2f} m, < 4 m {(ecarts < 4).float().mean():.3f}, "
        f"< 8 m {(ecarts < 8).float().mean():.3f}, log densité {densite:.3f}"
    )


def entrainer(dossier, sortie, sans=(), pas=10000, lot=14, graine=0, ouvriers=8, juges=384):
    """Apprend le réseau sur les mi-temps de `dossier` et enregistre ses poids."""
    chemins = sorted(dossier.glob("*.npz"))
    retires = [c for c in chemins if any(c.stem.startswith(f"{s}_") for s in sans)]
    matchs = [charger(c) for c in chemins if c not in retires]
    controle = [charger(c) for c in retires]
    print(len(matchs), "mi-temps,", len(controle), "retirées", flush=True)
    appareil = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(graine)
    modele = Devin().to(appareil)
    optim = torch.optim.AdamW(modele.parameters(), 2e-3, weight_decay=0.02)
    rythme = torch.optim.lr_scheduler.OneCycleLR(optim, 2e-3, total_steps=pas, pct_start=0.1)
    exemples = Exemples(matchs, pas * lot, graine)
    debut, somme = time.time(), 0.0
    for k, donnees in enumerate(
        torch.utils.data.DataLoader(exemples, lot, num_workers=ouvriers), 1
    ):
        mesures, presents, places, ballon, connu = (x.to(appareil) for x in donnees)
        perte = -log_densite(modele(mesures, presents), places, ballon)[connu].mean()
        optim.zero_grad()
        perte.backward()
        nn.utils.clip_grad_norm_(modele.parameters(), 1.0)
        optim.step()
        rythme.step()
        somme += perte.item()
        if k % 1000 == 0 or k == pas:
            bilan = juger(modele, controle, appareil, juges) if controle else ""
            print(k, f"perte {somme / ((k - 1) % 1000 + 1):.3f}", bilan, flush=True)
            somme = 0.0
    print(f"{time.time() - debut:.0f} s")
    torch.save({nom: x.cpu() for nom, x in modele.state_dict().items()}, sortie)


@torch.no_grad()
def juger_jeu(modele, matchs, appareil, n=256):
    """Part des instants bien jugés (jeu en cours ou arrêté), sur des matchs retirés."""
    modele.eval()
    justes = []
    for lot in torch.utils.data.DataLoader(Exemples(matchs, n, 9), 32):
        mesures, presents, _, _, en_jeu = (x.to(appareil) for x in lot)
        justes.append(((modele(mesures, presents) > 0) == en_jeu).float().mean().item())
    modele.train()
    return f"instants justes {np.mean(justes):.3f}"


def entrainer_jeu(dossier, depart, sortie, sans=(), pas=2000, lot=14, graine=0, ouvriers=8):
    """Apprend « le jeu est en cours » sur les matchs IDSSE de `dossier`, en partant de `depart`."""
    chemins = sorted(dossier.glob("J03*.npz"))
    retires = [c for c in chemins if any(c.stem.startswith(f"{s}_") for s in sans)]
    # Le ballon n'est pas lu : sans lui, « ballon connu » veut dire « ballon en jeu »
    lus = {c: charger(c) for c in chemins}
    lus = {c: {**m, "ballon": np.zeros_like(m["ballon"])} for c, m in lus.items()}
    matchs = [m for c, m in lus.items() if c not in retires]
    controle = [m for c, m in lus.items() if c in retires]
    print(len(matchs), "mi-temps,", len(controle), "retirées", flush=True)
    appareil = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(graine)
    modele = Jeu()
    poids = torch.load(depart, map_location="cpu", weights_only=True)
    modele.load_state_dict(
        {nom: x for nom, x in poids.items() if not nom.startswith("sortie")}, strict=False
    )
    modele.to(appareil)
    optim = torch.optim.AdamW(modele.parameters(), 1e-3, weight_decay=0.05)
    rythme = torch.optim.lr_scheduler.OneCycleLR(optim, 1e-3, total_steps=pas, pct_start=0.1)
    exemples = Exemples(matchs, pas * lot, graine)
    for k, donnees in enumerate(
        torch.utils.data.DataLoader(exemples, lot, num_workers=ouvriers), 1
    ):
        mesures, presents, _, _, en_jeu = (x.to(appareil) for x in donnees)
        perte = nn.functional.binary_cross_entropy_with_logits(
            modele(mesures, presents), en_jeu.float()
        )
        optim.zero_grad()
        perte.backward()
        nn.utils.clip_grad_norm_(modele.parameters(), 1.0)
        optim.step()
        rythme.step()
        if k % 250 == 0 or k == pas:
            bilan = juger_jeu(modele, controle, appareil) if controle else ""
            print(k, f"perte {perte.item():.3f}", bilan, flush=True)
    torch.save({nom: x.cpu() for nom, x in modele.state_dict().items()}, sortie)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commandes = parser.add_subparsers(dest="commande", required=True)
    p = commandes.add_parser("preparer")
    p.add_argument("source", choices=SOURCES)
    p.add_argument("donnees", type=Path, help="dossier des fichiers de la source")
    p.add_argument("match", help="J03WMX, 1886347, 1...")
    p.add_argument("dossier", type=Path)
    e = commandes.add_parser("entrainer")
    e.add_argument("dossier", type=Path)
    e.add_argument("sortie", type=Path)
    e.add_argument("--sans", nargs="*", default=[], help="matchs laissés de côté, pour contrôler")
    e.add_argument("--pas", type=int, default=10000)
    e.add_argument("--lot", type=int, default=14)
    e.add_argument("--graine", type=int, default=0)
    j = commandes.add_parser("jeu")
    j.add_argument("dossier", type=Path)
    j.add_argument("depart", type=Path, help="poids écrits par `entrainer`")
    j.add_argument("sortie", type=Path)
    j.add_argument("--sans", nargs="*", default=[])
    j.add_argument("--pas", type=int, default=2000)
    args = parser.parse_args()
    if args.commande == "jeu":
        entrainer_jeu(args.dossier, args.depart, args.sortie, args.sans, args.pas)
        return
    if args.commande == "entrainer":
        entrainer(args.dossier, args.sortie, args.sans, args.pas, args.lot, args.graine)
        return
    args.dossier.mkdir(parents=True, exist_ok=True)
    lire, pas = SOURCES[args.source]
    prefixe = "M" if args.source == "metrica" else ""
    for numero, positions, equipes, ballon, vu in lire(args.donnees, args.match):
        chemin = args.dossier / f"{prefixe}{args.match}_{numero}.npz"
        ecrire(chemin, positions, equipes, ballon, vu, pas)
        print(chemin.name, len(positions) // pas, "instants, ballon connu", f"{vu.mean():.2f}")


if __name__ == "__main__":
    main()
