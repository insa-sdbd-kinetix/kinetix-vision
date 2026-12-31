"""Entraîne le vérificateur de ballon : une vignette sur cinq images, ballon ou pas (24/12).

Trois étapes. Les détections viennent du cache de `run.py --cache-detections`, sans vérificateur.

1. `vignettes` découpe les candidats d'une vidéo. L'étiquette vient :
   - de l'annotation au format MOT quand la vidéo en a une (`--verite`, TeamTrack) ;
   - sinon de la trajectoire : le ballon bien vu et suivi d'une image à l'autre est vrai, les
     candidats faibles loin de lui sont faux (SoccerTrack v2) ;
   - ou des ballons trouvés par `etiquettes_guidees.py` (`--exemples`), quand le détecteur se trompe
     trop pour que sa trajectoire serve de réponse : le match de nuit.
   Des pieds, des mains et des têtes de joueurs s'ajoutent aux faux.
2. `poses` cherche les ballons posés avant une reprise (corner, coup franc, six mètres), à
   l'endroit annoté de la passe suivante. Une planche montre ce qui est trouvé : les reprises où
   l'on voit bien le ballon sont données à la main (`--bonnes`), les autres sont laissées.
3. `entrainer` apprend sur toutes les vignettes, sauf celles des vidéos de `--validation`. Avec
   `--depart`, il reprend un vérificateur déjà appris, à petits pas.

Exemple :
    python entrainement/verificateur_ballon.py vignettes clip.mp4 det.npz v/ --verite clip.txt
    python entrainement/verificateur_ballon.py poses 128058 det.npz v/ --bonnes 2564 3034
    python entrainement/verificateur_ballon.py entrainer v/ verificateur.pt --validation 118576
"""

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import yaml

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE))

from vision.modules.ballon.verificateur import (  # noqa: E402
    COTE,
    ECARTS,
    Verificateur,
    donner_avis,
    vignettes_ballon,
)


def refuser_reserves(noms, chemin=RACINE / "eval/videos.yaml"):
    """Arrête le programme si une vidéo de mesure est sur le point d'être apprise."""
    reserves = tuple(yaml.safe_load(Path(chemin).read_text(encoding="utf-8"))["reserves"])
    interdits = sorted(nom for nom in map(str, noms) if nom.startswith(reserves))
    if interdits:
        raise SystemExit(f"Vidéos réservées à la mesure (eval/videos.yaml) : {interdits}")


def centres(boites):
    """Centres (n, 2) de boîtes (n, ≥4) x, y, largeur, hauteur."""
    return boites[:, :2] + boites[:, 2:4] / 2


def candidats_fixes(cache, case_px=4, portee=250, vues=40):
    """Candidats revus au même endroit plus de `vues` fois sur une image sur 5 des 20 s autour.

    Un ballon de réserve est un vrai ballon, mais pas celui du match : ni vrai, ni faux.
    """
    cases = defaultdict(set)
    for numero, detections in cache.items():
        if numero % 5 == 0:
            for x, y in centres(detections["ballons"]) // case_px:
                cases[int(x), int(y)].add(numero)
    fixes = {}
    for numero, detections in cache.items():
        marque = []
        for x, y in (centres(detections["ballons"]) // case_px).astype(int):
            revus = set()
            for i in (-1, 0, 1):
                for j in (-1, 0, 1):
                    revus |= cases.get((x + i, y + j), set())
            marque.append(sum(abs(n - numero) <= portee for n in revus) > vues)
        fixes[numero] = np.array(marque, dtype=bool)
    return fixes


def parties_du_corps(personnes, n, rng):
    """`n` points au hasard sur les chaussures, les mains et les têtes : pièges courants."""
    if not len(personnes):
        return np.zeros((0, 2))
    boites = personnes[rng.integers(0, len(personnes), n)]
    hauteurs = rng.choice([0.95, 0.95, 0.9, 0.55, 0.08], n)
    return np.column_stack(
        [
            boites[:, 0] + boites[:, 2] * rng.uniform(0.1, 0.9, n),
            boites[:, 1] + boites[:, 3] * hauteurs,
        ]
    )


def exemples_annotes(cache, ballon, rng, proche=12.0, loin=35.0):
    """{image: [(x, y, 1 ou 0)]} d'après la position (x, y) annotée du ballon de chaque image."""
    fixes = candidats_fixes(cache)
    exemples = {}
    for numero, detections in cache.items():
        if numero not in ballon:
            continue
        candidats = detections["ballons"]
        points = centres(candidats)
        ecarts = np.linalg.norm(points - ballon[numero], axis=1)
        lignes = [(*p, 1) for p in points[ecarts <= proche]]
        if numero % 2 == 0:
            faux = (ecarts >= loin) & ~(fixes[numero] & (candidats[:, 4] >= 0.3))
            lignes += [(*p, 0) for p in points[faux]]
        if lignes and numero % 4 == 0:
            corps = parties_du_corps(detections["personnes"], 3, rng)
            loins = np.linalg.norm(corps - ballon[numero], axis=1) > 2 * loin
            lignes += [(*p, 0) for p in corps[loins]]
        if lignes:
            exemples[numero] = lignes
    return exemples


def exemples_suivis(cache, rng, sure=0.55, faible=0.3, loin=60.0, saut=90.0):
    """{image: [(x, y, 1 ou 0)]} d'après le ballon bien vu et suivi, sans annotation."""
    fixes = candidats_fixes(cache)
    libres = {}
    for numero, detections in cache.items():
        boites = detections["ballons"]
        libres[numero] = boites[~(fixes[numero] & (boites[:, 4] >= faible))]
    surs = {}
    for numero, boites in libres.items():
        ordre = np.argsort(-boites[:, 4])
        if len(boites) and boites[ordre[0], 4] >= sure:
            points = centres(boites)[ordre]
            if len(boites) < 2 or boites[ordre[1], 4] < faible or np.ptp(points[:2], 0).max() < 8:
                surs[numero] = points[0]
    exemples = {}
    for numero, boites in libres.items():
        points, lignes = centres(boites), []
        voisins = [surs[numero + k] for k in (-2, -1, 1, 2) if numero + k in surs]
        if numero in surs:
            vrai = surs[numero]
            if len(voisins) < 2 or np.median(np.linalg.norm(voisins - vrai, axis=1)) >= saut:
                continue
            lignes.append((*vrai, 1))
        else:
            # Ballon mal vu entre deux images sûres : à la place attendue, c'est un vrai difficile
            avant = next((k for k in range(1, 6) if numero - k in surs), None)
            apres = next((k for k in range(1, 6) if numero + k in surs), None)
            if not len(boites) or avant is None or apres is None:
                continue
            a, b = surs[numero - avant], surs[numero + apres]
            attendu = a + (b - a) * avant / (avant + apres)
            ecarts = np.linalg.norm(points - attendu, axis=1)
            if ecarts.min() >= 6 or np.linalg.norm(b - a) >= 60 * (avant + apres):
                continue
            vrai = points[ecarts.argmin()]
            lignes.append((*vrai, 1))
        if numero % 2 == 0:
            faux = (np.linalg.norm(points - vrai, axis=1) > loin) & (boites[:, 4] < faible)
            lignes += [(*p, 0) for p in points[faux]]
            corps = parties_du_corps(cache[numero]["personnes"], 2, rng)
            lignes += [(*p, 0) for p in corps[np.linalg.norm(corps - vrai, axis=1) > 45]]
        exemples[numero] = lignes
    return exemples


def decouper_exemples(chemin_video, exemples, cote=COTE, carte=None):
    """Vignettes (n, 64, 64, 15) et étiquettes (n,) des `exemples` d'une vidéo."""
    from run import lire_images

    vignettes, etiquettes = [], []
    video = cv2.VideoCapture(str(chemin_video))
    lecteur = lire_images(video, min(exemples), max(exemples) + 1, ECARTS, carte)
    for numero, _, voisines in lecteur:
        if numero not in exemples:
            continue
        points = np.array([ligne[:2] for ligne in exemples[numero]])
        boites = np.column_stack([points, np.zeros_like(points)])
        vignettes.append(vignettes_ballon([voisines[e] for e in ECARTS], boites, cote))
        etiquettes += [ligne[2] for ligne in exemples[numero]]
    video.release()
    return np.concatenate(vignettes), np.array(etiquettes)


def ballons_poses(cache, table, reprises, rayon_m=2.5, avant=100, vues=12, case_px=5):
    """Candidats immobiles à l'endroit de chaque reprise, avant qu'elle soit jouée.

    Parameters
    ----------
    cache : dict
        {image: détections}.
    table : np.ndarray
        Table pixel -> mètres.
    reprises : list of tuple
        (image précédente, image de la reprise, position (2,) annotée en mètres).

    Returns
    -------
    dict
        {image de la reprise: {image: [(x, y, 1)]}}.
    """
    from vision.modules.trajectoires.trajectoires import pieds, projeter

    trouves = {}
    for precedente, reprise, position in reprises:
        cases = defaultdict(list)
        for numero in range(max(reprise - avant, precedente + 10, 0), reprise - 3):
            boites = cache[numero]["ballons"] if numero in cache else np.zeros((0, 5))
            if not len(boites):
                continue
            ecarts = np.linalg.norm(projeter(pieds(boites[:, :4]), table) - position, axis=1)
            for x, y in centres(boites)[ecarts < rayon_m]:
                cases[int(x // case_px), int(y // case_px)].append((numero, x, y))
        groupes = [
            [p for i in (-1, 0, 1) for j in (-1, 0, 1) for p in cases.get((a + i, b + j), [])]
            for a, b in list(cases)
        ]
        meilleur = max(groupes, key=len, default=[])
        if len(meilleur) >= vues:
            exemples = defaultdict(list)
            for numero, x, y in meilleur:
                exemples[numero].append((x, y, 1))
            trouves[reprise] = dict(exemples)
    return trouves


def augmenter(x):
    """Miroir, temps à l'envers, zoom, rotation, lumière, couleur, flou et bruit (n, 15, 64, 64)."""
    n, appareil = len(x), x.device
    x = x.float() / 255

    def tirer(bas, haut, *forme):
        return torch.empty(n, *forme, device=appareil).uniform_(bas, haut)

    if torch.rand(1) < 0.5:
        x = x.flip(-1)
    if torch.rand(1) < 0.5:
        x = x.view(n, 5, 3, COTE, COTE).flip(1).reshape(n, 15, COTE, COTE)
    # Un quart des vignettes rapetissées : ballon lointain
    zoom = tirer(0.7, 1.45) * torch.where(torch.rand(n, device=appareil) < 0.25, 1.5, 1.0)
    angle, decalage = tirer(-0.2, 0.2), tirer(-0.06, 0.06, 2)
    c, s = zoom * angle.cos(), zoom * angle.sin()
    lignes = [torch.stack([c, -s, decalage[:, 0]], 1), torch.stack([s, c, decalage[:, 1]], 1)]
    grille = F.affine_grid(torch.stack(lignes, 1), x.shape, align_corners=False)
    x = F.grid_sample(x, grille, align_corners=False).view(n, 5, 3, COTE, COTE)
    x = x * tirer(0.6, 1.5, 1, 1, 1, 1) * tirer(0.85, 1.15, 1, 3, 1, 1)
    x = (x + tirer(-0.12, 0.12, 1, 1, 1, 1)).clamp(0, 1).reshape(n, 15, COTE, COTE)
    if torch.rand(1) < 0.3:  # compression, mise au point
        flou = F.avg_pool2d(F.pad(x, (1, 1, 1, 1), mode="replicate"), 3, 1)
        x = 0.7 * flou + 0.3 * x
    return x + torch.randn_like(x) * 0.02


def poids_tirage(etiquettes, sources):
    """Chance de tirer chaque vignette : vrais et faux à égalité, et autant pour chaque source."""
    poids = np.zeros(len(etiquettes))
    for source in np.unique(sources):
        for etiquette in (0, 1):
            groupe = (sources == source) & (etiquettes == etiquette)
            # Les ballons posés sont rares et se ressemblent : moins souvent que le jeu
            poids[groupe] = (0.3 if source == "pose" else 1.0) / max(groupe.sum(), 1)
    return poids


def entrainer(dossier, sortie, validation=(), pas=5000, lot=512, depart=None):
    """Entraîne sur les fichiers .npz de `dossier` ; mesure sur ceux dont le nom contient un mot
    de `validation`. `depart` : vérificateur à reprendre, au lieu de partir de zéro."""
    appris, mesures = [], []
    fichiers = sorted(Path(dossier).glob("*.npz"))
    refuser_reserves(chemin.name for chemin in fichiers)
    for chemin in fichiers:
        with np.load(chemin) as z:
            morceau = (z["vignettes"], z["etiquettes"], str(z["source"]))
        (mesures if any(mot in chemin.name for mot in validation) else appris).append(morceau)
    vignettes = torch.from_numpy(np.concatenate([v for v, *_ in appris]))
    etiquettes = np.concatenate([e for _, e, _ in appris])
    sources = np.concatenate([np.full(len(e), source) for _, e, source in appris])
    print(f"{len(etiquettes)} vignettes, {etiquettes.sum()} ballons", flush=True)

    torch.manual_seed(0)
    appareil = "cuda" if torch.cuda.is_available() else "cpu"
    modele = Verificateur().to(appareil).to(memory_format=torch.channels_last)
    if depart:
        modele.load_state_dict(torch.load(depart, map_location=appareil, weights_only=True))
    vitesse = 5e-4 if depart else 4e-3
    optimiseur = torch.optim.AdamW(modele.parameters(), vitesse, weight_decay=0.02)
    rythme = torch.optim.lr_scheduler.OneCycleLR(
        optimiseur, vitesse, total_steps=pas, pct_start=0.1
    )
    echelle = torch.amp.GradScaler(appareil, enabled=appareil == "cuda")
    poids = torch.from_numpy(poids_tirage(etiquettes, sources))
    cibles = torch.from_numpy(etiquettes).float()
    for k in range(1, pas + 1):
        tires = torch.multinomial(poids, lot, replacement=True)
        x = augmenter(vignettes[tires].to(appareil).permute(0, 3, 1, 2))
        y = cibles[tires].to(appareil) * 0.96 + 0.02
        with torch.autocast(appareil, enabled=appareil == "cuda"):
            cotes = modele(x.to(memory_format=torch.channels_last))
        perte = F.binary_cross_entropy_with_logits(cotes.float(), y)
        optimiseur.zero_grad()
        echelle.scale(perte).backward()
        echelle.step(optimiseur)
        echelle.update()
        rythme.step()
        if k % 1000 == 0 or k == pas:
            torch.save(modele.state_dict(), sortie)
            print(f"pas {k} : perte {perte.item():.3f}", mesurer(modele, mesures), flush=True)


def mesurer(modele, morceaux):
    """Part des ballons gardés et des autres objets pris pour un ballon, pour chaque source."""
    modele.eval()
    bilans = []
    for source in sorted({m[2] for m in morceaux}):
        avis, etiquettes = [], []
        for vignettes, reponses, origine in morceaux:
            if origine == source:
                avis += [donner_avis(modele, v) for v in np.array_split(vignettes, 40) if len(v)]
                etiquettes.append(reponses)
        avis, vrais = np.concatenate(avis), np.concatenate(etiquettes) == 1
        bilan = f"{source} : ballons gardés {np.mean(avis[vrais] > 0.5):.3f}"
        if not vrais.all():
            bilan += f", autres acceptés {np.mean(avis[~vrais] > 0.5):.3f}"
        bilans.append(bilan)
    modele.train()
    return " | ".join(bilans)


def etape_vignettes(args):
    """Vignettes des candidats d'une vidéo, voir `exemples_annotes` et `exemples_suivis`."""
    from run import charger_cache

    refuser_reserves([Path(args.video).stem])
    cache = charger_cache(args.cache)
    rng = np.random.default_rng(0)
    if args.verite:
        pistes = np.loadtxt(args.verite, delimiter=",", ndmin=2)
        aires = {
            i: np.median(np.prod(pistes[pistes[:, 1] == i, 4:6], 1)) for i in set(pistes[:, 1])
        }
        ballon = min(aires, key=aires.get)  # la piste aux plus petites boîtes
        lignes = pistes[pistes[:, 1] == ballon]
        premiere = pistes[:, 0].min()
        points = dict(
            zip((lignes[:, 0] - premiere).astype(int), centres(lignes[:, 2:6]), strict=True)
        )
        exemples, source = exemples_annotes(cache, points, rng), "teamtrack"
    elif args.exemples:
        exemples, source = defaultdict(list), "guide"
        for numero, *exemple in np.load(args.exemples):
            exemples[int(numero)].append(tuple(exemple))
    else:
        exemples, source = exemples_suivis(cache, rng), "match"
    vignettes, etiquettes = decouper_exemples(args.video, exemples, args.cote)
    enregistrer(args.sortie, Path(args.video).stem, vignettes, etiquettes, source)


def etape_poses(args):
    """Vignettes des ballons posés d'un match, avec une planche par reprise pour les choisir."""
    from eval.chargeurs import charger_ballon, charger_evenements
    from run import charger_cache, charger_config, charger_table

    refuser_reserves([args.match])
    with open(args.videos, encoding="utf-8") as f:
        fiche = yaml.safe_load(f)["matchs"][args.match]
    cfg = charger_config(args.config, args.match)
    debut = fiche.get("debut_clip", 0)
    ballon = charger_ballon(fiche["ballon"])
    milieu = np.array([cfg["terrain"]["longueur_m"], cfg["terrain"]["largeur_m"]]) / 2
    positions = np.column_stack([ballon["x_m"], ballon["y_m"]]) + milieu
    evenements = charger_evenements(fiche["evenements"], fiche.get("mi_temps", 1))
    images = sorted({e["image"] - debut for e in evenements})
    cache = charger_cache(args.cache)
    reprises = [
        (avant, k, positions[k + debut])
        for avant, k in zip([-999, *images], images, strict=False)
        if k - avant >= 75 and 0 < k <= max(cache) and k + debut < len(positions)
    ]
    trouves = ballons_poses(cache, charger_table(cfg), reprises)
    lignes, gardees = [], []
    for reprise, exemples in trouves.items():
        vignettes, _ = decouper_exemples(fiche["source"], exemples)
        rangs = np.linspace(0, len(vignettes) - 1, 12).astype(int)
        lignes.append(np.hstack([vignettes[k][:, :, 6:9] for k in rangs]))
        cv2.putText(lignes[-1], str(reprise), (2, 12), 0, 0.4, (0, 255, 255), 1)
        if reprise in args.bonnes:
            gardees.append(vignettes)
    if lignes:
        cv2.imwrite(str(Path(args.sortie) / f"{args.match}_pose.jpg"), np.vstack(lignes))
    if gardees:
        vignettes = np.concatenate(gardees)
        enregistrer(args.sortie, f"{args.match}_pose", vignettes, np.ones(len(vignettes)), "pose")


def enregistrer(dossier, nom, vignettes, etiquettes, source):
    """Écrit un fichier de vignettes, relu par `entrainer`."""
    chemin = Path(dossier) / f"{nom}.npz"
    etiquettes = etiquettes.astype(np.uint8)
    np.savez(chemin, vignettes=vignettes, etiquettes=etiquettes, source=source)
    print(f"{chemin} : {len(etiquettes)} vignettes, {etiquettes.sum()} ballons")


def main():
    parseur = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    etapes = parseur.add_subparsers(dest="etape", required=True)
    p = etapes.add_parser("vignettes")
    p.add_argument("video")
    p.add_argument("cache", help="détections de run.py --cache-detections")
    p.add_argument("sortie", help="dossier des vignettes")
    p.add_argument("--verite", help="annotation MOT avec le ballon ; sinon, ballon bien suivi")
    p.add_argument("--exemples", help="exemples.npy de etiquettes_guidees.py")
    p.add_argument("--cote", type=int, default=COTE, help="côté découpé : 0,2 x taille des tuiles")
    p = etapes.add_parser("poses")
    p.add_argument("match")
    p.add_argument("cache")
    p.add_argument("sortie")
    p.add_argument("--bonnes", type=int, nargs="*", default=[], help="images des reprises gardées")
    p.add_argument("--config", default="configs/football.yaml")
    p.add_argument("--videos", default="eval/videos.yaml")
    p = etapes.add_parser("entrainer")
    p.add_argument("dossier")
    p.add_argument("sortie", help="poids du vérificateur (.pt)")
    p.add_argument("--validation", nargs="*", default=[], help="mots des noms de fichiers à part")
    p.add_argument("--pas", type=int, default=5000)
    p.add_argument("--depart", help="vérificateur à reprendre")
    args = parseur.parse_args()
    if args.etape == "entrainer":
        entrainer(args.dossier, args.sortie, args.validation, args.pas, depart=args.depart)
        return
    Path(args.sortie).mkdir(parents=True, exist_ok=True)
    etape_vignettes(args) if args.etape == "vignettes" else etape_poses(args)


if __name__ == "__main__":
    main()
