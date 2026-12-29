"""Lecteur de numéros de maillot (vision/modules/suivi/numeros.py) : données, entraînement, mesure.

    python entrainement/numeros_maillots.py telecharger <match> [...]
    python entrainement/numeros_maillots.py etiqueter <match> [...]
    python entrainement/numeros_maillots.py extraire <match> [...]
    python entrainement/numeros_maillots.py entrainer <sortie.pt> <dossier de polices> <match> [...]
    python entrainement/numeros_maillots.py mesurer <poids.pt> <match> [...]

SoccerTrack v2 donne le numéro des joueurs dans le fichier de suivi (positions en mètres) et les
boîtes en pixels dans les fichiers MOT, sans lien entre les deux. `etiqueter` les relie : décalage
dans le temps trouvé sur le centre de gravité des joueurs, puis joueur le plus proche au sol,
seconde par seconde (une piste MOT change parfois de joueur).

Avec ~22 maillots par match, un réseau entraîné sur toutes les vignettes reconnaît le joueur au
lieu de lire. Deux parades :
- des dossards dessinés, de toutes les couleurs et de 1 à 99 ;
- parmi les vraies vignettes, seulement celles qu'un lecteur entraîné sur d'autres matchs lit
  correctement (7 % : il faut être de dos et côté caméra). Sur les autres, le réseau apprend à
  répondre « je ne sais pas ».
"""

import re
import sys
import warnings
from copy import deepcopy
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from scipy.optimize import linear_sum_assignment
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vision.modules.suivi.apparence import recouvrements
from vision.modules.suivi.numeros import NUMEROS, TAILLE, Lecteur, charger_lecteur, lire
from vision.modules.terrain.terrain import table_projection
from vision.modules.trajectoires.trajectoires import pieds, projeter

warnings.filterwarnings("ignore", "Mean of empty slice|All-NaN|Degrees of freedom", RuntimeWarning)

BRUT = Path("donnees/soccertrack_v2/raw")
MOT = Path("donnees/soccertrack_v2/mot")
DOSSIER = Path("donnees/entrainement/numeros")
DIMENSIONS = np.array([105.0, 68.0])
OCTETS_SUIVI = 24_000_000  # début du fichier de suivi : 10 min sur 90, assez pour nos extraits
GRAND = 92  # vignette avec de la marge, pour les décalages aléatoires
PAS = 5  # images


def telecharger(match):
    """Début du fichier de suivi, feuille de match et calibration (Hugging Face)."""
    import requests
    from huggingface_hub import get_token, hf_hub_url

    dossier = BRUT / match
    dossier.mkdir(parents=True, exist_ok=True)
    for nom in ("tracker_box_metadata.xml", "homography.npy", "mapx.npy", "tracker_box_data.xml"):
        chemin = dossier / f"{match}_{nom}"
        if chemin.exists():
            continue
        entetes = {"Authorization": f"Bearer {get_token()}"}
        if nom == "tracker_box_data.xml":
            entetes["Range"] = f"bytes=0-{OCTETS_SUIVI}"
        adresse = hf_hub_url(
            "atomscott/soccertrack-v2", f"raw/{match}/{match}_{nom}", repo_type="dataset"
        )
        reponse = requests.get(adresse, headers=entetes, timeout=60)
        reponse.raise_for_status()
        chemin.write_bytes(reponse.content)
        print(chemin, len(reponse.content))


def lire_suivi(match):
    """Position de chaque joueur du fichier de suivi.

    Returns
    -------
    positions : np.ndarray
        Tableau (images, joueurs, 2) en mètres, NaN si absent.
    numeros : np.ndarray
        Numéro de maillot (joueurs,).
    """
    feuille = (BRUT / match / f"{match}_tracker_box_metadata.xml").read_text("utf-8")
    numeros = {}
    for balise in re.findall(r"<player [^>]*>", feuille):
        champs = dict(re.findall(r'(\w+)="([^"]*)"', balise))
        if champs.get("shirtNumber", "").isdigit() and "id" in champs:
            numeros[champs["id"]] = int(champs["shirtNumber"])
    points, image = [], None
    suivi = BRUT / match / f"{match}_tracker_box_data.xml"
    with open(suivi, encoding="utf-8", errors="ignore") as f:
        for ligne in f:
            if trouve := re.search(r'frameNumber="(\d+)"', ligne):
                image = int(trouve.group(1))
            trouve = re.search(r'playerId="(\d+)" loc="\[([-\d.]+), ([-\d.]+)\]"', ligne)
            if trouve and trouve.group(1) in numeros:
                points.append((image, trouve.group(1), *map(float, trouve.groups()[1:])))
    joueurs = sorted({p[1] for p in points})
    positions = np.full((max(p[0] for p in points) + 1, len(joueurs), 2), np.nan)
    for image, joueur, x, y in points:
        positions[image, joueurs.index(joueur)] = np.array([x, y]) * DIMENSIONS
    return positions, np.array([numeros[j] for j in joueurs])


def caler(pistes, suivi, images):
    """Décalage d'images et sens des axes qui superposent les deux nuages de joueurs.

    Le centre et l'étalement du nuage suffisent : pas besoin de savoir qui est qui.
    """
    essais = []
    resume = [np.concatenate([f(p, axis=1) for f in (np.nanmean, np.nanstd)], 1) for p in (pistes,)]
    for sens in ((1, 1), (-1, 1), (1, -1), (-1, -1)):
        tourne = suivi * sens + DIMENSIONS * (np.array(sens) < 0)
        s = np.concatenate([np.nanmean(tourne, axis=1), np.nanstd(tourne, axis=1)], axis=1)
        for decalage in range(-images[-1], len(suivi), 3):
            k = images + decalage
            dedans = (k >= 0) & (k < len(suivi))
            if dedans.mean() > 0.5:
                ecart = np.abs(resume[0][dedans] - s[k[dedans]]).sum(axis=1)
                essais.append((np.nanmean(ecart), decalage, sens))
    _, decalage, sens = min(essais)
    return decalage, suivi * sens + DIMENSIONS * (np.array(sens) < 0)


def etiqueter(match, fenetre=10):
    """Numéro de chaque piste MOT, seconde par seconde ; 0 quand la position ne tranche pas."""
    suivi, numeros = lire_suivi(match)
    carte = np.load(BRUT / match / f"{match}_mapx.npy")
    homographie = np.linalg.inv(np.load(BRUT / match / f"{match}_homography.npy"))
    table = table_projection(carte, homographie)
    mot = np.loadtxt(MOT / f"{match}.txt", delimiter=",", usecols=range(6))
    mot = mot[mot[:, 0] % PAS == 0]
    images, i = np.unique(mot[:, 0].astype(int), return_inverse=True)
    pistes, j = np.unique(mot[:, 1].astype(int), return_inverse=True)
    positions = np.full((len(images), len(pistes), 2), np.nan)
    positions[i, j] = projeter(pieds(mot[:, 2:6]), table)
    decalage, suivi = caler(positions, suivi, images)
    k = images + decalage
    proches = np.full((len(images), *suivi.shape[1:]), np.nan)
    dedans = (k >= 0) & (k < len(suivi))
    proches[dedans] = suivi[k[dedans]]
    ecarts = np.linalg.norm(positions[:, :, None] - proches[:, None], axis=3)
    lignes = []
    for t in range(0, len(images), 5):
        cout = np.nanmean(ecarts[max(t - fenetre, 0) : t + fenetre + 1], axis=0)
        cout = np.nan_to_num(cout, nan=99.0)
        for p, n in zip(*linear_sum_assignment(cout), strict=True):
            sur = cout[p, n] < 3 and np.partition(cout[p], 1)[1] - cout[p, n] > 1.5
            lignes.append((images[t], pistes[p], numeros[n] if sur else 0))
    lignes = np.array(lignes)
    DOSSIER.mkdir(parents=True, exist_ok=True)
    np.save(DOSSIER / f"{match}_etiquettes.npy", lignes)
    print(f"{match} : décalage {decalage}, étiquettes sûres {(lignes[:, 2] > 0).mean():.0%}")


def fenetre_large(image, boite):
    """Vignette (92, 92, 3) autour du dos, un quart plus large que celle de `decouper_dos`."""
    from vision.modules.suivi.numeros import BAS, HAUT

    x, y, w, h = boite
    zoom = GRAND / TAILLE
    demi, milieu, haut = 0.33 * (w + 0.24 * h) * zoom, (HAUT + BAS) / 2, (BAS - HAUT) / 2 * zoom
    source = np.float32(
        [[x + w / 2 - demi, y + (milieu - haut) * h], [x + w / 2 + demi, 0], [0, 0]]
    )
    source[1, 1], source[2] = source[0, 1], (source[0, 0], y + (milieu + haut) * h)
    but = np.float32([[0, 0], [GRAND, 0], [0, GRAND]])
    affine = cv2.getAffineTransform(source, but)
    return cv2.cvtColor(cv2.warpAffine(image, affine, (GRAND, GRAND)), cv2.COLOR_BGR2RGB)


def extraire(match, hauteur_min=40, recouvrement_max=0.25):
    """Vignettes des joueurs au numéro connu, une image sur 10."""
    etiquettes = np.load(DOSSIER / f"{match}_etiquettes.npy")
    mot = np.loadtxt(MOT / f"{match}.txt", delimiter=",", usecols=range(6))
    video = cv2.VideoCapture(str(MOT / "clips" / f"{match}.mp4"))
    vignettes, infos, numero = [], [], 0
    while video.grab():
        lignes = mot[mot[:, 0] == numero] if numero % (2 * PAS) == 0 else []
        if len(lignes):
            image = video.retrieve()[1]
            instants = etiquettes[:, 0]
            proche = etiquettes[instants == instants[np.abs(instants - numero).argmin()]]
            noms = dict(proche[:, 1:].tolist())
            visibles = recouvrements(lignes[:, 2:6]) < recouvrement_max
            for ligne in lignes[visibles & (lignes[:, 5] >= hauteur_min)]:
                maillot = noms.get(int(ligne[1]), 0)
                if 0 < maillot < 100:
                    vignettes.append(fenetre_large(image, ligne[2:6]))
                    infos.append((numero, int(ligne[1]), maillot))
        numero += 1
    np.savez(DOSSIER / f"{match}.npz", vignettes=np.array(vignettes), infos=np.array(infos))
    print(f"{match} : {numero} images, {len(infos)} vignettes")


def dessiner(alea, numero, polices):
    """Dossard dessiné (92, 92, 3) : torse uni ou rayé, numéro contrasté, flou d'un plan large."""
    c = 2 * GRAND
    gris = np.array([0.3, 0.59, 0.11])
    maillot, encre = alea.integers(0, 256, (2, 3))
    while abs((maillot - encre) @ gris) < 60:
        encre = (
            alea.integers(0, 256, 3) if alea.random() < 0.6 else np.full(3, alea.choice([0, 255]))
        )
        maillot = alea.integers(0, 256, 3)
    gazon = np.clip(np.array([60, 110, 60]) + alea.integers(-35, 60, 3), 0, 255)
    image = Image.new("RGB", (c, c), tuple(map(int, gazon)))
    dessin = ImageDraw.Draw(image)
    milieu, large, haut = c / 2 + alea.integers(-10, 11), alea.uniform(0.5, 0.9) * c / 1.3, 0.05 * c
    gauche, droite = milieu - large / 2, milieu + large / 2
    dessin.rounded_rectangle([gauche, haut, droite, c + 30], 18, fill=tuple(map(int, maillot)))
    if alea.random() < 0.35:
        rayure = tuple(map(int, np.clip(maillot + alea.integers(-90, 91, 3), 0, 255)))
        pas = int(alea.integers(10, 30))
        for k in range(0, c, pas):
            if pas % 2:
                dessin.rectangle([gauche, haut + k, droite, haut + k + pas / 2], fill=rayure)
            elif k < large:
                dessin.rectangle([gauche + k, haut, gauche + k + pas / 2, c], fill=rayure)
    dessin.ellipse([milieu - 20, haut - 45, milieu + 20, haut + 5], fill=(20, 15, 15))
    taille = int(alea.uniform(0.42, 0.72) * large) + (10 if numero < 10 else 0)
    police = ImageFont.truetype(str(polices[alea.integers(len(polices))]), taille)
    x0, y0, x1, _ = dessin.textbbox((0, 0), str(numero), font=police)
    place = (milieu - (x0 + x1) / 2 + alea.integers(-5, 6), alea.uniform(0.2, 0.36) * c - y0)
    dessin.text(place, str(numero), font=police, fill=tuple(map(int, encre)))
    # Penché, puis réduit à la taille d'un joueur lointain, bruité et compressé
    affine = cv2.getRotationMatrix2D((c / 2, c / 2), alea.uniform(-14, 14), 1)
    affine[0, 1] += alea.uniform(-0.1, 0.1)
    image = cv2.warpAffine(np.array(image), affine, (c, c), borderMode=cv2.BORDER_REPLICATE)
    petit = int(GRAND * alea.uniform(0.2, 0.75))
    image = cv2.resize(image, (petit, petit), interpolation=cv2.INTER_AREA)
    image = np.clip(image + alea.normal(0, alea.uniform(0, 9), image.shape), 0, 255)
    qualite = [cv2.IMWRITE_JPEG_QUALITY, int(alea.integers(50, 95))]
    image = cv2.imdecode(cv2.imencode(".jpg", image.astype(np.uint8), qualite)[1], 1)
    return cv2.resize(image, (GRAND, GRAND))


def varier(lot):
    """Fenêtre de 64 px décalée, tournée et zoomée au hasard, couleurs permutées ou inversées."""
    n, hasard = len(lot), lambda a, b: torch.empty(n).uniform_(a, b)
    x = torch.from_numpy(lot).permute(0, 3, 1, 2).float()
    zoom, angle = TAILLE / GRAND * hasard(0.85, 1.18), hasard(-0.13, 0.13)
    theta = torch.zeros(n, 2, 3)
    theta[:, 0, 0], theta[:, 1, 1] = zoom * hasard(0.9, 1.1), zoom * hasard(0.93, 1.07)
    theta[:, 0, 1], theta[:, 1, 0] = angle * zoom, -angle * zoom
    theta[:, 0, 2], theta[:, 1, 2] = hasard(-0.12, 0.12), hasard(-0.1, 0.1)
    grille = nn.functional.affine_grid(theta, (n, 3, TAILLE, TAILLE), align_corners=False)
    x = nn.functional.grid_sample(x, grille, align_corners=False, padding_mode="border")
    permute = torch.stack([torch.eye(3)[torch.randperm(3)] for _ in range(n)])
    garde = torch.rand(n) < 0.5
    x[garde] = torch.einsum("nij,njhw->nihw", permute, x)[garde]
    inverse = torch.rand(n) < 0.2
    x[inverse] = 255 - x[inverse]
    x = x * hasard(0.75, 1.25).view(-1, 1, 1, 1) + hasard(-20, 20).view(-1, 1, 1, 1)
    return x.clamp(0, 255)


def au_centre(vignettes):
    """Fenêtre de `decouper_dos` au centre d'une vignette large."""
    marge = (GRAND - TAILLE) // 2
    return vignettes[:, marge : marge + TAILLE, marge : marge + TAILLE]


def apprendre(modele, tirer, etapes, pas_max):
    """Entraîne sur `etapes` lots de `tirer()` : vignettes et numéros, 0 = illisible."""
    appareil = next(modele.parameters()).device
    optimiseur = torch.optim.AdamW(modele.parameters(), pas_max, weight_decay=0.03)
    rythme = torch.optim.lr_scheduler.OneCycleLR(
        optimiseur, pas_max, total_steps=etapes, pct_start=0.15
    )
    pertes = []
    for etape in range(etapes):
        vignettes, numeros = tirer()
        numeros = torch.from_numpy(numeros).to(appareil)
        modele.train()
        dizaine, unite = (x.log_softmax(1) for x in modele(varier(vignettes).to(appareil)))
        lu = numeros > 0
        cible = torch.where(numeros < 10, 10, numeros // 10)
        perte = nn.functional.nll_loss(dizaine[lu], cible[lu])
        perte = perte + nn.functional.nll_loss(unite[lu], numeros[lu] % 10)
        if not lu.all():  # illisible : tous les chiffres à égalité
            perte = perte - 0.25 * (dizaine[~lu].mean() + unite[~lu].mean())
        optimiseur.zero_grad()
        perte.backward()
        optimiseur.step()
        rythme.step()
        pertes.append(perte.item())
        if etape % 200 == 199:
            print(f"  {etape + 1}/{etapes} perte {np.mean(pertes[-200:]):.3f}", flush=True)
    return modele.eval()


def entrainer(sortie, polices, matchs, n_dessins=48000, largeur=16):
    """Dessins, puis tri croisé des vraies vignettes, puis apprentissage final."""
    alea = np.random.default_rng(0)
    torch.manual_seed(0)
    polices = sorted(p for p in Path(polices).iterdir() if p.suffix.lower() == ".ttf")
    numeros = alea.integers(1, 100, n_dessins)
    numeros[: n_dessins // 5] = alea.integers(1, 10, n_dessins // 5)
    dessins = np.array([dessiner(alea, int(n), polices) for n in numeros])
    donnees = [np.load(DOSSIER / f"{match}.npz") for match in matchs]
    vrais = np.concatenate([d["vignettes"] for d in donnees])
    vrais_numeros = np.concatenate([d["infos"][:, 2] for d in donnees])
    match = np.concatenate([np.full(len(d["infos"]), k) for k, d in enumerate(donnees)])
    print(f"{len(vrais)} vraies vignettes, {n_dessins} dessins", flush=True)

    def tirage(lisibles, illisibles):
        # Racine du nombre de vignettes : un joueur souvent lisible ne prend pas toute la place
        joueurs = match[lisibles] * 100 + vrais_numeros[lisibles]
        _, rang, nombre = np.unique(joueurs, return_inverse=True, return_counts=True)
        chances = 1 / np.sqrt(nombre[rang])

        def tirer(n_dessines=48, n_lisibles=56, n_illisibles=24):
            a = alea.integers(0, n_dessins, n_dessines)
            b = alea.choice(lisibles, n_lisibles, p=chances / chances.sum())
            c = alea.choice(illisibles, n_illisibles)
            vignettes = np.concatenate([dessins[a], vrais[b], vrais[c]])
            zeros = np.zeros(n_illisibles, dtype=int)
            return vignettes, np.concatenate([numeros[a], vrais_numeros[b], zeros]).astype(int)

        return tirer

    def juger(modele, lignes):
        """Probabilité du vrai numéro et bonne réponse, pour trier lisibles et illisibles."""
        p = np.exp(lire(modele, list(au_centre(vrais[lignes]))))
        bonne = NUMEROS[p.argmax(axis=1)] == vrais_numeros[lignes]
        return p[np.arange(len(lignes)), vrais_numeros[lignes] - 1], bonne

    def tirer_dessins():
        a = alea.integers(0, n_dessins, 128)
        return dessins[a], numeros[a].astype(int)

    appareil = "cuda" if torch.cuda.is_available() else "cpu"
    base = apprendre(Lecteur(largeur).to(appareil), tirer_dessins, 7800, 3e-3)
    proba, bonne = juger(base, np.arange(len(vrais)))
    for _ in range(2):
        lisibles, illisibles = (proba > 0.05) & bonne, proba < 0.012
        print(f"{lisibles.sum()} vignettes lisibles, {illisibles.sum()} illisibles", flush=True)
        jugement = proba.copy(), bonne.copy()
        for moitie in (0, 1):
            appris = match % 2 == moitie
            tirer = tirage(np.flatnonzero(lisibles & appris), np.flatnonzero(illisibles & appris))
            modele = apprendre(deepcopy(base), tirer, 600, 2e-3)
            autres = np.flatnonzero(~appris)
            jugement[0][autres], jugement[1][autres] = juger(modele, autres)
        proba, bonne = jugement
    tirer = tirage(np.flatnonzero((proba > 0.02) & bonne), np.flatnonzero(proba < 0.011))
    modele = apprendre(base, tirer, 21000, 2e-3)
    Path(sortie).parent.mkdir(parents=True, exist_ok=True)
    poids = {cle: valeur.cpu() for cle, valeur in modele.state_dict().items()}
    torch.save({"largeur": largeur, "poids": poids}, sortie)


def mesurer(modele, matchs):
    """Part de vignettes nettes (voir `numeros.compter_nettes`) et justesse, matchs jamais vus."""
    for match in matchs:
        donnees = np.load(DOSSIER / f"{match}.npz")
        p = np.exp(lire(modele, list(au_centre(donnees["vignettes"]))))
        sur, juste = p.max(axis=1) > 0.4, NUMEROS[p.argmax(axis=1)] == donnees["infos"][:, 2]
        print(f"{match} : nettes {sur.mean():.1%}, justes {juste[sur].mean():.1%}")


def main():
    commande, *reste = sys.argv[1:]
    if commande == "entrainer":
        entrainer(reste[0], reste[1], reste[2:])
    elif commande == "mesurer":
        mesurer(charger_lecteur(reste[0]), reste[1:])
    else:
        for match in reste:
            {"telecharger": telecharger, "etiqueter": etiqueter, "extraire": extraire}[commande](
                match
            )


if __name__ == "__main__":
    main()
