"""Lecteur de numéros de maillot (vision/modules/suivi/numeros.py) : données, entraînement, mesure.

    python entrainement/numeros_maillots.py extraire <resultat.json> <gsr.npy> <video> <sortie>
    python entrainement/numeros_maillots.py convertir <SJN-210k> <sjn>
    python entrainement/numeros_maillots.py entrainer <sortie.pt> <polices> <sjn> <vignettes>...
    python entrainement/numeros_maillots.py mesurer <poids.pt> <vignettes>...

`extraire` part d'un résultat de `run.py` sur une mi-temps entière et du GSR compacté du même moment
(`eval/chargeurs.py`), qui donne le numéro de chaque joueur au sol. La sortie s'appelle
`<match>_<mi-temps>` ; deux fichiers sont écrits, `.npy` (vignettes) et `_numeros.npy`.

Avec ~22 maillots par match, et souvent les mêmes équipes d'un match à l'autre, un réseau entraîné
sur nos seules vignettes récite les numéros qu'il a vus. Quatre parades :
- SJN-210k (Zenodo 14247819, CC BY-SA 4.0 ; citer Li et al., CVPR Workshops 2018), des maillots
  d'autres clubs : `convertir` met ses 20 466 numéros au format de nos vignettes ;
- des numéros de 1 à 99 dessinés sur de vrais dos, et des dossards entièrement dessinés ;
- parmi nos vignettes, seulement celles qu'un lecteur entraîné sur d'autres matchs lit
  correctement (une sur dix : il faut être de dos et côté caméra). Sur les autres, le réseau
  apprend à répondre « je ne sais pas » ;
- un tirage par numéro : le 55, porté dans trois matchs, ne pèse pas plus que le 35.
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from entrainement.verificateur_ballon import refuser_reserves
from eval.chargeurs import charger_gsr
from vision.modules.suivi.apparence import recouvrements
from vision.modules.suivi.numeros import (
    BAS,
    HAUT,
    NUMEROS,
    TAILLE,
    Lecteur,
    chances,
    charger_lecteur,
    lire,
)

GRAND = 80  # vignette avec de la marge, pour les décalages aléatoires
PAS = 10  # images
DOUTE = 0.03  # part de vignettes mal étiquetées : une erreur sûre ne coûte pas l'infini


def fenetre_large(image, boite):
    """Vignette (80, 80, 3) autour du dos, un quart plus large que celle de `decouper_dos`."""
    x, y, w, h = boite
    zoom = GRAND / TAILLE
    demi, milieu, haut = 0.33 * (w + 0.24 * h) * zoom, (HAUT + BAS) / 2, (BAS - HAUT) / 2 * zoom
    x0, y0 = x + w / 2 - demi, y + (milieu - haut) * h
    source = np.float32([[x0, y0], [x + w / 2 + demi, y0], [x0, y + (milieu + haut) * h]])
    affine = cv2.getAffineTransform(source, np.float32([[0, 0], [GRAND, 0], [0, GRAND]]))
    vignette = cv2.warpAffine(image, affine, (GRAND, GRAND), borderMode=cv2.BORDER_REPLICATE)
    return cv2.cvtColor(vignette, cv2.COLOR_BGR2RGB)


def numeros_au_sol(positions, verite, distance_max=3.0):
    """Numéro (n,) de chaque position (n, 2) en mètres, 0 si le GSR ne tranche pas.

    Le joueur et sa position GSR doivent être chacun le plus proche de l'autre.
    """
    numeros = np.zeros(len(positions), dtype=int)
    if not len(positions) or not len(verite):
        return numeros
    ecarts = np.linalg.norm(verite[:, None, 9:11] + [52.5, 34.0] - positions[None], axis=2)
    ecarts = np.nan_to_num(ecarts, nan=99.0)
    proche = ecarts.argmin(axis=0)
    rangs = np.arange(len(positions))
    sur = (ecarts[proche, rangs] < distance_max) & (ecarts.argmin(axis=1)[proche] == rangs)
    numeros[sur] = verite[proche[sur], 4]
    return np.where((numeros > 0) & (numeros < 100), numeros, 0)


def extraire(resultat, gsr, video, sortie, hauteur_min=36, recouvrement_max=0.25):
    """Vignettes des joueurs au numéro connu, une image sur 10."""
    images = json.loads(Path(resultat).read_text("utf-8"))["frames"][::PAS]
    premiere, derniere = images[0]["frame_index"], images[-1]["frame_index"]
    verite = charger_gsr(gsr, premiere, derniere + 1)
    capture = cv2.VideoCapture(str(video))
    capture.set(cv2.CAP_PROP_POS_FRAMES, premiere)
    vignettes, numeros, courante = [], [], premiere - 1
    for contenu in images:
        while courante < contenu["frame_index"]:
            if not capture.grab():
                raise ValueError(f"{video} : image {courante + 1} illisible")
            courante += 1
        gens = [o for o in contenu["objects"] if o["type"] != "ball" and o["position_m"]]
        lignes = verite.get(courante, np.zeros((0, 11)))
        if not gens or not len(lignes):
            continue
        boites = np.array([o["video_bbox_px"] for o in gens], dtype=float)
        connus = numeros_au_sol(
            np.array([o["position_m"] for o in gens]), lignes[lignes[:, 2] <= 1]
        )
        bonnes = (connus > 0) & (boites[:, 3] >= hauteur_min)
        bonnes &= recouvrements(boites) < recouvrement_max
        if bonnes.any():
            image = capture.retrieve()[1]
            vignettes += [fenetre_large(image, boite) for boite in boites[bonnes]]
            numeros += connus[bonnes].tolist()
    Path(sortie).parent.mkdir(parents=True, exist_ok=True)
    np.save(f"{sortie}.npy", np.array(vignettes))
    np.save(f"{sortie}_numeros.npy", np.array(numeros))
    print(f"{sortie} : {len(numeros)} vignettes")


def convertir(dossier, sortie, sans_numero=40000):
    """Vignettes de SJN-210k au format d'`extraire`, avec le numéro 0 pour « aucun visible »."""
    alea = np.random.default_rng(0)
    exemples = []
    for part in ("train", "test"):
        racine = Path(dossier) / part
        for ligne in (racine / f"{part}_pos_label.txt").read_text().splitlines():
            nom, premier, second, *coins = ligne.split()
            numero = int(premier) if second == "10" else 10 * int(premier) + int(second)
            coins = np.array(coins, float).reshape(-1, 2) if coins else None
            if premier != "10" and 0 < numero < 100:
                exemples.append((racine / f"{part}_pos_image" / nom, numero, coins))
    vides = sorted(Path(dossier).glob("*/*_neg_image/*.jpg"))
    choix = alea.permutation(len(vides))[:sans_numero]
    exemples += [(vides[k], 0, None) for k in choix]
    vignettes, numeros = [], []
    for chemin, numero, coins in exemples:
        image = cv2.imread(str(chemin))
        boite = None if image is None else boite_du_joueur(image.shape, coins)
        if boite is not None:
            vignettes.append(fenetre_large(image, boite))
            numeros.append(numero)
    np.save(f"{sortie}.npy", np.array(vignettes))
    np.save(f"{sortie}_numeros.npy", np.array(numeros))
    print(f"{sortie} : {len(numeros)} vignettes, {np.count_nonzero(numeros)} numéros")


def boite_du_joueur(forme, coins):
    """Boîte du corps entier dans une image de SJN-210k, d'après les coins du numéro (4, 2)."""
    h, w = forme[:2]
    en_pied = h / w > 1.6
    if coins is None:  # sans les coins, on ne sait pas recadrer un gros plan
        return (0, 0, w, h) if en_pied and h / w < 3.6 else None
    x, y = coins.mean(axis=0) * [w, h]
    haut = np.ptp(coins[:, 1]) * h
    if en_pied and 0.12 < y / h < 0.46 and haut < 0.3 * h:
        return (0, 0, w, h)
    corps = haut / 0.12  # un numéro fait un huitième de la taille du joueur
    return (x - 0.2 * corps, y - 0.29 * corps, 0.4 * corps, corps)


def poser(alea, vignette, numero, polices, finesse=4):
    """Numéro dessiné sur un vrai dos (80, 80, 3) : penché, flou et éclairé comme le maillot."""
    c, gris = finesse * GRAND, np.array([0.3, 0.59, 0.11])
    maillot = np.median(vignette[24:54, 28:52].reshape(-1, 3), axis=0)
    encre = np.full(3, 255.0 if maillot @ gris < 128 else 0.0)
    for _ in range(30):
        essai = alea.integers(0, 256, 3) if alea.random() < 0.55 else np.full(3, encre[0])
        if abs((essai - maillot) @ gris) > 55:
            encre = essai.astype(float)
            break
    haut = alea.uniform(17, 28) * finesse
    police = ImageFont.truetype(str(polices[alea.integers(len(polices))]), int(haut / 0.72))
    calque = Image.new("L", (c, c), 0)
    x, y = (40 + alea.normal(0, 4.5)) * finesse, (37 + alea.normal(0, 3.5)) * finesse
    ImageDraw.Draw(calque).text((x, y), str(numero), font=police, fill=255, anchor="mm")
    affine = cv2.getRotationMatrix2D((x, y), alea.uniform(-13, 13), 1)
    affine[:, 0] *= alea.uniform(0.55, 1.05)  # joueur de trois quarts : numéro plus étroit
    affine[1, 0] += alea.uniform(-0.12, 0.12)
    affine[:, 2] += [x, y] - affine @ [x, y, 1]
    masque = cv2.warpAffine(np.array(calque, np.float32) / 255, affine, (c, c))
    masque = cv2.GaussianBlur(masque, (0, 0), alea.uniform(0.5, 1.7) * finesse)
    masque = cv2.resize(masque, (GRAND, GRAND), interpolation=cv2.INTER_AREA)[..., None]
    masque = masque * alea.uniform(0.75, 1)
    lumiere = cv2.GaussianBlur(vignette.astype(np.float32), (0, 0), 2) @ gris
    ombre = np.clip(lumiere / max(maillot @ gris, 20), 0.5, 1.5)[..., None]
    image = vignette * (1 - masque) + np.clip(encre * ombre, 0, 255) * masque
    return np.clip(image + alea.normal(0, 2, image.shape) * masque, 0, 255).astype(np.uint8)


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
    """Fenêtre de 64 px décalée, tournée et zoomée au hasard, parfois floue ou d'autres couleurs."""
    n, appareil = len(lot), lot.device

    def hasard(a, b, *forme):
        return torch.empty(n, *forme, device=appareil).uniform_(a, b)

    x = lot.permute(0, 3, 1, 2).float()
    zoom, angle = TAILLE / GRAND * hasard(0.82, 1.2), hasard(-0.16, 0.16)
    theta = torch.zeros(n, 2, 3, device=appareil)
    theta[:, 0, 0], theta[:, 1, 1] = zoom * hasard(0.88, 1.12), zoom * hasard(0.93, 1.07)
    theta[:, 0, 1], theta[:, 1, 0] = angle * zoom + hasard(-0.08, 0.08), -angle * zoom
    theta[:, 0, 2], theta[:, 1, 2] = hasard(-0.14, 0.14), hasard(-0.12, 0.12)
    grille = nn.functional.affine_grid(theta, (n, 3, TAILLE, TAILLE), align_corners=False)
    x = nn.functional.grid_sample(x, grille, align_corners=False, padding_mode="border")
    floues = hasard(0, 1) < 0.2  # joueur loin de la caméra
    if floues.any():
        petit = int(torch.randint(18, 48, (1,)))
        reduites = nn.functional.interpolate(x[floues], size=(petit, petit), mode="area")
        x[floues] = nn.functional.interpolate(
            reduites, size=(TAILLE, TAILLE), mode="bilinear", align_corners=False
        )
    echanges = torch.stack([torch.eye(3)[torch.randperm(3)] for _ in range(n)]).to(appareil)
    melange = 0.7 * echanges + 0.3 * torch.softmax(3 * hasard(0, 1, 3, 3), dim=2)
    teintes = hasard(0, 1) < 0.6
    x[teintes] = torch.einsum("nij,njhw->nihw", melange, x)[teintes]
    inverses = hasard(0, 1) < 0.25
    x[inverses] = 255 - x[inverses]
    moyenne = x.mean((2, 3), keepdim=True)
    x = (x - moyenne) * hasard(0.6, 1.4, 1, 1, 1) + moyenne * hasard(0.75, 1.25, 1, 1, 1)
    x = x + hasard(-15, 15, 1, 1, 1) + torch.randn_like(x) * hasard(0, 7, 1, 1, 1)
    return x.clamp(0, 255)


def au_centre(vignettes):
    """Fenêtre de `decouper_dos` au centre d'une vignette large."""
    marge = (GRAND - TAILLE) // 2
    return vignettes[:, marge : marge + TAILLE, marge : marge + TAILLE]


def perte(dizaines, unites, numeros):
    """Erreur sur les numéros lisibles ; sur les autres (0), écart à « tous les chiffres égaux »."""
    dizaines, unites = dizaines.float().log_softmax(1), unites.float().log_softmax(1)
    lus = numeros > 0
    cibles = torch.where(numeros < 10, 10, numeros // 10)
    cout = nn.functional.nll_loss(dizaines[lus], cibles[lus], reduction="none")
    cout = cout + nn.functional.nll_loss(unites[lus], numeros[lus] % 10, reduction="none")
    total = -torch.log((1 - DOUTE) * torch.exp(-cout) + DOUTE / 121).mean()
    if not lus.all():
        total = total - 0.25 * (dizaines[~lus].mean() + unites[~lus].mean())
    return total


def apprendre(modele, tirer, etapes, pas_max=1e-3):
    """Entraîne sur `etapes` lots de `tirer()` : vignettes et numéros, 0 = illisible."""
    appareil = next(modele.parameters()).device
    optimiseur = torch.optim.AdamW(modele.parameters(), pas_max, weight_decay=0.05)
    rythme = torch.optim.lr_scheduler.OneCycleLR(
        optimiseur, pas_max, total_steps=etapes, pct_start=0.15
    )
    echelle = torch.amp.GradScaler(appareil.type)
    pertes = []
    modele.train()
    for etape in range(etapes):
        vignettes, numeros = tirer()
        numeros = torch.from_numpy(numeros).to(appareil)
        lot = varier(torch.from_numpy(vignettes).to(appareil))
        with torch.autocast(appareil.type):
            sorties = modele(lot)
        cout = perte(*sorties, numeros)
        optimiseur.zero_grad()
        echelle.scale(cout).backward()
        echelle.step(optimiseur)
        echelle.update()
        rythme.step()
        pertes.append(cout.item())
        if etape % 500 == 499:
            print(f"  {etape + 1}/{etapes} perte {np.mean(pertes[-500:]):.3f}", flush=True)
    return modele.eval()


def tirage_egal(alea, *cles):
    """Fonction qui tire des rangs au hasard, sans laisser un joueur ou un numéro dominer.

    `cles` va du plus précis (match et numéro) au plus général (numéro). Un joueur pèse comme la
    racine de son nombre de vignettes, un numéro porté dans trois matchs pas plus qu'un autre.
    """
    _, rang, nombre = np.unique(cles[0], return_inverse=True, return_counts=True)
    poids = 1 / np.sqrt(nombre[rang])
    for cle in cles[1:]:
        paires = np.unique(np.stack([cle, cles[0]]), axis=1)[0]
        valeurs, porteurs = np.unique(paires, return_counts=True)
        poids = poids / porteurs[np.searchsorted(valeurs, cle)]
    cumul = np.cumsum(poids)
    return lambda n: np.searchsorted(cumul, alea.random(n) * cumul[-1])


def entrainer(
    sortie, polices, publiques, vignettes, tri=None, n_dessins=60000, etapes=6000, tours=2
):
    """Dessins et vignettes publiques, puis tri croisé des nôtres, puis apprentissage final.

    Le tri est de loin le plus long : il est gardé dans `<sortie>.tri.npy`, à redonner par `tri`.
    """
    refuser_reserves([Path(v).name for v in vignettes])
    alea = np.random.default_rng(0)
    torch.manual_seed(0)
    polices = sorted(p for p in Path(polices).iterdir() if p.suffix.lower() == ".ttf")
    dessines = alea.integers(1, 100, n_dessins)
    dessines[: n_dessins // 6] = alea.integers(1, 10, n_dessins // 6)
    dessins = np.array([dessiner(alea, int(n), polices) for n in dessines])
    publics, numeros_publics = np.load(f"{publiques}.npy"), np.load(f"{publiques}_numeros.npy")
    pleins, vides = np.flatnonzero(numeros_publics), np.flatnonzero(numeros_publics == 0)
    choix_publics = tirage_egal(alea, numeros_publics[pleins])
    vrais = [np.load(f"{v}.npy", mmap_mode="r") for v in vignettes]
    numeros = np.concatenate([np.load(f"{v}_numeros.npy") for v in vignettes])
    source = np.concatenate([np.full(len(v), k) for k, v in enumerate(vrais)])
    rangs = np.concatenate([np.arange(len(v)) for v in vrais])
    noms, match = np.unique([Path(v).name.split("_")[0] for v in vignettes], return_inverse=True)
    match = match[source]
    print(f"{len(numeros)} vraies vignettes, {len(noms)} matchs, {n_dessins} dessins", flush=True)

    def vraies(lignes):
        return np.stack([vrais[source[k]][rangs[k]] for k in lignes])

    def tirer_ailleurs(n_dessines, n_publics, n_vides):
        a = alea.integers(0, n_dessins, n_dessines)
        b = np.r_[pleins[choix_publics(n_publics)], alea.choice(vides, n_vides)]
        return np.concatenate([dessins[a], publics[b]]), np.r_[dessines[a], numeros_publics[b]]

    def tirage(lisibles, illisibles, n_poses=40000):
        choix = tirage_egal(alea, match[lisibles] * 100 + numeros[lisibles], numeros[lisibles])
        poses = alea.integers(1, 100, n_poses)
        poses[: n_poses // 6] = alea.integers(1, 10, n_poses // 6)
        dos = alea.choice(illisibles, n_poses)
        ajouts = np.stack(
            [poser(alea, vraies([k])[0], int(n), polices) for k, n in zip(dos, poses, strict=True)]
        )

        def tirer():
            ailleurs, numeros_ailleurs = tirer_ailleurs(24, 72, 16)
            a, b = alea.integers(0, n_poses, 60), lisibles[choix(60)]
            lot = np.concatenate(
                [ailleurs, ajouts[a], vraies(b), vraies(alea.choice(illisibles, 24))]
            )
            return lot, np.r_[numeros_ailleurs, poses[a], numeros[b], np.zeros(24, dtype=int)]

        return tirer

    def juger(modele, lignes):
        """Probabilité du vrai numéro, probabilité maximale et bonne réponse."""
        lues = []
        for k in np.unique(source[lignes]):
            for lot in np.array_split(rangs[lignes][source[lignes] == k], 50):
                lues.append(chances(modele, list(au_centre(np.asarray(vrais[k][lot])))))
        p = np.concatenate(lues)
        vrai = p[np.arange(len(lignes)), numeros[lignes] - 1]
        return vrai, p.max(axis=1), NUMEROS[p.argmax(axis=1)] == numeros[lignes]

    def trier(vrai, sommet, bonne, choix):
        """Vignettes lisibles et illisibles de `choix`, d'après `juger`."""
        lisibles = (vrai > 0.05) & ((bonne > 0) | (vrai > 0.25)) & choix
        illisibles = (vrai < 0.015) & (sommet < 0.12) & choix
        print(f"{lisibles.sum()} vignettes lisibles, {illisibles.sum()} illisibles", flush=True)
        return np.flatnonzero(lisibles), np.flatnonzero(illisibles)

    appareil = "cuda" if torch.cuda.is_available() else "cpu"
    tous = np.ones(len(numeros), dtype=bool)
    if tri is None:
        base = apprendre(
            Lecteur(appris=True).to(appareil), lambda: tirer_ailleurs(120, 96, 40), etapes // 2
        )
        jugement = juger(base, np.arange(len(numeros)))
    else:
        jugement, tours = tuple(np.load(tri)), 0
    for _ in range(tours):
        suivant = tuple(x.copy() for x in jugement)
        for k in range(len(noms)):
            modele = Lecteur(appris=True).to(appareil)
            apprendre(modele, tirage(*trier(*jugement, match != k)), etapes // 2)
            retenus = np.flatnonzero(match == k)
            for avant, apres in zip(suivant, juger(modele, retenus), strict=True):
                avant[retenus] = apres
        jugement = suivant
    Path(sortie).parent.mkdir(parents=True, exist_ok=True)
    np.save(f"{sortie}.tri.npy", np.array(jugement))
    modele = apprendre(
        Lecteur(appris=True).to(appareil), tirage(*trier(*jugement, tous)), 2 * etapes
    )
    torch.save({nom: valeur.cpu().half() for nom, valeur in modele.state_dict().items()}, sortie)


def mesurer(modele, vignettes):
    """Part de vignettes nettes (voir `numeros.compter_nettes`) et justesse, matchs jamais vus."""
    for nom in vignettes:
        p = np.exp(lire(modele, list(au_centre(np.load(f"{nom}.npy")))))
        sur = p.max(axis=1) > 0.4
        juste = NUMEROS[p.argmax(axis=1)] == np.load(f"{nom}_numeros.npy")
        print(f"{nom} : nettes {sur.mean():.1%}, justes {juste[sur].mean():.1%}")


def main():
    commande, *reste = sys.argv[1:]
    if commande == "extraire":
        extraire(*reste)
    elif commande == "entrainer":
        entrainer(*reste[:3], reste[3:])
    elif commande == "convertir":
        convertir(*reste)
    else:
        mesurer(charger_lecteur(reste[0]), reste[1:])


if __name__ == "__main__":
    main()
