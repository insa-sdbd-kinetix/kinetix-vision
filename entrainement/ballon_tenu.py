"""Entraîne le réseau « il tient le ballon » (25/12), voir vision/modules/ballon/mains.py.

Le même réseau reconnaît le gardien et le lanceur d'une touche. Aucune annotation ne dit quand un
joueur tient le ballon. Cinq étapes :

1. `extraits` cherche dans les événements annotés les moments où il le garde peut-être : deux
   événements éloignés d'au moins 3 s, le second dans une surface de réparation. Seuls ces passages
   sont copiés depuis Hugging Face, pas les mi-temps entières (plusieurs Go chacune).
2. `vignettes` suit la personne la plus proche du but et découpe le haut de son corps. Une planche
   par extrait sert à noter à l'œil quand il tient le ballon : `entrainement/ballon_tenu.csv`.
3. `teamtrack` tire d'autres exemples de TeamTrack : le ballon annoté reste au même endroit du haut
   du corps d'un joueur pendant une seconde.
4. `touches` découpe les personnes de `entrainement/touches.csv` : 138 lanceurs de touches annotées
   (« tient »), leurs voisins (« autre ») et des gestes trompeurs (« geste » : bras levés, dos
   penché). Le détecteur a proposé les boîtes, le lanceur a été vérifié à l'œil.
5. `entrainer` apprend, sans les vidéos de mesure. Il y a peu de gardiens : maillots et pelouses
   changent de couleur, et la moitié des ballons sont dessinés, à moitié à l'ombre ou à contre-jour.

Exemple :
    python entrainement/ballon_tenu.py extraits 118575 1 tenues/
    python entrainement/ballon_tenu.py vignettes tenues/ v/
    python entrainement/ballon_tenu.py teamtrack clip.mp4 clip.txt v/
    python entrainement/ballon_tenu.py touches 118575 1 118575_panorama_1st_half.mp4 v/
    python entrainement/ballon_tenu.py entrainer v/ mains_v2.pt --validation 118576
"""

import argparse
import csv
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE))

from entrainement.verificateur_ballon import refuser_reserves  # noqa: E402
from vision.modules.ballon.mains import (  # noqa: E402
    COTE,
    TAILLE_CORPS,
    Mains,
    avis_mains,
    vignettes_corps,
)
from vision.modules.ballon.verificateur import ECARTS  # noqa: E402

ETIQUETTES = Path(__file__).with_suffix(".csv")
TOUCHES = Path(__file__).with_name("touches.csv")
LONGUEUR, LARGEUR = 105.0, 68.0
# Part de chaque groupe dans un lot d'entraînement ; « sans » : ne tient pas le ballon
PARTS = {
    "gardien": 1.0,
    "gardien sans": 1.6,
    "teamtrack": 0.4,
    "teamtrack sans": 0.64,
    "touche": 0.6,
    "touche sans": 0.72,
    "touche geste": 0.36,
}


def moments_a_regarder(evenements, ballon, nombre=12):
    """Passages où un gardien garde peut-être le ballon.

    Parameters
    ----------
    evenements : list of tuple
        (image, étiquette) dans l'ordre, voir `eval.chargeurs.charger_evenements`.
    ballon : np.ndarray
        Position annotée (n, 2) du ballon à chaque image, en mètres, origine au coin.
    nombre : int, optional
        Au plus autant de passages, les plus longs d'abord.

    Returns
    -------
    list of tuple
        (image de début, image de fin, but "g" ou "d"), dans l'ordre.
    """
    passages = []
    for (debut, avant), (fin, apres) in zip(evenements, evenements[1:], strict=False):
        arret = avant in ("OUT", "GOAL", "FREE KICK") or apres in ("THROW IN", "OUT")
        if arret or not 75 <= fin - debut <= 900 or fin >= len(ballon):
            continue
        x, y = ballon[fin]
        if min(x, LONGUEUR - x) < 17 and abs(y - LARGEUR / 2) < 21:
            passages.append((debut, fin, "g" if x < LONGUEUR / 2 else "d"))
    passages.sort(key=lambda p: -min(p[1] - p[0], 300))
    return sorted(passages[:nombre])


def telecharger_extraits(match, mi_temps, sortie):
    """Copie les passages de `moments_a_regarder` d'une mi-temps de SoccerTrack v2."""
    import requests
    from huggingface_hub import get_token, hf_hub_url

    from eval.chargeurs import charger_ballon, charger_evenements

    donnees = RACINE / "donnees/soccertrack_v2"
    moitie = "1st" if mi_temps == 1 else "2nd"
    ballon = charger_ballon(donnees / f"ball/{match}_{moitie}_ball.npz")
    ballon = np.column_stack([ballon["x_m"] + LONGUEUR / 2, ballon["y_m"] + LARGEUR / 2])
    evenements = charger_evenements(donnees / f"bas/{match}/{match}_12_class_events.json", mi_temps)
    evenements = sorted((e["image"], e["label"]) for e in evenements)
    url = hf_hub_url(
        "atomscott/soccertrack-v2",
        f"videos/{match}/{match}_panorama_{moitie}_half.mp4",
        repo_type="dataset",
    )
    # Lien signé : ffmpeg ne lit que les passages demandés
    reponse = requests.head(url, headers={"Authorization": f"Bearer {get_token()}"}, timeout=30)
    for debut, fin, but in moments_a_regarder(evenements, ballon):
        depart = max(fin - 300, debut - 25)
        fichier = sortie / f"{match}_{mi_temps}_{debut}_{fin}_{but}.mp4"
        commande = ["ffmpeg", "-nostdin", "-y", "-loglevel", "error", "-ss", f"{depart / 25:.2f}"]
        commande += ["-i", reponse.headers["location"], "-t", f"{(fin + 25 - depart) / 25:.2f}"]
        subprocess.run([*commande, "-c", "copy", "-an", str(fichier)], check=True)
        print(fichier.name)


def suivre_gardien(positions, but_x):
    """Personne la plus proche du but tout le long de l'extrait, sans sauter de l'une à l'autre.

    Parameters
    ----------
    positions : list of np.ndarray
        Positions (n_t, 2) en mètres des personnes de chaque image.
    but_x : float
        Abscisse de la ligne de but.

    Returns
    -------
    list of int
        Indice de la personne à chaque image, -1 si personne.
    """
    vers_terrain = 1 if but_x == 0 else -1
    couts, choix = {-1: 0.0}, []
    avant = np.zeros((0, 2))
    for ici in positions:
        loin = (ici[:, 0] - but_x) * vers_terrain
        possibles = np.flatnonzero((np.abs(ici[:, 1] - LARGEUR / 2) < 20) & (loin > -1.5))
        nouveaux, d_ou = {}, {}
        for j in [-1, *possibles[loin[possibles] < 20].tolist()]:
            chemins = {}
            for i, cout in couts.items():
                if i < 0 or j < 0:
                    chemins[i] = cout + (i != j)
                else:
                    chemins[i] = cout + min(2 * np.linalg.norm(ici[j] - avant[i]), 8.0)
            d_ou[j] = min(chemins, key=chemins.get)
            nouveaux[j] = chemins[d_ou[j]] + (2.5 if j < 0 else abs(loin[j]) / 10)
        choix.append(d_ou)
        couts, avant = nouveaux, ici
    j, suivi = min(couts, key=couts.get), []
    for d_ou in reversed(choix):
        suivi.append(j)
        j = d_ou[j]
    return suivi[::-1]


def cinq_vues(images, k):
    """Images de `ECARTS` autour de `k`, bornées à l'extrait."""
    return [images[min(max(k + ecart, 0), len(images) - 1)] for ecart in ECARTS]


def lire(chemin):
    """Toutes les images d'un extrait court."""
    video, images = cv2.VideoCapture(str(chemin)), []
    while True:
        ok, image = video.read()
        if not ok:
            return images
        images.append(image)


def decouper_extraits(dossier, sortie, poids_joueurs):
    """Vignettes du gardien de chaque extrait, et une planche pour les étiqueter à l'œil."""
    from ultralytics import YOLO

    import run
    from vision.modules.joueurs.joueurs import detecter
    from vision.modules.trajectoires.trajectoires import pieds, projeter

    modele = YOLO(str(poids_joueurs))
    for chemin in sorted(dossier.glob("*.mp4")):
        match, *_, but = chemin.stem.split("_")
        table = run.charger_table(run.charger_config(RACINE / "configs/football.yaml", match))
        images = lire(chemin)
        personnes = []
        for image in images:
            vues = detecter(modele, image, 2560, 0.25, classes=run.classes_du_modele(modele.names))
            personnes.append(np.concatenate([vues["personnes"], vues["autres"]])[:, :4])
        positions = [projeter(pieds(p), table) for p in personnes]
        suivi = suivre_gardien(positions, 0.0 if but == "g" else LONGUEUR)
        vignettes = np.zeros((len(images), COTE, COTE, 3 * len(ECARTS)), np.uint8)
        for k, j in enumerate(suivi):
            if j >= 0:
                vignettes[k] = vignettes_corps(cinq_vues(images, k), personnes[k][j : j + 1])[0]
        np.save(sortie / f"{chemin.stem}.npy", vignettes)
        cases = []
        for k in np.linspace(4, len(images) - 5, 24).astype(int):
            case = cv2.resize(vignettes[k][:, :, 6:9].copy(), (150, 150))
            cases.append(cv2.putText(case, str(k), (3, 145), 0, 0.5, (0, 255, 255), 1))
        planche = np.vstack([np.hstack(cases[:12]), np.hstack(cases[12:])])
        cv2.imwrite(str(sortie / f"{chemin.stem}.jpg"), planche)


def passages_tenus(ballon, personnes, duree=25):
    """Joueurs qui tiennent le ballon d'après des annotations au format MOT.

    Parameters
    ----------
    ballon : dict
        {image: centre (2,)}.
    personnes : dict
        {image: {identifiant: boîte (4,)}}.
    duree : int, optional
        Images pendant lesquelles le ballon garde sa place sur le haut du corps.

    Returns
    -------
    tenus, doutes : set of tuple
        (image, identifiant). `doutes` : ballon devant le joueur, mais trop peu de temps.
    """
    places = {}
    for image, centre in ballon.items():
        for joueur, (x, y, w, h) in personnes.get(image, {}).items():
            place = ((centre[0] - x - w / 2) / h, (centre[1] - y) / h)
            if abs(place[0]) < 0.36 and -0.12 < place[1] < 0.6:
                places.setdefault(joueur, []).append((image, *place))
    tenus, doutes = set(), set()
    for joueur, lignes in places.items():
        lignes = np.array(sorted(lignes))
        for passage in np.split(lignes, np.flatnonzero(np.diff(lignes[:, 0]) > 4) + 1):
            stable = len(passage) >= duree and passage[:, 1:].std(axis=0).max() < 0.13
            (tenus if stable else doutes).update((int(image), joueur) for image in passage[:, 0])
    return tenus, doutes


def decouper_teamtrack(video, annotation, sortie, pas=5, graine=0):
    """Vignettes d'un clip TeamTrack : ballon tenu, et d'autres joueurs du même clip."""
    lignes = np.loadtxt(annotation, delimiter=",", usecols=range(6), ndmin=2)
    lignes[:, 0] -= lignes[:, 0].min()
    aires = {
        j: np.median(np.prod(lignes[lignes[:, 1] == j][:, 4:6], axis=1))
        for j in np.unique(lignes[:, 1])
    }
    numero = min(aires, key=aires.get)  # le ballon : de loin la plus petite boîte
    if aires[numero] > 0.35 * np.median(list(aires.values())):
        raise SystemExit(f"{annotation} : ballon non annoté")
    ballon, personnes = {}, {}
    for image, joueur, *boite in lignes:
        if joueur == numero:
            ballon[int(image)] = np.array(boite[:2]) + np.array(boite[2:]) / 2
        else:
            personnes.setdefault(int(image), {})[int(joueur)] = boite
    tenus, doutes = passages_tenus(ballon, personnes)
    rng, images = np.random.default_rng(graine), lire(video)
    vignettes, etiquettes = [], []
    for image in sorted(personnes):
        choisis = [j for j in personnes[image] if (image, j) in tenus and image % 2 == 0]
        if image % pas == 0:
            autres = [j for j in personnes[image] if (image, j) not in tenus | doutes]
            choisis += rng.permutation(autres)[:4].tolist()
        if not choisis or image >= len(images):
            continue
        boites = np.array([personnes[image][j] for j in choisis])
        vignettes.append(vignettes_corps(cinq_vues(images, image), boites))
        etiquettes += [int((image, j) in tenus) for j in choisis]
    np.savez(
        sortie / f"{Path(video).stem}.npz", X=np.concatenate(vignettes), Y=np.array(etiquettes)
    )


def lire_touches(match, mi_temps, chemin=TOUCHES):
    """{image: (boîtes (k, 4), états)} des personnes notées d'une mi-temps, dans l'ordre."""
    personnes = {}
    with open(chemin, encoding="utf-8", newline="") as fichier:
        for ligne in csv.DictReader(fichier):
            if (ligne["match"], int(ligne["mi_temps"])) == (match, mi_temps):
                boites, etats = personnes.setdefault(int(ligne["image"]), ([], []))
                boites.append([float(ligne[c]) for c in "xywh"])
                etats.append(ligne["etat"])
    return {image: (np.array(b), e) for image, (b, e) in sorted(personnes.items())}


def decouper_touches(match, mi_temps, video, sortie):
    """Vignettes des personnes de `touches.csv`, lues dans la vidéo de la mi-temps."""
    lecteur, marge = cv2.VideoCapture(str(video)), max(ECARTS)
    vignettes, etats = [], []
    for image, (boites, ici) in lire_touches(match, mi_temps).items():
        lecteur.set(cv2.CAP_PROP_POS_FRAMES, image - marge)
        lues = [lecteur.read()[1] for _ in range(2 * marge + 1)]
        vignettes.append(vignettes_corps([lues[marge + ecart] for ecart in ECARTS], boites))
        etats += ici
    y = np.array([etat == "tient" for etat in etats], int)
    durs = np.array([etat == "geste" for etat in etats])
    nom = f"touches_{match}_{mi_temps}.npz"
    np.savez(sortie / nom, X=np.concatenate(vignettes), Y=y, durs=durs)


def lire_etiquettes(chemin=ETIQUETTES):
    """{extrait: [(première image, dernière image, "tenu" ou "ignore")]}, `ignore` d'abord."""
    passages = {}
    with open(chemin, encoding="utf-8", newline="") as fichier:
        for ligne in csv.DictReader(fichier):
            passages.setdefault(ligne["extrait"], []).append(
                (int(ligne["debut"]), int(ligne["fin"]), ligne["etat"])
            )
    return {nom: sorted(liste, key=lambda p: p[2] == "tenu") for nom, liste in passages.items()}


def etiqueter(vignettes, passages):
    """Étiquette de chaque image d'un extrait : 1 tenu, 0 pas tenu, -1 à ne pas apprendre."""
    etiquettes = np.zeros(len(vignettes), int)
    for debut, fin, etat in passages:
        etiquettes[debut : fin + 1] = 1 if etat == "tenu" else -1
    etiquettes[~vignettes[:, ::16, ::16].reshape(len(vignettes), -1).any(axis=1)] = -1
    return etiquettes


def dessiner_ballons(x, tenu):
    """Dessine un ballon sur des vignettes (n, 15, c, c) de 0 à 255.

    Sur le torse (`tenu`), ou au pied et à côté du joueur : le réseau apprend que la place compte.
    """
    n, cote, appareil = len(x), x.shape[-1], x.device

    def tirer(bas, haut, *forme):
        return torch.empty(n, *forme, device=appareil).uniform_(bas, haut)

    def carte(valeurs):
        return valeurs[:, None, None, None]

    hauteur, milieu = cote / TAILLE_CORPS, cote / 2
    if tenu:
        cx, cy = tirer(-0.2, 0.2), tirer(-0.12, 0.2)
    else:
        au_pied = torch.rand(n, device=appareil) < 0.5
        cx = torch.where(au_pied, tirer(-0.45, 0.45), tirer(0.36, 0.7) * tirer(-1, 1).sign())
        cy = torch.where(au_pied, tirer(0.42, 0.68), tirer(-0.55, 0.55))
    rayon = tirer(0.055, 0.08) * hauteur
    instants = torch.arange(-2, 3, device=appareil).float()
    derive = tirer(-0.8, 0.8, 2)
    cx = milieu + cx[:, None] * hauteur + derive[:, :1] * instants + tirer(-0.5, 0.5, 5)
    cy = milieu + cy[:, None] * hauteur + derive[:, 1:] * instants + tirer(-0.5, 0.5, 5)
    axe = torch.arange(cote, device=appareil) + 0.5
    dy, dx = axe[:, None] - cy[:, :, None, None], axe[None] - cx[:, :, None, None]
    opacite = torch.sigmoid((carte(rayon) - torch.hypot(dx, dy)) * carte(tirer(0.8, 2.0)))
    opacite = opacite * carte(tirer(0.75, 1.0))
    # Soleil d'un côté : ballon coupé en deux. Contre-jour : ballon tout sombre.
    coupe = (torch.rand(n, device=appareil) < 0.45).float()
    sombre = (torch.rand(n, device=appareil) < 0.15).float() * (1 - coupe)
    angle = tirer(0, 2 * np.pi)
    vers_ombre = (dx * carte(angle.cos()) + dy * carte(angle.sin())) / carte(rayon)
    ombre = torch.sigmoid((vers_ombre - carte(tirer(-0.6, 0.6))) * carte(tirer(1.5, 6.0)))
    creux = tirer(0.1, 0.45) * (1 - coupe) + tirer(0.5, 0.85) * coupe
    clarte = tirer(0.5, 1.02) * (1 - sombre) + tirer(0.12, 0.45) * sombre
    couleur = carte(x.amax((1, 2, 3)) * clarte) * (1 - carte(creux) * ombre)
    teinte = 1 + tirer(-0.08, 0.08, 1, 3, 1, 1)
    vues, opacite = x.view(n, 5, 3, cote, cote), opacite[:, :, None]
    vues = vues * (1 - opacite) + couleur[:, :, None] * teinte * opacite
    return vues.clamp(0, 255).reshape(n, 15, cote, cote)


def augmenter(x):
    """Miroir, temps à l'envers, zoom, rotation, lumière, couleurs, flou (n, 15, c, c), 0 à 255."""
    n, cote, appareil = len(x), x.shape[-1], x.device
    x = x / 255

    def tirer(bas, haut, *forme):
        return torch.empty(n, *forme, device=appareil).uniform_(bas, haut)

    if torch.rand(1) < 0.5:
        x = x.flip(-1)
    if torch.rand(1) < 0.5:
        x = x.view(n, 5, 3, cote, cote).flip(1).reshape(n, 15, cote, cote)
    zoom, angle, decalage = tirer(0.8, 1.2), tirer(-0.2, 0.2), tirer(-0.08, 0.08, 2)
    c, s = zoom * angle.cos(), zoom * angle.sin()
    lignes = [torch.stack([c, -s, decalage[:, 0]], 1), torch.stack([s, c, decalage[:, 1]], 1)]
    grille = F.affine_grid(torch.stack(lignes, 1), x.shape, align_corners=False)
    x = F.grid_sample(x, grille, align_corners=False, padding_mode="border")
    x = x.view(n, 5, 3, cote, cote)
    x = x * tirer(0.55, 1.5, 1, 1, 1, 1) * tirer(0.85, 1.15, 1, 3, 1, 1)
    x = (x + tirer(-0.12, 0.12, 1, 1, 1, 1)).clamp(0, 1)
    # Canaux échangés : maillots et pelouses de toutes les couleurs, le ballon reste blanc
    ordre = torch.stack([torch.randperm(3, device=appareil) for _ in range(n)])
    echange = x.gather(2, ordre[:, None, :, None, None].expand_as(x))
    part = tirer(-0.6, 1, 1, 1, 1, 1).clamp(0, 1)
    x = (x * (1 - part) + echange * part).reshape(n, 15, cote, cote)
    taille = [40, 60, cote, cote, cote][int(torch.randint(0, 5, (1,)))]  # joueur lointain
    if taille < cote:
        petit = F.interpolate(x, size=taille, mode="area")
        x = F.interpolate(petit, size=cote, mode="bilinear", align_corners=False)
    return x + torch.randn_like(x) * 0.02


def charger_exemples(dossier, validation):
    """Vignettes, étiquettes et poids de tirage à apprendre, et extraits de validation."""
    passages = lire_etiquettes()
    lots, juges = [], []  # un lot : vignettes, étiquettes, numéro de groupe
    for chemin in sorted(dossier.glob("*.npy")):
        x = np.load(chemin)
        y = etiqueter(x, passages.get(chemin.stem, []))
        if validation and chemin.stem.startswith(validation):
            juges.append((chemin.stem, x, y))
            continue
        k = np.flatnonzero(y >= 0)
        k = k[(y[k] == 1) | (k % 3 == 0)]
        lots.append((x[k], y[k], np.where(y[k] == 1, "gardien", "gardien sans")))
    for chemin in sorted(dossier.glob("*.npz")):
        if validation and validation in chemin.stem:
            continue
        with np.load(chemin) as fichier:
            x, y = fichier["X"], fichier["Y"]
            nom = "touche" if chemin.stem.startswith("touches_") else "teamtrack"
            groupes = np.where(y == 1, nom, f"{nom} sans").astype(object)
            if "durs" in fichier:
                groupes[fichier["durs"]] = "touche geste"
            lots.append((x, y, groupes))
    x, y, groupes = (np.concatenate([lot[k] for lot in lots]) for k in range(3))
    poids = np.zeros(len(y))
    for groupe, part in PARTS.items():
        ici = groupes == groupe
        poids[ici] = part / max(ici.sum(), 1)
    return x, y, poids, juges


def juger(modele, juges, demi=12):
    """Affiche l'avis moyen sur 1 s des passages tenus et des autres, extrait par extrait."""
    modele.eval()
    for nom, x, y in juges:
        avis = np.concatenate([avis_mains(modele, x[i : i + 256]) for i in range(0, len(x), 256)])
        noyau = np.ones(2 * demi + 1)
        avis = np.convolve(avis, noyau, "same") / np.convolve(np.ones(len(avis)), noyau, "same")
        moyennes = [f"{avis[y == e].mean():.2f}" if (y == e).any() else "-" for e in (1, 0)]
        print(f"{nom}  tenu {moyennes[0]}  pas tenu {moyennes[1]}")
    modele.train()


def entrainer(dossier, sortie, validation=None, pas=800, graine=0):
    """Apprend le réseau et enregistre ses poids."""
    refuser_reserves([p.stem for p in dossier.glob("*.np[yz]")])
    torch.manual_seed(graine)
    x, y, poids, juges = charger_exemples(dossier, validation)
    print(f"{len(y)} vignettes, {int(y.sum())} avec le ballon tenu, {len(juges)} extraits jugés")
    x, poids = torch.from_numpy(x), torch.from_numpy(poids).cuda()
    y = torch.from_numpy(y).float().cuda()
    faux = torch.nonzero(y == 0)[:, 0]
    modele = Mains("IMAGENET1K_V1").cuda()
    optimiseur = torch.optim.AdamW(modele.parameters(), 1e-3, weight_decay=0.05)
    rythme = torch.optim.lr_scheduler.OneCycleLR(optimiseur, 4e-4, total_steps=pas, pct_start=0.2)
    echelle = torch.amp.GradScaler("cuda")
    cible = torch.cat([torch.zeros(128), torch.ones(32), torch.zeros(32)]).cuda()
    for _ in range(pas):
        vrais = torch.multinomial(poids, 128, replacement=True)
        fonds = faux[torch.multinomial(poids[faux], 64, replacement=True)]
        lot = x[torch.cat([vrais, fonds]).cpu()].cuda().permute(0, 3, 1, 2).float()
        lot[128:160] = dessiner_ballons(lot[128:160], tenu=True)
        lot[160:] = dessiner_ballons(lot[160:], tenu=False)
        cible[:128] = y[vrais]
        with torch.autocast("cuda"):
            cotes = modele(augmenter(lot))
        perte = F.binary_cross_entropy_with_logits(cotes.float(), cible * 0.94 + 0.03)
        optimiseur.zero_grad()
        echelle.scale(perte).backward()
        echelle.step(optimiseur)
        echelle.update()
        rythme.step()
    juger(modele, juges)
    torch.save(modele.state_dict(), sortie)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sous = p.add_subparsers(dest="etape", required=True)
    e = sous.add_parser("extraits")
    e.add_argument("match")
    e.add_argument("mi_temps", type=int, choices=(1, 2))
    e.add_argument("sortie", type=Path)
    e = sous.add_parser("vignettes")
    e.add_argument("dossier", type=Path)
    e.add_argument("sortie", type=Path)
    e.add_argument("--joueurs", default=str(RACINE / "donnees/modeles/joueurs_kinetix/best.pt"))
    e = sous.add_parser("teamtrack")
    e.add_argument("video", type=Path)
    e.add_argument("annotation", type=Path)
    e.add_argument("sortie", type=Path)
    e = sous.add_parser("touches")
    e.add_argument("match")
    e.add_argument("mi_temps", type=int, choices=(1, 2))
    e.add_argument("video", type=Path)
    e.add_argument("sortie", type=Path)
    e = sous.add_parser("entrainer")
    e.add_argument("dossier", type=Path)
    e.add_argument("sortie", type=Path)
    e.add_argument("--validation", help="match gardé à part, par exemple 118576")
    e.add_argument("--pas", type=int, default=800)
    e.add_argument("--graine", type=int, default=0)
    args = p.parse_args()
    if args.etape == "extraits":
        refuser_reserves([args.match])
        args.sortie.mkdir(parents=True, exist_ok=True)
        telecharger_extraits(args.match, args.mi_temps, args.sortie)
    elif args.etape == "entrainer":
        entrainer(args.dossier, args.sortie, args.validation, args.pas, args.graine)
    else:
        args.sortie.mkdir(parents=True, exist_ok=True)
        if args.etape == "vignettes":
            decouper_extraits(args.dossier, args.sortie, args.joueurs)
        elif args.etape == "touches":
            refuser_reserves([args.match])
            decouper_touches(args.match, args.mi_temps, args.video, args.sortie)
        else:
            refuser_reserves([args.video.stem])
            decouper_teamtrack(args.video, args.annotation, args.sortie)


if __name__ == "__main__":
    main()
