"""Ce que montre l'image autour du ballon : passe, duel, touche, et par quelle équipe (31/12).

`reseau.py` ne lit que des trajectoires. Dans un duel, elles ne disent pas qui a touché le ballon :
les pieds, l'élan et le corps des joueurs, si. Ce réseau regarde donc l'image autour du ballon,
12,5 fois par seconde, agrandie pour que les joueurs aient toujours la même taille : il sert à toute
caméra. Trois couches de plus lui montrent les boîtes de chaque équipe et la place du ballon.

Ses notes sont écrites dans le result.json (`contact_scores`), puis mélangées à celles des
trajectoires par `reseau.lire_actions`. Entraînement : `entrainement/regard_contacts.py`.
"""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torchvision.models import resnet18

from vision.modules.actions.actions import taille_pres_du_ballon
from vision.modules.actions.reseau import GENRES, Bloc

CADENCE = 12.5  # images regardées par seconde
FENETRE = 64  # images lues ensemble, 5 s
COTE = 176  # côté de l'image donnée au réseau, en pixels
HAUTEURS = 3.93  # et en tailles de joueur : le ballon, le porteur et son adversaire direct
VOISINS = 14


def boucher(valeurs):
    """Valeurs (n,) sans trou : interpolées entre deux connues, 0 si aucune ne l'est."""
    rangs, connues = np.arange(len(valeurs)), np.isfinite(valeurs)
    if not connues.any():
        return np.zeros(len(valeurs))
    return np.interp(rangs, rangs[connues], valeurs[connues])


def cadrer(t, fps):
    """Centre (n, 2) et côté (n,) en pixels de l'image prise autour du ballon.

    Ballon perdu : le cadre glisse de la dernière place connue à la suivante.
    """
    centres = np.column_stack([boucher(t["ballon_px"][:, axe]) for axe in (0, 1)])
    tailles = boucher(taille_pres_du_ballon(t["boites"], t["ballon_px"]))
    demi = max(1, round(fps))  # la taille du joueur le plus proche saute : moyenne sur 2 s
    bords = np.pad(np.clip(tailles, 12, 400), demi, mode="edge")
    tailles = np.convolve(bords, np.ones(2 * demi + 1) / (2 * demi + 1), "valid")
    return centres, np.maximum(tailles * HAUTEURS, 38)


def decouper(image, centre, cote, taille=COTE):
    """Carré (taille, taille, 3) de l'image, de `cote` pixels autour de `centre`."""
    zoom = taille / cote
    decalage = taille / 2 - np.asarray(centre) * zoom
    matrice = np.float32([[zoom, 0, decalage[0]], [0, zoom, decalage[1]]])
    lecture = cv2.INTER_AREA if zoom < 0.6 else cv2.INTER_LINEAR
    return cv2.warpAffine(image, matrice, (taille, taille), flags=lecture)


def dessiner(boites, equipes, centre, cote, ballon=None):
    """Couches (3, COTE / 2, COTE / 2) : boîtes de l'équipe 0, de l'équipe 1, ballon s'il est vu."""
    couches = np.zeros((3, COTE // 2, COTE // 2), np.uint8)
    milieux = boites[:, :2] + boites[:, 2:] / 2
    loin = np.nan_to_num(np.abs(milieux - centre).max(axis=1), nan=np.inf)
    zoom = COTE // 2 / cote
    for rang in np.argsort(loin)[:VOISINS]:
        if loin[rang] > cote:
            break
        x, y, largeur, hauteur = boites[rang]
        coins = np.array([[x, y], [x + largeur, y + hauteur]])
        haut, bas = np.round((coins - centre) * zoom + COTE / 4).astype(int).tolist()
        cv2.rectangle(couches[equipes[rang]], haut, bas, 255, -1)
    if ballon is not None:
        place = np.round((np.asarray(ballon) - centre) * zoom + COTE / 4).astype(int).tolist()
        cv2.circle(couches[2], place, 3, 255, -1)
    return couches


class Glisse(nn.Module):
    """Convolution qui voit aussi les images voisines : un huitième des canaux vient de chacune."""

    def __init__(self, convolution):
        super().__init__()
        self.conv = convolution

    def forward(self, x):
        suite = x.view(-1, FENETRE, *x.shape[1:])
        part = x.shape[1] // 8
        glisse = suite.clone()
        glisse[:, :-1, :part], glisse[:, -1, :part] = suite[:, 1:, :part], 0
        glisse[:, 1:, part : 2 * part] = suite[:, :-1, part : 2 * part]
        glisse[:, 0, part : 2 * part] = 0
        return self.conv(glisse.view(x.shape))


class Regard(nn.Module):
    """Images lues une par une (ResNet-18), reliées dans le temps, puis notées."""

    def __init__(self, poids=None):
        super().__init__()
        self.base = resnet18(weights=poids)
        rgb = self.base.conv1.weight.detach()
        self.base.conv1 = nn.Conv2d(6, 64, 7, 2, 3, bias=False)
        with torch.no_grad():  # les trois couches dessinées partent de la moyenne des couleurs
            self.base.conv1.weight[:, :3] = rgb
            self.base.conv1.weight[:, 3:] = rgb.mean(1, keepdim=True) / 2
        for etage in (self.base.layer1, self.base.layer2, self.base.layer3, self.base.layer4):
            for bloc in etage:
                bloc.conv1 = Glisse(bloc.conv1)
        self.base.fc = nn.Identity()
        self.entree = nn.Conv1d(512 + 256 + 128, 192, 1)
        blocs = [Bloc(192, dilatation) for dilatation in (1, 2, 4, 8, 1, 2)]
        self.temps = nn.Sequential(nn.Dropout(0.3), *blocs)
        self.genres = nn.Conv1d(192, len(GENRES), 1)
        self.equipe = nn.Conv1d(192, 1, 1)
        nn.init.constant_(self.genres.bias, -4.0)  # une action est rare

    def forward(self, images, couches):
        """Images (b, t, h, l, 3) et couches (b, t, 3, h / 2, l / 2), en octets.

        Rend les scores des genres (b, t, GENRES) et de l'équipe 1 (b, t).
        """
        lot = len(images)
        moyenne = images.new_tensor([0.485, 0.456, 0.406], dtype=torch.float32)
        ecart = images.new_tensor([0.229, 0.224, 0.225], dtype=torch.float32)
        x = (images.flatten(0, 1).float().flip(-1) / 255 - moyenne) / ecart  # OpenCV donne BGR
        dessins = nn.functional.interpolate(couches.flatten(0, 1).float() / 255, scale_factor=2)
        x = torch.cat([x.permute(0, 3, 1, 2), dessins], 1)
        base = self.base
        x = base.maxpool(base.relu(base.bn1(base.conv1(x))))
        pres = base.layer2(base.layer1(x))
        moyen = base.layer3(pres)
        loin = base.layer4(moyen)
        # La scène entière, et le détail tout près du ballon
        traits = [loin.mean((2, 3)), au_centre(moyen, 2), au_centre(pres, 3)]
        x = self.entree(torch.cat(traits, 1).view(lot, FENETRE, -1).permute(0, 2, 1))
        x = self.temps(x)
        return self.genres(x).permute(0, 2, 1), self.equipe(x)[:, 0]


def au_centre(x, demi):
    """Moyenne (n, canaux) des `2 * demi` cases du milieu, de chaque côté."""
    ligne, colonne = x.shape[2] // 2, x.shape[3] // 2
    milieu = x[:, :, ligne - demi : ligne + demi, colonne - demi : colonne + demi]
    return milieu.mean((2, 3))


def charger_regard(chemin):
    """Réseaux prêts à servir (leurs notes sont moyennées), ou None si le fichier est absent."""
    if not Path(chemin).exists():
        return None
    appareil = "cuda" if torch.cuda.is_available() else "cpu"
    reseaux = []
    for poids in torch.load(chemin, map_location="cpu", weights_only=True):
        reseau = Regard()
        reseau.load_state_dict(poids)
        reseaux.append(reseau.to(appareil).eval())
    return reseaux


def lire_morceau(chemin, numeros, t, centres, cotes, rangs):
    """Images et couches données au réseau, pour les images `rangs` du résultat, dans l'ordre."""
    images = np.zeros((len(rangs), COTE, COTE, 3), np.uint8)
    couches = np.zeros((len(rangs), 3, COTE // 2, COTE // 2), np.uint8)
    vus = np.isfinite(t["ballon_px"][:, 0]) & ~t["interpole"]
    video = cv2.VideoCapture(str(chemin))
    prochaine = int(numeros[rangs[0]])
    video.set(cv2.CAP_PROP_POS_FRAMES, prochaine)
    for k, i in enumerate(rangs):
        while prochaine < numeros[i]:
            video.grab()
            prochaine += 1
        lue, image = video.read()
        prochaine += 1
        if not lue:
            break
        images[k] = decouper(image, centres[i], cotes[i])
        ballon = centres[i] if vus[i] else None
        couches[k] = dessiner(t["boites"][i], t["equipes"], centres[i], cotes[i], ballon)
    video.release()
    return images, couches


@torch.no_grad()
def noter_fenetres(reseaux, images, couches):
    """Notes (b, FENETRE, GENRES) et scores de l'équipe 1 (b, FENETRE), moyens des réseaux."""
    appareil = next(reseaux[0].parameters()).device
    lots = [torch.from_numpy(np.stack(x)).to(appareil) for x in (images, couches)]
    with torch.autocast(appareil.type, enabled=appareil.type == "cuda"):
        sorties = [reseau(*lots) for reseau in reseaux]
    genres = sum(g.float() for g, _ in sorties) / len(reseaux)
    equipe = sum(e.float() for _, e in sorties) / len(reseaux)
    return genres.sigmoid().cpu().numpy(), equipe.cpu().numpy()


def regarder(reseaux, chemin, t, fps, fils=8, fenetres=16, lot=4):
    """Notes de chaque genre d'action et de l'équipe qui touche le ballon, d'après l'image.

    Parameters
    ----------
    reseaux : list of Regard
        Voir `charger_regard`.
    chemin : str or Path
        Vidéo du résultat.
    t : dict
        Voir `analyser.tableaux`.
    fps : float
    fils : int, optional
        Morceaux de vidéo lus en même temps.
    fenetres : int, optional
        Fenêtres d'un morceau de vidéo.
    lot : int, optional
        Fenêtres notées ensemble. Quatre tiennent dans 1 Go, sans GPU aussi.

    Returns
    -------
    dict
        `images` (k,) rangs des images regardées, `genres` (k, GENRES) notes entre 0 et 1,
        `equipe` (k,) chance que ce soit l'équipe 1.
    """
    n = len(t["images"])
    rangs = np.unique(np.round(np.arange(0, n, fps / CADENCE)).astype(int).clip(0, n - 1))
    centres, cotes = cadrer(t, fps)
    k, pas = len(rangs), FENETRE // 2
    genres, equipe = np.zeros((k, len(GENRES))), np.zeros(k)
    total = np.full(k, 1e-9)
    cloche = np.hanning(FENETRE + 2)[1:-1]  # le milieu d'une fenêtre compte plus que ses bords
    debuts = list(range(0, max(k - pas, 1), pas))
    groupes = [debuts[i : i + fenetres] for i in range(0, len(debuts), fenetres)]

    def lire(groupe):
        ici = rangs[groupe[0] : groupe[-1] + FENETRE]
        return lire_morceau(chemin, t["images"], t, centres, cotes, ici)

    with ThreadPoolExecutor(fils) as executeur:
        for i in range(0, len(groupes), fils):  # quelques morceaux à la fois : 50 Mo chacun
            suite = groupes[i : i + fils]
            for groupe, (images, couches) in zip(suite, executeur.map(lire, suite), strict=True):
                manque = groupe[-1] - groupe[0] + FENETRE - len(images)
                fin = [(0, manque), (0, 0), (0, 0), (0, 0)]
                images, couches = np.pad(images, fin), np.pad(couches, fin)
                for j in range(0, len(groupe), lot):
                    morceaux = [
                        slice(d - groupe[0], d - groupe[0] + FENETRE) for d in groupe[j:][:lot]
                    ]
                    notes = noter_fenetres(
                        reseaux, [images[m] for m in morceaux], [couches[m] for m in morceaux]
                    )
                    for d, g, e in zip(groupe[j:], *notes, strict=False):
                        long = min(FENETRE, k - d)
                        genres[d : d + long] += (g * cloche[:, None])[:long]
                        equipe[d : d + long] += (e * cloche)[:long]
                        total[d : d + long] += cloche[:long]
    equipe = 1 / (1 + np.exp(-equipe / total))
    return {"images": rangs, "genres": genres / total[:, None], "equipe": equipe}
