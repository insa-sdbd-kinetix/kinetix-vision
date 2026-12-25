"""Ballon tenu par le gardien.

Contre le corps du gardien, le ballon est caché par les bras et les gants : le détecteur ne propose
rien, même au seuil le plus bas. La silhouette, elle, se reconnaît : bras repliés, tache claire sur
le torse pendant plusieurs secondes. Ce réseau regarde le haut du corps sur cinq images et répond
« il tient le ballon ». Entraîné par `entrainement/ballon_tenu.py`.
"""

import cv2
import numpy as np
import torch
import torchvision
from torch import nn

from vision.modules.ballon.verificateur import ECARTS

COTE = 96  # vignette gardée, en pixels
ENTREE = 128  # taille passée au réseau
# Carré de 1,5 fois la hauteur du joueur, centré sur le torse
TAILLE_CORPS = 1.5
HAUTEUR_TORSE = 0.38
DIAMETRE_BALLON = 0.12  # 22 cm pour un joueur de 1,85 m
MOYENNE = (0.406, 0.456, 0.485)  # ImageNet, dans l'ordre BGR
ECART_TYPE = (0.225, 0.224, 0.229)


class Mains(nn.Module):
    """ResNet18 : vignettes (n, 15, c, c), valeurs de 0 à 1, vers une cote (logit)."""

    def __init__(self, poids=None):
        super().__init__()
        reseau = torchvision.models.resnet18(weights=poids)
        entree = nn.Conv2d(3 * len(ECARTS), 64, 7, stride=2, padding=3, bias=False)
        if poids is not None:  # filtres ImageNet recopiés, surtout sur l'image du milieu
            filtres = reseau.conv1.weight.flip(1)
            with torch.no_grad():
                entree.weight.copy_(
                    torch.cat([filtres * p for p in (0.1, 0.15, 0.5, 0.15, 0.1)], 1)
                )
        reseau.conv1 = entree
        reseau.fc = nn.Sequential(nn.Dropout(0.4), nn.Linear(512, 1))
        self.reseau = reseau
        for nom, valeurs in (("moyenne", MOYENNE), ("ecart_type", ECART_TYPE)):
            self.register_buffer(nom, torch.tensor(valeurs * len(ECARTS)).view(1, -1, 1, 1))

    def forward(self, x):
        x = nn.functional.interpolate(x, size=ENTREE, mode="bilinear", align_corners=False)
        return self.reseau((x - self.moyenne) / self.ecart_type)[:, 0]


def charger_mains(chemin):
    """Charge le réseau, sur la carte graphique s'il y en a une."""
    appareil = "cuda" if torch.cuda.is_available() else "cpu"
    modele = Mains().to(appareil)
    modele.load_state_dict(torch.load(chemin, map_location=appareil, weights_only=True))
    return modele.eval()


def vignettes_corps(images, boites):
    """Haut du corps de chaque personne sur les cinq images.

    Parameters
    ----------
    images : list of np.ndarray
        Images BGR de même taille, aux instants de `ECARTS`.
    boites : np.ndarray
        Boîtes (n, ≥4) des personnes sur l'image du milieu : x, y, largeur, hauteur.

    Returns
    -------
    np.ndarray
        Vignettes (n, 96, 96, 15) uint8.
    """
    vignettes = np.zeros((len(boites), COTE, COTE, 3 * len(images)), np.uint8)
    for vignette, (x, y, w, h) in zip(vignettes, np.asarray(boites)[:, :4], strict=True):
        cote = max(TAILLE_CORPS * h, 20.0)
        zoom = COTE / cote
        coin = (x + w / 2 - cote / 2, y + HAUTEUR_TORSE * h - cote / 2)
        passage = np.array([[zoom, 0, -coin[0] * zoom], [0, zoom, -coin[1] * zoom]])
        methode = cv2.INTER_AREA if cote > COTE else cv2.INTER_LINEAR
        for k, image in enumerate(images):
            vignette[:, :, 3 * k : 3 * k + 3] = cv2.warpAffine(
                image, passage, (COTE, COTE), flags=methode
            )
    return vignettes


def pres_des_buts(positions, dimensions, surface_m=(18.0, 44.0), nombre=8):
    """Personnes qui peuvent être un gardien ballon en main : dans une surface de réparation.

    Parameters
    ----------
    positions : np.ndarray
        Positions (n, 2) en mètres, origine au coin.
    dimensions : tuple of float
        Longueur et largeur du terrain.
    surface_m : tuple of float, optional
        Profondeur et largeur de la surface, avec une marge.
    nombre : int, optional
        Au plus autant de personnes, les plus proches d'un but.

    Returns
    -------
    np.ndarray
        Indices dans `positions`.
    """
    longueur, largeur = dimensions
    vers_ligne = np.minimum(positions[:, 0], longueur - positions[:, 0])
    cote = np.abs(positions[:, 1] - largeur / 2)
    dedans = np.flatnonzero((vers_ligne <= surface_m[0]) & (cote <= surface_m[1] / 2))
    return dedans[np.argsort(np.hypot(vers_ligne, cote)[dedans], kind="stable")[:nombre]]


def pres_des_touches(positions, dimensions, dedans_m=3.5, dehors_m=3.0):
    """Personnes qui peuvent faire une touche : au bord du terrain, d'un côté ou de l'autre.

    Parameters
    ----------
    positions : np.ndarray
        Positions (n, 2) en mètres, origine au coin.
    dimensions : tuple of float
        Longueur et largeur du terrain.
    dedans_m, dehors_m : float, optional
        Distance à la ligne, dans le terrain et derrière. Loin de la caméra, la position d'un
        joueur est fausse de 1 à 3 m.

    Returns
    -------
    np.ndarray
        Indices dans `positions`.
    """
    hors_ligne = np.maximum(-positions[:, 1], positions[:, 1] - dimensions[1])
    return np.flatnonzero((hors_ligne >= -dedans_m) & (hors_ligne <= dehors_m))


def avis_mains(modele, vignettes):
    """Probabilité (n,) que chaque personne tienne le ballon : moyenne avec l'image en miroir."""
    if len(vignettes) == 0:
        return np.zeros(0)
    appareil = next(modele.parameters()).device
    lot = torch.from_numpy(vignettes).to(appareil).permute(0, 3, 1, 2).float() / 255
    with torch.no_grad(), torch.autocast(appareil.type, enabled=appareil.type == "cuda"):
        cotes = (modele(lot) + modele(lot.flip(-1))) / 2
    return torch.sigmoid(cotes.float()).cpu().numpy()


def vus_durablement(vus, fps, part=0.5, autour_s=0.25, pas=5.0):
    """Ballons vus aussi, au même endroit ou presque, sur la plupart des images voisines.

    Un gant ou une tête passe pour un ballon sur une image ou deux, un vrai ballon reste visible.

    Parameters
    ----------
    vus : dict
        {numéro d'image: boîte (≥4,)}.
    fps : float
    part : float, optional
        Part minimale des images voisines où le ballon est vu, d'un côté au moins.
    autour_s : float, optional
        Durée regardée de chaque côté.
    pas : float, optional
        Déplacement maximal d'une image à la suivante, en tailles de ballon.

    Returns
    -------
    dict
        Sous-ensemble de `vus`.
    """
    n = max(round(autour_s * fps), 1)
    gardes = {}
    for t, boite in vus.items():
        portee = pas * max(boite[2:4])
        cotes = [
            sum(
                t + k in vus and np.hypot(*(vus[t + k][:2] - boite[:2])) <= portee * abs(k)
                for k in cote
            )
            for cote in (range(-n, 0), range(1, n + 1))
        ]
        if max(cotes) >= part * n:
            gardes[t] = boite
    return gardes


def ballon_du_passage(vus, instants, boites, fps, pres=2.0, part_ailleurs=0.2, autour_s=4.0):
    """Le ballon vu par le détecteur confirme-t-il que ce gardien le tient ?

    Parameters
    ----------
    vus : dict
        {numéro d'image: boîte (≥4,)} du ballon bien vu par le détecteur.
    instants, boites : np.ndarray
        Images (n,) du passage et boîtes (n, 4) du gardien.
    fps : float
    pres : float, optional
        Distance au gardien, en tailles de gardien, en dessous de laquelle le ballon est à lui.
    part_ailleurs : float, optional
        Part du passage où un ballon bien vu ailleurs suffit à le refuser.
    autour_s : float, optional
        Temps avant et après le passage où chercher l'arrivée et le départ du ballon.

    Returns
    -------
    tuple of (int or None)
        Dernière image où le ballon arrive au gardien, première où il en repart. (None, None) :
        passage refusé.
    """

    def distance(t, boite):
        ecart = np.array(vus[t][:2]) + np.array(vus[t][2:4]) / 2 - boite[:2] - boite[2:] / 2
        return np.hypot(*ecart) / boite[3]

    ailleurs = [t in vus and distance(t, b) > pres for t, b in zip(instants, boites, strict=True)]
    if np.mean(ailleurs) >= part_ailleurs:
        return None, None
    debut, fin = int(instants[0]), int(instants[-1])
    autour, marge = round(autour_s * fps), round(fps / 2)
    avant = [t for t in range(debut - autour, debut + marge) if t in vus][-1:]
    apres = [t for t in range(fin - marge, fin + autour) if t in vus][:1]
    arrive = avant[0] if avant and distance(avant[0], boites[0]) < pres else None
    repart = apres[0] if apres and distance(apres[0], boites[-1]) < pres else None
    return arrive, repart


def passages_surs(instants, avis, fps, seuil, lissage_s, duree_s, maintien=0.65):
    """Passages où l'avis moyen sur `lissage_s` reste au-dessus de `seuil`, `duree_s` au moins.

    Parameters
    ----------
    instants, avis : np.ndarray
        Images (n,) croissantes d'une même personne, et avis (n,) du réseau.
    maintien : float, optional
        Le passage continue, avant et après, tant que l'avis reste au-dessus de cette part du
        seuil : un joueur qui passe devant ne fait pas lâcher le ballon.

    Returns
    -------
    list of np.ndarray
        Rangs dans `instants` de chaque passage.
    """
    demi = max(round(lissage_s * fps / 2), 1)
    cumul = np.r_[0.0, np.cumsum(avis)]
    bas = np.searchsorted(instants, instants - demi)
    haut = np.searchsorted(instants, instants + demi, side="right")
    moyennes = (cumul[haut] - cumul[bas]) / (haut - bas)

    def suites(rangs):
        return np.split(rangs, np.flatnonzero(np.diff(instants[rangs]) > demi) + 1)

    surs = [p for p in suites(np.flatnonzero(moyennes >= seuil)) if len(p)]
    surs = [p for p in surs if np.ptp(instants[p]) >= duree_s * fps]
    passages = []
    for large in suites(np.flatnonzero(moyennes >= maintien * seuil)):
        francs = large[avis[large] >= seuil]  # le lissage déborde après le lâcher
        if any(p[0] in large for p in surs):
            passages.append(large[(large >= francs[0]) & (large <= francs[-1])])
    return passages


def ballons_tenus(
    images,
    ids,
    boites,
    avis,
    vus,
    fps,
    seuil=0.5,
    lissage_s=1.0,
    duree_s=0.5,
    conf=0.5,
    pause_s=4.0,
    part_ailleurs=0.2,
    **autour,
):
    """Ballon placé sur le torse du gardien pendant qu'il le tient.

    Un avis isolé se trompe souvent (gants blancs, bras croisés) : on garde la moyenne sur
    `lissage_s`, au-dessus de `seuil` pendant au moins `duree_s`. Il faut aussi que le ballon ait
    été vu près de ce gardien juste avant ou juste après, et pas ailleurs pendant ce temps. Deux
    passages proches du même gardien n'en font qu'un si le ballon n'a presque pas été vu entre les
    deux : à l'ombre ou de dos, le réseau ne le voit plus.

    Parameters
    ----------
    images : np.ndarray
        Numéro d'image (n,) de chaque ligne ; seulement les gardiens.
    ids : np.ndarray
        Identifiant (n,) du gardien.
    boites : np.ndarray
        Boîtes (n, 4).
    avis : np.ndarray
        Sortie (n,) de `avis_mains`, NaN si la personne n'a pas été regardée.
    vus : dict
        {numéro d'image: boîte (≥4,)} du ballon bien vu par le détecteur.
    fps : float
    seuil, lissage_s, duree_s : float, optional
    conf : float, optional
        Confiance donnée à ce ballon : un ballon bien vu ailleurs l'emporte.
    pause_s : float, optional
        Écart maximal entre deux passages réunis.
    part_ailleurs : float, optional
        Part des images où le ballon est bien vu ailleurs, au-delà de laquelle il n'est pas tenu.
    **autour
        Réglages de `ballon_du_passage`.

    Returns
    -------
    dict
        {numéro d'image: (boîte du ballon (5,), boîte du gardien (4,))}.
    """
    tenus = {}
    vus = vus_durablement(vus, fps)
    regardes = ~np.isnan(avis)
    for piste in np.unique(ids[regardes]):
        lignes = np.flatnonzero(regardes & (ids == piste))
        lignes = lignes[np.argsort(images[lignes], kind="stable")]
        instants = images[lignes]
        passages = []
        for passage in passages_surs(instants, avis[lignes], fps, seuil, lissage_s, duree_s):
            fin = instants[passages[-1][-1]] if passages else -np.inf
            entre = range(int(max(fin, instants[0])) + 1, int(instants[passage[0]]))
            perdu = np.mean([t in vus for t in entre] or [0.0]) < part_ailleurs
            if len(entre) <= pause_s * fps and perdu and passages:
                passages[-1] = np.r_[passages[-1], passage]
            else:
                passages.append(passage)
        toutes = np.flatnonzero(ids == piste)  # l'avis n'est donné qu'une image sur deux
        for passage in passages:
            arrive, repart = ballon_du_passage(
                vus,
                instants[passage],
                boites[lignes[passage]],
                fps,
                part_ailleurs=part_ailleurs,
                **autour,
            )
            if arrive is None and repart is None:
                continue
            # Le ballon ne quitte pas le gardien entre la dernière vue et la première
            debut = instants[passage[0]] if arrive is None else min(arrive, instants[passage[0]])
            fin = instants[passage[-1]] if repart is None else max(repart, instants[passage[-1]])
            for i in toutes[(images[toutes] >= debut) & (images[toutes] <= fin)]:
                ballon = ballon_dans_les_mains(boites[i], HAUTEUR_TORSE, conf)
                tenus[int(images[i])] = (ballon, np.array(boites[i], float))
    return tenus


def ballon_dans_les_mains(boite, hauteur, conf):
    """Boîte (5,) d'un ballon tenu à `hauteur` (part du joueur, depuis le haut de sa boîte)."""
    x, y, w, h = boite[:4]
    cote = DIAMETRE_BALLON * h
    centre = (x + w / 2, y + hauteur * h)
    return np.array([centre[0] - cote / 2, centre[1] - cote / 2, cote, cote, conf], np.float32)
