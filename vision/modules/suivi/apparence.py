"""Apparence des joueurs : un vecteur par vignette, proche pour deux vues du même joueur.

ResNet18 ImageNet affiné sur les joueurs de 6 matchs SoccerTrack v2, à partir des boîtes MOT
(`entrainement/apparence_joueurs.py`). À cette taille (~30 x 70 px) on ne lit pas les numéros :
le modèle s'appuie sur la silhouette, la peau, les cheveux, les chaussures, les chaussettes.
"""

import cv2
import numpy as np
import torch
import torchvision
from torch import nn

TAILLE = (64, 128)  # largeur, hauteur d'une vignette
MOYENNE = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1) * 255
ECART = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1) * 255


def recouvrements(boites):
    """Part de chaque boîte (n, 4) recouverte par sa voisine la plus gênante."""
    haut = np.maximum(boites[:, None, :2], boites[None, :, :2])
    bas = np.minimum(
        boites[:, None, :2] + boites[:, None, 2:], boites[None, :, :2] + boites[None, :, 2:]
    )
    part = np.clip(bas - haut, 0, None).prod(axis=2)
    part /= np.maximum(boites[:, 2:].prod(axis=1), 1e-6)[:, None]
    np.fill_diagonal(part, 0)
    return part.max(axis=1, initial=0)


def decouper(image, boite):
    """Vignette RGB (128, 64, 3) d'une boîte x, y, largeur, hauteur."""
    x, y, w, h = boite
    x0, y0 = max(int(x), 0), max(int(y), 0)
    morceau = image[y0 : max(int(y + h), y0 + 2), x0 : max(int(x + w), x0 + 2)]
    if morceau.size == 0:
        return np.zeros((TAILLE[1], TAILLE[0], 3), np.uint8)
    return cv2.cvtColor(cv2.resize(morceau, TAILLE), cv2.COLOR_BGR2RGB)


class ModeleApparence(nn.Module):
    """ResNet à deux têtes : quel joueur (entraînement seulement), et « pas un joueur »."""

    def __init__(self, n_joueurs, reseau="resnet18", poids=None):
        super().__init__()
        self.reseau = getattr(torchvision.models, reseau)(weights=poids)
        # Dernier étage sans réduction : garde le détail sur de petites vignettes
        bloc = self.reseau.layer4[0]
        (bloc.conv1 if reseau == "resnet18" else bloc.conv2).stride = (1, 1)
        bloc.downsample[0].stride = (1, 1)
        taille = self.reseau.fc.in_features
        self.reseau.fc = nn.Identity()
        self.identite = nn.Sequential(nn.BatchNorm1d(taille), nn.Linear(taille, n_joueurs))
        self.autre = nn.Linear(taille, 1)

    def forward(self, lot):
        """Descripteurs (n, d) et score « pas un joueur » (n,), avant sigmoïde."""
        desc = self.reseau(lot)
        return desc, self.autre(desc)[:, 0]


def charger_modele(chemin):
    """Charge les poids de `entrainement/apparence_joueurs.py`, prêts pour `decrire`."""
    appareil = "cuda" if torch.cuda.is_available() else "cpu"
    sauve = torch.load(chemin, map_location="cpu", weights_only=True)
    modele = ModeleApparence(sauve["n"], sauve["reseau"])
    modele.load_state_dict(sauve["poids"])
    return modele.to(appareil).eval()


def normaliser(lot):
    """Vignettes uint8 (n, 128, 64, 3) -> entrée du réseau (n, 3, 128, 64)."""
    return (lot.permute(0, 3, 1, 2).float() - MOYENNE.to(lot.device)) / ECART.to(lot.device)


def decrire(modele, vignettes):
    """Descripteurs de longueur 1 et probabilité « pas un joueur ».

    Parameters
    ----------
    modele : ModeleApparence
        Modèle de `charger_modele`.
    vignettes : list of np.ndarray
        Vignettes de `decouper`.

    Returns
    -------
    descripteurs : np.ndarray
        Tableau (n, d).
    autre : np.ndarray
        Probabilités (n,) : arbitre, staff, remplaçant.
    """
    if len(vignettes) == 0:
        return np.zeros((0, modele.autre.in_features), np.float32), np.zeros(0, np.float32)
    appareil = next(modele.parameters()).device
    descripteurs, autre = [], []
    with torch.inference_mode():
        for k in range(0, len(vignettes), 256):
            lot = torch.from_numpy(np.stack(vignettes[k : k + 256])).to(appareil)
            d, a = modele(normaliser(lot))
            descripteurs.append(nn.functional.normalize(d).cpu().numpy())
            autre.append(torch.sigmoid(a).cpu().numpy())
    return np.concatenate(descripteurs), np.concatenate(autre)
