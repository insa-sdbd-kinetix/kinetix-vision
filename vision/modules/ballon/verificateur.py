"""Second avis sur chaque ballon candidat, à partir de cinq images.

Le détecteur juge une seule image : une chaussure blanche, un gant ou un bout de ligne lui
ressemblent parfois plus que le ballon. Ce petit réseau regarde une vignette autour du candidat
sur cinq images (t-4 à t+4) : une chaussure reste au bout d'une jambe, un ballon a sa propre
trajectoire. Entraîné par `entrainement/verificateur_ballon.py`.
"""

import cv2
import numpy as np
import torch
from torch import nn

# Images regardées autour de celle du candidat. L'image du candidat est au milieu.
ECARTS = (-4, -2, 0, 2, 4)
COTE = 64


class Verificateur(nn.Module):
    """Vignette (n, 15, 64, 64), valeurs de 0 à 1, vers une cote (logit) d'être un ballon."""

    def __init__(self, largeurs=(48, 96, 192, 256)):
        super().__init__()
        couches, entree = [], 3 * len(ECARTS)
        for largeur in largeurs:
            for _ in range(2):
                couches += [
                    nn.Conv2d(entree, largeur, 3, padding=1, bias=False),
                    nn.BatchNorm2d(largeur),
                    nn.ReLU(True),
                ]
                entree = largeur
            couches.append(nn.MaxPool2d(2))
        self.corps = nn.Sequential(*couches)
        self.tete = nn.Sequential(nn.Dropout(0.3), nn.Linear(2 * entree, 1))

    def forward(self, x):
        z = self.corps(x)
        # Le centre (le candidat) et toute la vignette (jambe, ligne, corps autour)
        centre = z[:, :, 1:3, 1:3].mean((2, 3))
        return self.tete(torch.cat([centre, z.mean((2, 3))], 1))[:, 0]


def charger_verificateur(chemin):
    """Charge le réseau, sur la carte graphique s'il y en a une."""
    appareil = "cuda" if torch.cuda.is_available() else "cpu"
    modele = Verificateur().to(appareil)
    modele.load_state_dict(torch.load(chemin, map_location=appareil, weights_only=True))
    return modele.eval()


def vignettes_ballon(images, candidats, cote=COTE):
    """Vignette de chaque candidat sur les cinq images.

    Parameters
    ----------
    images : list of np.ndarray
        Images BGR (h, w, 3) de même taille, aux instants de `ECARTS`.
    candidats : np.ndarray
        Boîtes (n, ≥4) : x, y, largeur, hauteur.
    cote : int, optional
        Côté découpé dans l'image, en pixels, ramené à `COTE`.

    Returns
    -------
    np.ndarray
        Vignettes (n, 64, 64, 15) uint8, noires hors de l'image.
    """
    hauteur, largeur = images[0].shape[:2]
    rayon = cote // 2
    vignettes = np.zeros((len(candidats), 2 * rayon, 2 * rayon, 3 * len(images)), np.uint8)
    centres = np.round(candidats[:, :2] + candidats[:, 2:4] / 2).astype(int) - rayon
    for vignette, (x, y) in zip(vignettes, centres, strict=True):
        x0, y0 = max(x, 0), max(y, 0)
        x1, y1 = min(x + 2 * rayon, largeur), min(y + 2 * rayon, hauteur)
        if x1 <= x0 or y1 <= y0:
            continue
        for k, image in enumerate(images):
            vignette[y0 - y : y1 - y, x0 - x : x1 - x, 3 * k : 3 * k + 3] = image[y0:y1, x0:x1]
    if 2 * rayon == COTE:
        return vignettes
    reduites = np.zeros((len(vignettes), COTE, COTE, vignettes.shape[3]), np.uint8)
    for reduite, vignette in zip(reduites, vignettes, strict=True):
        for k in range(0, vignettes.shape[3], 3):
            reduite[:, :, k : k + 3] = cv2.resize(
                vignette[:, :, k : k + 3], (COTE, COTE), interpolation=cv2.INTER_AREA
            )
    return reduites


def donner_avis(modele, vignettes):
    """Probabilité (n,) que chaque vignette montre un ballon : moyenne avec l'image en miroir."""
    if len(vignettes) == 0:
        return np.zeros(0)
    appareil = next(modele.parameters()).device
    x = torch.from_numpy(vignettes).to(appareil).permute(0, 3, 1, 2).float() / 255
    with torch.no_grad(), torch.autocast(appareil.type, enabled=appareil.type == "cuda"):
        cotes = (modele(x) + modele(x.flip(-1))) / 2
    return torch.sigmoid(cotes.float()).cpu().numpy()


def combiner(confiances, avis, poids_detecteur=0.7, poids_avis=0.3, decalage=0.0):
    """Confiance finale : moyenne pondérée des cotes (logits) du détecteur et du second avis.

    Bornées : aucun des deux ne peut écarter ou imposer seul un candidat.
    """
    p = np.clip(confiances, 0.003, 0.99)
    q = np.clip(avis, 0.003, 0.997)
    cote = poids_detecteur * np.log(p / (1 - p)) + poids_avis * np.log(q / (1 - q)) + decalage
    return 1 / (1 + np.exp(-cote))


def verifier(modele, images, candidats, cote=COTE, **poids):
    """Candidats (n, 5) avec la confiance corrigée par le second avis, voir `combiner`."""
    if len(candidats) == 0:
        return candidats
    corriges = candidats.copy()
    avis = donner_avis(modele, vignettes_ballon(images, candidats, cote))
    corriges[:, 4] = combiner(candidats[:, 4], avis, **poids)
    return corriges
