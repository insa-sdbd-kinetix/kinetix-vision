"""Le jeu est-il en cours ou arrêté, d'après les seuls joueurs (01/01).

Pendant un arrêt (sortie, faute, changement, boisson), le vrai ballon est dehors ou dans des mains,
et le détecteur le remplace volontiers par une chaussure blanche. Les joueurs, eux, marchent et se
regroupent : un réseau les regarde, comme `avis_joueurs.Devin` dont il reprend les couches, et dit
à chaque instant si le ballon est en jeu. `run.py` s'en sert pour le choix du ballon, `analyser.py`
pour écarter les actions trouvées en plein arrêt et compter le temps de jeu effectif.

Le réseau ne voit ni l'image ni le ballon. Entraînement, sur 6 matchs publics de Bundesliga où
chaque image est annotée : `entrainement/ballon_devine.py jeu`.
"""

import numpy as np
import torch
from torch import nn
from torch.nn import functional

from vision.modules.ballon.avis_joueurs import (
    ABSENT,
    DIMENSIONS,
    FENETRE,
    FPS,
    PLACES,
    Devin,
    choisir_places,
    mesurer,
)

SANS_JOUEUR = 10.0


class Jeu(Devin):
    """Couches de `Devin`, puis une note par instant : log des chances que le jeu soit en cours."""

    def __init__(self, canaux=96):
        super().__init__(canaux)
        self.sortie = None
        self.lire = nn.Sequential(
            nn.LayerNorm(2 * canaux), nn.Linear(2 * canaux, canaux), nn.GELU()
        )
        self.temps = nn.Conv1d(canaux, canaux, 9, padding=4)
        self.fin = nn.Linear(canaux, 1)

    def forward(self, mesures, presents):
        x = torch.where(presents[..., None], self.entree(mesures), self.absent)
        for couche in self.couches:
            x = couche(x, presents)
        poids = presents[..., None].float()
        moyenne = (x * poids).sum(dim=2) / poids.sum(dim=2).clamp(min=1)
        maximum = x.masked_fill(~presents[..., None], ABSENT).amax(dim=2).clamp(min=-50)
        x = self.lire(torch.cat([moyenne, maximum], dim=-1))
        x = x + functional.gelu(self.temps(x.transpose(1, 2))).transpose(1, 2)
        return self.fin(x)[..., 0]


def charger_jeu(chemin):
    """Réseau prêt à servir, sur le GPU s'il y en a un."""
    appareil = "cuda" if torch.cuda.is_available() else "cpu"
    modele = Jeu()
    modele.load_state_dict(torch.load(chemin, map_location="cpu", weights_only=True))
    return modele.to(appareil).eval()


@torch.no_grad()
def noter_jeu(modele, positions, equipes, fps, dimensions, lot=16):
    """Note « le jeu est en cours » de chaque image, en log des chances.

    Parameters
    ----------
    modele : Jeu
    positions : np.ndarray
        (n, m, 2) : chaque joueur à chaque image, en mètres, NaN si absent. Sans les arbitres.
    equipes : np.ndarray
        (m,) : 0 pour l'équipe qui attaque vers x = longueur, 1 pour l'autre.
    fps : float
        Images par seconde de la vidéo.
    dimensions : tuple of float
        (longueur, largeur) du terrain.
    lot : int, optional
        Fenêtres passées ensemble au réseau.

    Returns
    -------
    np.ndarray
        (n,), négatif pendant un arrêt. Sans aucun joueur, le jeu est supposé en cours.
    """
    n = len(positions)
    if n == 0 or positions.shape[1] == 0:
        return np.full(n, SANS_JOUEUR)
    appareil = next(modele.parameters()).device
    pas = fps / FPS
    gardees = np.unique(np.arange(0, n, pas).round().astype(int).clip(0, n - 1))
    places = (positions[gardees] * (DIMENSIONS / np.asarray(dimensions))).astype(np.float32)
    debuts = np.arange(0, max(len(places) - FENETRE // 2, 1), FENETRE // 2)
    debuts = np.unique(debuts.clip(0, max(len(places) - FENETRE, 0)))
    # Fenêtres à moitié recouvertes : chacune compte surtout en son milieu
    poids = np.minimum(np.arange(FENETRE) + 1, FENETRE - np.arange(FENETRE)).astype(float)
    sommes, totaux = np.zeros(len(places) + FENETRE), np.zeros(len(places) + FENETRE)
    for d in range(0, len(debuts), lot):
        entrees = []
        for debut in debuts[d : d + lot]:
            siennes, cotes = choisir_places(places[debut : debut + FENETRE], equipes)
            vides = np.full((FENETRE - len(siennes), PLACES, 2), np.nan, np.float32)
            entrees.append(mesurer(np.concatenate([siennes, vides]), cotes))
        mesures, presents = zip(*entrees, strict=True)
        mesures = torch.from_numpy(np.stack(mesures)).to(appareil)
        presents = torch.from_numpy(np.stack(presents)).to(appareil)
        for debut, notes in zip(
            debuts[d : d + lot], modele(mesures, presents).cpu().numpy(), strict=True
        ):
            sommes[debut : debut + FENETRE] += notes * poids
            totaux[debut : debut + FENETRE] += poids
    notes = (sommes / np.maximum(totaux, 1e-9))[: len(places)]
    notes[~np.isfinite(places[..., 0]).any(axis=1)] = SANS_JOUEUR
    return np.interp(np.arange(n), gardees, notes)


def chance_de_jeu(notes, fps, prudence, avant_s, apres_s):
    """Chance (n,) que le jeu soit en cours ou sur le point de reprendre.

    Parameters
    ----------
    notes : np.ndarray
        Sortie (n,) de `noter_jeu`.
    fps : float
        Images par seconde.
    prudence : float
        Ajouté aux notes : il faut être d'autant plus sûr pour conclure à un arrêt.
    avant_s, apres_s : float
        Le jeu compte comme repris `avant_s` secondes plus tôt (le ballon est déjà en place) et
        comme arrêté `apres_s` secondes plus tard.
    """
    chances = 1 / (1 + np.exp(-np.clip(notes + prudence, -30, 30)))
    avant, apres = round(avant_s * fps), round(apres_s * fps)
    bords = np.pad(chances, (apres, avant), mode="edge")
    return np.lib.stride_tricks.sliding_window_view(bords, avant + apres + 1).max(axis=1)
