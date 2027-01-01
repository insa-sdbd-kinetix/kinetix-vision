"""Où est le ballon, d'après les seuls joueurs : un second avis sur ses candidats (01/01).

Le détecteur prend parfois une chaussure, un reflet ou un ballon de réserve pour le ballon. Or les
22 joueurs courent, s'arrêtent et se tournent en fonction du vrai. Ce petit réseau (0,7 million de
poids) regarde 19 s de déplacements et donne, à chaque instant, la densité de probabilité de la
place du ballon : une bosse par joueur, décalée et plus ou moins étalée.

`noter_candidats` lit cette densité à l'endroit de chaque candidat, et `corriger_confiances` ajoute
l'avis à la confiance du détecteur avant le choix de la trajectoire (`ballon.choisir_ballons`).

Un ballon à 2 m du sol, sur une tête, se projette 10 m derrière le joueur. La densité est donc lue
à toutes les hauteurs possibles sous le candidat (`places_possibles`). La plus plausible donne
aussi la vraie place au sol (`place_retenue`).

Le réseau ne voit ni l'image ni le ballon : il marche avec toute caméra et tout maillot.
Entraînement, sur des matchs publics seulement : `entrainement/ballon_devine.py`.
"""

import numpy as np
import torch
from torch import nn
from torch.nn import functional

FPS = 5.0  # cadence apprise : une autre vidéo y est ramenée
FENETRE = 96
PLACES = 24  # joueurs regardés à la fois, les plus présents d'abord
DIMENSIONS = np.array([105.0, 68.0], np.float32)  # terrain appris : un autre y est ramené
MESURES = 7
ABSENT = -1e4
# Hauteurs essayées sous chaque candidat, en mètres. La première est le sol.
HAUTEURS = np.array([0, 0.7, 1.2, 1.7, 2.2, 2.7, 3.5, 4.5, 6, 8, 10.5, 13.5, 17])


def choisir_places(positions, equipes):
    """Range les joueurs d'une fenêtre dans `PLACES` places, NaN dans les places vides.

    Parameters
    ----------
    positions : np.ndarray
        (n, m, 2) en mètres, NaN si absent.
    equipes : np.ndarray
        (m,) : 0 pour l'équipe qui attaque vers x = longueur, 1 pour l'autre.

    Returns
    -------
    tuple of np.ndarray
        Positions (n, PLACES, 2) et équipes (PLACES,).
    """
    presence = np.isfinite(positions[..., 0]).mean(axis=0)
    gardes = np.flatnonzero(presence > 0.05)
    gardes = gardes[np.argsort(-presence[gardes], kind="stable")][:PLACES]
    places = np.full((len(positions), PLACES, 2), np.nan, np.float32)
    places[:, : len(gardes)] = positions[:, gardes]
    cotes = np.zeros(PLACES)
    cotes[: len(gardes)] = equipes[gardes]
    return places, cotes


def mesurer(positions, equipes):
    """Mesures lues par le réseau : place, vitesse, accélération et sens d'attaque.

    Returns
    -------
    mesures : np.ndarray
        (n, m, MESURES), 0 pour un joueur absent.
    presents : np.ndarray
        Booléens (n, m).
    """
    presents = np.isfinite(positions[..., 0])
    vitesses, accelerations = np.zeros_like(positions), np.zeros_like(positions)
    ecarts = (positions[2:] - positions[:-2]) / 2 * FPS
    vitesses[1:-1] = np.where(np.isfinite(ecarts), ecarts, 0)
    vitesses = np.clip(vitesses, -11, 11)
    accelerations[1:-1] = (vitesses[2:] - vitesses[:-2]) / 2 * FPS
    centre = DIMENSIONS / 2
    mesures = np.concatenate(
        [
            np.where(presents[..., None], (positions - centre) / centre, 0),
            vitesses / 5,
            np.clip(accelerations, -8, 8) / 4,
            np.broadcast_to((1.0 - 2 * equipes)[None, :, None], (*presents.shape, 1)),
        ],
        axis=-1,
    )
    return mesures.astype(np.float32), presents


class Couche(nn.Module):
    """Attention entre les joueurs d'un même instant, puis convolution le long de chaque joueur."""

    def __init__(self, canaux, ecart):
        super().__init__()
        self.normes = nn.ModuleList(nn.LayerNorm(canaux) for _ in range(3))
        self.attention = nn.MultiheadAttention(canaux, 4, batch_first=True)
        self.temps = nn.Conv1d(canaux, canaux, 5, padding=2 * ecart, dilation=ecart)
        self.suite = nn.Sequential(
            nn.Linear(canaux, 2 * canaux),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(2 * canaux, canaux),
        )

    def forward(self, x, presents):
        lot, n, m, canaux = x.shape
        y = self.normes[0](x).flatten(0, 1)
        caches = ~presents.flatten(0, 1)
        caches = caches & ~caches.all(dim=1, keepdim=True)  # personne : rien à cacher
        y = self.attention(y, y, y, key_padding_mask=caches, need_weights=False)[0]
        x = x + y.view(lot, n, m, canaux)
        y = self.normes[1](x).permute(0, 2, 3, 1).reshape(lot * m, canaux, n)
        y = functional.gelu(self.temps(y)).view(lot, m, canaux, n).permute(0, 3, 1, 2)
        x = x + y
        return x + self.suite(self.normes[2](x))


class Devin(nn.Module):
    """Mélange de bosses, une par joueur : poids, écart au joueur (m) et étalement (m)."""

    def __init__(self, canaux=96, ecarts=(1, 2, 4, 8, 1, 2)):
        super().__init__()
        self.entree = nn.Sequential(
            nn.Linear(MESURES, canaux), nn.GELU(), nn.Linear(canaux, canaux)
        )
        self.absent = nn.Parameter(torch.zeros(canaux))
        self.couches = nn.ModuleList(Couche(canaux, ecart) for ecart in ecarts)
        self.sortie = nn.Sequential(nn.LayerNorm(canaux), nn.Linear(canaux, 4))

    def forward(self, mesures, presents):
        x = torch.where(presents[..., None], self.entree(mesures), self.absent)
        for couche in self.couches:
            x = couche(x, presents)
        x = self.sortie(x)
        poids = x[..., 0].masked_fill(~presents, ABSENT)
        return poids, x[..., 1:3] * 5, functional.softplus(x[..., 3]) + 0.25


def log_densite(bosses, joueurs, points):
    """Log de la densité (par m²) du ballon en `points`.

    Loi de Student à 3 degrés de liberté : un ballon loin de tout joueur reste possible.

    Parameters
    ----------
    bosses : tuple of torch.Tensor
        Sortie de `Devin` : poids (..., m), écarts (..., m, 2), étalements (..., m).
    joueurs : torch.Tensor
        Positions (..., m, 2) en mètres, NaN si absent.
    points : torch.Tensor
        (..., 2) en mètres.
    """
    poids, ecarts, etalements = bosses
    centres = torch.nan_to_num(joueurs) + ecarts
    distances = ((points[..., None, :] - centres) ** 2).sum(dim=-1) / etalements**2
    bosse = -np.log(2 * np.pi) - 2 * etalements.log() - 2.5 * torch.log1p(distances / 3)
    return torch.logsumexp(poids.log_softmax(dim=-1) + bosse, dim=-1)


def charger_modele(chemin):
    """Réseau prêt à servir, sur le GPU s'il y en a un."""
    appareil = "cuda" if torch.cuda.is_available() else "cpu"
    modele = Devin()
    modele.load_state_dict(torch.load(chemin, map_location="cpu", weights_only=True))
    return modele.to(appareil).eval()


@torch.no_grad()
def noter_candidats(modele, positions, equipes, points, fps, dimensions, lot=16):
    """Log de la densité du ballon à l'endroit de chaque candidat, d'après les joueurs.

    Parameters
    ----------
    modele : Devin
    positions : np.ndarray
        (n, m, 2) : chaque joueur à chaque image, en mètres, NaN si absent. Sans les arbitres.
    equipes : np.ndarray
        (m,) : 0 pour l'équipe qui attaque vers x = longueur, 1 pour l'autre.
    points : list of np.ndarray
        Candidats (k_t, 2) de chaque image, en mètres.
    fps : float
        Images par seconde de la vidéo.
    dimensions : tuple of float
        (longueur, largeur) du terrain.
    lot : int, optional
        Fenêtres passées ensemble au réseau.

    Returns
    -------
    list of np.ndarray
        Notes (k_t,) de chaque image, NaN quand la place est inconnue ou sans aucun joueur.
    """
    notes = [np.full(len(p), np.nan, np.float32) for p in points]
    n = len(positions)
    if n == 0 or positions.shape[1] == 0:
        return notes
    appareil = next(modele.parameters()).device
    echelle = (DIMENSIONS / np.asarray(dimensions)).astype(np.float32)
    pas = fps / FPS
    gardees = np.unique(np.arange(0, n, pas).round().astype(int).clip(0, n - 1))
    positions = (positions[gardees] * echelle).astype(np.float32)
    instants = (np.arange(n) / pas).round().astype(int).clip(0, len(positions) - 1)
    # Fenêtres à moitié recouvertes : chaque instant est lu dans celle où il est le plus au milieu
    debuts = np.arange(0, max(len(positions) - FENETRE // 2, 1), FENETRE // 2)
    debuts = np.unique(debuts.clip(0, max(len(positions) - FENETRE, 0)))
    fenetres = np.abs(debuts + FENETRE / 2 - instants[:, None]).argmin(axis=1)
    for d in range(0, len(debuts), lot):
        places, mesures, presents = [], [], []
        for debut in debuts[d : d + lot]:
            place, cotes = choisir_places(positions[debut : debut + FENETRE], equipes)
            vides = np.full((FENETRE - len(place), PLACES, 2), np.nan, np.float32)
            place = np.concatenate([place, vides])  # extrait plus court que la fenêtre
            mesure, present = mesurer(place, cotes)
            places.append(place)
            mesures.append(mesure)
            presents.append(present)
        presents = torch.from_numpy(np.stack(presents)).to(appareil)
        places = torch.from_numpy(np.stack(places)).to(appareil)
        bosses = modele(torch.from_numpy(np.stack(mesures)).to(appareil), presents)
        images = np.flatnonzero((fenetres >= d) & (fenetres < d + lot))
        images = np.array([t for t in images if len(points[t])], dtype=int)
        if len(images) == 0:
            continue
        tailles = [len(points[t]) for t in images]
        rangs = np.repeat(fenetres[images] - d, tailles)
        instant = np.repeat(instants[images] - debuts[fenetres[images]], tailles)
        rangs, instant = torch.from_numpy(rangs), torch.from_numpy(instant)
        vises = np.concatenate([points[t] for t in images]) * echelle
        vises = torch.from_numpy(vises.astype(np.float32)).to(appareil)
        ici = [b[rangs, instant] for b in bosses]
        densites = log_densite(ici, places[rangs, instant], vises)
        densites[~presents[rangs, instant].any(dim=1)] = np.nan
        morceaux = np.split(densites.cpu().numpy(), np.cumsum(tailles)[:-1])
        for t, morceau in zip(images, morceaux, strict=True):
            notes[t] = morceau
    return notes


def places_possibles(directions, pentes, camera, hauteur):
    """Place au sol de chaque candidat, selon la hauteur où se trouve le ballon.

    Parameters
    ----------
    directions, pentes : np.ndarray
        Regard (k, 2) et (k,) vers le bas de chaque candidat, voir `vol.viser`.
    camera, hauteur : np.ndarray, float
        Place (2,) au sol et hauteur de la caméra, en mètres.

    Returns
    -------
    np.ndarray
        (k, len(HAUTEURS), 2) en mètres, NaN quand le regard ne passe pas à cette hauteur.
    """
    pentes = np.where(np.abs(pentes) < 1e-6, 1e-6, pentes)
    distances = (1 - HAUTEURS / hauteur) / pentes[:, None]
    distances[distances <= 0] = np.nan
    return camera + directions[:, None] * distances[..., None]


def peser_hauteurs(notes, part_en_l_air, echelle_m):
    """Ajoute à chaque note la chance que le ballon soit à cette hauteur, en log.

    Parameters
    ----------
    notes : np.ndarray
        (k, len(HAUTEURS)) : sortie de `noter_candidats` à chaque place possible.
    part_en_l_air : float
        Part du temps où le ballon n'est pas au sol.
    echelle_m : float
        En l'air, la chance baisse d'un facteur e tous les `echelle_m` mètres.

    Returns
    -------
    np.ndarray
        (k, len(HAUTEURS)), -inf pour une place inconnue. Leur somme (en chances) note le candidat.
    """
    chances = np.exp(-HAUTEURS / echelle_m) * np.r_[0, np.gradient(HAUTEURS[1:])]
    chances *= part_en_l_air / chances.sum()
    chances[0] = 1 - part_en_l_air
    return np.where(np.isfinite(notes), notes, -np.inf) + np.log(chances)


def place_retenue(pesees, places, marge):
    """Place au sol (k, 2) des candidats en l'air, NaN pour ceux qui sont au sol.

    `marge` : ce que la meilleure hauteur doit gagner sur le sol, en log, pour être crue.
    """
    rangs = np.arange(len(pesees))
    mieux = pesees.argmax(axis=1)
    en_l_air = (mieux > 0) & (pesees[rangs, mieux] > pesees[:, 0] + marge)
    return np.where(en_l_air[:, None], places[rangs, mieux], np.nan)


def reperer_immobiles(candidats, pas, rayon_px):
    """Candidats qu'on retrouve à la même place `pas` images avant et après.

    Returns
    -------
    list of np.ndarray
        Booléens (k_t,) de chaque image.
    """
    milieux = [np.asarray(c)[:, :2] + np.asarray(c)[:, 2:4] / 2 for c in candidats]
    immobiles = []
    for t, ici in enumerate(milieux):
        fixe = np.ones(len(ici), dtype=bool)
        for voisine in (t - pas, t + pas):
            if 0 <= voisine < len(milieux) and len(ici):
                ecarts = np.linalg.norm(ici[:, None] - milieux[voisine][None], axis=2)
                fixe &= (ecarts < rayon_px).any(axis=1)
        immobiles.append(fixe)
    return immobiles


def reperer_pieds(candidats, boites, marge):
    """Candidats (k,) dans la moitié basse d'un joueur, où une chaussure passe pour le ballon.

    Parameters
    ----------
    candidats, boites : np.ndarray
        (k, 4+) et (m, 4+), x, y, largeur, hauteur.
    marge : float
        Largeur ajoutée de chaque côté du joueur, et sous lui, en largeurs de joueur.
    """
    if len(candidats) == 0 or len(boites) == 0:
        return np.zeros(len(candidats), dtype=bool)
    x, y = (candidats[:, :2] + candidats[:, 2:4] / 2).T[..., None]
    gauche, haut, largeur, hauteur = boites[:, :4].T
    marges = marge * largeur
    dedans = (x > gauche - marges) & (x < gauche + largeur + marges)
    return (dedans & (y > haut + hauteur / 2) & (y < haut + hauteur + marges)).any(axis=1)


def corriger_confiances(
    confiances, notes, poids, neutre, malus_max, bonus_max, nets=False, en_jeu=1.0, arret=0.0
):
    """Ajoute l'avis des joueurs à la confiance de chaque candidat, en log des chances.

    Pendant un arrêt (corner qu'on prépare, ballon sorti), les joueurs ne disent plus rien du
    ballon : un candidat net ne perd donc rien.

    Parameters
    ----------
    confiances : np.ndarray
        Confiance (k,) du détecteur.
    notes : np.ndarray
        Sortie (k,) de `noter_candidats`. NaN = pas d'avis.
    poids : float
        Part de l'avis.
    neutre : float
        Note qui ne change rien à la confiance.
    malus_max, bonus_max : float
        Ce que l'avis peut retirer ou ajouter au plus, avant `poids`.
    nets : np.ndarray or bool, optional
        (k,) : candidats auxquels l'avis ne retire rien.
    en_jeu : np.ndarray or float, optional
        (k,) : chance que le jeu soit en cours, voir `jeu_en_cours.py`. À l'arrêt, les joueurs se
        regroupent loin du ballon : l'avis n'ajoute plus rien.
    arret : np.ndarray or float, optional
        (k,) : ce que le candidat perd pendant un arrêt.

    Returns
    -------
    np.ndarray
        Confiances (k,).
    """
    malus = np.where(nets, 0.0, malus_max)
    avis = np.where(np.isfinite(notes), notes - neutre, 0).clip(-malus, bonus_max * en_jeu)
    avis = avis - arret * (1 - en_jeu)
    confiances = np.clip(confiances, 0.002, 0.998).astype(float)
    return 1 / (1 + np.exp(-(np.log(confiances / (1 - confiances)) + poids * avis)))
