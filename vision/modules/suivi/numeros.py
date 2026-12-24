"""Numéro de maillot de chaque joueur, lu sur ses vignettes puis cumulé sur tout l'extrait.

Le numéro n'est lisible que de dos et côté caméra, soit 7 vignettes sur 100 en plan large. Le réseau
donne donc une probabilité par numéro (1 à 99), étalée quand il ne voit rien, et ce sont toutes les
vignettes d'un joueur qui tranchent. Il lit la dizaine et l'unité à part : il reconnaît ainsi des
numéros absents de l'entraînement (`entrainement/numeros_maillots.py`). Pas de numéro à 3 chiffres.
"""

import cv2
import numpy as np
import torch
from torch import nn

TAILLE = 64  # côté d'une vignette, en pixels ; le numéro y fait une vingtaine de pixels de haut
NUMEROS = np.arange(1, 100)
DIZAINES = np.where(NUMEROS < 10, 10, NUMEROS // 10)  # 10 = pas de dizaine
UNITES = NUMEROS % 10
# Partie de la boîte gardée, en part de sa hauteur : des épaules à la taille
HAUT, BAS = 0.09, 0.49


def _bloc(entree, sortie):
    return [
        nn.Conv2d(entree, sortie, 3, 1, 1, bias=False),
        nn.BatchNorm2d(sortie),
        nn.ReLU(True),
    ]


class Lecteur(nn.Module):
    """Petit réseau (0,8 M de paramètres) à deux sorties : la dizaine et l'unité."""

    def __init__(self, largeur=16):
        super().__init__()
        c = largeur
        # Couche dense à la fin, et pas une moyenne : le chiffre n'occupe qu'un coin de l'image
        self.corps = nn.Sequential(
            nn.Conv2d(3, c, 5, 2, 2, bias=False),
            nn.BatchNorm2d(c),
            nn.ReLU(True),
            *_bloc(c, 2 * c),
            nn.MaxPool2d(2),
            *_bloc(2 * c, 4 * c),
            *_bloc(4 * c, 4 * c),
            nn.MaxPool2d(2),
            *_bloc(4 * c, 8 * c),
            *_bloc(8 * c, 8 * c),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(8 * c * 16, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(True),
            nn.Dropout(0.3),
        )
        self.dizaine = nn.Linear(256, 11)
        self.unite = nn.Linear(256, 11)

    def forward(self, lot):
        """Scores (n, 11) de la dizaine et de l'unité, pour un lot (n, 3, 64, 64) de 0 à 255."""
        traits = self.corps((lot.float() / 255 - 0.45) / 0.25)
        return self.dizaine(traits), self.unite(traits)


def decouper_dos(image, boite):
    """Vignette RGB (64, 64, 3) du dos ou du torse d'une boîte x, y, largeur, hauteur."""
    x, y, w, h = boite
    demi = 0.33 * (w + 0.24 * h)
    x0, x1 = max(int(x + w / 2 - demi), 0), int(x + w / 2 + demi)
    y0, y1 = max(int(y + HAUT * h), 0), int(y + BAS * h)
    morceau = image[y0 : max(y1, y0 + 2), x0 : max(x1, x0 + 2)]
    if morceau.size == 0:
        return np.zeros((TAILLE, TAILLE, 3), np.uint8)
    return cv2.cvtColor(cv2.resize(morceau, (TAILLE, TAILLE)), cv2.COLOR_BGR2RGB)


def charger_lecteur(chemin):
    """Charge les poids de `entrainement/numeros_maillots.py`, prêts pour `lire`."""
    appareil = "cuda" if torch.cuda.is_available() else "cpu"
    sauve = torch.load(chemin, map_location="cpu", weights_only=True)
    modele = Lecteur(sauve["largeur"])
    modele.load_state_dict(sauve["poids"])
    return modele.to(appareil).eval()


def lire(modele, vignettes):
    """Probabilité de chaque numéro sur chaque vignette.

    Une vignette douteuse ne doit pas peser contre une vignette nette : la réponse du réseau est
    mêlée à « je ne sais pas » (tous les numéros égaux), d'autant plus qu'il hésite. Sur les
    matchs de contrôle, une réponse sûre à 90 % est juste 8 fois sur 10, une réponse sûre à 30 %
    l'est 2 fois sur 10.

    Parameters
    ----------
    modele : Lecteur
        Modèle de `charger_lecteur`.
    vignettes : list of np.ndarray
        Vignettes de `decouper_dos`.

    Returns
    -------
    np.ndarray
        Logarithme de la probabilité (n, 99) des numéros 1 à 99.
    """
    if len(vignettes) == 0:
        return np.zeros((0, len(NUMEROS)), np.float32)
    appareil = next(modele.parameters()).device
    lignes = []
    with torch.inference_mode():
        for k in range(0, len(vignettes), 256):
            lot = torch.from_numpy(np.stack(vignettes[k : k + 256])).to(appareil)
            d, u = modele(lot.permute(0, 3, 1, 2))
            d, u = d.softmax(1).cpu().numpy(), u.softmax(1).cpu().numpy()
            lignes.append(d[:, DIZAINES] * u[:, UNITES])
    p = np.concatenate(lignes)
    p /= p.sum(axis=1, keepdims=True)
    fiable = 0.95 * p.max(axis=1, keepdims=True) ** 1.5
    return np.log(fiable * p + (1 - fiable) / len(NUMEROS)).astype(np.float32)


def cumuler(scores, rangs, groupes, n, redite=0.3):
    """Additionne les lectures de chaque groupe de détections (une piste, un joueur).

    Parameters
    ----------
    scores : np.ndarray
        Tableau (v, 99) de `lire`.
    rangs : np.ndarray
        Vignette (d,) de chaque détection, -1 si elle n'en a pas.
    groupes : np.ndarray
        Groupe (d,) de chaque détection, -1 pour l'ignorer.
    n : int
        Nombre de groupes.
    redite : float, optional
        Poids d'une vignette. Deux vignettes à 0,2 s d'écart montrent presque la même chose : les
        compter comme deux avis rendrait le cumul trop sûr de lui.

    Returns
    -------
    np.ndarray
        Tableau (n, 99), à passer à `probabilites`. Zéro si le groupe n'a pas de vignette.
    """
    somme = np.zeros((n, len(NUMEROS)))
    g = (rangs >= 0) & (groupes >= 0)
    np.add.at(somme, groupes[g], redite * scores[rangs[g]])
    return somme


def probabilites(somme):
    """Probabilité de chaque numéro, lignes de somme 1, à partir de `cumuler`."""
    p = np.exp(somme - somme.max(axis=-1, keepdims=True))
    return p / p.sum(axis=-1, keepdims=True)


def meme_numero(p, q, plafond=6.0):
    """Preuve que deux groupes portent le même numéro : logarithme du rapport de chances.

    0 si l'un des deux n'a pas été lu ; positif s'ils se ressemblent, négatif s'ils diffèrent.

    Parameters
    ----------
    p, q : np.ndarray
        Tableaux (n, 99) et (m, 99) de `probabilites`.
    plafond : float, optional
        Aucune lecture ne prouve plus que ça.

    Returns
    -------
    np.ndarray
        Tableau (n, m).
    """
    return np.log(p @ q.T * len(NUMEROS) + np.exp(-plafond)).clip(-plafond, plafond)


def compter_nettes(scores, rangs, groupes, n, nette=0.4):
    """Nombre de vignettes nettes de chaque groupe, par numéro lu.

    Parameters
    ----------
    scores, rangs, groupes, n
        Voir `cumuler`.
    nette : float, optional
        Probabilité à partir de laquelle une lecture compte. Après `lire`, 0.4 correspond à un
        réseau sûr à 70 %.

    Returns
    -------
    np.ndarray
        Tableau (n, 99) de comptes.
    """
    votes = np.zeros((n, len(NUMEROS)), dtype=int)
    g = np.flatnonzero((rangs >= 0) & (groupes >= 0))
    lues = scores[rangs[g]]
    g, lues = g[lues.max(axis=1) > np.log(nette)], lues[lues.max(axis=1) > np.log(nette)]
    np.add.at(votes, (groupes[g], lues.argmax(axis=1)), 1)
    return votes


def attribuer_numeros(votes, equipes, debuts, fins, minimum=8, accord=0.5, commun_max=0):
    """Numéro de chaque joueur, du mieux lu au moins bien lu.

    Le numéro doit être lu sur assez de vignettes nettes, et sur au moins la moitié d'entre elles :
    mieux vaut ne rien dire que donner un faux numéro. Deux coéquipiers présents en même temps ne
    peuvent pas porter le même : le mieux lu le garde.

    Parameters
    ----------
    votes : np.ndarray
        Tableau (n, 99) de `compter_nettes`.
    equipes : np.ndarray
        Équipe (n,) de chaque joueur.
    debuts, fins : np.ndarray
        Première et dernière image (n,) de chaque joueur.
    minimum : int, optional
        Vignettes nettes qui portent ce numéro.
    accord : float, optional
        Part de ces vignettes parmi toutes les vignettes nettes du joueur.
    commun_max : int, optional
        Nombre d'images communes toléré entre deux identités du même joueur.

    Returns
    -------
    numeros : np.ndarray
        Numéro (n,), 0 si inconnu.
    accords : np.ndarray
        Part (n,) des vignettes nettes d'accord avec le numéro donné.
    """
    numeros, accords = np.zeros(len(votes), dtype=int), np.zeros(len(votes))
    for k in np.argsort(-votes.max(axis=1, initial=0), kind="stable"):
        pris = {
            numeros[i]
            for i in np.flatnonzero((numeros > 0) & (equipes == equipes[k]))
            if min(fins[i], fins[k]) - max(debuts[i], debuts[k]) > commun_max
        }
        libres = np.where(np.isin(NUMEROS, list(pris)), 0, votes[k])
        rang = libres.argmax()
        if libres[rang] >= minimum and libres[rang] >= accord * votes[k].sum():
            numeros[k], accords[k] = NUMEROS[rang], libres[rang] / votes[k].sum()
    return numeros, accords
