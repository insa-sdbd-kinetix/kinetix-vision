"""Matchs SoccerNet : ballon reconstitué, sur une mi-temps inventée de 40 secondes."""

import numpy as np
import pytest

pytest.importorskip("torch")

from entrainement.matchs_publics import DIMENSIONS  # noqa: E402
from entrainement.soccernet import (  # noqa: E402
    lire_mi_temps,
    preparer_mi_temps,
    refaire_ballon,
    trajet,
)
from vision.modules.actions.reseau import FPS, GENRES  # noqa: E402

N = 1000
# Joueur 11 : conduite puis passe ; 12 : tête ; 21 : tacle ; 12 : touche ; 13 : tir
CONTACTS = {100: (11, 1), 150: (11, 2), 200: (12, 6), 240: (21, 7), 600: (12, 4), 650: (13, 5)}


def table():
    """Quatre joueurs ; l'image 0 du fichier porte le numéro 5000."""
    lignes = []
    for joueur, equipe, x, y in (
        (11, 0, 30, 30),
        (12, 0, 55, 40),
        (13, 0, 80, 30),
        (21, 1, 60, 45),
    ):
        for k in range(N):
            ligne = np.full(14, np.nan)
            ligne[[0, 1, 2, 3, 4]] = 5000 + k, joueur, equipe, 9, 1
            ligne[5] = (x + (np.clip(k, 100, 150) - 100) / FPS * 5 * (joueur == 11)) / DIMENSIONS[0]
            ligne[6] = (0.5 if joueur == 12 and k > 500 else y) / DIMENSIONS[1]
            ligne[13] = CONTACTS[k][1] if CONTACTS.get(k, (0,))[0] == joueur else 0
            lignes.append(ligne)
    return np.array(lignes)


def ballon_refait():
    places, equipes, contacts = lire_mi_temps(table())
    sens = np.where(equipes == 0, 1, -1)
    return places, contacts, refaire_ballon(places, contacts, sens, np.random.default_rng(0))


def test_lire_mi_temps():
    places, equipes, contacts = lire_mi_temps(table())
    assert places.shape == (N, 4, 2)
    assert places[0, 0] == pytest.approx((30, 30))
    assert equipes.tolist() == [0, 0, 0, 1]
    assert contacts[0] == (100, 0, "DRIVE")
    assert contacts[-1] == (650, 2, "SHOT")


def test_ballon_au_pied_a_chaque_action():
    places, contacts, ballon = ballon_refait()
    assert np.isfinite(ballon).all()
    for image, joueur, _ in contacts:
        assert np.hypot(*(ballon[image, :2] - places[image, joueur])) < 1.6
        assert ballon[image, 3] == 1
    # Conduite : jamais loin du joueur
    ecarts = np.hypot(*(ballon[100:150, :2] - places[100:150, 0]).T)
    assert ecarts.max() < 1.6


def test_ballon_vole_vers_une_tete_et_s_arrete():
    _, _, ballon = ballon_refait()
    assert ballon[175, 2] > 2  # passe reprise de la tête
    assert ballon[120, 2] == 0  # conduite
    assert ballon[450, 3] == 0  # rien entre le tacle et la touche, 14 s plus tard
    assert ballon[900, 3] == 0  # tir, puis plus rien
    assert ballon[650:700, 0].max() > 100  # vers le but de droite


def test_trajet_au_sol_freine():
    chemin = trajet(np.zeros(2), np.array([20.0, 0.0]), 51)
    pas = np.diff(chemin[:, 0])
    assert chemin[-1, 0] == pytest.approx(20)
    assert pas[0] > pas[-1] > 0


def test_preparer_mi_temps():
    exemple = preparer_mi_temps(table(), np.random.default_rng(0))
    genres = list(GENRES)
    assert exemple["cibles"].shape == (N, len(GENRES))
    assert exemple["cibles"][650, genres.index("tir")] == 1
    assert exemple["cibles"][240, genres.index("defense")] == 1
    assert np.isnan(exemple["cibles"][:, genres.index("sortie")]).all()
    assert exemple["auteurs"][240] == 3
    assert exemple["auteurs"][300] == -1
