"""Tests du ballon posé au point de corner, sur des positions fabriquées."""

import numpy as np

from vision.modules.ballon.corners import chercher_corners, place_du_ballon

TERRAIN = (105.0, 68.0)


def scene(n=500, dans_la_surface=10, passages=((100, 250), (400, 420)), coin=(0.0, 68.0)):
    """`n` images : des joueurs dans la surface, un tireur au coin pendant `passages`."""
    rng = np.random.default_rng(0)
    groupe = np.column_stack(
        [np.abs(coin[0] - rng.uniform(2, 14, 30)), 34 + rng.uniform(-15, 15, 30)]
    )[:dans_la_surface]
    joueurs = []
    for k in range(n):
        au_coin = any(a <= k < b for a, b in passages)
        tireur = np.array(coin) + (0.5 if au_coin else 12.0) * np.sign(52.5 - coin[0])
        joueurs.append(np.vstack([groupe, tireur]))
    return joueurs, np.full((n, 2), np.nan)


def test_corner_du_passage_du_tireur_a_son_retour():
    joueurs, ballon = scene()
    assert chercher_corners(joueurs, ballon, TERRAIN, 25.0) == [(100, 400, (0.0, 68.0))]
    joueurs, ballon = scene(coin=(105.0, 0.0))
    assert chercher_corners(joueurs, ballon, TERRAIN, 25.0) == [(100, 400, (105.0, 0.0))]


def test_corner_sans_retour_jusqu_au_ballon_suivant():
    joueurs, ballon = scene(passages=((100, 250),))
    ballon[300:] = (10.0, 34.0)
    assert chercher_corners(joueurs, ballon, TERRAIN, 25.0) == [(100, 275, (0.0, 68.0))]


def test_pas_de_corner_pour_une_touche_ou_un_joueur_de_passage():
    """Peu de joueurs dans la surface, passage trop court, ou ballon bien vu ailleurs."""
    joueurs, ballon = scene(dans_la_surface=3)
    assert chercher_corners(joueurs, ballon, TERRAIN, 25.0) == []
    joueurs, ballon = scene(passages=((100, 120),))
    assert chercher_corners(joueurs, ballon, TERRAIN, 25.0) == []
    joueurs, ballon = scene()
    ballon[:] = (40.0, 30.0)
    assert chercher_corners(joueurs, ballon, TERRAIN, 25.0) == []


def test_images_sans_joueur():
    joueurs = [np.zeros((0, 2))] * 50
    assert chercher_corners(joueurs, np.full((50, 2), np.nan), TERRAIN, 25.0) == []


def test_place_du_ballon_ou_un_candidat_reste():
    """Un candidat faible mais immobile gagne sur une chaussure vue une fois ; sinon, l'arc."""
    y, x = np.mgrid[0:680, 0:1050]
    table = np.dstack([x, y]) / 10.0  # 10 px par mètre
    ballon = np.array([[8.0, 663.0, 4.0, 4.0, 0.1]])
    chaussure = np.array([[20.0, 670.0, 4.0, 4.0, 0.9]])
    candidats = [ballon] * 20 + [np.zeros((0, 5))] * 5 + [np.vstack([ballon, chaussure])]
    place = place_du_ballon(candidats, table, (0.0, 68.0), TERRAIN)
    np.testing.assert_allclose(place, [10, 665])
    place = place_du_ballon([chaussure], table, (0.0, 68.0), TERRAIN)
    np.testing.assert_allclose(place, [6, 674])
