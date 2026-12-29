"""Tests du ballon tenu au-dessus de la tête pendant une touche, sur des boîtes inventées."""

import numpy as np

from vision.modules.ballon.touches import (
    ballons_en_touche,
    lancers,
    lanceurs_reconnus,
    ramasses,
)


def lanceur(n, hors_ligne=0.5):
    """Lignes d'un joueur immobile sur `n` images : images, ids, boîtes, distance à la ligne."""
    boites = np.tile([100.0, 50.0, 40.0, 100.0], (n, 1))
    return np.arange(n), np.full(n, 7), boites, np.full(n, hors_ligne)


def ballons(instants, y=45.0):
    return {t: np.array([115.0, y, 10.0, 10.0, 0.9]) for t in instants}


def test_ballon_au_dessus_de_la_tete_place_aux_pieds_du_lanceur():
    lanceurs = ballons_en_touche(*lanceur(60), ballons(range(20, 45)), fps=25)
    assert sorted(lanceurs) == list(range(20, 45))
    assert lanceurs[30] == 30  # la ligne du joueur à cette image


def test_courte_coupure_acceptee_mais_pas_un_ballon_de_passage():
    vus = [t for t in range(20, 45) if t not in (30, 31)]
    assert sorted(ballons_en_touche(*lanceur(60), ballons(vus), fps=25)) == vus
    assert ballons_en_touche(*lanceur(60), ballons(range(20, 26)), fps=25) == {}


def test_rien_au_milieu_du_terrain_ni_avec_le_ballon_au_pied():
    assert ballons_en_touche(*lanceur(60, -20.0), ballons(range(60)), fps=25) == {}
    assert ballons_en_touche(*lanceur(60), ballons(range(60), y=140.0), fps=25) == {}
    assert ballons_en_touche(*lanceur(60), {}, fps=25) == {}


def test_un_seul_lancer_si_le_joueur_reprend_le_ballon():
    porteurs = np.full(500, -1)
    porteurs[[*range(20, 40), *range(60, 80), *range(450, 470)]] = 1
    positions = np.tile([[50.0, 34.0], [30.0, 68.5]], (500, 1, 1))
    assert lancers(porteurs, positions, 68.0, fps=25) == [(20, 79, 1), (450, 469, 1)]


def test_ballon_passe_de_main_en_main_avant_la_touche():
    porteurs = np.full(400, -1)
    porteurs[20:40], porteurs[60:80], porteurs[150:170] = 0, 1, 2
    positions = np.tile([[30.0, 68.5], [32.0, 68.5], [34.0, 68.5]], (400, 1, 1))
    assert lancers(porteurs, positions, 68.0, fps=25) == [(150, 169, 2)]


def test_le_gardien_qui_tient_le_ballon_ne_fait_pas_une_touche():
    positions = np.tile([[5.0, 34.0]], (50, 1, 1))
    assert lancers(np.zeros(50, int), positions, 68.0, fps=25) == []


def test_geste_du_lanceur_reconnu_sans_voir_le_ballon():
    avis = np.r_[np.full(30, 0.05), np.full(40, 0.95), np.full(30, 0.05)]
    lance = {t: np.array([400.0, 90.0, 10.0, 10.0, 0.9]) for t in range(85, 100)}
    tenus = lanceurs_reconnus(*lanceur(100, -2.0), avis, lance, fps=25)
    assert 30 <= len(tenus) <= 50
    assert lanceurs_reconnus(*lanceur(100, -2.0), avis, {}, fps=25) == {}  # il boit
    boite, joueur = tenus[50]
    assert abs(boite[0] + boite[2] / 2 - 120.0) < 0.01  # au-dessus du joueur, en haut de sa boîte
    assert abs(boite[1] + boite[3] / 2 - 50.0) < 0.01
    assert joueur.tolist() == [100.0, 50.0, 40.0, 100.0]


def test_geste_refuse_si_le_ballon_est_vu_ailleurs_ou_loin_de_la_ligne():
    avis = np.full(100, 0.95)
    ailleurs = {t: np.array([900.0, 300.0, 10.0, 10.0, 0.9]) for t in range(100)}
    assert lanceurs_reconnus(*lanceur(100), avis, ailleurs, fps=25) == {}
    pres = {99: np.array([115.0, 45.0, 10.0, 10.0, 0.9])}
    assert len(lanceurs_reconnus(*lanceur(100), avis, pres, fps=25)) == 100
    assert lanceurs_reconnus(*lanceur(100, -10.0), avis, pres, fps=25) == {}
    assert lanceurs_reconnus(*lanceur(100), np.full(100, np.nan), pres, fps=25) == {}


def test_deux_fois_plus_d_images_par_seconde_meme_duree():
    assert ballons_en_touche(*lanceur(60), ballons(range(20, 38)), fps=50) == {}


def test_ballon_ramasse_puis_donne_au_lanceur():
    """Le joueur 0 ramasse le ballon, le joueur 1 fait la touche, le gardien 2 est loin du bord."""
    porteurs = np.full(400, -1)
    porteurs[50:80], porteurs[150:180], porteurs[300:350] = 0, 1, 2
    positions = np.tile([[30.0, -1.0], [31.0, -1.0], [5.0, 34.0]], (400, 1, 1))
    touches = lancers(porteurs, positions, 68.0, 25.0)
    assert touches == [(150, 179, 1)]
    assert np.flatnonzero(ramasses(porteurs, positions, 68.0, touches)).tolist() == [*range(50, 80)]
