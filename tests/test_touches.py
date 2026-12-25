"""Tests du ballon tenu au-dessus de la tête pendant une touche, sur des boîtes inventées."""

import numpy as np

from vision.modules.ballon.touches import ballons_en_touche, lancers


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
    images = np.arange(300)
    lanceurs = {t: t for t in [*range(20, 40), *range(60, 80), *range(250, 270)]}
    touches = lancers(images, np.full(300, 7), lanceurs, fps=25)
    assert touches == [(20, 79, 7), (250, 269, 7)]


def test_deux_fois_plus_d_images_par_seconde_meme_duree():
    assert ballons_en_touche(*lanceur(60), ballons(range(20, 38)), fps=50) == {}
