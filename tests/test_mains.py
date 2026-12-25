"""Tests du ballon tenu par le gardien, sur des images et des avis inventés."""

import numpy as np
import torch

from vision.modules.ballon.ballon import choisir_ballons
from vision.modules.ballon.mains import (
    COTE,
    Mains,
    avis_mains,
    ballons_tenus,
    pres_des_buts,
    vignettes_corps,
)

PIEDS = np.array([115.0, 140.0, 10.0, 10.0])  # ballon dans les pieds du gardien
LOIN = np.array([900.0, 500.0, 10.0, 10.0])


def vu(boite, *instants):
    """Ballon bien vu à cet endroit pendant 5 images, à partir de chaque instant."""
    return {t + k: boite for t in instants for k in range(5)}


PRES = vu(PIEDS, 0, 95)


def gardien(n, avis):
    """Lignes d'un gardien immobile sur `n` images : images, ids, boîtes, avis."""
    boites = np.tile([100.0, 50.0, 40.0, 100.0], (n, 1))
    return np.arange(n), np.full(n, 7), boites, np.asarray(avis, dtype=float)


def test_vignettes_corps_centrees_sur_le_torse():
    image = np.zeros((300, 400, 3), np.uint8)
    image[86:91, 118:123] = 255  # torse : 38 % de la hauteur de la boîte
    vignettes = vignettes_corps([image] * 5, np.array([[100.0, 50.0, 40.0, 100.0, 0.9]]))
    assert vignettes.shape == (1, COTE, COTE, 15)
    y, x = np.argwhere(vignettes[0, :, :, 6] > 128).mean(axis=0)
    assert abs(x - COTE / 2) < 2 and abs(y - COTE / 2) < 2


def test_pres_des_buts_garde_les_surfaces_du_plus_proche_au_plus_loin():
    positions = np.array([[52.0, 34.0], [12.0, 30.0], [103.0, 34.0], [5.0, 5.0]])
    assert pres_des_buts(positions, (105.0, 68.0)).tolist() == [2, 1]
    assert pres_des_buts(positions, (105.0, 68.0), nombre=1).tolist() == [2]


def test_reseau_une_reponse_par_vignette():
    torch.manual_seed(0)
    avis = avis_mains(Mains().eval(), np.zeros((2, COTE, COTE, 15), np.uint8))
    assert avis.shape == (2,) and ((avis >= 0) & (avis <= 1)).all()
    assert len(avis_mains(Mains().eval(), np.zeros((0, COTE, COTE, 15), np.uint8))) == 0


def test_ballon_tenu_malgre_quelques_doutes():
    avis = np.full(100, 0.05)
    avis[30:70] = 0.9
    avis[[40, 55]] = 0.2
    tenus = ballons_tenus(*gardien(100, avis), PRES, fps=25)
    assert set(range(35, 65)) <= set(tenus)
    ballon, boite = tenus[50]
    assert np.allclose(ballon[:2] + ballon[2:4] / 2, [120, 88])
    assert np.allclose(boite, [100, 50, 40, 100])


def test_avis_isole_ou_absent_ignore():
    avis = np.full(100, 0.05)
    avis[50:56] = 1.0
    assert ballons_tenus(*gardien(100, avis), PRES, fps=25) == {}
    assert ballons_tenus(*gardien(100, np.full(100, np.nan)), PRES, fps=25) == {}


def test_ballon_tenu_seulement_si_le_detecteur_l_a_vu_arriver_ou_repartir():
    avis = np.full(100, 0.05)
    avis[30:70] = 0.9
    lignes = gardien(100, avis)
    assert ballons_tenus(*lignes, {}, fps=25) == {}
    assert ballons_tenus(*lignes, vu(LOIN, 10, 85), fps=25) == {}
    # Un gant pris pour un ballon sur une image ne compte pas
    assert ballons_tenus(*lignes, {10: PIEDS}, fps=25) == {}
    # Vu ailleurs pendant qu'il devrait le tenir
    assert ballons_tenus(*lignes, PRES | {t: LOIN for t in range(35, 60)}, fps=25) == {}
    # Arrivé à l'image 10, jamais revu ensuite : tenu de 10 à la fin du passage
    tenus = ballons_tenus(*lignes, vu(PIEDS, 6), fps=25)
    assert min(tenus) == 10 and 65 <= max(tenus) <= 75


def test_deux_passages_reunis_si_le_ballon_n_est_pas_vu_entre_les_deux():
    avis = np.full(200, 0.05)
    avis[30:70] = avis[130:170] = 0.9
    lignes = gardien(200, avis)
    assert set(range(10, 165)) <= set(ballons_tenus(*lignes, vu(PIEDS, 6), fps=25))
    # Une fausse détection ne suffit pas à dire que le gardien a lâché le ballon
    assert 100 in ballons_tenus(*lignes, vu(PIEDS, 6) | vu(LOIN, 100), fps=25)
    ailleurs = {t: LOIN for t in range(85, 110)}
    separes = ballons_tenus(*lignes, vu(PIEDS, 6) | ailleurs, fps=25)
    assert 50 in separes and 100 not in separes and 150 not in separes


def test_ballon_tenu_sur_chaque_image_meme_sans_avis():
    avis = np.full(100, 0.05)
    avis[30:70] = 0.9
    avis[1::2] = np.nan  # le réseau ne regarde qu'une image sur deux
    assert set(range(35, 65)) <= set(ballons_tenus(*gardien(100, avis), PRES, fps=25))


def test_ballon_tenu_montre_meme_si_le_gardien_ne_bouge_pas():
    images, ids, boites, avis = gardien(150, np.full(150, 0.9))
    tenus = ballons_tenus(images, ids, boites, avis, vu(PIEDS, 0), fps=25)
    tenus = {t: ballon for t, (ballon, _) in tenus.items()}
    vides = [np.zeros((0, 5))] * 150
    joueurs = [np.zeros((0, 7))] * 150
    reglages = {"immobiles": {"fenetre": 50, "part": 0.9}, "trajectoire": {"cout_depart": 8.0}}
    assert choisir_ballons(images, vides, joueurs, reglages) == {}
    assert len(choisir_ballons(images, vides, joueurs, reglages, tenus=tenus)) == 150
    # Un ballon bien vu ailleurs, en mouvement, l'emporte
    vus = [np.array([[900.0 + 5 * t, 500.0, 12.0, 12.0, 0.9]]) for t in images]
    trajectoire = choisir_ballons(images, vus, joueurs, reglages, tenus=tenus)
    assert all(boite[0] >= 900 for boite, _ in trajectoire.values())
