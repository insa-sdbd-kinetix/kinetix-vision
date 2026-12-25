"""Tests de l'entraînement « il tient le ballon », sur des exemples fabriqués."""

import numpy as np
import torch

from entrainement.ballon_tenu import (
    PARTS,
    augmenter,
    charger_exemples,
    dessiner_ballons,
    etiqueter,
    lire_etiquettes,
    lire_touches,
    moments_a_regarder,
    passages_tenus,
    suivre_gardien,
)
from entrainement.verificateur_ballon import refuser_reserves


def test_moments_longs_qui_finissent_dans_une_surface():
    ballon = np.tile([50.0, 34.0], (2000, 1))
    ballon[[400, 1000, 1500]] = [4.0, 34.0], [100.0, 30.0], [4.0, 34.0]
    evenements = [(100, "PASS"), (400, "PASS"), (800, "PASS"), (1000, "SHOT")]
    evenements += [(1300, "OUT"), (1500, "PASS")]  # sortie : ballon pas dans les mains
    assert moments_a_regarder(evenements, ballon) == [(100, 400, "g"), (800, 1000, "d")]
    assert moments_a_regarder(evenements, ballon, nombre=1) == [(100, 400, "g")]


def test_gardien_suivi_sans_sauter_sur_un_defenseur():
    positions = []
    for t in range(40):
        # Le défenseur passe devant le gardien, plus près du but, puis s'éloigne
        gardien, defenseur = [5.0, 34.0], [2.0 + 0.4 * abs(t - 12), 40.0]
        positions.append(np.array([defenseur, gardien, [60.0, 34.0]]))
    positions[30] = positions[30][[2]]  # gardien perdu une image
    suivi = suivre_gardien(positions, 0.0)
    assert suivi[30] == -1 and suivi[:30] + suivi[31:] == [1] * 39


def test_ballon_tenu_sur_le_torse_mais_pas_au_pied_ni_en_passant():
    personnes = {t: {1: [100, 100, 40, 100], 2: [300, 100, 40, 100]} for t in range(60)}
    tenus, doutes = passages_tenus({t: (122, 140) for t in range(40)}, personnes)
    assert tenus == {(t, 1) for t in range(40)} and not doutes
    assert passages_tenus({t: (122, 195) for t in range(40)}, personnes) == (set(), set())
    tenus, doutes = passages_tenus({t: (320, 140) for t in range(5)}, personnes)
    assert not tenus and len(doutes) == 5


def test_etiquettes_tenu_l_emporte_sur_ignore():
    vignettes = np.full((10, 96, 96, 15), 90, np.uint8)
    vignettes[9] = 0  # gardien non trouvé
    etiquettes = etiqueter(vignettes, [(2, 7, "ignore"), (4, 5, "tenu")])
    assert etiquettes.tolist() == [0, 0, -1, -1, 1, 1, -1, -1, 0, -1]


def test_fichier_d_etiquettes_lisible_et_sans_video_de_mesure():
    passages = lire_etiquettes()
    refuser_reserves(list(passages))
    assert all(debut <= fin for liste in passages.values() for debut, fin, _ in liste)
    assert {etat for liste in passages.values() for *_, etat in liste} == {"tenu", "ignore"}


def test_touches_notees_lisibles_et_sans_video_de_mesure():
    for match in ("118575", "118576", "118577", "118578", "128058"):
        refuser_reserves([match])
        for mi_temps in (1, 2):
            touches = lire_touches(match, mi_temps)
            assert all(len(boites) == len(etats) > 0 for boites, etats in touches.values())
            etats = {etat for _, ici in touches.values() for etat in ici}
            assert {"tient", "autre"} <= etats <= {"tient", "autre", "geste"}
    assert lire_touches("117093", 1) == {}


def test_poids_de_chaque_groupe_d_exemples(tmp_path):
    images = np.zeros((6, 96, 96, 15), np.uint8)
    np.savez(tmp_path / "clip.npz", X=images[:3], Y=np.array([1, 0, 0]))
    durs = np.array([False, False, False, False, True, True])
    np.savez(tmp_path / "touches_1_1.npz", X=images, Y=np.array([1, 1, 0, 0, 0, 0]), durs=durs)
    _, y, poids, _ = charger_exemples(tmp_path, None)
    assert y.tolist() == [1, 0, 0, 1, 1, 0, 0, 0, 0]
    groupes = ["teamtrack", "teamtrack sans", "touche", "touche sans", "touche geste"]
    sommes = [poids[[0]], poids[[1, 2]], poids[[3, 4]], poids[[5, 6]], poids[[7, 8]]]
    assert np.allclose([s.sum() for s in sommes], [PARTS[g] for g in groupes])


def test_ballon_dessine_sur_le_torse_ou_a_cote():
    torch.manual_seed(0)
    fond = torch.full((64, 15, 96, 96), 80.0)
    fond[:, :, 0, 0] = 255.0  # point le plus clair : couleur du ballon
    for tenu in (True, False):
        ecart = (dessiner_ballons(fond, tenu) - fond).abs()[:, 6:9].sum(1)
        ecart[:, 0, 0] = 0
        y, x = torch.meshgrid(torch.arange(96.0), torch.arange(96.0), indexing="ij")
        vus = ecart.sum((1, 2)) > 50
        cx = (ecart * x).sum((1, 2))[vus] / ecart.sum((1, 2))[vus] - 48
        cy = (ecart * y).sum((1, 2))[vus] / ecart.sum((1, 2))[vus] - 48
        assert vus.float().mean() > 0.7
        sur_le_torse = (cx.abs() < 16) & (cy.abs() < 16)
        assert sur_le_torse.float().mean() > 0.95 if tenu else sur_le_torse.float().mean() < 0.05


def test_augmenter_garde_la_taille():
    torch.manual_seed(0)
    x = augmenter(torch.full((4, 15, 96, 96), 128.0))
    assert x.shape == (4, 15, 96, 96) and -0.2 < x.min() and x.max() < 1.2
