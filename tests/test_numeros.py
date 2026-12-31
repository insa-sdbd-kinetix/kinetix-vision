import numpy as np
import torch

from vision.modules.suivi.numeros import (
    Lecteur,
    attribuer_numeros,
    charger_lecteur,
    compter_nettes,
    cumuler,
    decouper_dos,
    lire,
    meme_numero,
    probabilites,
)


def scores_de(numero, sur=0.9):
    """Une vignette où `numero` est lu avec la probabilité `sur`."""
    ligne = np.full(99, (1 - sur) / 98)
    ligne[numero - 1] = sur
    return np.log(ligne)


def test_decouper_dos_garde_le_haut_et_reste_dans_l_image():
    image = np.zeros((100, 60, 3), np.uint8)
    image[:60, :, 0] = 200  # haut du corps bleu en BGR
    vignette = decouper_dos(image, [20, 0, 30, 100])
    assert vignette.shape == (64, 64, 3)
    assert (vignette[:, :, 2] == 200).all()
    assert (decouper_dos(image, [200, 200, 5, 5]) == 0).all()


def test_lire_rend_une_probabilite_par_numero(tmp_path):
    chemin = tmp_path / "lecteur.pt"
    torch.save({nom: v.half() for nom, v in Lecteur().state_dict().items()}, chemin)
    modele = charger_lecteur(chemin)
    scores = lire(modele, [np.zeros((64, 64, 3), np.uint8)] * 2)
    assert scores.shape == (2, 99)
    assert np.allclose(np.exp(scores).sum(axis=1), 1, atol=1e-3)
    assert lire(modele, []).shape == (0, 99)


def test_cumuler_tranche_malgre_une_vignette_fausse():
    scores = np.array([scores_de(9), scores_de(9), scores_de(9), scores_de(8), scores_de(50)])
    rangs, groupes = np.array([0, 1, 2, 3, 4, -1]), np.array([0, 0, 0, 0, -1, 1])
    p = probabilites(cumuler(scores, rangs, groupes, 2, redite=1))
    assert p[0].argmax() + 1 == 9 and p[0].max() > 0.95
    assert np.allclose(p[1], 1 / 99)  # aucune vignette : aucun avis


def test_meme_numero_ne_dit_rien_sans_lecture():
    p = np.exp(
        [scores_de(9, 0.99), scores_de(9, 0.99), scores_de(7, 0.99), np.log(np.ones(99) / 99)]
    )
    preuve = meme_numero(p, p)
    assert preuve[0, 1] > 4 and preuve[0, 2] < -1
    assert abs(preuve[0, 3]) < 0.01


def test_compter_nettes_ignore_les_vignettes_floues():
    scores = np.array([scores_de(9, 0.8), scores_de(9, 0.5), scores_de(8, 0.1), scores_de(7, 0.9)])
    votes = compter_nettes(scores, np.array([0, 1, 2, 3, -1]), np.array([0, 0, 0, 1, 1]), 2)
    assert votes[0, 8] == 2 and votes[0].sum() == 2
    assert votes[1, 6] == 1


def test_un_numero_par_equipe_en_meme_temps():
    votes = np.zeros((6, 99), dtype=int)
    votes[0, 8] = 40
    votes[1, 8], votes[1, 6] = 20, 5  # coéquipier en même temps que le mieux lu
    votes[2, 8] = 20  # autre équipe
    votes[3, 8] = 20  # vient après le mieux lu : même joueur
    votes[4, 3], votes[4, 5] = 10, 11  # lectures trop partagées
    votes[5, 1] = 7  # trop peu de vignettes
    votes[4, 6] = 10
    equipes, debuts = np.array([0, 0, 1, 0, 1, 1]), np.array([0, 50, 0, 200, 0, 0])
    numeros, accords = attribuer_numeros(votes, equipes, debuts, debuts + 100)
    assert numeros.tolist() == [9, 0, 9, 9, 0, 0]
    assert accords[0] == 1 and accords[1] == 0
