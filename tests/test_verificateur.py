"""Tests du second avis sur les ballons candidats, sur des images fabriquées."""

import numpy as np
import torch

from vision.modules.ballon.verificateur import (
    COTE,
    Verificateur,
    charger_verificateur,
    combiner,
    donner_avis,
    verifier,
    vignettes_ballon,
)


def images_avec_ballon():
    """Cinq images noires, avec un carré blanc de 4 px qui avance de 10 px par image."""
    images = [np.zeros((200, 300, 3), np.uint8) for _ in range(5)]
    for k, image in enumerate(images):
        image[98:102, 128 + 10 * k : 132 + 10 * k] = 255
    return images


def test_vignette_centree_sur_le_candidat():
    vignettes = vignettes_ballon(images_avec_ballon(), np.array([[148.0, 98.0, 4.0, 4.0, 0.5]]))
    assert vignettes.shape == (1, COTE, COTE, 15) and vignettes.dtype == np.uint8
    # Image du candidat au centre ; deux images plus tôt, le ballon est 20 px à gauche
    assert vignettes[0, 32, 32, 6] == 255 and vignettes[0, 32, 12, 0] == 255
    assert vignettes[0, 32, 32, 0] == 0


def test_vignette_au_bord_et_agrandie():
    boites = np.array([[0.0, 0.0, 4.0, 4.0, 0.5], [900.0, 900.0, 4.0, 4.0, 0.5]])
    images = [np.full((200, 300, 3), 80, np.uint8)] * 5
    vignettes = vignettes_ballon(images, boites, cote=90)
    assert vignettes.shape == (2, COTE, COTE, 15)
    assert vignettes[0, 0, 0, 0] == 0 and vignettes[0, -1, -1, 0] == 80
    assert vignettes[1].max() == 0


def test_combiner_suit_les_deux_avis():
    haut, bas = combiner(np.array([0.3, 0.3]), np.array([0.95, 0.02]))
    assert haut > 0.3 > bas
    # Bornes : un avis nul n'efface pas un candidat bien vu
    assert combiner(np.array([0.9]), np.array([0.0]))[0] > 0.3
    np.testing.assert_allclose(combiner(np.array([0.4]), np.array([0.8]), 1.0, 0.0), 0.4)


def test_verifier_ne_change_que_la_confiance(tmp_path):
    torch.manual_seed(0)
    torch.save(Verificateur().state_dict(), tmp_path / "v.pt")
    modele = charger_verificateur(tmp_path / "v.pt")
    candidats = np.array([[148.0, 98.0, 4.0, 4.0, 0.5], [20.0, 20.0, 4.0, 4.0, 0.2]], np.float32)
    corriges = verifier(modele, images_avec_ballon(), candidats)
    np.testing.assert_array_equal(corriges[:, :4], candidats[:, :4])
    assert ((corriges[:, 4] > 0) & (corriges[:, 4] < 1)).all()
    assert candidats[0, 4] == 0.5
    assert len(verifier(modele, images_avec_ballon(), candidats[:0])) == 0
    assert donner_avis(modele, np.zeros((0, COTE, COTE, 15), np.uint8)).shape == (0,)
