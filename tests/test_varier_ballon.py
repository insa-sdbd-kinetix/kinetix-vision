"""Tests de la variation de couleur des tuiles du ballon, sur image synthétique."""

import cv2
import numpy as np

from entrainement.erreurs_ballon_teamtrack import retirer_fixes, trier_candidats
from entrainement.varier_ballon import COULEURS, teinter, varier


def tuile():
    image = np.full((320, 320, 3), (60, 130, 70), dtype=np.uint8)
    cv2.circle(image, (100, 150), 7, (235, 235, 235), -1)
    return image


def test_teinter():
    """Le ballon devient orange, l'herbe autour ne change pas."""
    copie = tuile().astype(np.float32)
    teinter(copie, (100, 150), (15, 15), COULEURS[0])
    bleu, _, rouge = copie[150, 100]
    assert rouge > 200 and bleu < 60
    assert np.allclose(copie[150, 125], (60, 130, 70))


def test_varier():
    """Même taille et même type, avec ou sans ballon, et résultat répétable."""
    boites = np.array([[100 / 320, 150 / 320, 15 / 320, 15 / 320]])
    for b in (boites, boites[:0]):
        copie = varier(tuile(), b, np.random.default_rng(3))
        assert copie.shape == (320, 320, 3) and copie.dtype == np.uint8
        assert (copie == varier(tuile(), b, np.random.default_rng(3))).all()


def test_erreurs_du_detecteur():
    """Le faux ballon mobile est gardé, l'objet fixe et le vrai ballon ne le sont pas."""
    vrai = np.array([100.0, 100.0, 10.0, 10.0])
    faux = {}
    for t in range(10):
        candidats = np.array(
            [[102, 99, 10, 10, 0.2], [500, 50, 9, 9, 0.6], [300 + 40 * t, 400, 9, 9, 0.5]]
        )
        faux[t], mal_vu = trier_candidats(candidats, vrai)
        assert mal_vu and len(faux[t]) == 2
    gardes = retirer_fixes(faux)
    assert all(len(f) == 1 and f[0, 1] == 400 for f in gardes.values())
    assert not trier_candidats([[102, 99, 10, 10, 0.7]], vrai)[1]
