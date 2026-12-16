from types import SimpleNamespace

import numpy as np

from vision.modules.joueurs.joueurs import (
    BALLON,
    PERSONNE,
    detecter,
    detecter_tuiles,
    ids_par_nom,
)


class FauxModele:
    """Rend une personne au centre de chaque image reçue, et un ballon sur la première."""

    def __init__(self):
        self.appels = 0

    def predict(self, image, **_):
        h, w = image.shape[:2]
        boites = [[w / 2 - 10, h / 2 - 20, w / 2 + 10, h / 2 + 20, 0.9, PERSONNE]]
        if self.appels == 0:
            boites.append([0, 0, 4, 4, 0.5, BALLON])
        self.appels += 1
        b = np.array(boites, np.float32)
        return [SimpleNamespace(boxes=SimpleNamespace(xyxy=b[:, :4], conf=b[:, 4], cls=b[:, 5]))]


def test_detecter_separe_personnes_et_ballons():
    det = detecter(FauxModele(), np.zeros((100, 200, 3), np.uint8), imgsz=640, conf=0.1)
    assert det["personnes"].shape == (1, 5)
    np.testing.assert_allclose(det["personnes"][0, :4], [90, 30, 20, 40])
    assert det["ballons"].shape == (1, 5)


def test_tuiles_couvrent_l_image_et_decalent_les_boites():
    modele = FauxModele()
    det = detecter_tuiles(
        modele, np.zeros((100, 300, 3), np.uint8), taille=100, recouvrement=0.0, conf=0.1
    )
    assert modele.appels == 3
    np.testing.assert_allclose(sorted(det["personnes"][:, 0]), [40, 140, 240])


def test_autre_modele_classes_par_nom():
    """Modèle dédié (soccana : 0 Player, 1 Ball, 2 Referee) : on ne garde que ses ballons."""
    noms = {0: "Player", 1: "Ball", 2: "Referee"}
    ids = ids_par_nom(noms, "ball")
    assert ids == [1]

    class FauxSoccana:
        def predict(self, image, classes=None, **_):
            assert classes == [1]
            b = np.array([[10, 10, 16, 16, 0.4, 1]], np.float32)
            return [
                SimpleNamespace(boxes=SimpleNamespace(xyxy=b[:, :4], conf=b[:, 4], cls=b[:, 5]))
            ]

    det = detecter(
        FauxSoccana(), np.zeros((50, 50, 3), np.uint8), 640, 0.03, classes={"ballons": ids}
    )
    assert det["personnes"].shape == (0, 5)
    np.testing.assert_allclose(det["ballons"], [[10, 10, 6, 6, 0.4]])
