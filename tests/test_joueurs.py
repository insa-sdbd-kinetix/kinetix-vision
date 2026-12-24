from types import SimpleNamespace

import cv2
import numpy as np
import torch

from vision.modules.joueurs.joueurs import (
    BALLON,
    PERSONNE,
    detecter,
    detecter_tuiles,
    ids_par_nom,
    tuiles_sur_carte,
)


class FauxModele:
    """Rend une personne au centre de chaque image reçue, et un ballon sur la première."""

    def __init__(self):
        self.appels = 0

    def predict(self, image, **_):
        if isinstance(image, list):  # lot de tuiles : un résultat par tuile
            return [r for tuile in image for r in FauxModele.predict(self, tuile)]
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


def test_tuiles_agrandies_passent_imgsz_au_modele():
    # Tuiles de 100 px agrandies à 400 : le modèle reçoit imgsz=400, les boîtes restent en
    # pixels de l'image d'origine (Ultralytics les ramène à la taille de la tuile).
    tailles = []

    class Espion(FauxModele):
        def predict(self, image, imgsz=None, **kwargs):
            tailles.append(imgsz)
            return super().predict(image, **kwargs)

    det = detecter_tuiles(
        Espion(),
        np.zeros((100, 300, 3), np.uint8),
        taille=100,
        recouvrement=0.0,
        conf=0.1,
        imgsz=400,
    )
    assert set(tailles) == {400}
    np.testing.assert_allclose(sorted(det["personnes"][:, 0]), [40, 140, 240])


def test_tuiles_par_lots_donnent_les_memes_boites():
    image = np.zeros((100, 300, 3), np.uint8)
    une = detecter_tuiles(FauxModele(), image, taille=100, recouvrement=0.0, conf=0.1, lot=1)
    lots = detecter_tuiles(FauxModele(), image, taille=100, recouvrement=0.0, conf=0.1, lot=2)
    np.testing.assert_allclose(une["personnes"], lots["personnes"])
    np.testing.assert_allclose(une["ballons"], lots["ballons"])


def test_ids_ballon_accepte_un_modele_a_une_classe():
    from vision.modules.joueurs.joueurs import ids_ballon

    assert ids_ballon({0: "Player", 1: "Ball"}) == [1]
    assert ids_ballon({0: "item"}) == [0]
    assert ids_ballon({0: "person", 1: "car"}) == []


def test_detecter_tuiles_saute_les_tuiles_hors_masque():
    class Compteur(FauxModele):
        vues = 0

        def predict(self, image, **kwargs):
            Compteur.vues += len(image)
            return FauxModele.predict(self, image, **kwargs)

    image = np.zeros((100, 200, 3), np.uint8)
    masque = np.zeros((100, 200), bool)
    masque[10, 150] = True
    detecter_tuiles(Compteur(), image, taille=100, recouvrement=0.0, conf=0.1, masque=masque)
    assert Compteur.vues == 1


def test_classes_du_modele_a_deux_classes():
    from vision.modules.joueurs.joueurs import classes_du_modele

    assert classes_du_modele({0: "person", 1: "autre"}) == {
        "personnes": [0],
        "autres": [1],
        "ballons": [],
    }
    assert classes_du_modele({0: "person", 32: "sports ball"})["ballons"] == [32]


def test_fusionner_classes_garde_la_boite_la_plus_confiante():
    from vision.modules.joueurs.joueurs import fusionner_classes

    personnes = np.array([[0, 0, 10, 20, 0.9], [50, 0, 10, 20, 0.4]], np.float32)
    autres = np.array([[1, 0, 10, 20, 0.5], [51, 0, 10, 20, 0.8], [90, 0, 10, 20, 0.7]])
    boites, est_autre = fusionner_classes(personnes, autres)
    assert boites[:, 0].tolist() == [0, 51, 90]
    assert est_autre.tolist() == [False, True, True]
    boites, est_autre = fusionner_classes(personnes, np.zeros((0, 5)))
    assert len(boites) == 2 and not est_autre.any()


def test_tuiles_sur_carte_comme_celles_du_processeur():
    """Même agrandissement qu'OpenCV à un niveau de gris près, canaux remis dans l'ordre RGB."""
    alea = np.random.default_rng(0)
    image = cv2.GaussianBlur(alea.integers(0, 256, (90, 120, 3)).astype(np.uint8), (5, 5), 1.5)
    lot = tuiles_sur_carte(torch.from_numpy(image), [(10, 20), (56, 0)], 64, 128)
    assert lot.shape == (2, 3, 128, 128)
    attendu = cv2.resize(image[20:84, 10:74], (128, 128))[..., ::-1]
    obtenu = lot[0].permute(1, 2, 0).numpy() * 255
    assert np.abs(obtenu - attendu).max() <= 1.0
