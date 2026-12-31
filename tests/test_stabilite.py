"""Suivi d'une caméra qui bouge, sur un décor synthétique."""

import argparse
import json

import cv2
import numpy as np
import pytest

from vision.modules.terrain import stabilite

TAILLE = (1280, 480)


def _decor():
    """Image (480, 1280, 3) pleine de détails reconnaissables."""
    hasard = np.random.default_rng(0)
    image = np.full((TAILLE[1], TAILLE[0], 3), 90, np.uint8)
    for x, y, cote, teinte in hasard.integers((0, 0, 6, 0), (1280, 480, 40, 255), (900, 4)):
        cv2.rectangle(
            image, (int(x), int(y)), (int(x + cote), int(y + cote)), [int(teinte)] * 3, -1
        )
    return cv2.GaussianBlur(image, (5, 5), 0)


def _bouger(image, angle, glisse):
    """Image vue par une caméra penchée de `angle` degrés, et la matrice (2, 3) du mouvement."""
    matrice = cv2.getRotationMatrix2D((TAILLE[0] / 2, TAILLE[1] / 2), angle, 1.0)
    matrice[:, 2] += glisse
    return cv2.warpAffine(image, matrice, TAILLE, borderMode=cv2.BORDER_REFLECT), matrice


@pytest.fixture(scope="module")
def video(tmp_path_factory):
    """Vidéo de 21 images : immobile au début, la caméra penche ensuite de plus en plus."""
    chemin = str(tmp_path_factory.mktemp("video") / "essai.avi")
    sortie = cv2.VideoWriter(chemin, cv2.VideoWriter_fourcc(*"MJPG"), 25, TAILLE)
    decor = _decor()
    for k in range(21):
        sortie.write(_bouger(decor, 0.1 * k, (0.5 * k, 0))[0])
    sortie.release()
    return chemin, decor


def test_boites_ramenees_a_la_reference(video):
    chemin, decor = video
    mouvement = stabilite.suivre_camera(chemin, range(0, 21, 5), decor, fils=2)
    assert list(mouvement["images"]) == [0, 5, 10, 15, 20]
    assert stabilite.amplitude(mouvement)[0] < 0.5
    assert stabilite.amplitude(mouvement)[-1] > 15

    pieds = np.array([[200.0, 150.0], [640.0, 300.0], [1050.0, 330.0]])
    _, matrice = _bouger(decor, 1.8, (9.0, 0))  # image 18, entre deux images suivies
    vus = pieds @ matrice[:, :2].T + matrice[:, 2]
    boites = np.column_stack(
        [vus[:, 0] - 10, vus[:, 1] - 40, np.full((3, 2), (20, 40)), np.ones(3)]
    )
    ramenees = stabilite.boites_vers_reference(boites, mouvement, 18)
    assert np.abs(ramenees[:, :2] + [10, 40] - pieds).max() < 1.0
    assert np.array_equal(ramenees[:, 2:], boites[:, 2:])
    retour = stabilite.boites_vers_image(ramenees, mouvement, 18)
    assert np.abs(retour - boites).max() < 0.05


def test_camera_immobile_ne_change_rien():
    boites = np.array([[10.0, 20.0, 30.0, 60.0, 0.9]])
    assert stabilite.boites_vers_reference(boites, None, 4) is boites
    assert stabilite.boites_vers_image(boites, None, 4) is boites


def test_image_noire_non_suivie():
    reference = stabilite.preparer_image(_decor())
    points = stabilite.points_fixes(reference)
    assert stabilite.deplacement(reference, points, np.zeros_like(reference)) is None


def test_fond_stable_net(video):
    chemin, decor = video
    mouvement = stabilite.suivre_camera(chemin, range(0, 21, 2), decor, fils=2)
    fond = stabilite.fond_stable(chemin, mouvement, n_images=9)
    centre = np.s_[80:400, 150:1130]
    ecart = np.abs(fond[centre].astype(int) - decor[centre]).mean()
    bougee = _bouger(decor, 1.0, (5.0, 0))[0]
    assert ecart < 0.35 * np.abs(bougee[centre].astype(int) - decor[centre]).mean()


@pytest.mark.parametrize(("fin", "lisible"), [(2, True), (21, True), (21, False)])
def test_calibration_calee_si_la_camera_bouge(video, tmp_path, monkeypatch, fin, lisible):
    import run

    monkeypatch.setattr(
        run, "tourner_sur_image", lambda fond, camera, dim: camera if lisible else None
    )
    monkeypatch.setattr(run, "caler_sur_image", lambda fond, camera, *a: {**camera, "calee": 1})
    monkeypatch.setattr(run, "raccorder", lambda fond, camera, dimensions: camera)
    monkeypatch.setattr(run, "trouver_camera", lambda *a: {"parametres": [0.0]})
    cfg = {
        "terrain": {
            "longueur_m": 105.0,
            "largeur_m": 68.0,
            "stabilite": {"seuil_px": 3.0, "controles": 5, "pas_s": 0.2},
        },
        "calibration": {
            "type": "points",
            "camera": str(tmp_path / "camera.json"),
            "reference": str(tmp_path / "reference.png"),
        },
    }
    args = argparse.Namespace(video=video[0], debut=0, fin=fin)
    mouvement = run.suivre_mouvement(cfg, args, 25.0, None)
    calee = tmp_path / "camera.calee.json"
    assert (mouvement is not None) == calee.exists() == (fin == 21)
    if fin == 21:
        assert cfg["calibration"]["camera"] == str(calee)
        assert list(mouvement["images"]) == [0, 5, 10, 15, 20]
        # Lignes illisibles : la caméra suit le décor, mais garde sa calibration
        assert ("calee" in json.loads(calee.read_text(encoding="utf-8"))) == lisible


def test_rafale_suivie_depuis_l_image_voisine():
    """Loin de la référence, le bon départ suffit, et un mauvais ne gâche pas une image facile."""
    decor = _decor()
    reference = stabilite.preparer_image(decor)
    points = stabilite.points_fixes(reference)
    voisine, _ = _bouger(decor, 5.0, (40.0, 0))
    voisine = stabilite.preparer_image(voisine)
    _, matrice = _bouger(decor, 4.6, (36.0, 0))
    grille = np.array([[x, y] for x in (300.0, 640.0, 980.0) for y in (150.0, 330.0)])
    vus = grille @ matrice[:, :2].T + matrice[:, 2]
    termes = stabilite._termes(vus, TAILLE)
    depart = np.linalg.lstsq(termes, grille - vus, rcond=None)[0]
    trouve = stabilite.deplacement(reference, points, voisine, depart)
    _, matrice = _bouger(decor, 5.0, (40.0, 0))
    vus = grille @ matrice[:, :2].T + matrice[:, 2]
    assert np.abs(stabilite.vers_reference(vus, trouve, TAILLE) - grille).max() < 1.0

    facile = stabilite.deplacement(reference, points, reference, 5 * depart)
    assert np.abs(stabilite.vers_reference(grille, facile, TAILLE) - grille).max() < 0.5
