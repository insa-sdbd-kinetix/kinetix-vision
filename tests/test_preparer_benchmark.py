"""Préparation des vidéos du benchmark (Alfheim, ISSIA), sur des données fabriquées."""

import numpy as np

from eval.preparer_benchmark import (
    ballon_issia,
    heure_segment,
    heures_images,
    points_calibration,
    positions_aux_images,
    projeter,
)


def test_heure_segment_et_images():
    a = heure_segment("0035_2013-11-03 18:01:12.794293000.h264")
    b = heure_segment("0036_2013-11-03 18:01:15.793287000.h264")
    assert round(b - a, 6) == 2.998994
    heures = heures_images(["0035_2013-11-03 18:01:12.5.h264", "0036_2013-11-03 18:01:15.5.h264"])
    assert len(heures) == 150
    assert round(heures[1] - heures[0], 3) == 0.04 and round(heures[75] - heures[0], 3) == 3.0


def test_positions_aux_images():
    temps = np.arange(0, 2.0, 0.05)  # 20 Hz
    zxy = {
        3: (temps, np.c_[10 + temps, np.full_like(temps, 20.0)]),
        4: (temps, np.c_[np.full_like(temps, 50.0), np.full_like(temps, 80.0)]),  # hors terrain
        5: (temps[:10], np.c_[np.full(10, 30.0), np.full(10, 30.0)]),  # perdu après 0,45 s
    }
    heures = np.array([0.02, 0.5, 1.0])
    lignes = positions_aux_images(zxy, heures)
    # 0,5 s est à 0,05 s du dernier relevé du capteur 5 : gardé ; 1 s : trop loin
    assert lignes[:, :2].tolist() == [[0, 3], [1, 3], [2, 3], [0, 5], [1, 5]]
    assert np.allclose(lignes[:3, 2], [10.02, 10.5, 11.0])


def test_projeter_et_points():
    camera = {
        "x_focal_length": 100.0,
        "y_focal_length": 100.0,
        "principal_point": [50.0, 40.0],
        "rotation_matrix": np.eye(3).tolist(),
        "position_meters": [0.0, 0.0, -10.0],
    }
    pixels, profondeur = projeter(camera, [[1.0, 2.0, 0.0], [0.0, 0.0, -20.0]])
    assert np.allclose(pixels[0], [60.0, 60.0]) and profondeur[1] < 0
    points = points_calibration(camera, (100, 80), pas=(52.5, 34.0))
    # Repère ramené au coin : le centre du terrain (52,5 ; 34) est au point principal
    assert points == [[52.5, 34.0, 50.0, 40.0]]  # les autres points de la grille sont hors image
    # Caméra de l'autre côté : terrain tourné d'un demi-tour
    camera["position_meters"] = [0.0, -1.0, -10.0]
    autre = points_calibration(camera, (100, 80), pas=(52.5, 34.0))
    assert autre[0][:2] == [52.5, 34.0]  # le centre reste au centre
    assert len(autre) == 1


def test_ballon_issia(tmp_path):
    chemin = tmp_path / "ISSIA-3D.csv"
    chemin.write_text(",frame,x_cam1,y_cam1,x_cam2,y_cam2\n0,358,,,10,20\n1,359,5,6,11,21\n")
    assert ballon_issia(chemin, 1).tolist() == [[359, 5.0, 6.0]]
    assert ballon_issia(chemin, 2).tolist() == [[358, 10.0, 20.0], [359, 11.0, 21.0]]
