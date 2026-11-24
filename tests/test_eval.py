"""Mesures et chargeurs de eval/, sur données synthétiques."""

import json

import numpy as np

from eval.chargeurs import charger_ballon, charger_evenements, charger_points_calibration
from eval.mesures import (
    mesures_suivi,
    part_hors_terrain,
    part_vitesses_aberrantes,
    taux_ballon,
)


def _vt(n=20):
    # 2 joueurs immobiles, ids 1 et 2
    return {f: (np.array([1, 2]), np.array([[0.0, 0.0], [10.0, 0.0]])) for f in range(n)}


def test_prediction_parfaite():
    m, _ = mesures_suivi(_vt(), _vt(), list(range(20)), fps=25)
    assert m["rappel"] == 1 and m["precision"] == 1 and m["idf1"] == 1
    assert m["id_switch"] == 0 and m["erreur_pos_med_m"] == 0


def test_seuil_2m_et_changement_d_id():
    pred = {}
    for f in range(20):
        ids = [7, 8] if f < 10 else [9, 8]  # changement d'id du 1er joueur à l'image 10
        pred[f] = (np.array(ids), np.array([[1.5, 0.0], [10.0, 3.0]]))  # 2e joueur à 3 m : raté
    m, _ = mesures_suivi(_vt(), pred, list(range(20)), fps=25)
    assert m["rappel"] == 0.5 and m["precision"] == 0.5
    assert m["id_switch"] == 1
    np.testing.assert_allclose(m["erreur_pos_med_m"], 1.5)


def test_hors_terrain_et_vitesses():
    assert part_hors_terrain([[0, 0], [55, 0], [0, 35.5]], 105, 68) == 1 / 3
    pistes = {1: [(0, 0, 0), (1, 0.2, 0), (2, 1.0, 0)]}  # 5 m/s puis 20 m/s à 25 im/s
    assert part_vitesses_aberrantes(pistes, fps=25) == 0.5


def test_taux_ballon():
    taux, n = taux_ballon({1: (0, 0), 2: (5, 5)}, {1: (0.5, 0), 2: (0, 0), 3: (0, 0)}, [1, 2, 3])
    assert n == 3 and taux == 1 / 3


def test_chargeurs(tmp_path):
    np.savez(
        tmp_path / "b.npz",
        frame=np.array([1, 2]),
        x=np.array([0.0, 1.0]),
        y=np.array([0.0, 2.0]),
        status=np.array([-1, 2]),
        y_flipped=False,
    )
    b = charger_ballon(str(tmp_path / "b.npz"))
    assert b["image"].tolist() == [0, 1] and b["status"].tolist() == [-1, 2]
    (tmp_path / "e.json").write_text(
        json.dumps(
            {
                "actions": [
                    {"gameTime": "1 - 0:01", "label": "PASS", "frame": 39},
                    {"gameTime": "2 - 0:01", "label": "PASS", "frame": 50},
                ]
            }
        )
    )
    assert [e["image"] for e in charger_evenements(str(tmp_path / "e.json"))] == [38]
    (tmp_path / "k.json").write_text(json.dumps({"(0,68)": [105.0, 599.0], "(5.5,0)": [1, 2]}))
    px, m = charger_points_calibration(str(tmp_path / "k.json"))
    assert m.tolist() == [[0, 68], [5.5, 0]] and px.tolist() == [[105, 599], [1, 2]]
