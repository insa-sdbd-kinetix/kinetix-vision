"""Matchs SkillCorner : lecture et réponses, sur un match inventé de 40 secondes."""

import csv
import json

import numpy as np
import pytest

pytest.importorskip("torch")

from entrainement.skillcorner import (  # noqa: E402
    a_notre_cadence,
    lire_actions,
    lire_match,
    lire_possessions,
    noter,
    preparer_mi_temps,
    sans_ballon_devine,
)
from vision.modules.actions.reseau import GENRES  # noqa: E402

N = 400  # images à 10 par seconde


def ecrire(dossier):
    """Le joueur 1 passe à l'image 100, le 2 dégage en touche à 200, le 3 remet en jeu à 300."""
    joueurs = [{"id": k, "team_id": 10 if k < 3 else 20} for k in (1, 2, 3, 4)]
    feuille = {
        "players": joueurs,
        "pitch_length": 105,
        "pitch_width": 68,
        "home_team": {"id": 10},
        "away_team": {"id": 20},
        "home_team_side": ["left_to_right", "right_to_left"],
    }
    (dossier / "7_match.json").write_text(json.dumps(feuille), encoding="utf-8")
    places = {1: (0, 0), 2: (20, 0), 3: (20, 34), 4: (-20, 10)}
    lignes = []
    for periode in (1, 2):
        for k in range(N):
            x = np.interp(k, [100, 150], [0, 20])
            y = np.interp(k, [200, 220], [0, 36]) if k < 270 else 33.8 if k < 300 else 20.0
            ballon = {"x": x, "y": y, "z": 0.0, "is_detected": not 50 <= k < 90}
            data = [{"player_id": j, "x": px, "y": py} for j, (px, py) in places.items()]
            image = {"frame": 1000 + k, "period": periode, "ball_data": ballon, "player_data": data}
            lignes.append(json.dumps(image))
    chemin = dossier / "7_tracking_extrapolated.jsonl"
    chemin.write_text("\n".join(lignes), encoding="utf-8")
    vide = {"game_interruption_before": "", "game_interruption_after": "", "high_pass": "False"}
    vide.update(event_type="player_possession", period=1, is_header="False", start_type="reception")
    possessions = [
        dict(player_id=1, team_id=10, frame_start=1090, frame_end=1100, end_type="pass"),
        dict(player_id=2, team_id=10, frame_start=1150, frame_end=1200, end_type="clearance"),
        dict(player_id=4, team_id=20, frame_start=1310, frame_end=1350, end_type="shot"),
    ]
    possessions[1]["game_interruption_after"] = "throw_in_against"
    possessions[2].update(start_type="throw_in_reception")
    possessions[2]["game_interruption_before"] = "throw_in_for"
    phases = [
        dict(period=1, frame_start=1000, frame_end=1210),
        dict(period=1, frame_start=1300, frame_end=1399),
    ]
    for nom, lignes in (
        ("dynamic_events", [{**vide, **p} for p in possessions]),
        ("phases_of_play", phases),
    ):
        with open(dossier / f"7_{nom}.csv", "w", encoding="utf-8", newline="") as fichier:
            ecrivain = csv.DictWriter(fichier, lignes[0])
            ecrivain.writeheader()
            ecrivain.writerows(lignes)


def test_actions_sorties_et_touches(tmp_path):
    ecrire(tmp_path)
    mi_temps = lire_match(tmp_path, "7")[1]
    assert mi_temps["gauche"] == 10 and np.allclose(mi_temps["ballon"][0, :2], [52.5, 34.0])
    lues = lire_actions(*lire_possessions(tmp_path, "7"), mi_temps)
    assert lues["actions"][0] == (100, "PASS", 0) and lues["actions"][1] == (200, "PASS", 1)
    assert lues["actions"][3] == (299, "THROW IN", 2)  # le joueur 3, sur la ligne, pas le receveur
    assert lues["sorties"] == [219]
    assert lues["jeu"][540] and not lues["jeu"][600] and lues["jeu"][760]


def test_notes(tmp_path):
    ecrire(tmp_path)
    lues = lire_actions(*lire_possessions(tmp_path, "7"), lire_match(tmp_path, "7")[1])
    lues["flous"].append((20, 40, "tout"))
    notes, genres = noter(lues, 1000), list(GENRES)
    assert notes[250, genres.index("lance")] == 1 and notes[875, genres.index("tir")] == 1
    assert notes[547, genres.index("sortie")] == 1
    assert np.isnan(notes[:, genres.index("conduite")]).all()
    assert np.isnan(notes[75, genres.index("lance")])
    assert notes[75, genres.index("sortie")] == 0


def test_cadence_et_ballon_devine():
    places = np.c_[np.arange(40.0), np.zeros(40)]
    places[10:13] = np.nan
    places[20:35] = np.nan
    lues = a_notre_cadence(places, 5)
    assert len(lues) == 100 and np.allclose(lues[25:35, 0], np.arange(25, 35) / 2.5)
    assert np.isnan(lues[60, 0]) and lues[90, 0] == 36
    ballon = np.c_[np.ones((60, 3)), np.arange(60) < 30]
    assert np.isnan(sans_ballon_devine(ballon)[:, 0]).sum() == 20


def test_exemple_complet(tmp_path):
    ecrire(tmp_path)
    mi_temps = lire_match(tmp_path, "7")[1]
    hasard = np.random.default_rng(0)
    exemple = preparer_mi_temps(mi_temps, *lire_possessions(tmp_path, "7"), hasard)
    assert exemple["cibles"].shape == (1000, len(GENRES)) and len(exemple["ballon"]) == 1000
    assert exemple["auteurs"][250] == 0 and exemple["auteurs"][500] == 1
