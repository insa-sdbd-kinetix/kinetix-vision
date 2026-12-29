"""Statistiques sur des courses dont on connaît la distance, et analyse d'un petit result.json."""

import numpy as np
import pytest
import yaml

from analyser import analyser, ecrire_csv
from vision.modules.statistiques.statistiques import (
    compter_courses,
    forme,
    lisser,
    part_possession,
    physique,
    reseau_de_passes,
    territoire,
    vitesses,
)

FPS = 25.0
REGLAGES = {"course_ms": 5.5, "sprint_ms": 7.0}


def test_distance_et_vitesse_malgre_le_bruit():
    """Course droite à 6 m/s, bruit de 10 cm : distance juste à 3 % et vitesse à 0,3 m/s."""
    bruit = np.random.default_rng(0).normal(0, 0.1, (500, 1, 2))
    positions = np.zeros((500, 1, 2))
    positions[:, 0, 0] = np.arange(500) * 6 / FPS
    lissees = lisser(positions + bruit, FPS)
    bilan = physique(lissees[:, 0], vitesses(lissees, FPS)[:, 0], FPS, REGLAGES)
    assert bilan["time_tracked_s"] == pytest.approx(19, abs=0.1)
    assert bilan["distance_m"] == pytest.approx(6 * bilan["time_tracked_s"], rel=0.03)
    assert bilan["top_speed_ms"] == pytest.approx(6, abs=0.5)
    assert bilan["high_speed_distance_m"] > 0.8 * bilan["distance_m"]


def test_trou_court_comble_mais_pas_un_long():
    """Un trou de 0,2 s est comblé ; après 2 s, le déplacement ne compte pas."""
    positions = np.zeros((300, 1, 2))
    positions[:, 0, 0] = np.arange(300) * 0.2
    positions[100:105] = np.nan
    positions[200:250] = np.nan
    lissees = lisser(positions, FPS)
    assert np.isfinite(lissees[100:105]).all()
    assert np.isnan(lissees[200:250]).all()
    vitesse = vitesses(lissees, FPS)[:, 0]
    assert np.nanmax(vitesse) == pytest.approx(5, abs=0.01)


def test_saut_d_identite_non_compte():
    """L'identité passe à un joueur 15 m plus loin : ni sprint, ni distance ajoutée."""
    positions = np.zeros((300, 1, 2))
    positions[:, 0, 0] = np.arange(300) * 0.1
    positions[150:, 0, 1] = 15.0
    vitesse = vitesses(lisser(positions, FPS), FPS)[:, 0]
    assert np.nanmax(vitesse) == pytest.approx(2.5, abs=0.01)


def test_compter_courses():
    """Deux courses assez longues, une trop brève."""
    vitesse = np.full(200, 3.0)
    vitesse[20:50] = 8.0
    vitesse[80:85] = 8.0
    vitesse[150:200] = 8.0
    assert compter_courses(vitesse, 7.0, FPS) == 2


def test_forme_du_bloc():
    """Largeur, profondeur et hauteur de la défense, vues de chaque sens d'attaque."""
    positions = np.zeros((10, 3, 2))
    positions[:, 1] = 40.0, 10.0
    positions[:, 2] = 60.0, 50.0
    images = np.arange(10) < 5
    positions[5:] += 20.0  # hors des images demandées
    bloc = forme(positions, [1, 2], 1, 105.0, images)
    assert bloc == {
        "average_centre_m": [50.0, 30.0],
        "average_width_m": 40.0,
        "average_depth_m": 20.0,
        "defensive_line_m": 50.0,
    }
    assert forme(positions, [1, 2], -1, 105.0, images)["defensive_line_m"] == 55.0
    assert forme(positions, [1, 2], 1, 105.0, np.zeros(10, bool)) is None


def test_territoire_vu_de_chaque_equipe():
    """Le dernier tiers d'une équipe est le premier de l'autre."""
    ballon = np.array([[100.0, 30.0]] * 3 + [[50.0, 30.0]])
    vu = np.ones(4, dtype=bool)
    assert territoire(ballon, vu, 1, 105.0)["attacking_third"] == 0.75
    assert territoire(ballon, vu, -1, 105.0)["defensive_third"] == 0.75


def test_possession_et_reseau():
    """Images inconnues hors du calcul ; seules les passes réussies font le réseau."""
    assert part_possession(np.array([0, 0, 0, 1, -1, -1])) == {0: 0.75, 1: 0.25}
    passes = [
        {"type": "passe", "joueur": 0, "receveur": 1, "reussie": True},
        {"type": "passe", "joueur": 0, "receveur": 1, "reussie": True},
        {"type": "passe", "joueur": 0, "receveur": 5, "reussie": False},
        {"type": "passe", "joueur": 0, "receveur": None, "reussie": True},  # receveur non vu
    ]
    assert reseau_de_passes(passes, {0, 1}) == [(0, 1, 2)]


def objet(nom, type_, equipe, x, y):
    """Objet du result.json, à 20 pixels par mètre."""
    taille = (6, 6) if type_ == "ball" else (20, 60)
    boite = [x * 20 - taille[0] / 2, y * 20 - taille[1], *taille]
    return {
        "id": nom,
        "type": type_,
        "team": equipe,
        "video_bbox_px": boite,
        "position_m": [x, y],
        "confidence": 0.8,
        "state": "detected",
    }


def match_simple():
    """Une passe de 20 m entre deux joueurs, un arbitre et un passant : résultat et config."""
    images = []
    for t in range(400):
        x_ballon = 30 + 20 * np.clip((t - 150) / 25, 0, 1)
        objets = [
            objet("player_1", "player", "home", 3, 34),
            objet("player_2", "player", "home", 30, 30),
            objet("player_3", "player", "home", 50, 30),
            objet("player_4", "player", "away", 100, 34),
            objet("player_5", "player", "away", 70, 50),
            objet("referee_6", "referee", None, 40, 40),
            objet("ball", "ball", None, float(x_ballon), 30),
        ]
        if t < 50:
            objets.append(objet("player_9", "player", "away", 80, 10))
        images.append({"frame_index": t, "timestamp_s": t / FPS, "objects": objets})
    resultat = {
        "metadata": {"fps": FPS, "pitch_dimensions_m": {"length": 105.0, "width": 68.0}},
        "frames": images,
    }
    with open("configs/football.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["actions"]["reseau"]["modele"] = "absent.pt"  # règles seules, même si les poids sont là
    return resultat, cfg


def test_analyse_complete():
    analyse = analyser(*match_simple())
    assert [f["id"] for f in analyse["players"]] == [f"player_{k}" for k in range(1, 6)]
    passes = [e for e in analyse["events"] if e["type"] == "pass"]
    assert [(e["player"], e["receiver"], e["completed"]) for e in passes] == [
        ("player_2", "player_3", True)
    ]
    maison = analyse["teams"]["home"]
    assert maison["possession"] == 1.0
    assert maison["goalkeeper"] == "player_1"
    assert maison["attacks_towards"] == "right"
    assert maison["pass_network"] == [{"from": "player_2", "to": "player_3", "count": 1}]
    assert analyse["possession"][0]["team"] == "home"


def test_analyse_avec_le_reseau_d_actions(monkeypatch):
    """Le réseau voit une passe, puis de nouveau le même joueur : le receveur n'a pas été vu."""
    lues = [(100, 150, 1), (250, 260, 1)], {(100, 150, 1)}, set(), set(), None
    monkeypatch.setattr("analyser.reseau_actions", lambda cfg: "réseau")
    monkeypatch.setattr("analyser.lire_actions", lambda *_: lues)
    analyse = analyser(*match_simple())
    passes = [e for e in analyse["events"] if e["type"] == "pass"]
    assert [(e["player"], e["receiver"]) for e in passes] == [("player_2", None)]
    assert analyse["teams"]["home"]["pass_network"] == []


def test_table_pour_tableur(tmp_path):
    """Virgule décimale, position sur deux colonnes, listes laissées de côté."""
    chemin = tmp_path / "joueurs.csv"
    ligne = {"id": "player_1", "distance_m": 12.5, "average_position_m": [1.0, 2.5], "carte": [[1]]}
    ecrire_csv([ligne, {"id": "player_2", "average_position_m": None}], chemin)
    assert chemin.read_text(encoding="utf-8-sig").splitlines() == [
        "id;distance_m;average_position_m_x;average_position_m_y",
        "player_1;12,5;1,0;2,5",
        "player_2;;;",
    ]
