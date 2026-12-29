"""Benchmark des actions sur SkillCorner : lecture, extraits et mesures, sur des données fausses."""

import json

import numpy as np

from eval.actions_skillcorner import (
    FPS,
    combler,
    debuts_extraits,
    extrait,
    jeu_en_cours,
    lire_possessions,
    lire_suivi,
    mesurer,
    total,
)

DIMENSIONS = (105.0, 68.0)


def image_suivi(frame, joueurs=True, groupe="home team"):
    """Une ligne du suivi SkillCorner : 18 joueurs, le ballon au centre, ou rien (ralenti)."""
    return {
        "frame": frame,
        "period": 1,
        "ball_data": {"x": 0.0 if joueurs else None, "y": 0.0 if joueurs else None, "z": 0.1},
        "possession": {"player_id": None, "group": groupe},
        "player_data": [
            {"x": float(j), "y": 1.0, "player_id": j, "is_detected": True} for j in range(18)
        ]
        if joueurs
        else [],
    }


def test_lire_suivi_origine_au_coin_et_trous_combles(tmp_path):
    chemin = tmp_path / "suivi.jsonl"
    lignes = [{"frame": 0, "period": None, "ball_data": {}, "player_data": []}]
    lignes += [image_suivi(1), image_suivi(2, joueurs=False, groupe=None), image_suivi(3)]
    chemin.write_text("\n".join(json.dumps(ligne) for ligne in lignes), encoding="utf-8")
    suivi = lire_suivi(chemin, DIMENSIONS)
    assert list(suivi["images"]) == [1, 2, 3]
    assert list(suivi["trous"]) == [False, True, False]
    assert list(suivi["groupes"]) == [0, -1, 0]
    # Origine au centre chez SkillCorner, au coin chez nous ; le trou est comblé
    assert np.allclose(suivi["ballon"][:, :2], [[52.5, 34.0]] * 3)
    assert np.allclose(suivi["joueurs"][1, 3], [52.5 + 3, 35.0])


def test_combler_seulement_entre_deux_valeurs():
    valeurs = np.array([np.nan, 0.0, np.nan, 4.0, np.nan])
    trous = np.array([True, False, True, False, True])
    assert np.allclose(combler(valeurs, trous), [np.nan, 0.0, 2.0, 4.0, np.nan], equal_nan=True)


def test_lire_possessions_et_jeu_arrete(tmp_path):
    chemin = tmp_path / "evenements.csv"
    colonnes = (
        "event_type,frame_start,frame_end,team_id,start_type,end_type,game_interruption_after"
    )
    chemin.write_text(
        "\n".join(
            [
                colonnes,
                "player_possession,10,20,7,pass_reception,pass,",
                "passing_option,12,14,7,,,",
                "player_possession,40,50,9,recovery,shot,corner_for",
                "player_possession,80,90,7,corner_reception,pass,",
            ]
        ),
        encoding="utf-8",
    )
    possessions = lire_possessions(chemin, domicile=7)
    assert [(p["debut"], p["equipe"], p["fin_type"]) for p in possessions] == [
        (10, 0, "pass"),
        (40, 1, "shot"),
        (80, 0, "pass"),
    ]
    jeu = jeu_en_cours(np.arange(100), possessions)
    assert jeu[30] and not jeu[60] and jeu[85]


def test_extraits_evitent_les_trous():
    images, periodes = np.arange(1000), np.r_[np.ones(500, int), 2 * np.ones(500, int)]
    trous = np.zeros(1000, bool)
    trous[0:150] = True  # début de la 1re période sans terrain
    debuts = debuts_extraits(images, periodes, trous, 3, 100)
    assert len(debuts) == 3
    assert debuts[0] >= 150 and debuts[1] >= debuts[0] + 100 and debuts[2] >= 500


def suivi_fabrique(k=200):
    """Deux joueurs, un par équipe, le ballon qui avance ; possession domicile puis extérieur."""
    temps = np.arange(k)
    ballon = np.column_stack([10 + 0.2 * temps, np.full(k, 34.0), np.zeros(k)])
    joueurs = np.stack([ballon[:, :2], ballon[:, :2] + 5], axis=1)
    groupes = np.where(temps < 100, 0, 1)
    trous = np.zeros(k, bool)
    trous[150:160] = True
    return {
        "images": temps + 1000,
        "periodes": np.ones(k, int),
        "ballon": ballon,
        "ids": [11, 22],
        "joueurs": joueurs,
        "groupes": groupes,
        "trous": trous,
    }


def test_extrait_a_25_images_et_verite():
    suivi = suivi_fabrique()
    possessions = [
        {
            "debut": 1010,
            "fin": 1040,
            "equipe": 0,
            "debut_type": "recovery",
            "fin_type": "pass",
            "arret_apres": "",
        },
        {
            "debut": 1100,
            "fin": 1120,
            "equipe": 1,
            "debut_type": "pass_interception",
            "fin_type": "shot",
            "arret_apres": "goal_for",
        },
    ]
    jeu = np.ones(200, bool)
    ballon, joueurs, equipes, ids, verite = extrait(
        suivi, jeu, possessions, {11: 0, 22: 1}, 1000, 400
    )
    assert ballon.shape == (400, 4) and joueurs.shape == (400, 2, 2)
    assert list(equipes) == [0, 1] and ids == [11, 22]
    # 10 images par seconde -> 25 : l'image 1040 du suivi devient la 100e de l'extrait
    assert verite["passe"] == [(100, 0)]
    assert verite["tir"] == [(300, 1)] and verite["but"] == [(300, 1)]
    assert verite["recuperation"] == [(25, 0), (250, 1)]
    assert verite["possession"][0] == 0 and verite["possession"][300] == 1
    assert verite["trous"][380] and not ballon[380, 3]  # trou : jeu arrêté, possession inconnue
    assert verite["possession"][380] == -1


def test_mesurer_et_total():
    n = 500
    trous = np.zeros(n, bool)
    trous[400:450] = True
    verite = {
        "passe": [(100, 0), (200, 1), (420, 0)],  # la dernière tombe dans un trou : ignorée
        "tir": [(300, 1)],
        "but": [],
        "recuperation": [(150, 1)],
        "sortie": [],
        "possession": np.r_[np.zeros(250, int), np.ones(250, int)],
        "trous": trous,
    }
    actions = [
        {"type": "passe", "image": 100 + int(FPS / 2), "equipe": 0},  # juste, à 0,5 s
        {"type": "passe", "image": 205, "equipe": 0},  # juste, mauvaise équipe
        {"type": "passe", "image": 350, "equipe": 1},  # fausse
        {"type": "tir", "image": 310, "equipe": 0},  # donné à l'autre équipe : faux
        {"type": "recuperation", "image": 160, "equipe": 1},
    ]
    possessions = [(0, 240, 0), (260, 499, 1)]
    ligne, comptes = mesurer(actions, possessions, np.array([0, 1]), verite, n)
    assert comptes["passes"] == (2, 3, 2)
    assert ligne["passes_bonne_equipe"] == 0.5
    assert comptes["tirs"] == (0, 1, 1) and comptes["recuperations"] == (1, 1, 1)
    assert ligne["trous"] == 0.1
    assert ligne["possession_juste"] == 1.0
    somme = total([comptes, comptes], [ligne, ligne])
    assert somme["passes"] == "4 / 6 / 4" and somme["passes_f1"] == ligne["passes_f1"]
