"""Tuiles du jeu de joueurs (entrainement/jeu_joueurs.py), sur des boîtes synthétiques."""

import numpy as np

from entrainement.jeu_joueurs import autres_personnes, boites_tuile, lignes_yolo, lire_mot


def test_boites_coupees_au_bord_de_la_tuile():
    boites = np.array([[100.0, 100.0, 20.0, 40.0], [1010.0, 50.0, 20.0, 40.0], [1020.0, 0, 10, 40]])
    dedans = boites_tuile(boites, 0, 0, 1024)
    # La 1re entière, la 2e coupée à 14 px sur 20 (70 %), la 3e à 4 px sur 10 (40 %, gardée)
    assert dedans.shape == (3, 4)
    assert np.allclose(dedans[1], [1010, 50, 14, 40])
    # Depuis la tuile voisine : il reste 30 % de la 2e (oubliée) et 60 % de la 3e (gardée)
    assert len(boites_tuile(boites, 1024, 0, 1024)) == 1


def test_lignes_yolo_normalisees():
    (ligne,) = lignes_yolo(np.array([[0.0, 0.0, 512.0, 256.0]]), 1024)
    assert ligne == "0 0.250000 0.125000 0.500000 0.250000"


def test_lire_mot(tmp_path):
    chemin = tmp_path / "m.txt"
    chemin.write_text(
        "0,1,10,20,5,8,-1,-1,-1,-1\n0,2,1,2,3,4,-1,-1,-1,-1\n3,1,11,21,5,8,-1,-1,-1,-1\n"
    )
    boites = lire_mot(chemin)
    assert sorted(boites) == [0, 3]
    assert boites[0].shape == (2, 4)
    assert np.allclose(boites[3][0], [11, 21, 5, 8])


def test_autres_personnes_hors_des_joueurs_annotes():
    joueurs = np.array([[0, 0, 10, 20], [100, 0, 10, 20]])
    personnes = np.array(
        [
            [1, 1, 10, 20],  # un joueur annoté
            [50, 0, 10, 20],  # personne d'autre : arbitre
            [100, 5, 10, 20],  # sur un joueur, IoU 0,6 : joueur
            [104, 0, 12, 20],  # à moitié sur un joueur : incertain, oublié
        ]
    )
    np.testing.assert_array_equal(autres_personnes(personnes, joueurs), [[50, 0, 10, 20]])
    assert autres_personnes(personnes, np.zeros((0, 4))).shape == (4, 4)
