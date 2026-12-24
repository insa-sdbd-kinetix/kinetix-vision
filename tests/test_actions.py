"""Actions de jeu sur des trajectoires inventées : 4 joueurs fixes, un ballon qui circule."""

import numpy as np
import pytest
import yaml

from vision.modules.actions.actions import (
    PERSONNE,
    actions,
    ballon_sur,
    cassures,
    distances_ballon,
    equipe_en_possession,
    possessions,
    sans_impossibles,
    sens_attaque,
    sorties,
    suites,
    taille_pres_du_ballon,
    valeur_passe,
)

FPS = 25.0
PX_PAR_M = 20.0
TERRAIN = (105.0, 68.0)
# Équipe 0 (gardien puis joueur) attaque vers la droite, équipe 1 vers la gauche
JOUEURS = np.array([[5.0, 34.0], [40.0, 30.0], [60.0, 40.0], [100.0, 34.0]])
EQUIPES = np.array([0, 0, 1, 1])


@pytest.fixture
def reglages():
    """Réglages du football."""
    with open("configs/football.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)["actions"]


def scene(etapes):
    """Trajectoire du ballon : étapes (x, y, images pour y aller), en mètres."""
    points = [np.array(etapes[0][:2], dtype=float)]
    for x, y, duree in etapes[1:]:
        depart = points[-1]
        for k in range(1, duree + 1):
            points.append(depart + (np.array([x, y]) - depart) * k / duree)
    ballon_m = np.array(points)
    n = len(ballon_m)
    positions = np.repeat(JOUEURS[None], n, axis=0)
    boites = np.empty((n, len(JOUEURS), 4))
    boites[..., 0] = positions[..., 0] * PX_PAR_M - 10
    boites[..., 1] = positions[..., 1] * PX_PAR_M - 60
    boites[..., 2:] = 20, 60
    return ballon_m, ballon_m * PX_PAR_M, positions, boites


def analyser_scene(etapes, reglages):
    """Possessions et actions d'une scène, ballon toujours bien vu."""
    ballon_m, ballon_px, positions, boites = scene(etapes)
    vu = np.ones(len(ballon_m), dtype=bool)
    cassure = cassures(ballon_px, taille_pres_du_ballon(boites, ballon_px))
    distances = distances_ballon(boites, ballon_px)
    liste = possessions(distances, cassure, vu, EQUIPES, positions, FPS, reglages)
    sens = sens_attaque(positions, EQUIPES, TERRAIN[0])
    return liste, actions(liste, EQUIPES, positions, ballon_m, vu, sens, TERRAIN, FPS, reglages)


def test_distance_en_tailles_de_joueur():
    """Nulle dans la boîte, 1 à une hauteur de joueur du bord, NaN sans ballon."""
    boites = np.tile(np.array([[[0.0, 0.0, 20.0, 60.0]]]), (3, 1, 1))
    ballon = np.array([[10.0, 50.0], [80.0, 50.0], [np.nan, np.nan]])
    distances = distances_ballon(boites, ballon)
    assert distances[0, 0] == 0
    assert distances[1, 0] == pytest.approx(1.0)
    assert np.isnan(distances[2, 0])


def test_cassure_au_moment_de_la_frappe():
    """Ballon arrêté puis lancé : le changement de vitesse est le plus fort à la frappe."""
    ballon = np.zeros((40, 2))
    ballon[20:, 0] = np.arange(20) * 12.0
    force = cassures(ballon, np.full(40, 60.0))
    assert abs(int(force.argmax()) - 20) <= 1
    assert force.max() == pytest.approx(12 / 60, rel=0.1)
    assert force[5] == pytest.approx(0, abs=1e-9)


def test_ballon_peu_sur_ignore():
    """Seuil relatif : une vidéo où le détecteur est moins sûr garde ses bonnes images."""
    confiances = np.r_[np.full(50, 0.4), np.full(50, 0.05), np.zeros(20)]
    vu = ballon_sur(confiances)
    assert vu[:45].all()
    assert not vu[55:].any()


def test_passe_reussie_puis_perdue(reglages):
    """Du gardien à son joueur, puis de ce joueur à un adversaire."""
    etapes = [(5, 34), (5, 34, 25), (40, 30, 40), (40, 30, 25), (60, 40, 25), (60, 40, 25)]
    liste, trouvees = analyser_scene(etapes, reglages)
    assert [joueur for _, _, joueur in liste] == [0, 1, 2]
    passes = [a for a in trouvees if a["type"] == "passe"]
    assert [(a["joueur"], a["receveur"], a["reussie"]) for a in passes] == [
        (0, 1, True),
        (1, 2, False),
    ]
    assert passes[0]["longueur_m"] == pytest.approx(35.2, abs=0.5)
    assert abs(passes[0]["image"] - 25) <= 4
    au_ballon = equipe_en_possession(liste, EQUIPES, 141, FPS)
    assert au_ballon[45] == 0  # pendant la passe, le ballon reste à l'équipe
    assert au_ballon[-1] == 1


def test_ballon_qui_passe_a_cote(reglages):
    """Un ballon qui file devant un adversaire sans changer de vitesse n'est pas à lui."""
    # Du joueur 1 au joueur 3 en ligne droite, le joueur 2 est loin ; puis tout près du trajet
    etapes = [(40, 30), (40, 30, 25), (80, 50, 40)]
    liste, _ = analyser_scene(etapes, reglages)
    assert [joueur for _, _, joueur in liste] == [1]


def test_tir_vers_le_but(reglages):
    """Frappe rapide dans l'axe du but adverse ; la même vers l'aile n'est pas un tir."""
    # Joueur 2 (équipe 1, attaque vers x = 0) déplacé au point de penalty
    joueurs = JOUEURS.copy()
    JOUEURS[2] = 16.0, 34.0
    try:
        _, tir = analyser_scene([(16, 34), (16, 34, 25), (-2, 35, 20)], reglages)
        _, aile = analyser_scene([(16, 34), (16, 34, 25), (4, 5, 25)], reglages)
    finally:
        JOUEURS[:] = joueurs
    assert [a["type"] for a in tir if a["type"] in ("tir", "passe")] == ["tir"]
    assert not [a for a in aile if a["type"] == "tir"]


def test_sortie_comptee_une_fois():
    """Le ballon qui roule derrière la ligne ne sort qu'une fois."""
    ballon = np.full((200, 2), 30.0)
    ballon[50:60, 1] = 69.0
    ballon[70:90, 1] = 70.0
    ballon[180:190, 0] = -2.0
    assert sorties(ballon, np.ones(200, bool), TERRAIN, FPS) == [50, 180]


def test_sens_attaque():
    """L'équipe dont le gardien est à gauche attaque vers la droite."""
    positions = np.repeat(JOUEURS[None], 5, axis=0)
    assert sens_attaque(positions, EQUIPES, 105.0) == {0: 1, 1: -1}
    assert sens_attaque(positions, 1 - EQUIPES, 105.0) == {1: 1, 0: -1}


def test_suites_reunit_les_trous_courts():
    """Un trou de 2 images au milieu d'une possession est accepté si on le demande."""
    porteurs = np.array([PERSONNE, 3, 3, PERSONNE, PERSONNE, 3, 1])
    assert suites(porteurs) == [(1, 2, 3), (5, 5, 3), (6, 6, 1)]
    assert suites(porteurs, trou=3) == [(1, 5, 3), (6, 6, 1)]


def test_possession_impossible_retiree():
    """Le ballon ne fait pas 40 m en 3 images : la possession la plus courte est fausse."""
    positions = np.repeat(JOUEURS[None], 100, axis=0)
    liste = [(0, 30, 1), (33, 37, 3), (60, 90, 2)]
    assert sans_impossibles(liste, positions, FPS, 35.0) == [(0, 30, 1), (60, 90, 2)]
    lente = [(0, 30, 1), (90, 95, 3)]
    assert sans_impossibles(lente, positions, FPS, 35.0) == lente


def test_valeur_d_une_passe():
    """Deux adversaires éliminés sur trois, passeur pressé à 2 m ; en arrière, personne."""
    adversaires = np.array([[42.0, 30.0], [55.0, 40.0], [90.0, 34.0], [np.nan, np.nan]])
    depart, arrivee = np.array([40.0, 30.0]), np.array([70.0, 34.0])
    valeur = valeur_passe(depart, arrivee, adversaires, 1, TERRAIN)
    assert valeur == {"elimines": 2, "progressive": True, "pression_m": 2.0}
    retour = valeur_passe(depart, arrivee, adversaires, -1, TERRAIN)
    assert (retour["elimines"], retour["progressive"]) == (0, False)
