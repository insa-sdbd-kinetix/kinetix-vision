"""Ballon en l'air : une caméra inventée à 8 m de haut regarde une passe levée."""

import numpy as np

from vision.modules.terrain.camera import position_camera
from vision.modules.trajectoires.vol import (
    hauteur_camera,
    place_camera,
    poser_au_sol,
    viser,
    vols,
)

CAMERA, HAUTEUR, DIMENSIONS, FPS = np.array([50.0, 86.0]), 8.0, (105.0, 68.0), 25.0
REGLAGES = {
    "ecart_max_m": 0.35,
    "cote_max_m": 1.5,
    "hauteur_min_m": 1.0,
    "duree_max_s": 5.0,
    "pieds_m": 2.0,
}
LARGEUR, HAUT = 1600, 500


def table():
    """Panoramique : une colonne par direction, une ligne par pente du regard."""
    angles = np.linspace(-np.pi + 0.15, -0.15, LARGEUR)
    pentes = np.linspace(-0.01, 0.12, HAUT)  # les premières lignes sont au-dessus de l'horizon
    distances = 1 / np.where(np.abs(pentes) < 1e-6, 1e-6, pentes)
    directions = np.stack([np.cos(angles), np.sin(angles)], -1)
    return (CAMERA + distances[:, None, None] * directions[None]).astype(np.float32)


def en_pixels(sol, hauteur=0.0):
    """Pixel d'un point à `hauteur` mètres au-dessus de la position `sol`."""
    ecart = np.asarray(sol, float) - CAMERA
    pente = (1 - hauteur / HAUTEUR) / np.linalg.norm(ecart)
    x = (np.arctan2(ecart[1], ecart[0]) + np.pi - 0.15) / (np.pi - 0.3) * (LARGEUR - 1)
    return np.array([x, (pente + 0.01) / 0.13 * (HAUT - 1)])


def passe(hauteur_max):
    """Ballon du joueur 0 (image 10) au joueur 1 (image 60) : vraies places et projections."""
    depart, arrivee = np.array([30.0, 40.0]), np.array([65.0, 20.0])
    part = np.clip((np.arange(70) - 10) / 50, 0, 1)
    sol = depart + (arrivee - depart) * part[:, None]
    hauteurs = 9.81 / 2 * part * (1 - part) * (50 / FPS) ** 2 if hauteur_max else np.zeros(70)
    pixels = np.array([en_pixels(p, h) for p, h in zip(sol, hauteurs, strict=True)])
    directions, pentes = viser(pixels, table(), CAMERA, DIMENSIONS)
    projete = CAMERA + directions / pentes[:, None]
    joueurs = np.broadcast_to(np.stack([depart, arrivee]), (70, 2, 2))
    return sol, projete, directions, pentes, joueurs


def test_place_et_hauteur_de_la_camera():
    assert np.allclose(place_camera(table(), DIMENSIONS), CAMERA, atol=0.05)
    boites = []
    for joueur in ([20, 10], [50, 30], [80, 60], [60, 5]):
        (x, bas), (_, haut) = en_pixels(joueur), en_pixels(joueur, 1.75)
        boites.append([x - 5, haut, 10, bas - haut])
    trouvee = hauteur_camera(np.array(boites), table(), CAMERA, DIMENSIONS)
    assert abs(trouvee - HAUTEUR) < 0.3


def test_viser_au_dessus_de_l_horizon():
    direction, pente = viser(en_pixels([50, 10], 9.0)[None], table(), CAMERA, DIMENSIONS)
    assert pente[0] < 0 and np.allclose(direction[0], [0, -1], atol=0.01)


def test_passe_levee_ramenee_au_sol():
    sol, projete, directions, pentes, joueurs = passe(True)
    contacts = [(10, 10, 0), (60, 60, 1)]
    assert np.linalg.norm(projete - sol, axis=1).max() > 50  # presque 5 m de haut
    trouves = vols(projete, directions, pentes, contacts, joueurs, CAMERA, HAUTEUR, FPS, REGLAGES)
    assert [(v["debut"], v["fin"]) for v in trouves] == [(10, 60)]
    posees = poser_au_sol(projete, trouves)
    assert np.linalg.norm(posees - sol, axis=1).max() < 0.3


def test_ballon_au_sol_ou_autre_trajet_inchange():
    _, projete, directions, pentes, joueurs = passe(False)
    contacts = [(10, 10, 0), (60, 60, 1)]
    suite = (contacts, joueurs, CAMERA, HAUTEUR, FPS, REGLAGES)
    assert vols(projete, directions, pentes, *suite) == []
    # Même vol, mais le joueur qui touche le ballon n'est pas au bout : rien à redresser
    _, projete, directions, pentes, joueurs = passe(True)
    joueurs = joueurs + np.array([[0.0, 0.0], [-30.0, 5.0]])
    suite = (contacts, joueurs, CAMERA, HAUTEUR, FPS, REGLAGES)
    assert vols(projete, directions, pentes, *suite) == []


def test_position_camera():
    parametres = [0.0, 0.0, 1.2, 0.0, 0.0, 52.0, 80.0, -12.0, 0.0, 0.0, 0.0, 0.0]
    sol, hauteur = position_camera({"parametres": parametres, "taille": [1920, 1080]})
    assert sol.tolist() == [52.0, 80.0] and hauteur == 12.0
