"""Coups de pied arrêtés sur des trajectoires inventées."""

import numpy as np

from vision.modules.actions.arrets import avec_arrets, coups_arretes

FPS = 25.0
TERRAIN = (105.0, 68.0)
SENS = {0: 1, 1: -1}
REGLAGES = {
    "pose_m": 0.7,
    "corner_m": 3.0,
    "corner_pose_s": 2.0,
    "franc_pose_s": 3.0,
    "pause_s": 5.0,
    "franc_ms": 4.0,
    "replace_s": 10.0,
}


def scene(place, images=300, depart=200, vitesse=15.0):
    """Ballon posé à `place` puis lancé vers le centre, deux joueurs à 1,5 et 2 m."""
    ballon = np.full((images, 2), place, dtype=float)
    vers = np.array([52.5, 34.0]) - place
    vers = vers / np.linalg.norm(vers)
    apres = np.arange(1, images - depart)
    ballon[depart + 1 :] += apres[:, None] / FPS * vitesse * vers
    positions = np.full((images, 2, 2), place, dtype=float)
    positions[:, 0] += 1.5 * vers
    positions[:, 1] += 2.0 * vers
    return ballon, positions


def chercher(ballon, positions, equipes, liste=()):
    """`coups_arretes` avec les réglages du test."""
    return coups_arretes(liste, ballon, positions, np.array(equipes), SENS, TERRAIN, FPS, REGLAGES)


def test_corner_tire_par_l_attaquant():
    """L'adversaire est plus proche, et le tireur n'est vu que juste après sa frappe."""
    ballon, positions = scene(np.array([104.6, 67.6]))
    positions[:205, 1] = np.nan
    ((_, frappe, joueur, genre),) = chercher(ballon, positions, [1, 0])
    assert (frappe, joueur, genre) == (205, 1, "corner")


def test_ballon_replace_avant_la_frappe():
    """Le tireur reprend le ballon et le repose au coin : un seul corner."""
    ballon, positions = scene(np.array([104.6, 67.6]))
    ballon[90:110] = np.nan
    ((_, frappe, _, genre),) = chercher(ballon, positions, [1, 0])
    assert genre == "corner"
    assert abs(frappe - 200) <= 2


def test_coup_franc_au_plus_proche():
    """Au milieu du terrain, le plus proche tire ; sans vraie frappe, rien."""
    place = np.array([70.0, 20.0])
    ((pose, frappe, joueur, genre),) = chercher(*scene(place), [1, 0])
    assert (pose, joueur, genre) == (0, 0, "coup_franc")
    assert abs(frappe - 200) <= 2
    assert chercher(*scene(place, vitesse=2.0), [1, 0]) == []
    assert chercher(*scene(place, depart=60), [1, 0]) == []


def test_passe_d_un_joueur_qui_avait_arrete_le_ballon():
    """Quelqu'un avait le ballon 3 s plus tôt : le jeu n'était pas arrêté."""
    place = np.array([70.0, 20.0])
    assert chercher(*scene(place), [1, 0], [(100, 125, 1)]) == []
    assert chercher(*scene(place), [1, 0], [(150, 205, 0)]) == []
    assert len(chercher(*scene(place), [1, 0], [(10, 40, 1), (195, 205, 0)])) == 1


def test_ailleurs_le_jeu_reprend_autrement():
    """Six mètres, engagement, ballon hors du terrain, extrait qui finit avant la frappe."""
    for place in ([5.0, 30.0], [52.5, 34.0], [40.0, -2.0]):
        ballon, positions = scene(np.array(place) + 1e-3)
        assert chercher(ballon, positions, [1, 0]) == []
    assert chercher(*scene(np.array([104.6, 67.6]), depart=299), [1, 0]) == []


def test_la_frappe_remplace_les_possessions_du_ballon_pose():
    """Un voisin « avait » le ballon pendant l'attente, le tireur le touche encore juste après."""
    liste = [(10, 20, 2), (60, 90, 0), (156, 160, 1), (200, 210, 2)]
    arretes = [(50, 155, 1, "corner")]
    assert avec_arrets(liste, arretes, FPS) == [(10, 20, 2), (155, 155, 1), (200, 210, 2)]
