"""Calibration d'une caméra : points cliqués et lignes blanches, sur un terrain dessiné."""

import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from vision.modules.terrain import lignes
from vision.modules.terrain.camera import (
    PROJECTIONS,
    ajuster_camera,
    image_vers_terrain,
    table_camera,
    taille_personnes,
    terrain_vers_image,
    zone_ballon,
)
from vision.modules.terrain.lignes import calibrer, detecter_lignes, masque_gazon, modele_lignes

TAILLE = (1200, 316)


def camera_test(projection="sphere"):
    """Caméra à 8 m de haut, 15 m derrière la touche, au niveau de la ligne médiane."""
    return {
        "projection": projection,
        "taille": list(TAILLE),
        "parametres": [np.log(0.37), -0.03, -1.35, 0, 0, 51.2, 83, -7.7, 0, 0, 0, -0.06],
    }


def terrain_dessine(camera):
    """Image d'un gazon un peu bruité avec les lignes blanches vues par la caméra."""
    alea = np.random.default_rng(0)
    image = np.empty((TAILLE[1], TAILLE[0], 3), np.float32)
    image[:] = (50, 120, 70)
    image += alea.normal(0, 3, image.shape)
    points, _ = modele_lignes(pas=0.05)
    trace = np.zeros(image.shape[:2], np.uint8)
    for x, y in terrain_vers_image(points, camera):
        cv2.circle(trace, (int(round(x)), int(round(y))), 1, 255, -1)
    image[trace > 0] = 230
    return image.clip(0, 255).astype(np.uint8)


@pytest.mark.parametrize("projection", PROJECTIONS)
def test_aller_retour(projection):
    camera = camera_test(projection)
    points = np.array([[30.0, 10.0], [52.5, 34.0], [70.0, 60.0]])
    np.testing.assert_allclose(
        image_vers_terrain(terrain_vers_image(points, camera), camera), points, atol=1e-3
    )


def test_camera_d_avant_sans_courbure():
    """Une caméra gardée en cache avant l'ajout de la courbure se relit telle quelle."""
    droite = camera_test()
    droite["parametres"][11] = 0.0
    ancienne = {**droite, "parametres": droite["parametres"][:11]}
    points = [[5.0, 2.0], [100.0, 60.0]]
    np.testing.assert_allclose(
        terrain_vers_image(points, ancienne), terrain_vers_image(points, droite)
    )


def test_touche_calee_sur_la_vraie_ligne():
    """Lettres blanches derrière une touche pâle : la caméra posée dessus revient sur la ligne."""
    taille = (4096, 1080)
    camera = {**camera_test(), "taille": list(taille)}
    image = np.full((taille[1], taille[0], 3), (50, 120, 70), np.uint8)
    points, _ = modele_lignes(pas=0.05)
    lettres = np.array([[x, -2.5] for x in np.arange(30, 75, 0.05) if x % 3 < 2])
    for trait, clarte in ((points, 170), (lettres, 250)):
        for x, y in terrain_vers_image(trait, camera):
            cv2.circle(image, (int(round(x)), int(round(y))), 1, (clarte,) * 3, -1)
    decalee = np.array(camera["parametres"])
    decalee[1] -= 4 / taille[1]  # la touche lointaine tombe sur les lettres
    trouvee = lignes.caler_sur_image(image, {**camera, "parametres": decalee})
    grille = np.array([[x, y] for x in range(10, 100, 10) for y in (0, 20, 34, 60)], float)
    ecarts = image_vers_terrain(terrain_vers_image(grille, camera), trouvee) - grille
    assert np.abs(ecarts).max() < 0.4
    # Rien à suivre : la caméra reste telle quelle
    vide = np.full_like(image, 90)
    assert lignes.caler_sur_image(vide, camera) is camera


def test_camera_tournee_par_le_vent():
    """Un terrain vu de travers, à des dizaines de pixels de la calibration, est retrouvé."""
    camera = camera_test()
    parametres = np.array(camera["parametres"], dtype=float)
    vent = Rotation.from_rotvec(np.radians([2.0, -1.5, 2.0]))
    parametres[2:5] = (vent * Rotation.from_rotvec(parametres[2:5])).as_rotvec()
    penchee = {**camera, "parametres": list(parametres)}
    trouvee = lignes.tourner_sur_image(terrain_dessine(penchee), camera)
    grille = np.array([[x, y] for x in range(10, 100, 10) for y in (0, 20, 34, 60)], float)
    vrais = terrain_vers_image(grille, penchee)
    avant = np.linalg.norm(terrain_vers_image(grille, camera) - vrais, axis=1)
    apres = np.linalg.norm(terrain_vers_image(grille, trouvee) - vrais, axis=1)
    assert np.median(avant) > 15
    assert np.median(apres) < 2


def test_camera_non_tournee_sans_lignes_lisibles():
    """De nuit, les traits trouvés sont des reflets : mieux vaut garder la calibration fournie."""
    camera = camera_test()
    nuit = np.full_like(terrain_dessine(camera), 40)
    assert lignes.tourner_sur_image(nuit, camera) is None  # pas même de pelouse
    nuit[:] = (30, 60, 30)
    alea = np.random.default_rng(0)
    for debut in alea.integers(0, (nuit.shape[1], nuit.shape[0]), (60, 2)):
        fin = debut + alea.integers(-60, 60, 2)
        cv2.line(nuit, tuple(map(int, debut)), tuple(map(int, fin)), (200, 200, 200), 2)
    assert lignes.tourner_sur_image(nuit, camera) is None


def test_panoramique_de_deux_cameras():
    """Lignes qui sautent de 9 px au milieu : une caméra par moitié ; sinon une seule suffit."""
    camera = {**camera_test(), "taille": [3 * TAILLE[0], 3 * TAILLE[1]]}  # taille des vraies vidéos
    image = cv2.resize(terrain_dessine(camera_test()), None, fx=3, fy=3)
    camera = lignes.caler_sur_image(image, camera)
    assert "raccord" not in lignes.raccorder(image, camera, parts=(0.5,))

    milieu = image.shape[1] // 2
    image[:, milieu:] = np.roll(image[:, milieu:], 9, axis=0)
    trouvee = lignes.raccorder(image, camera, parts=(0.5,))
    assert trouvee["raccord"]["colonne"] == milieu
    points = np.array([[x, y] for x in (10.0, 30.0, 75.0, 95.0) for y in (5.0, 34.0, 60.0)])
    a_droite = points[:, 0] > 52.5
    vus = terrain_vers_image(points, camera) + np.where(a_droite[:, None], [0, 9], 0)
    ecarts = np.linalg.norm(terrain_vers_image(points, trouvee) - vus, axis=1)
    assert ecarts[~a_droite].mean() < 3, ecarts
    assert ecarts[a_droite].mean() < 6, ecarts  # 9 px avec une seule caméra


def test_aller_retour_de_part_et_d_autre_du_raccord():
    camera = camera_test()
    droite = np.array(camera["parametres"], dtype=float)
    droite[3] += 0.01
    camera["raccord"] = {"colonne": TAILLE[0] // 2, "parametres": list(droite)}
    points = np.array([[20.0, 10.0], [30.0, 50.0], [75.0, 10.0], [85.0, 50.0]])
    pixels = terrain_vers_image(points, camera)
    np.testing.assert_allclose(image_vers_terrain(pixels, camera), points, atol=0.01)
    seule = {cle: camera[cle] for cle in camera if cle != "raccord"}
    ecarts = np.abs(terrain_vers_image(points, seule) - pixels).max(axis=1)
    assert (ecarts > 0.5).tolist() == [False, False, True, True]


def test_points_cliques():
    """11 points repérés à 1 px près suffisent à retrouver la caméra à moins de 50 cm."""
    points = np.array(
        [
            [0, 0], [105, 0], [0, 68], [105, 68], [52.5, 0], [52.5, 68],
            [52.5, 24.85], [52.5, 43.15], [16.5, 13.84], [16.5, 54.16], [88.5, 54.16],
        ]
    )  # fmt: skip
    pixels = terrain_vers_image(points, camera_test())
    pixels += np.random.default_rng(1).normal(0, 1, pixels.shape)
    camera = ajuster_camera(pixels, points, TAILLE, projections=("sphere", "perspective"))
    assert camera["projection"] == "sphere"
    grille = np.array([[x, y] for x in range(5, 105, 10) for y in range(4, 68, 10)], float)
    ecarts = image_vers_terrain(terrain_vers_image(grille, camera_test()), camera) - grille
    assert np.median(np.linalg.norm(ecarts, axis=1)) < 0.5
    with pytest.raises(ValueError):
        ajuster_camera(pixels[:4], points[:4], TAILLE)


def test_table_camera():
    camera = camera_test()
    table = table_camera(camera)
    x, y = np.round(terrain_vers_image([[52.5, 34.0]], camera)[0]).astype(int)
    assert table.shape == (TAILLE[1], TAILLE[0], 2)
    np.testing.assert_allclose(table[y, x], [52.5, 34.0], atol=0.5)
    assert (np.abs(table[0]) > 200).any(axis=1).all()  # ciel : loin du terrain


def test_lignes_blanches():
    """Les lignes dessinées sont vues, le gazon nu ne l'est pas."""
    camera = camera_test()
    image = terrain_dessine(camera)
    assert masque_gazon(image).mean() > 0.9
    force, _ = detecter_lignes(image)
    points, _ = modele_lignes(pas=0.5)
    pixels = np.round(terrain_vers_image(points, camera)).astype(int)
    vues = cv2.dilate(force, np.ones((5, 5)))[pixels[:, 1], pixels[:, 0]]
    assert (vues > 0.3).mean() > 0.7
    assert (force > 0.3).mean() < 0.03


def test_calibration_automatique(monkeypatch):
    """Sans aucun clic : la caméra est retrouvée à moins de 2 m."""
    monkeypatch.setattr(lignes, "N_DEPARTS", 3)  # recherche courte pour le test
    monkeypatch.setattr(lignes, "LARGEUR_FINE", 1200)
    camera = camera_test()
    trouvee = calibrer(
        terrain_dessine(camera), projections=("sphere",), n=6000, graines=(0,), sensibilites=1
    )
    grille = np.array([[x, y] for x in range(5, 105, 10) for y in range(4, 68, 10)], float)
    ecarts = image_vers_terrain(terrain_vers_image(grille, camera), trouvee) - grille
    assert trouvee["accord"] > 0.35
    assert np.median(np.linalg.norm(ecarts, axis=1)) < 2


def joueurs_debout(camera, taille_m):
    """Boîtes des joueurs de cette taille, vus par cette caméra."""
    au_sol = np.array([[20.0, 20.0], [40.0, 30.0], [52.5, 34.0], [80.0, 50.0]])
    bas = terrain_vers_image(au_sol, camera)
    hauteurs = bas[:, 1] - terrain_vers_image(au_sol, camera, taille_m)[:, 1]
    return np.column_stack([bas[:, 0] - 5, bas[:, 1] - hauteurs, np.full(4, 10.0), hauteurs])


def test_taille_des_personnes():
    """Des joueurs de 1,80 m dessinés dans l'image font 1,80 m ; hors du terrain, ignorés."""
    camera = camera_test()
    boites = np.vstack([joueurs_debout(camera, 1.8), [[0.0, 0.0, 10.0, 500.0]]])
    assert taille_personnes(boites, camera) == pytest.approx(1.8, abs=0.02)


@pytest.mark.parametrize(("taille", "acceptee"), [(1.0, False), (1.8, True), (2.7, False)])
def test_camera_ecartee_si_les_joueurs_n_ont_pas_une_taille_humaine(monkeypatch, taille, acceptee):
    """Suivre les lignes ne suffit pas : une caméra fausse peut y arriver par hasard."""
    camera = camera_test()
    trouvees = [("sphere", np.array(camera["parametres"][:11]))]  # la recherche : sans courbure
    monkeypatch.setattr(lignes, "_chercher_cameras", lambda *a: trouvees)
    options = {"projections": ("sphere",), "graines": (0,), "sensibilites": 1}
    trouvee = calibrer(terrain_dessine(camera), joueurs_debout(camera, taille), **options)
    assert (trouvee is not None) == acceptee


def test_zone_ballon():
    """Un ballon haut est dans la zone, un ballon posé devant la touche proche n'y est pas."""
    camera = camera_test()
    zone = zone_ballon(camera, hauteur_max=10.0)

    def dedans(x, y, hauteur):
        colonne, ligne = np.round(terrain_vers_image([[x, y]], camera, hauteur)[0]).astype(int)
        return bool(zone[max(ligne, 0), colonne])

    assert dedans(52.5, 34, 0) and dedans(52.5, 5, 6)
    assert not dedans(52.5, 71, 0)  # au bord, côté caméra
    assert not zone_ballon(camera, hauteur_max=0.0)[0].any()


@pytest.mark.parametrize("zoom", [1.0, 1.45])
def test_vue_redressee_d_une_video_a_plat(zoom):
    """Même terrain vu par la vidéo et par sa vue ; boîtes ramenées dans la vidéo."""
    from vision.modules.terrain.camera import boites_origine, redresser_camera, redresser_image

    # 150 degrés d'ouverture dans une image à plat de 6500 px
    parametres = [-2.0, -0.05, -1.5, 0.0, 0.0, 52.5, 85.0, -9.0, 0.0, -0.002, 0.02]
    camera = {"projection": "perspective", "taille": [6500, 1000], "parametres": parametres}
    vue, carte = redresser_camera(camera, agrandissement=zoom)
    assert vue["projection"] == "cylindre"
    assert carte.shape[0] == 1000 * zoom
    assert carte.shape[1] < 2600 * zoom

    points = np.array([[52.5, 34.0], [10.0, 50.0], [95.0, 60.0], [30.0, 5.0]])
    dans_vue = terrain_vers_image(points, vue)
    boites = np.column_stack([dans_vue - 3, np.full((4, 2), 6.0), np.full(4, 0.9)])
    ramenees = boites_origine(boites, carte)
    centres = ramenees[:, :2] + ramenees[:, 2:4] / 2
    np.testing.assert_allclose(centres, terrain_vers_image(points, camera), atol=1.5)
    assert ramenees[0, 2] / ramenees[0, 3] < 1.2  # au centre : inchangé
    assert ramenees[1, 2] / ramenees[1, 3] > 1.5  # au bord : étiré dans la vidéo
    assert redresser_image(np.zeros((1000, 6500, 3), np.uint8), carte).shape[:2] == carte.shape[:2]


def test_pas_de_vue_pour_un_panoramique_ou_un_angle_normal():
    from vision.modules.terrain.camera import boites_origine, redresser_camera

    parametres = [0.0, 0.0, -1.5, 0.0, 0.0, 52.5, 85.0, -9.0, 0.0, 0.0, 0.0]
    normale = {"projection": "perspective", "taille": [1920, 1080], "parametres": parametres}
    panoramique = {**normale, "projection": "sphere", "parametres": [-2.0, *parametres[1:]]}
    for camera in (normale, panoramique):
        assert redresser_camera(camera) == (camera, None)
    assert boites_origine([[1, 2, 3, 4]], None).tolist() == [[1, 2, 3, 4]]
