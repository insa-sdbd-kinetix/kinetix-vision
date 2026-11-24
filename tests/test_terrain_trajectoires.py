import numpy as np

from vision.modules.terrain.terrain import (
    appliquer_homographie,
    homographie_4_points,
    plaque_mince,
    table_projection,
)
from vision.modules.trajectoires.trajectoires import dans_terrain, pieds, projeter


def test_homographie_4_points_retrouve_les_coins():
    px = [[10, 10], [90, 10], [0, 50], [100, 50]]
    m = [[0, 0], [105, 0], [0, 68], [105, 68]]
    H = homographie_4_points(px, m)
    np.testing.assert_allclose(appliquer_homographie(px, H), m, atol=1e-4)


def test_table_sans_distorsion_egale_l_homographie():
    h, w = 20, 30
    carte = np.stack(np.meshgrid(np.arange(w), np.arange(h)), -1).astype(np.int16)  # identité
    H = np.diag([2.0, 3.0, 1.0])  # pixel -> mètres : x * 2, y * 3
    table = table_projection(carte, H)
    np.testing.assert_allclose(table[5, 7], [14, 15], atol=1e-4)
    np.testing.assert_allclose(projeter([[7.5, 5.5]], table)[0], [15, 16.5], atol=1e-4)


def test_projeter_hors_image_rend_nan():
    table = np.zeros((10, 10, 2), np.float32)
    assert np.isnan(projeter([[-1, 3]], table)).all()


def test_pieds_et_filtre():
    np.testing.assert_allclose(pieds([[10, 20, 4, 30]]), [[12, 50]])
    garde = dans_terrain([[-1, 10], [-3, 10], [50, 71], [np.nan, np.nan]], 105, 68, 2.0)
    assert garde.tolist() == [True, False, False, False]


def test_plaque_mince_interpole_un_plan():
    px = np.array([[x, y] for x in range(0, 50, 10) for y in range(0, 50, 10)], float)
    f = plaque_mince(px, px * 0.5)
    np.testing.assert_allclose(f([[25, 15]]), [[12.5, 7.5]], atol=1e-6)


def test_lissage_reduit_le_bruit_et_respecte_les_trous():
    from vision.modules.trajectoires.trajectoires import lisser_piste

    rng = np.random.default_rng(0)
    # Joueur qui court en ligne droite à 5 m/s, avec 0,3 m de bruit, puis un trou de 5 images
    images = np.concatenate([np.arange(0, 50), np.arange(55, 60)])
    vraies = np.column_stack([images * 5 / 25, np.zeros(len(images))])
    bruitees = vraies + rng.normal(0, 0.3, vraies.shape)
    lissees = lisser_piste(images, bruitees, fps=25, duree_s=0.5)

    erreur_avant = np.abs(bruitees[:50] - vraies[:50]).mean()
    erreur_apres = np.abs(lissees[:50] - vraies[:50]).mean()
    assert erreur_apres < erreur_avant / 2
    # Le morceau après le trou (5 images < fenêtre de 13) n'est pas modifié
    np.testing.assert_allclose(lissees[50:], bruitees[50:])
    # duree_s = 0 : pas de lissage
    np.testing.assert_allclose(lisser_piste(images, bruitees, fps=25, duree_s=0), bruitees)
