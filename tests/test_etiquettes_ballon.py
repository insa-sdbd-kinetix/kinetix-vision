import numpy as np

from entrainement.etiquettes_ballon import (
    arbre_inverse,
    boite_ballon,
    images_a_etiqueter,
    ligne_yolo,
    metres_vers_pixels,
    placer_tuile,
    taille_ballon_px,
)
from entrainement.etiquettes_guidees import (
    coins_autour,
    exemples_verificateur,
    garder_proches,
    garder_sures,
    positions_annotees,
    separer_autres,
    vers_pixel,
)
from entrainement.mesurer_ballon import resumer


def table_synthetique(h=50, w=100, pixels_par_metre=2.0):
    # Table sans distorsion : x_m = x_px / 2, y_m = y_px / 2
    yy, xx = np.mgrid[0:h, 0:w]
    return (np.stack([xx, yy], axis=-1) / pixels_par_metre).astype(np.float32)


def test_metres_vers_pixels_inverse_la_table():
    table = table_synthetique()
    pixels, ecarts = metres_vers_pixels([[10.0, 5.0], [500.0, 5.0]], table, arbre_inverse(table))
    np.testing.assert_allclose(pixels[0], [20, 10])
    assert ecarts[0] < 0.01
    assert ecarts[1] > 1  # hors de l'image : écart grand, l'image sera écartée


def test_boite_posee_au_sol_et_tuile_qui_la_contient():
    table = table_synthetique(pixels_par_metre=50.0)
    diametre = taille_ballon_px([50, 25], table)
    assert 10 < diametre < 12  # 0,22 m à 50 px/m
    boite = boite_ballon([50, 40], 10)
    np.testing.assert_allclose(boite, [45, 30, 10, 10])
    rng = np.random.default_rng(0)
    for _ in range(20):
        x0, y0 = placer_tuile(boite, 32, 100, 50, rng)
        assert x0 <= 45 and x0 + 32 >= 55 and y0 <= 30 and y0 + 32 >= 40
        assert 0 <= x0 <= 68 and 0 <= y0 <= 18
    assert ligne_yolo(boite, 40, 20, 32).startswith("0 0.312500 0.468750 0.312500")


def test_v1_v2_exclues_et_validation_en_fin_de_mi_temps():
    evenements = [{"image": i} for i in (10, 20, 30, 40, 50)]
    ballon = {
        "image": np.arange(60),
        "x_m": np.zeros(60),
        "y_m": np.zeros(60),
        "status": np.where(np.arange(60) == 40, -1, 1),
    }
    images = images_a_etiqueter(evenements, ballon, [(15, 25)], 0.34)
    assert sorted(images) == [10, 30, 50]  # 20 dans V1, 40 sans donnée
    assert images[50][0] == "val" and images[10][0] == "train"


def test_resumer_les_ecarts():
    nan = float("nan")
    r = resumer([0.5, 1.5, nan, 3.0], [0.5, 0.8, nan, 1.9], [2, 3, 0, 1])
    assert r["taux_1m"] == 0.25 and r["taux_2m"] == 0.5
    assert r["rappel_1m"] == 0.5 and r["rappel_2m"] == 0.75 and r["candidats_median"] == 1.5


def test_pseudo_etiquette_garde_le_candidat_proche_puis_le_suit():
    from entrainement.pseudo_etiquettes import choisir_pres_de, suivre_voisin

    candidats = np.array([[0, 0, 10, 10, 0.9], [100, 0, 10, 10, 0.3], [105, 2, 10, 10, 0.6]])
    positions = np.array([[0.0, 0.0], [10.0, 0.0], [10.5, 0.0]])
    # Le plus confiant (0,9) est trop loin de la cible : on prend le plus confiant du voisinage
    assert choisir_pres_de(candidats, positions, [10.0, 0.0], 2.5) == 2
    assert choisir_pres_de(candidats, positions, [50.0, 0.0], 2.5) is None
    voisins = np.array([[300, 0, 10, 10, 0.9], [110, 4, 10, 10, 0.2]])
    assert suivre_voisin(voisins, candidats[2], saut_px=25, conf_min=0.15) == 1
    assert suivre_voisin(voisins, candidats[2], saut_px=25, conf_min=0.5) is None


def test_fausses_detections_garde_les_confiantes_loin_du_ballon():
    from entrainement.negatifs_durs import fausses_detections

    ballons = np.array([[0, 0, 8, 8, 0.9], [0, 0, 8, 8, 0.5], [0, 0, 8, 8, 0.1], [0, 0, 8, 8, 0.8]])
    positions = np.array([[50.0, 30.0], [20.0, 30.0], [80.0, 30.0], [11.0, 30.0]])
    # Ballon en (10, 30) : la 4e est le vrai ballon, la 3e est trop peu confiante
    np.testing.assert_array_equal(fausses_detections(ballons, positions, [10, 30], 8, 0.25), [0, 1])


def test_chaines_sures_garde_les_trajectoires_longues_et_confiantes():
    from entrainement.etiquettes_trajectoire import chaines_sures

    def boite(conf):
        return np.array([0, 0, 8, 8, conf], np.float32)

    trajectoire = {n: (boite(0.8), False) for n in range(10, 20)}  # 10 détections sûres
    trajectoire[15] = (boite(0.0), True)  # une interpolée au milieu : même suite
    trajectoire.update({n: (boite(0.9), False) for n in range(30, 33)})  # trop courte
    trajectoire.update({n: (boite(0.2), False) for n in range(40, 50)})  # peu confiante
    sures = chaines_sures(trajectoire, longueur_min=8, conf_moyenne_min=0.5)
    assert sorted(sures) == [10, 11, 12, 13, 14, 16, 17, 18, 19]


def test_garder_sures_garde_le_ballon_faible_sur_le_trajet():
    def ballon(x, conf):
        return np.array([x, 100.0, 10.0, 10.0, conf])

    ballons = {
        0: ballon(0, 0.8),
        5: ballon(52, 0.05),  # sur le trajet de 0 à 100 : gardé
        6: ballon(200, 0.1),  # loin du trajet
        10: ballon(100, 0.6),
        20: ballon(100, 0.1),  # trou trop long autour
        40: ballon(100, 0.7),
        41: ballon(100, 0.1),  # rien de sûr après
    }
    assert sorted(garder_sures(ballons)) == [0, 5, 10, 40]


def test_ballon_de_reserve_etiquete_et_erreur_sur_le_terrain():
    lignes, colonnes = np.mgrid[0:700, 0:1200].astype(float)
    table = np.stack([colonnes / 10, lignes / 10], axis=2)  # terrain de 100 x 60 m : 1000 x 600 px
    ballon = np.array([100.0, 100.0, 10.0, 10.0, 0.6])
    proche, faible = [104.0, 100.0, 10.0, 10.0, 0.9], [900.0, 100.0, 10.0, 10.0, 0.05]
    penalty, ligne = [600.0, 100.0, 10.0, 10.0, 0.4], [700.0, 100.0, 10.0, 10.0, 0.2]
    reserve, flou = [300.0, 650.0, 10.0, 10.0, 0.8], [400.0, 650.0, 10.0, 10.0, 0.3]

    reserves, douteux, faux = separer_autres(np.array([proche, faible]), ballon, table, (100, 60))
    assert len(reserves) == len(douteux) == 0 and faux is None
    tous = np.array([proche, ligne, faible, penalty, reserve, flou])
    reserves, douteux, faux = separer_autres(tous, ballon, table, (100, 60))
    np.testing.assert_allclose(reserves, [reserve[:4]])  # derrière la ligne et net : un ballon
    np.testing.assert_allclose(douteux, [flou[:4]])  # pas assez net pour décider
    np.testing.assert_allclose(faux, penalty)  # le plus confiant sur le terrain, loin du ballon


def test_exemples_du_verificateur_sans_ballon_de_reserve():
    lignes, colonnes = np.mgrid[0:700, 0:1200].astype(float)
    table = np.stack([colonnes / 10, lignes / 10], axis=2)  # terrain de 100 x 60 m : 1000 x 600 px
    ballon = np.array([95.0, 95.0, 10.0, 10.0, 0.6])
    candidats = np.array(
        [
            [98, 95, 10, 10, 0.9],  # le ballon lui-même
            [295, 95, 10, 10, 0.1],  # faux, mais deux autres trompent plus
            [595, 95, 10, 10, 0.7],
            [495, 645, 10, 10, 0.2],  # derrière la ligne, peu net : une lumière
            [395, 645, 10, 10, 0.8],  # derrière la ligne et net : peut-être un ballon de réserve
        ]
    )
    exemples = exemples_verificateur({1: ballon}, [None, candidats], table, (100, 60))
    np.testing.assert_allclose(exemples, [[1, 100, 100, 1], [1, 600, 100, 0], [1, 500, 650, 0]])
    assert exemples_verificateur({}, [], table, (100, 60)).shape == (0, 4)


def test_etiquettes_guidees_cherchent_au_bon_endroit(tmp_path):
    lignes, colonnes = np.mgrid[0:600, 0:1000].astype(float)
    table = np.stack([colonnes / 10, lignes / 10], axis=2)  # 10 pixels par mètre
    np.savez(
        tmp_path / "b.npz",
        frame=[101, 102, 103],  # le fichier compte à partir de 1
        x=[0.0, -20.0, 0.0],
        y=[0.0, 5.0, 0.0],
        status=[0, 0, -1],
    )
    positions = positions_annotees(str(tmp_path / "b.npz"), 100, 4, (100, 60))
    np.testing.assert_allclose(positions[:2], [[50, 30], [30, 35]])  # depuis le coin du terrain
    assert np.isnan(positions[2:]).all()  # sans donnée, puis hors du fichier

    centre = vers_pixel(positions[1], table)
    np.testing.assert_allclose(centre, [300, 350], atol=4)
    coins = coins_autour(centre, 1000, 600)
    assert all(0 <= x <= 1000 - 320 and 0 <= y <= 600 - 320 for x, y in coins)
    assert all(x <= 300 <= x + 320 for x, _ in coins)
    # Un ballon, un ballon trop loin, un morceau de ligne, un joueur
    candidats = np.array(
        [
            [305, 340, 10, 10, 0.1],
            [600, 340, 10, 10, 0.9],
            [305, 340, 5, 14, 0.4],
            [290, 290, 50, 60, 0.4],
        ]
    )
    np.testing.assert_allclose(garder_proches(candidats, positions[1], table, 6), candidats[:1])
