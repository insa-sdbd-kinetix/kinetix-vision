import numpy as np

from vision.modules.ballon.ballon import (
    choisir_ballon,
    retirer_immobiles,
    sur_un_joueur,
    trajectoire_ballon,
)


def boite(cx, cy, conf, cote=6.0):
    """Boîte de ballon (x, y, largeur, hauteur, confiance) centrée sur (cx, cy)."""
    return [cx - cote / 2, cy - cote / 2, cote, cote, conf]


def test_garde_le_plus_confiant():
    b = np.array([[0, 0, 5, 5, 0.2], [10, 10, 5, 5, 0.7]])
    assert choisir_ballon(b)[0] == 10
    assert choisir_ballon(np.zeros((0, 5))) is None


def test_candidat_sur_le_haut_d_un_joueur_rejete_pieds_autorises():
    joueurs = np.array([[100, 100, 20, 50, 0.9]])  # boîte de y = 100 à 150
    ballons = np.array([boite(110, 110, 0.5), boite(110, 147, 0.5), boite(300, 300, 0.5)])
    np.testing.assert_array_equal(sur_un_joueur(ballons, joueurs), [True, False, False])
    # Un joueur peu confiant ne compte pas
    joueurs[0, 4] = 0.1
    assert not sur_un_joueur(ballons, joueurs).any()


def test_candidat_immobile_retire_ballon_en_mouvement_garde():
    candidats = []
    for t in range(40):
        candidats.append(np.array([boite(500, 400, 0.6), boite(100 + 10 * t, 200, 0.3)]))
    gardes, immobiles = retirer_immobiles(candidats)
    for t in range(40):
        assert len(immobiles[t]) == 1 and immobiles[t][0, 0] == 497
        assert len(gardes[t]) == 1 and gardes[t][0, 1] == 197


def test_trajectoire_suit_le_ballon_et_comble_les_trous():
    images = list(range(100, 130))
    candidats = []
    for k, image in enumerate(images):
        c = [boite(100 + 20 * k, 300, 0.4)]
        if image in (110, 111):
            c = []  # ballon caché deux images
        c.append(boite(50 + 300 * (k % 3), 900, 0.35))  # bruit qui saute partout
        candidats.append(np.array(c).reshape(-1, 5))

    resultat = trajectoire_ballon(images, candidats, {"v_max_px": 40.0})

    for k, image in enumerate(images):
        position, interpole = resultat[image]
        cx = position[0] + position[2] / 2
        assert abs(cx - (100 + 20 * k)) < 1e-3
        assert interpole == (image in (110, 111))
    assert resultat[110][0][4] == 0.0


def test_trajectoire_vide_sans_candidat_assez_sur():
    candidats = [np.array([boite(100, 100, 0.05)]) for _ in range(5)]
    assert trajectoire_ballon(list(range(5)), candidats) == {}
    assert trajectoire_ballon([], []) == {}


def test_images_sans_candidat():
    """Cas réel : beaucoup d'images n'ont aucun candidat, tableau (0, 5)."""
    vide = np.zeros((0, 5))
    candidats = [vide, np.array([boite(100, 100, 0.9)]), vide, np.array([boite(110, 100, 0.9)])]
    gardes, immobiles = retirer_immobiles(candidats)
    assert len(gardes[0]) == 0 and len(immobiles[0]) == 0
    resultat = trajectoire_ballon([0, 1, 2, 3], gardes, {"v_max_px": 40.0})
    assert sorted(resultat) == [1, 2, 3] and resultat[2][1]


def test_combler_avec_joueurs_place_le_ballon_au_pied_du_joueur_proche():
    from vision.modules.ballon.ballon import combler_avec_joueurs

    images = list(range(10, 15))
    trajectoire = {
        10: (np.array([100, 100, 10, 10, 0.9], np.float32), False),
        14: (np.array([140, 100, 10, 10, 0.8], np.float32), False),
    }
    joueur = np.array([[110, 50, 20, 60, 7, 0.9, 0]], np.float32)  # pieds en (120, 110)
    vide = np.zeros((0, 7), np.float32)
    joueurs = [vide, vide, joueur, vide, vide]
    resultat = combler_avec_joueurs(images, trajectoire, joueurs, trou_max=10, rayon_px=20)
    assert sorted(resultat) == images
    boite, interpole = resultat[12]
    assert interpole and boite[4] == 0
    np.testing.assert_allclose(boite[:2], [115, 100])  # pieds du joueur, ballon de 10 px
    np.testing.assert_allclose(resultat[11][0][:2], [110, 100])  # ligne droite
    # Trou trop long : rien n'est ajouté
    assert len(combler_avec_joueurs(images, trajectoire, joueurs, trou_max=3)) == 2


def test_trajectoire_par_fenetres_couvre_tout_l_extrait():
    from vision.modules.ballon.ballon import trajectoire_par_fenetres

    images = list(range(40))
    candidats = [np.array([[10 + 2 * k, 50, 8, 8, 0.9]], np.float32) for k in images]
    resultat = trajectoire_par_fenetres(images, candidats, {"chaines_max": 1}, fenetre=10)
    assert sorted(resultat) == images


def test_pretraiter_garde_la_taille_et_rehausse_le_contraste():
    from vision.modules.ballon.ballon import pretraiter

    image = np.full((64, 64, 3), 100, np.uint8)
    image[30:34, 30:34] = 120  # petit objet peu contrasté
    assert pretraiter(image) is image
    for methode in ("clahe", "nettete", "clahe+nettete"):
        sortie = pretraiter(image, methode)
        assert sortie.shape == image.shape and sortie.dtype == np.uint8
    nette = pretraiter(image, "nettete").astype(int)
    assert nette[32, 32, 0] - nette[10, 10, 0] > 20


def test_empiler_temps_canaux():
    """Les 3 canaux sont les niveaux de gris d'avant, de l'image et d'après."""
    from vision.modules.ballon.ballon import empiler_temps

    avant = np.full((4, 5, 3), 10, np.uint8)
    image = np.full((4, 5, 3), 20, np.uint8)
    apres = np.full((4, 5), 30, np.uint8)  # déjà en niveaux de gris
    pile = empiler_temps(avant, image, apres)
    assert pile.shape == (4, 5, 3)
    assert pile.dtype == np.uint8
    assert list(pile[0, 0]) == [10, 20, 30]


PONTS = {
    "trou_max": 25,
    "v_max_px": 60.0,
    "poids_distance": 0.3,
    "penalite_trou": 0.1,
    "bonus": 0.05,
    "v_lente_px": 8.0,
    "rayon_px": 40.0,
}


def test_relier_trous_passe_par_le_candidat_faible_coherent():
    """Ballon en l'air : un candidat faible sur le chemin est pris, le faux lointain non."""
    from vision.modules.ballon.ballon import relier_trous

    vide = np.zeros((0, 5), np.float32)
    candidats = [vide] * 10
    candidats[4] = np.array([boite(40, 30, 0.02), boite(500, 500, 0.02)], np.float32)
    trajectoire = {
        0: (np.array(boite(0, 0, 0.9), np.float32), False),
        9: (np.array(boite(90, 0, 0.9), np.float32), False),
    }
    resultat = relier_trous(list(range(10)), trajectoire, candidats, [vide] * 10, PONTS)
    assert sorted(resultat) == list(range(10))
    assert resultat[4][1] is False  # candidat repris comme détection
    np.testing.assert_allclose(resultat[4][0][:2] + 3, [40, 30])
    centre_2 = resultat[2][0][:2] + resultat[2][0][2:4] / 2
    np.testing.assert_allclose(centre_2, [20, 15])  # ligne droite vers le candidat


def test_relier_trous_laisse_vide_entre_positions_incompatibles():
    from vision.modules.ballon.ballon import relier_trous

    vide = np.zeros((0, 5), np.float32)
    trajectoire = {
        0: (np.array(boite(0, 0, 0.9), np.float32), False),
        3: (np.array(boite(1000, 0, 0.9), np.float32), False),  # 333 px/image : impossible
    }
    resultat = relier_trous([0, 1, 2, 3], trajectoire, [vide] * 4, [vide] * 4, PONTS)
    assert sorted(resultat) == [0, 3]


def test_relier_trous_colle_au_pied_seulement_si_le_ballon_est_lent():
    from vision.modules.ballon.ballon import relier_trous

    vide = np.zeros((0, 5), np.float32)
    joueur = np.array([[95, 50, 20, 50]], np.float32)  # pieds en (105, 100)
    lent = {
        0: (np.array(boite(100, 97, 0.9), np.float32), False),
        4: (np.array(boite(108, 97, 0.9), np.float32), False),
    }
    resultat = relier_trous(list(range(5)), lent, [vide] * 5, [joueur] * 5, PONTS)
    np.testing.assert_allclose(resultat[2][0][:2] + 3, [105, 97])  # au pied du joueur
    rapide = {
        0: (np.array(boite(0, 97, 0.9), np.float32), False),
        4: (np.array(boite(200, 97, 0.9), np.float32), False),
    }
    resultat = relier_trous(list(range(5)), rapide, [vide] * 5, [joueur] * 5, PONTS)
    np.testing.assert_allclose(resultat[2][0][:2] + 3, [100, 97])  # reste sur la ligne
