import numpy as np
import pytest

from vision.modules.ballon.ballon import (
    allers_retours,
    choisir_ballon,
    choisir_ballons,
    fusionner_candidats,
    masquer_arrets,
    masquer_incertains,
    retirer_immobiles,
    sur_un_joueur,
    trajectoire_ballon,
    zone_a_fouiller,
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

    resultat = trajectoire_ballon(images, candidats, {"v_max_px": 40.0, "cout_vitesse": 2.0})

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
    resultat = trajectoire_ballon([0, 1, 2, 3], gardes, {"v_max_px": 40.0, "cout_depart": 5.0})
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


def test_trajectoire_absente_puis_revenue():
    """Deux vraies séquences à deux endroits, du bruit faible entre les deux : trou laissé."""
    rng = np.random.default_rng(0)
    images = list(range(120))
    candidats = []
    for k in images:
        bruit = boite(*rng.uniform(0, 2000, size=2), 0.1)
        vrai = boite(100 + 5 * k, 50, 0.6) if k < 40 else boite(1500 - 5 * k, 900, 0.6)
        candidats.append(np.array([bruit] if 40 <= k < 80 else [bruit, vrai]))
    resultat = trajectoire_ballon(images, candidats)
    assert sorted(resultat) == images[:40] + images[80:]


def test_ballon_ne_saute_pas_sur_un_ballon_de_reserve():
    """Ballon mal vu 20 images, ballon de réserve net au bord : le vrai ballon est gardé."""
    images = list(range(100))
    candidats = []
    for k in images:
        c = [boite(500 + 4 * k, 600, 0.2 if 40 <= k < 60 else 0.6)]
        if 40 <= k < 60:
            c.append(boite(2500 + 10 * (k % 2), 100, 0.95))
        candidats.append(np.array(c))
    trajet = {"trajectoire": {"cout_depart": 3.0}}
    ailleurs = choisir_ballons(images, candidats, [np.zeros((0, 4))] * 100, trajet)
    assert ailleurs[50][0][0] > 2000  # sans la règle, le ballon part et revient
    assert allers_retours(images, ailleurs)[0][:2] == (40, 59)
    juste = choisir_ballons(
        images, candidats, [np.zeros((0, 4))] * 100, {**trajet, "allers_retours": {"loin_px": 300}}
    )
    assert max(b[0] for b, _ in juste.values()) < 1000 and len(juste) == 100


def test_ballon_vraiment_parti_reste():
    """Un ballon qui roule là-bas, ou qui n'en revient pas, n'est pas un aller-retour."""
    ici = {t: (np.array(boite(500, 600, 0.6)), False) for t in [*range(40), *range(60, 100)]}
    roule = {t: (np.array(boite(2000 + 15 * (t - 40), 100, 0.6)), False) for t in range(40, 60)}
    fixe = {t: (np.array(boite(2000, 100, 0.6)), False) for t in range(40, 60)}
    images = list(range(100))
    assert allers_retours(images, {**ici, **roule}) == []
    assert len(allers_retours(images, {**ici, **fixe})) == 1
    assert allers_retours(images[:60], {t: v for t, v in {**ici, **fixe}.items() if t < 60}) == []
    assert allers_retours(images, {**ici, **fixe}, duree=10) == []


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


def test_ballon_pose_garde_seulement_s_il_repart():
    """Ballon posé 100 images puis frappé : suivi ; objet toujours immobile : ignoré."""
    images = list(range(160))
    pose = [
        boite(300, 300, 0.6) if k < 100 else boite(300 + 12 * (k - 100), 300, 0.6) for k in images
    ]
    fixe = boite(1500, 800, 0.6)
    reglages = {"immobiles": {"fenetre": 30, "part": 0.9, "rayon_px": 4.0}}
    resultat = choisir_ballons(images, [np.array([b, fixe]) for b in pose], [], reglages)
    assert sorted(resultat) == images
    assert all(resultat[k][0][0] < 1100 for k in images)
    assert choisir_ballons(images, [np.array([fixe])] * 160, [], reglages) == {}


def test_fusion_de_deux_detecteurs():
    """Le ballon vu par les deux passe devant la chaussure vue par un seul."""
    a = np.array([boite(100, 100, 0.5), boite(400, 50, 0.7)])
    b = np.array([boite(103, 101, 0.6), boite(900, 80, 0.2)])
    fusion = fusionner_candidats(a, b)
    assert len(fusion) == 3
    meilleur = fusion[fusion[:, 4].argmax()]
    np.testing.assert_allclose(meilleur, boite(101.5, 100.5, 0.55), atol=1e-4)
    np.testing.assert_allclose(sorted(fusion[:, 4]), [0.1, 0.35, 0.55], atol=1e-6)
    vide = np.zeros((0, 5))
    assert fusionner_candidats(vide, vide).shape == (0, 5)
    np.testing.assert_allclose(fusionner_candidats(vide, b)[:, 4], b[:, 4] / 2)


def test_decor_retire_hors_du_terrain_seulement():
    """Au bord : parabole toujours là, retirée ; ballon qui attend 6 s, gardé (loin : retiré)."""
    from vision.modules.ballon.ballon import retirer_decor

    zones = np.zeros((600, 1000), np.uint8)
    zones[200:] = 1
    zones[300:] = 2
    candidats = []
    for k in range(600):
        c = [boite(200, 500, 0.3)]  # posé au sol, dans le terrain
        if k % 4:
            c.append(boite(900, 50, 0.6))
        if 200 <= k < 350:
            c += [boite(100, 250, 0.4), boite(100, 150, 0.5)]
        candidats.append(np.array(c))
    gardes = retirer_decor(candidats, zones)
    assert not any((g[:, 4] == 0.6).any() for g in gardes)
    assert all((g[:, 4] == 0.3).any() for g in gardes)
    assert all((g[:, 4] == 0.4).any() for g in gardes[200:350])
    assert not any((g[:, 4] == 0.5).any() for g in gardes)


@pytest.mark.parametrize(("confiance", "gardes"), [(0.2, 0), (0.6, 200)])
def test_ligne_blanche_retiree_mais_pas_un_ballon_arrete(confiance, gardes):
    """Sur le terrain, un objet fixe n'est retiré que s'il est à peine reconnu."""
    from vision.modules.ballon.ballon import retirer_decor

    candidats = [np.array([[50, 50, 8, 8, confiance]], dtype=np.float32) for _ in range(200)]
    zones = np.full((100, 100), 2, dtype=np.uint8)
    restants = retirer_decor(candidats, zones, conf_sol=0.3)
    assert sum(len(c) for c in restants) == gardes


def test_ballon_de_reserve_vu_une_image_sur_trois():
    """Fouille complète une image sur 3 : le ballon posé au bord est retiré quand même."""
    from vision.modules.ballon.ballon import trier_candidats

    candidats = [
        np.array([boite(100, 100, 0.3)] * (k % 3 == 0) + [boite(20 + k, 300, 0.8)])
        for k in range(600)
    ]
    zones = np.ones((600, 1000), np.uint8)
    reglages = {"decor": {"part": 0.5}, "immobiles": {"fenetre": 50, "part": 0.9}}
    avant, _ = trier_candidats(candidats, reglages, zones)
    assert sum(len(c) for c in avant) == 800
    apres, _ = trier_candidats(candidats, {**reglages, "fouille": {"pas": 3}}, zones)
    assert [len(c) for c in apres] == [1] * 600


def test_ballon_de_reserve_defavorise():
    """Hors des lignes, le candidat posé perd de la confiance ; celui qui file et le reste, non."""
    from vision.modules.ballon.ballon import defavoriser_dehors

    zones = np.ones((600, 1000), np.uint8)
    zones[300:] = 2
    candidats = [
        np.array([boite(100, 100, 0.5), boite(100 + 20 * k, 200, 0.5), boite(500, 400, 0.5)])
        for k in range(30)
    ]
    for corriges in defavoriser_dehors(candidats, zones, malus=1.0):
        confiance = dict(zip(corriges[:, 1] + corriges[:, 3] / 2, corriges[:, 4], strict=True))
        assert confiance[100] == pytest.approx(1 / (1 + np.e), abs=1e-3)
        assert confiance[200] == confiance[400] == pytest.approx(0.5)


def test_ballon_incertain_masque():
    """Longue suite de faibles détections retirée ; pont et baisse courte gardés."""

    def boite(confiance):
        return np.array([10.0, 10.0, 8.0, 8.0, confiance])

    trajectoire = {t: (boite(0.8), False) for t in range(200)}
    for t in range(40, 60):  # pont pendant une passe, entre deux détections sûres
        trajectoire[t] = (boite(0.0), True)
    for t in range(80, 86):  # baisse courte
        trajectoire[t] = (boite(0.01), False)
    for t in range(120, 170):  # vrai ballon caché : une chaussure est suivie
        trajectoire[t] = (boite(0.05), False)
    gardes = masquer_incertains(list(range(200)), trajectoire)
    assert set(range(118)) <= set(gardes)
    assert not set(range(124, 166)) & set(gardes)
    assert set(range(172, 200)) <= set(gardes)


def test_faux_ballon_retire_pendant_un_arret():
    """Passage peu sûr : retiré après une sortie du ballon, gardé en plein jeu."""

    def boite(confiance):
        return np.array([10.0, 10.0, 8.0, 8.0, confiance])

    images = list(range(600))
    trajectoire = {t: (boite(0.8), False) for t in images}
    for t in list(range(100, 200)) + list(range(400, 500)):
        trajectoire[t] = (boite(0.2), False)
    positions = np.full((600, 2), 30.0)
    positions[90:100] = [30.0, 1.0]  # le ballon sort juste avant l'image 100
    positions[160:170] = [32.0, 2.0]  # posé pour la touche, près de la sortie
    gardes = masquer_arrets(images, trajectoire, positions, (105, 68))
    assert set(gardes) == set(images) - set(range(100, 160)) - set(range(170, 200))


def test_zone_a_fouiller_couvre_les_candidats_et_le_trajet():
    avant = np.array([[95, 95, 10, 10, 0.8], [500, 500, 10, 10, 0.01]])
    apres = np.array([[295, 95, 10, 10, 0.6]])
    zone = zone_a_fouiller(avant, apres, (600, 1000), rayon_px=20)
    assert zone[100, 100] and zone[100, 300]
    assert zone[100, 200]  # tir : le ballon est entre les deux
    assert not zone[505, 505]  # candidat trop faible
    assert not zone[200, 200]
    # Trop loin pour être le même ballon : pas de trajet
    assert not zone_a_fouiller(avant, apres, (600, 1000), rayon_px=20, saut_px=100)[100, 200]
    assert zone_a_fouiller(avant, np.zeros((0, 5)), (600, 1000)) is None
