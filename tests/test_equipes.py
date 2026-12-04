import numpy as np

from vision.modules.equipes.equipes import (
    ARBITRE,
    attribuer_roles,
    couleur_lab,
    couleurs_maillots,
    separer_equipes,
    vote_par_piste,
)


def test_deux_maillots_distincts_sur_image_synthetique():
    image = np.zeros((200, 400, 3), dtype=np.uint8)
    image[:] = (40, 160, 40)  # herbe
    boites = []
    for k in range(6):
        x = 20 + 60 * k
        couleur = (0, 0, 220) if k % 2 == 0 else (220, 220, 220)  # rouge / blanc (BGR)
        image[50:110, x : x + 30] = couleur
        boites.append([x, 40, 30, 120])
    etiquettes = separer_equipes(couleurs_maillots(image, np.array(boites)))
    assert len(set(etiquettes[::2])) == 1
    assert len(set(etiquettes[1::2])) == 1
    assert etiquettes[0] != etiquettes[1]


def test_moins_de_deux_boites():
    assert list(separer_equipes(np.zeros((1, 3)))) == [0]


def test_arbitre_trouve_par_sa_couleur():
    rng = np.random.default_rng(0)
    bleu, blanc, noir = [100, 145, 90], [210, 128, 118], [20, 128, 126]
    couleurs = np.concatenate([rng.normal(c, 3, (30, 3)) for c in (bleu, blanc, noir)]).astype(
        np.float32
    )
    ids = np.repeat([1, 2, 3], 30)  # piste 1 bleue, 2 blanche, 3 l'arbitre
    etiq = separer_equipes(couleurs, k=2)
    roles = attribuer_roles(ids, couleurs, etiq, couleur_lab("noir"))
    assert roles[3] == ARBITRE
    assert {roles[1], roles[2]} == {0, 1}
    assert ARBITRE not in attribuer_roles(ids, couleurs, etiq).values()  # pas d'arbitre


def test_vote_par_piste():
    vote = vote_par_piste(np.array([1, 1, 1, 2, 2]), np.array([0, 0, 1, 1, 1]))
    assert vote == {1: 0, 2: 1}


def test_vote_glissant_suit_le_changement_de_joueur():
    from vision.modules.equipes.equipes import vote_glissant

    # Une piste qui suit un joueur de l'équipe 0 pendant 50 images, puis un joueur de
    # l'équipe 1 pendant 30 images, avec une erreur isolée dans chaque partie
    images = np.arange(80)
    ids = np.full(80, 7)
    etiquettes = np.array([0] * 50 + [1] * 30)
    etiquettes[10] = 1
    etiquettes[70] = 0
    groupes = vote_glissant(ids, images, etiquettes, demi_fenetre=12)
    assert list(groupes[:45]) == [0] * 45  # l'erreur isolée est corrigée
    assert list(groupes[56:]) == [1] * 24  # la fin de piste garde l'équipe 1
    # Le vote sur toute la piste aurait donné l'équipe 0 aux 80 images
    assert vote_par_piste(ids, etiquettes) == {7: 0}
