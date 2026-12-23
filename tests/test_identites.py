import numpy as np
import yaml

from vision.modules.suivi.identites import AUTRE, combler_trous, identifier

with open("configs/football.yaml", encoding="utf-8") as f:
    REGLAGES = yaml.safe_load(f)["identites"]

# Descripteur = maillot (2 axes) + traits du joueur (4 axes)
ROUGE, BLEU = np.array([1.0, 0, 0, 0, 0, 0]), np.array([0, 1.0, 0, 0, 0, 0])


def joueur(maillot, trait):
    vecteur = maillot.copy()
    vecteur[2 + trait] = 0.8
    return vecteur


A, B, C, D = joueur(ROUGE, 0), joueur(ROUGE, 1), joueur(BLEU, 2), joueur(BLEU, 3)


def piste(numero, debut, fin, x, vecteur, role=0, autre=0.0):
    """Joueur immobile en (x, 30) : image, piste, x, rôle d'après la couleur, autre, vecteur."""
    return [[image, numero, x, role, autre, *vecteur] for image in range(debut, fin)]


def lancer(lignes):
    d = np.array(lignes, dtype=float)
    d[:, 5:] += np.random.default_rng(0).normal(0, 0.05, d[:, 5:].shape)
    positions = np.column_stack([d[:, 2], np.full(len(d), 30.0)])
    # 10 px par mètre, joueurs de 5 x 20 px : boîtes séparées dès 0,5 m
    boites = np.column_stack([positions * 10, np.full(len(d), 5.0), np.full(len(d), 20.0)])
    vecteurs = d[:, 5:] / np.linalg.norm(d[:, 5:], axis=1, keepdims=True)
    ids, roles = identifier(
        d[:, 0].astype(int),
        d[:, 1].astype(int),
        positions,
        boites,
        d[:, 3].astype(int),
        np.zeros(len(d), dtype=bool),
        vecteurs.astype(np.float32),
        d[:, 4],
        np.arange(len(d)),
        25.0,
        REGLAGES,
    )
    return d, ids, roles


def test_retrouve_deux_coequipiers_apres_un_trou():
    lignes = piste(1, 0, 100, 20.0, A) + piste(2, 0, 100, 24.0, B)
    lignes += piste(3, 150, 250, 24.0, B) + piste(4, 150, 250, 20.0, A)
    lignes += piste(5, 0, 250, 60.0, C, role=1) + piste(6, 0, 250, 70.0, D, role=1)
    d, ids, roles = lancer(lignes)
    assert len(set(ids)) == 4
    assert set(ids[d[:, 1] == 1]) == set(ids[d[:, 1] == 4])
    assert set(ids[d[:, 1] == 2]) == set(ids[d[:, 1] == 3])
    assert (roles == d[:, 3]).all()


def test_corrige_un_echange_au_croisement():
    """Deux coéquipiers se croisent et ByteTrack échange leurs pistes."""
    lignes = piste(1, 0, 100, 20.0, A) + piste(2, 0, 100, 21.0, B)
    lignes += piste(1, 100, 110, 20.5, A) + piste(2, 100, 110, 20.6, B)
    lignes += piste(1, 110, 210, 21.0, B) + piste(2, 110, 210, 20.0, A)
    lignes += piste(5, 0, 210, 60.0, C, role=1) + piste(6, 0, 210, 70.0, D, role=1)
    d, ids, _ = lancer(lignes)
    sur = (d[:, 0] < 90) | (d[:, 0] > 120)
    assert len(set(ids[sur & (d[:, 2] == 20.0)])) == 1
    assert len(set(ids[sur & (d[:, 2] == 21.0)])) == 1


def test_piste_qui_passe_d_un_joueur_a_l_arbitre():
    lignes = piste(1, 0, 100, 20.0, A) + piste(1, 100, 200, 21.0, A, autre=0.99)
    lignes += piste(2, 0, 200, 60.0, C, role=1) + piste(3, 0, 200, 70.0, D, role=1)
    d, ids, roles = lancer(lignes)
    assert (roles[(d[:, 1] == 1) & (d[:, 0] < 95)] == 0).all()
    assert (roles[(d[:, 1] == 1) & (d[:, 0] > 105)] == AUTRE).all()
    assert ids[roles == AUTRE].min() > ids[roles != AUTRE].max()


def test_jamais_deux_fois_le_meme_joueur_dans_une_image():
    lignes = piste(1, 0, 110, 20.0, A) + piste(2, 100, 200, 20.6, A)
    lignes += piste(3, 0, 200, 60.0, C, role=1) + piste(4, 0, 200, 70.0, D, role=1)
    d, ids, _ = lancer(lignes)
    gardees = ids >= 0
    couples = np.column_stack([d[gardees, 0], ids[gardees]])
    assert len(np.unique(couples, axis=0)) == gardees.sum()


def test_comble_les_trous_courts_seulement():
    images = np.array([0, 1, 5, 6, 40])
    boites = np.array([[x, 10.0, 5.0, 20.0] for x in images], dtype=float)
    nouvelles, origines, comblees = combler_trous(images, np.ones(5, dtype=int), boites, 12)
    assert nouvelles.tolist() == [2, 3, 4]
    assert set(origines) == {1}
    assert np.allclose(comblees[:, 0], [2, 3, 4])
