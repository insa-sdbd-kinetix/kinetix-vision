import numpy as np
import yaml

from vision.modules.suivi.identites import (
    AUTRE,
    combler_trous,
    identifier,
    peser,
    rattacher,
    regrouper,
    ressembler_au_reste,
    reunir_blocs,
)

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


def lancer(lignes, gardiens=()):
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
        np.isin(d[:, 1], gardiens),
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


def test_gardien_du_cote_ou_son_equipe_defend():
    """La couleur s'était trompée de côté : le gardien suit les joueurs, pas son premier rôle."""
    lignes = piste(1, 0, 100, 30.0, A) + piste(2, 0, 100, 40.0, B)
    lignes += piste(5, 0, 100, 60.0, C, role=1) + piste(6, 0, 100, 70.0, D, role=1)
    lignes += piste(8, 0, 100, 5.0, D, role=1) + piste(9, 0, 100, 100.0, A, role=0)
    d, _, roles = lancer(lignes, gardiens=(8, 9))
    assert set(roles[d[:, 1] == 8]) == {0} and set(roles[d[:, 1] == 9]) == {1}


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
    lignes = piste(1, 0, 100, 20.0, A) + piste(1, 103, 200, 21.0, A, autre=0.99)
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


def test_joueur_mal_vu_garde_si_l_equipe_est_au_complet():
    """Même maillot, mais vu à 45 % comme un non-joueur : écarté seulement s'ils sont 12."""
    adversaires = [piste(20, 0, 60, 95.0, C, role=1)]

    def restants(n_equipiers):
        lignes = sum((piste(k, 0, 60, 5.0 * k, A) for k in range(1, n_equipiers + 1)), [])
        d, _, roles = lancer(lignes + piste(15, 0, 60, 80.0, A, autre=0.45) + adversaires[0])
        return set(roles[d[:, 1] == 15])

    assert restants(10) == {0}
    assert restants(12) == {AUTRE}


def test_arbitre_ecarte_avant_un_joueur_mal_vu():
    """12 personnes dans l'équipe : l'arbitre sort, pas le joueur que le détecteur voit mal."""
    lignes = sum((piste(k, 0, 60, 5.0 * k, A) for k in range(1, 11)), [])
    arbitre = 0.9 * A + 0.25 * BLEU
    lignes += piste(15, 0, 60, 80.0, A, autre=0.42) + piste(16, 0, 60, 60.0, arbitre, autre=0.2)
    d, _, roles = lancer(lignes + piste(20, 0, 60, 95.0, C, role=1))
    assert set(roles[d[:, 1] == 15]) == {0}
    assert set(roles[d[:, 1] == 16]) == {AUTRE}


def test_joueur_pris_pour_un_arbitre_rappele_s_il_manque():
    """Maillot de l'équipe et 10 équipiers : c'est le 11e. Avec 11 équipiers : un non-joueur."""

    def role(n_equipiers, autre, arbitre=True):
        lignes = sum((piste(k, 0, 60, 6.0 + 5.0 * k, A) for k in range(n_equipiers)), [])
        lignes += piste(20, 0, 60, 95.0, C, role=1)
        if arbitre:
            lignes += piste(30, 0, 60, 70.0, B, role=AUTRE, autre=0.99)
        d, _, roles = lancer(lignes + piste(15, 0, 60, 80.0, A, role=AUTRE, autre=autre))
        return set(roles[d[:, 1] == 15])

    assert role(10, 0.65) == {0}
    assert role(11, 0.65) == {AUTRE}
    assert role(10, 0.95) == {AUTRE}  # détecteur sûr de lui
    assert role(10, 0.65, arbitre=False) == {AUTRE}  # le seul au milieu du jeu : l'arbitre


def test_pas_de_changement_de_role_sans_contact():
    """Le détecteur hésite sur un joueur isolé : même personne, donc même rôle."""
    lignes = sum((piste(k, 0, 120, 5.0 * k, A) for k in range(1, 4)), [])
    lignes += piste(20, 0, 120, 95.0, C, role=1)
    seul = piste(15, 0, 80, 60.0, A) + piste(15, 80, 120, 60.0, A, autre=0.9)
    d, _, roles = lancer(lignes + seul)
    assert set(roles[d[:, 1] == 15]) == {0}


def test_un_seul_arbitre_central():
    """Quelqu'un d'étrange au milieu du jeu : arbitre s'il n'y en a pas, joueur sinon."""

    def role(avec_arbitre):
        lignes = sum((piste(k, 0, 60, 6.0 + 5.0 * k, A) for k in range(9)), [])
        lignes += piste(20, 0, 60, 95.0, C, role=1)
        lignes += piste(15, 0, 60, 80.0, 0.75 * A + 0.5 * BLEU, autre=0.25)
        if avec_arbitre:
            lignes += piste(30, 0, 60, 70.0, B, role=AUTRE, autre=0.99)
        d, _, roles = lancer(lignes)
        return set(roles[d[:, 1] == 15])

    assert role(avec_arbitre=False) == {AUTRE}
    assert role(avec_arbitre=True) == {0}


def test_juge_de_touche_entre_sur_le_terrain():
    """L'arbitre central est là, mais le détecteur est sûr : pas un joueur."""
    lignes = sum((piste(k, 0, 100, 6.0 + 5.0 * k, A) for k in range(9)), [])
    lignes += piste(20, 0, 100, 95.0, C, role=1)
    lignes += piste(30, 0, 100, 70.0, B, role=AUTRE, autre=0.99)
    lignes += piste(15, 0, 60, 80.0, B, role=AUTRE, autre=0.99)
    d, _, roles = lancer(lignes)
    assert set(roles[d[:, 1] == 15]) == {AUTRE}


def test_arbitre_moins_longtemps_vu_que_le_joueur():
    """Deux candidats, 10 équipiers : l'arbitre est le plus étrange, même suivi moins longtemps."""
    lignes = sum((piste(k, 0, 100, 6.0 + 5.0 * k, A) for k in range(10)), [])
    lignes += piste(20, 0, 100, 95.0, C, role=1)
    lignes += piste(15, 0, 100, 80.0, A, role=AUTRE, autre=0.6)
    lignes += piste(30, 0, 60, 70.0, 0.9 * A + 0.25 * BLEU, role=AUTRE, autre=0.8)
    d, _, roles = lancer(lignes)
    assert set(roles[d[:, 1] == 15]) == {0}
    assert set(roles[d[:, 1] == 30]) == {AUTRE}


def test_arbitre_qui_a_pris_la_place_d_un_joueur():
    """Équipe complète : le douteux au maillot le plus éloigné rend sa place au joueur."""
    lignes = sum((piste(k, 0, 100, 5.0 + 5.0 * k, A) for k in range(10)), [])
    lignes += piste(20, 0, 100, 95.0, C, role=1)
    lignes += piste(30, 0, 100, 70.0, 0.75 * A + 0.5 * BLEU, autre=0.25)
    d, _, roles = lancer(lignes + piste(15, 0, 100, 80.0, A, role=AUTRE, autre=0.65))
    assert set(roles[d[:, 1] == 15]) == {0}
    assert set(roles[d[:, 1] == 30]) == {AUTRE}


def test_regrouper_beaucoup_de_morceaux():
    """4 joueurs coupés en 100 morceaux chacun (plus d'un bloc) : 4 groupes, aucun mélange."""
    joueurs, rang = np.tile(np.arange(4), 100), np.repeat(np.arange(100), 4)
    ordre = np.random.default_rng(0).permutation(400)
    joueurs, rang = joueurs[ordre], rang[ordre]
    place = np.column_stack([20.0 + 20 * joueurs, np.full(400, 30.0)])
    resume = {
        "debut": rang * 60,
        "fin": rang * 60 + 50,
        "longueur": np.full(400, 50),
        "p_debut": place,
        "p_fin": place,
        "v_debut": np.zeros((400, 2)),
        "v_fin": np.zeros((400, 2)),
        "place": place,
        "traits": np.eye(4)[joueurs],
        "vignettes": np.full(400, 10),
        "piste": np.arange(400),
        "equipe": joueurs % 2,
    }
    groupes = regrouper(peser(resume, 25.0, REGLAGES), REGLAGES)
    assert len(np.unique(groupes)) == 4
    assert len(np.unique(np.column_stack([groupes, joueurs]), axis=0)) == 4


def test_morceau_seul_rendu_au_joueur_absent():
    """Joueurs 0 et 1 vus longtemps, puis un morceau seul pendant que seul le 1 est visible."""
    n = 4  # morceaux : 0 et 1 au début, 2 = joueur 1 ensuite, 3 = inconnu, en même temps que 2
    longueurs = np.array([1000, 1000, 500, 50])
    interdit = np.zeros((n, n), dtype=bool)
    interdit[[0, 1, 2, 3], [1, 0, 3, 2]] = True
    matrices = np.zeros((n, n)), np.zeros((n, n)), interdit
    groupes = np.array([0, 1, 1, 3])
    assert rattacher(groupes, matrices, longueurs, 25.0, REGLAGES).tolist() == [0, 1, 1, 0]
    # Le joueur 0 est en fait un arbitre : le morceau ne lui est pas rendu
    ecartes = rattacher(groupes, matrices, longueurs, 25.0, REGLAGES, ecartes=[0])
    assert ecartes.tolist() == [0, 1, 1, 3]


def test_joueur_coupe_en_deux_groupes_malgre_un_intrus():
    """Morceaux 0, 1 et 2 du même joueur ; 3 est un autre, rangé à tort avec 2, présent avec 1."""
    longueurs = np.array([1000, 500, 900, 60])
    interdit = np.zeros((4, 4), dtype=bool)
    interdit[[1, 3], [3, 1]] = True
    poids = np.ones((4, 4))
    groupes = np.array([0, 0, 2, 2])
    reglages = REGLAGES | {"part_bloc": 0.6}
    # L'intrus reste seul : `rattacher` le replacera
    unis = reunir_blocs(groupes, (0 * poids, poids, interdit), longueurs, reglages)
    assert unis.tolist() == [0, 0, 0, 2]
    # Preuve trop faible, ou groupes trop souvent présents ensemble : rien ne bouge
    faible = reunir_blocs(groupes, (-9 * poids, poids, interdit), longueurs, reglages)
    assert faible.tolist() == groupes.tolist()
    interdit[[0, 2], [2, 0]] = True
    ensemble = reunir_blocs(groupes, (0 * poids, poids, interdit), longueurs, reglages)
    assert ensemble.tolist() == groupes.tolist()


def test_morceau_juge_sur_les_autres_minutes():
    # Deux coéquipiers bien distincts, vus dans trois blocs ; au 3e, leurs morceaux sont échangés
    hasard = np.random.default_rng(0)
    joueurs = np.tile([0, 1], 30)
    milieux = np.repeat(np.arange(30), 2) * 30.0
    traits = np.eye(8)[joueurs] + hasard.normal(0, 0.1, (60, 8))
    groupes = np.where(milieux >= 600, 1 - joueurs, joueurs)
    reglages = {"bloc_s": 300, "poids": 0.2, "ecart_max": 40}
    vignettes, equipes = np.full(60, 20.0), np.zeros(60, dtype=int)

    avis = ressembler_au_reste(traits * 20, vignettes, equipes, milieux, groupes, reglages)
    fin = milieux >= 600
    assert (avis[fin].argmax(axis=1) == joueurs[fin]).all()
    assert avis.max() == 0 and avis.min() >= -0.2 * 40

    # Extrait d'un seul bloc : rien pour apprendre, aucun avis
    court = ressembler_au_reste(traits * 20, vignettes, equipes, milieux / 10, groupes, reglages)
    assert not court.any()
