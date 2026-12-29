import numpy as np

from vision.modules.equipes.equipes import (
    ARBITRE,
    descripteurs_maillots,
    equipe_cote_gauche,
    etiqueter_equipes,
    gardiens,
    joueurs_pris_pour_arbitres,
    lisser_equipe,
    roles_et_equipes,
    sans_les_extremes,
)

DIMENSIONS = (105.0, 68.0)
REGLAGES = {"penalite_changement": 5.0, "part_hors_lignes": 0.5, "marge_lignes_m": 0.3}


def test_cote_gauche_malgre_un_defenseur_mal_reconnu():
    # Équipe 0 à gauche ; le joueur le plus reculé de chaque côté porte la mauvaise étiquette
    x = np.array([20.0, 30, 35, 40, 50, 45, 60, 65, 70, 85])
    etiquettes = np.array([1, 0, 0, 0, 0, 1, 1, 1, 1, 0])
    images = np.repeat(np.arange(5), len(x))
    positions = np.column_stack([np.tile(x, 5), np.full(len(images), 30.0)])
    exclus = np.zeros(len(images), dtype=bool)
    args = (images, positions, np.tile(etiquettes, 5), exclus, (105.0, 68.0))
    assert equipe_cote_gauche(*args) == 0


def test_deux_maillots_distincts_sur_image_synthetique():
    image = np.zeros((200, 400, 3), dtype=np.uint8)
    image[:] = (40, 160, 40)  # herbe
    boites = []
    for k in range(6):
        x = 20 + 60 * k
        couleur = (0, 0, 220) if k % 2 == 0 else (220, 220, 220)  # rouge / blanc (BGR)
        image[50:110, x : x + 30] = couleur
        boites.append([x, 40, 30, 120])
    descripteurs = descripteurs_maillots(image, np.array(boites))
    assert descripteurs.shape == (6, 60)
    etiquettes, marges, _ = etiqueter_equipes(descripteurs)
    assert len(set(etiquettes[::2])) == 1
    assert len(set(etiquettes[1::2])) == 1
    assert etiquettes[0] != etiquettes[1]
    assert (marges > 0).all()


def test_moins_de_deux_boites():
    etiquettes, marges, _ = etiqueter_equipes(np.zeros((1, 60)))
    assert list(etiquettes) == [0] and list(marges) == [0]
    assert descripteurs_maillots(np.zeros((10, 10, 3), np.uint8), np.zeros((0, 4))).shape == (
        0,
        60,
    )


def test_lissage_ignore_une_erreur_isolee_et_garde_un_vrai_changement():
    etiquettes = np.array([0] * 10 + [1] + [0] * 10 + [1] * 15)
    etats = lisser_equipe(etiquettes, np.ones(len(etiquettes)), penalite=5.0)
    assert (etats[:21] == 0).all()
    assert (etats[21:] == 1).all()


def scene(n_images=30):
    """Deux équipes de 3 joueurs, un gardien collé à chaque but, un arbitre de touche."""
    images, ids, positions, etiquettes = [], [], [], []
    for t in range(n_images):
        joueurs = [
            (1, (30, 20), 0),
            (2, (40, 30), 0),
            (3, (50, 40), 0),
            (4, (55, 25), 1),
            (5, (65, 35), 1),
            (6, (75, 45), 1),
            (7, (2, 34), 1),  # gardien à gauche, maillot proche de l'équipe 1
            (8, (103, 34), 0),  # gardien à droite
            (9, (60, -1.5), 0),  # arbitre de touche, hors des lignes
        ]
        for piste, (x, y), equipe in joueurs:
            images.append(t)
            ids.append(piste)
            positions.append((x + 0.1 * t, y))
            etiquettes.append(equipe)
    return np.array(images), np.array(ids), np.array(positions, float), np.array(etiquettes)


def test_roles_gardiens_et_arbitre_de_touche():
    images, ids, positions, etiquettes = scene()
    assert gardiens(images, ids, positions, DIMENSIONS) == {7, 8}
    marges = np.ones(len(ids), dtype=np.float32)
    nouveaux_ids, roles = roles_et_equipes(
        images, ids, positions, etiquettes, marges, DIMENSIONS, REGLAGES
    )
    # Équipe 0 à gauche (ses joueurs sont les plus à gauche) : le gardien de gauche en est
    assert set(roles[ids == 7]) == {0}
    assert set(roles[ids == 8]) == {1}
    assert set(roles[ids == 9]) == {ARBITRE}
    assert set(roles[ids == 1]) == {0} and set(roles[ids == 4]) == {1}
    # Une piste par joueur, sans coupure
    assert len(np.unique(nouveaux_ids)) == 9


def test_piste_coupee_quand_elle_passe_a_l_autre_equipe():
    images, ids, positions, etiquettes = scene()
    # La piste 2 passe à un joueur de l'autre équipe à l'image 15
    etiquettes[(ids == 2) & (images >= 15)] = 1
    marges = np.ones(len(ids), dtype=np.float32)
    nouveaux_ids, roles = roles_et_equipes(
        images, ids, positions, etiquettes, marges, DIMENSIONS, REGLAGES
    )
    avant = (ids == 2) & (images < 15)
    apres = (ids == 2) & (images >= 15)
    assert set(roles[avant]) == {0} and set(roles[apres]) == {1}
    assert len(set(nouveaux_ids[avant])) == 1 and len(set(nouveaux_ids[apres])) == 1
    assert nouveaux_ids[avant][0] != nouveaux_ids[apres][0]


def test_classe_autre_fait_un_arbitre_sauf_pour_un_gardien():
    images, ids, positions, etiquettes = scene()
    autres = np.isin(ids, [5, 7])  # un joueur pris pour un arbitre, et le gardien de gauche
    marges = np.ones(len(ids), dtype=np.float32)
    _, roles = roles_et_equipes(
        images, ids, positions, etiquettes, marges, DIMENSIONS, REGLAGES, autres=autres
    )
    assert set(roles[ids == 5]) == {ARBITRE}
    assert set(roles[ids == 7]) == {0}


def test_kmeans_ajuste_sur_les_joueurs_seulement():
    rng = np.random.default_rng(0)
    rouge, blanc, noir = np.array([200.0, 0]), np.array([0.0, 200]), np.array([-300.0, -300])
    x = np.concatenate([rng.normal(c, 5, (40, 2)) for c in (rouge, blanc)] + [noir[None]] * 10)
    ajuster = np.r_[np.ones(80, bool), np.zeros(10, bool)]
    etiquettes, _, _ = etiqueter_equipes(x, ajuster=ajuster)
    assert len(set(etiquettes[:40])) == 1 and len(set(etiquettes[40:80])) == 1
    assert etiquettes[0] != etiquettes[40]


def test_gardien_malgre_un_arbitre_de_but():
    """Quelqu'un derrière la ligne, ou un « autre » plus près du but, ne prend pas sa place."""
    images = np.repeat(np.arange(40), 3)
    ids = np.tile([1, 2, 3], 40)
    # 1 : gardien avancé ; 2 : arbitre à côté du but ; 3 : gardien d'en face
    positions = np.tile([[9.0, 34.0], [-1.5, 26.0], [104.0, 34.0]], (40, 1))
    assert gardiens(images, ids, positions, DIMENSIONS) == {1, 3}
    positions[ids == 2, 0] = 0.8
    assert gardiens(images, ids, positions, DIMENSIONS, autres=ids == 2) == {1, 3}
    # Le détecteur prend le gardien pour un « autre », personne d'autre près du but
    positions[ids == 2, 0] = 40.0
    assert gardiens(images, ids, positions, DIMENSIONS, autres=ids == 1) == {1, 3}


def test_equipe_en_noir_prise_pour_des_arbitres():
    """11 « autres » dans le terrain : une équipe, sauf l'arbitre d'une autre couleur."""
    rng = np.random.default_rng(0)
    couleurs = [[200.0, 0]] * 11 + [[-200.0, 0]] * 11 + [[0.0, 900.0]]
    n_images = 20
    images = np.repeat(np.arange(n_images), 23)
    descripteurs = np.tile(couleurs, (n_images, 1)) + rng.normal(0, 5, (23 * n_images, 2))
    positions = np.tile(np.column_stack([np.linspace(10, 95, 23), np.full(23, 30.0)]), (20, 1))
    qui = np.tile(np.arange(23), n_images)
    corriges = joueurs_pris_pour_arbitres(images, qui >= 11, positions, descripteurs, DIMENSIONS)
    assert corriges[qui < 22].all() and not corriges[qui == 22].any()
    # Match ordinaire, un seul arbitre : la classe est fiable, rien ne change
    assert not joueurs_pris_pour_arbitres(
        images, qui == 22, positions, descripteurs, DIMENSIONS
    ).any()


def test_un_maillot_fluo_ne_prend_pas_un_groupe_a_lui_seul():
    """Deux équipes de couleurs proches et un joueur très différent, 1 détection sur 21."""
    hasard = np.random.default_rng(0)
    equipe = np.r_[np.arange(200) % 2, np.zeros(10, int)]
    x = hasard.normal(0, 1, (210, 60))
    x[:, :20] += 1.5 * equipe[:, None]
    x[200:, 20:] += 40.0
    etiquettes, _, ecarts = etiqueter_equipes(x)
    accord = np.mean(etiquettes[:200] == equipe[:200])
    assert max(accord, 1 - accord) > 0.95
    assert np.median(ecarts[200:]) > 1.7


def test_sans_les_extremes_de_chaque_image():
    images = np.array([1, 1, 1, 1, 1, 0, 0, 0, 0])
    x = np.array([5.0, 50.0, 99.0, 60.0, 70.0, 30.0, 2.0, 80.0, 40.0])
    joueurs = np.ones(9, dtype=bool)
    joueurs[2] = False
    garde = sans_les_extremes(images, x, joueurs)
    assert np.flatnonzero(garde).tolist() == [1, 3, 5, 8]
    peu = sans_les_extremes(images[:3], x[:3], np.ones(3, dtype=bool))
    assert peu.all()  # il n'en resterait qu'un sur trois
    assert not sans_les_extremes(images, x, np.zeros(9, dtype=bool)).any()
