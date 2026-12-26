"""Actions de jeu sur des trajectoires inventées : 4 joueurs fixes, un ballon qui circule."""

import numpy as np
import pytest
import yaml

from vision.modules.actions.actions import (
    PERSONNE,
    actions,
    avec_touches,
    ballon_sur,
    buts,
    cassures,
    dater_sorties,
    distances_ballon,
    engagements,
    equipe_en_possession,
    possessions,
    remise_en_jeu,
    revoir_sorties,
    sans_impossibles,
    sens_attaque,
    sorties,
    suites,
    taille_pres_du_ballon,
    tirs_deduits,
    touches_possibles,
    une_par_arret,
    valeur_passe,
)

FPS = 25.0
PX_PAR_M = 20.0
TERRAIN = (105.0, 68.0)
# Équipe 0 (gardien puis joueur) attaque vers la droite, équipe 1 vers la gauche
JOUEURS = np.array([[5.0, 34.0], [40.0, 30.0], [60.0, 40.0], [100.0, 34.0]])
EQUIPES = np.array([0, 0, 1, 1])


@pytest.fixture
def reglages():
    """Réglages du football."""
    with open("configs/football.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)["actions"]


def scene(etapes):
    """Trajectoire du ballon : étapes (x, y, images pour y aller), en mètres."""
    points = [np.array(etapes[0][:2], dtype=float)]
    for x, y, duree in etapes[1:]:
        depart = points[-1]
        for k in range(1, duree + 1):
            points.append(depart + (np.array([x, y]) - depart) * k / duree)
    ballon_m = np.array(points)
    n = len(ballon_m)
    positions = np.repeat(JOUEURS[None], n, axis=0)
    boites = np.empty((n, len(JOUEURS), 4))
    boites[..., 0] = positions[..., 0] * PX_PAR_M - 10
    boites[..., 1] = positions[..., 1] * PX_PAR_M - 60
    boites[..., 2:] = 20, 60
    return ballon_m, ballon_m * PX_PAR_M, positions, boites


def analyser_scene(etapes, reglages, sans_tir=False):
    """Possessions et actions d'une scène, ballon toujours bien vu. `sans_tir` : avis du réseau."""
    ballon_m, ballon_px, positions, boites = scene(etapes)
    vu = np.ones(len(ballon_m), dtype=bool)
    cassure = cassures(ballon_px, taille_pres_du_ballon(boites, ballon_px))
    distances = distances_ballon(boites, ballon_px)
    liste = possessions(distances, cassure, vu, EQUIPES, positions, FPS, reglages)
    sens = sens_attaque(positions, EQUIPES, TERRAIN[0])
    refuses = set(liste) if sans_tir else ()
    suite = (vu, sens, TERRAIN, FPS, reglages)
    return liste, actions(liste, EQUIPES, positions, ballon_m, *suite, refuses=refuses)


def test_distance_en_tailles_de_joueur():
    """Nulle dans la boîte, 1 à une hauteur de joueur du bord, NaN sans ballon."""
    boites = np.tile(np.array([[[0.0, 0.0, 20.0, 60.0]]]), (3, 1, 1))
    ballon = np.array([[10.0, 50.0], [80.0, 50.0], [np.nan, np.nan]])
    distances = distances_ballon(boites, ballon)
    assert distances[0, 0] == 0
    assert distances[1, 0] == pytest.approx(1.0)
    assert np.isnan(distances[2, 0])


def test_cassure_au_moment_de_la_frappe():
    """Ballon arrêté puis lancé : le changement de vitesse est le plus fort à la frappe."""
    ballon = np.zeros((40, 2))
    ballon[20:, 0] = np.arange(20) * 12.0
    force = cassures(ballon, np.full(40, 60.0))
    assert abs(int(force.argmax()) - 20) <= 1
    assert force.max() == pytest.approx(12 / 60, rel=0.1)
    assert force[5] == pytest.approx(0, abs=1e-9)


def test_ballon_peu_sur_ignore():
    """Seuil relatif : une vidéo où le détecteur est moins sûr garde ses bonnes images."""
    confiances = np.r_[np.full(50, 0.4), np.full(50, 0.05), np.zeros(20)]
    vu = ballon_sur(confiances)
    assert vu[:45].all()
    assert not vu[55:].any()


def test_passe_reussie_puis_perdue(reglages):
    """Du gardien à son joueur, puis de ce joueur à un adversaire."""
    etapes = [(5, 34), (5, 34, 25), (40, 30, 40), (40, 30, 25), (60, 40, 25), (60, 40, 25)]
    liste, trouvees = analyser_scene(etapes, reglages)
    assert [joueur for _, _, joueur in liste] == [0, 1, 2]
    passes = [a for a in trouvees if a["type"] == "passe"]
    assert [(a["joueur"], a["receveur"], a["reussie"]) for a in passes] == [
        (0, 1, True),
        (1, 2, False),
    ]
    assert passes[0]["longueur_m"] == pytest.approx(35.2, abs=0.5)
    assert abs(passes[0]["image"] - 25) <= 4
    au_ballon = equipe_en_possession(liste, EQUIPES, 141, FPS)
    assert au_ballon[45] == 0  # pendant la passe, le ballon reste à l'équipe
    assert au_ballon[-1] == 1


def test_ballon_qui_passe_a_cote(reglages):
    """Un ballon qui file devant un adversaire sans changer de vitesse n'est pas à lui."""
    # Du joueur 1 au joueur 3 en ligne droite, le joueur 2 est loin ; puis tout près du trajet
    etapes = [(40, 30), (40, 30, 25), (80, 50, 40)]
    liste, _ = analyser_scene(etapes, reglages)
    assert [joueur for _, _, joueur in liste] == [1]


def test_tir_vers_le_but(reglages):
    """Frappe rapide dans l'axe du but adverse ; vers l'aile ou refusée par le réseau, non."""
    # Joueur 2 (équipe 1, attaque vers x = 0) déplacé au point de penalty
    joueurs = JOUEURS.copy()
    JOUEURS[2] = 16.0, 34.0
    try:
        _, tir = analyser_scene([(16, 34), (16, 34, 25), (-2, 35, 20)], reglages)
        _, centre = analyser_scene([(16, 34), (16, 34, 25), (-2, 35, 20)], reglages, sans_tir=True)
        _, aile = analyser_scene([(16, 34), (16, 34, 25), (4, 5, 25)], reglages)
    finally:
        JOUEURS[:] = joueurs
    assert [a["type"] for a in tir if a["type"] in ("tir", "passe")] == ["tir"]
    assert not [a for a in aile + centre if a["type"] == "tir"]


def test_sortie_comptee_une_fois():
    """Le ballon qui roule derrière la ligne ne sort qu'une fois."""
    ballon = np.full((200, 2), 30.0)
    ballon[50:60, 1] = 69.0
    ballon[70:90, 1] = 70.0
    ballon[180:190, 0] = -2.0
    assert sorties(ballon, np.ones(200, bool), TERRAIN, FPS) == [50, 180]


def test_une_sortie_par_arret_de_jeu():
    """Le ballon ramassé derrière la ligne et celui au fond des filets ne sortent pas."""
    liste = [(0, 20, 1), (200, 210, 2), (300, 310, 3)]
    assert une_par_arret([120, 50, 205, 250, 320], liste) == [50, 250, 320]
    assert une_par_arret([50, 250, 320], liste, buts=[310]) == [50, 250]


def test_sens_attaque():
    """L'équipe dont le gardien est à gauche attaque vers la droite."""
    positions = np.repeat(JOUEURS[None], 5, axis=0)
    assert sens_attaque(positions, EQUIPES, 105.0) == {0: 1, 1: -1}
    assert sens_attaque(positions, 1 - EQUIPES, 105.0) == {1: 1, 0: -1}


def test_suites_reunit_les_trous_courts():
    """Un trou de 2 images au milieu d'une possession est accepté si on le demande."""
    porteurs = np.array([PERSONNE, 3, 3, PERSONNE, PERSONNE, 3, 1])
    assert suites(porteurs) == [(1, 2, 3), (5, 5, 3), (6, 6, 1)]
    assert suites(porteurs, trou=3) == [(1, 5, 3), (6, 6, 1)]


def test_possession_impossible_retiree():
    """Le ballon ne fait pas 40 m en 3 images : la possession la plus courte est fausse."""
    positions = np.repeat(JOUEURS[None], 100, axis=0)
    liste = [(0, 30, 1), (33, 37, 3), (60, 90, 2)]
    assert sans_impossibles(liste, positions, FPS, 35.0) == [(0, 30, 1), (60, 90, 2)]
    lente = [(0, 30, 1), (90, 95, 3)]
    assert sans_impossibles(lente, positions, FPS, 35.0) == lente


def test_valeur_d_une_passe():
    """Deux adversaires éliminés sur trois, passeur pressé à 2 m ; en arrière, personne."""
    adversaires = np.array([[42.0, 30.0], [55.0, 40.0], [90.0, 34.0], [np.nan, np.nan]])
    depart, arrivee = np.array([40.0, 30.0]), np.array([70.0, 34.0])
    valeur = valeur_passe(depart, arrivee, adversaires, 1, TERRAIN)
    assert valeur == {"elimines": 2, "progressive": True, "pression_m": 2.0}
    retour = valeur_passe(depart, arrivee, adversaires, -1, TERRAIN)
    assert (retour["elimines"], retour["progressive"]) == (0, False)


def test_remise_en_jeu(reglages):
    """La place du passeur suffit ; l'équipe attaque vers la droite."""

    def genre(x, y, pause_s, adversaires=((60.0, 30.0), (70.0, 34.0))):
        place, autres = np.array([x, y]), np.array(adversaires)
        return remise_en_jeu(place, pause_s, autres, 1, TERRAIN, reglages["remises"])

    assert genre(50.0, -1.2, 1.0) == "touche"
    assert genre(50.0, 0.3, 9.0) is None  # joueur qui longe la ligne
    assert genre(50.0, -0.2, 9.0) == "touche"  # sur la ligne, après un arrêt de jeu
    assert genre(50.0, -0.2, 1.0) is None  # ballon contrôlé au ras de la ligne
    assert genre(104.5, 67.5, 12.0) == "corner"
    assert genre(104.5, 67.5, 1.0) is None  # ballon joué près du coin
    assert genre(0.5, 67.5, 12.0) is None  # coin de son propre camp
    assert genre(4.0, 30.0, 12.0) == "six_metres"
    assert genre(4.0, 30.0, 12.0, ((10.0, 30.0), (12.0, 34.0))) is None  # adversaires trop près
    # Deux attaquants juste derrière la ligne de la surface, à l'erreur de position près
    assert genre(4.0, 30.0, 12.0, ((15.8, 30.0), (15.9, 40.0))) == "six_metres"


def test_sortie_deduite_de_la_touche(reglages):
    """Le ballon n'est jamais vu dehors, mais la touche dit qu'il y était."""
    n = 400
    positions = np.repeat(JOUEURS[None], n, axis=0)
    positions[:, 2] = 60.0, -1.0  # il fait la touche
    ballon_m = np.full((n, 2), 30.0)
    liste = [(0, 50, 1), (250, 300, 2), (330, 399, 3)]
    sens = sens_attaque(positions, EQUIPES, TERRAIN[0])
    vu = np.zeros(n, dtype=bool)
    trouvees = actions(liste, EQUIPES, positions, ballon_m, vu, sens, TERRAIN, FPS, reglages)
    sortie = [a for a in trouvees if a["type"] == "sortie"]
    assert [a["image"] for a in sortie] == [95]
    assert sortie[0]["depart"].tolist() == [60.0, -1.0]
    passes = [a for a in trouvees if a["type"] == "passe"]
    assert [(a["remise"], a["receveur"], a["reussie"]) for a in passes] == [
        (None, None, False),  # passe de 37 m sortie en touche
        ("touche", 3, True),
    ]


def test_touche_vue_au_ballon_au_dessus_de_la_tete(reglages):
    """Lanceur vu 30 cm dans le terrain : seul le geste dit que c'est une touche."""
    n = 400
    positions = np.repeat(JOUEURS[None], n, axis=0)
    positions[:, 2] = 60.0, 0.3
    ballon_m = np.full((n, 2), 30.0)
    geste = (250, 300, 2)
    liste = avec_touches([(0, 50, 1), (240, 260, 1), (330, 399, 3)], [geste])
    assert liste == [(0, 50, 1), geste, (330, 399, 3)]
    sens = sens_attaque(positions, EQUIPES, TERRAIN[0])
    reste = (EQUIPES, positions, ballon_m, np.zeros(n, dtype=bool), sens, TERRAIN, FPS, reglages)
    remises = [a["remise"] for a in actions(liste, *reste) if a["type"] == "passe"]
    assert "touche" not in remises
    remises = [a["remise"] for a in actions(liste, *reste, [geste]) if a["type"] == "passe"]
    assert remises[-1] == "touche"


def test_sorties_revues_par_le_reseau():
    note = np.zeros(1000)
    note[[130, 500, 700]] = 0.5, 0.4, 0.4
    note[320] = 0.05
    reglages = {"sortie": 0.15, "sortie_min": 0.1, "sortie_ecart_s": 2.0}
    # 100 est ramenée à 130, 300 n'est pas confirmée, 500 est ajoutée, un joueur a le ballon à 700
    assert revoir_sorties([100, 300], note, [(690, 710, 0)], 25.0, reglages) == [130, 500]


def test_sortie_datee_du_dernier_joueur():
    liste = [(0, 90, 1), (300, 320, 3)]
    # Revu dehors 6 s après la passe ; 1 s après ; pendant la possession ; avant toute possession
    assert dater_sorties([240, 115, 310], liste, 62) == [152, 115, 310]
    assert dater_sorties([5], [(10, 20, 1)], 62) == [5]


def test_touche_impossible_juste_apres_un_autre_joueur():
    liste = [(0, 90, 1), (100, 130, 2), (300, 320, 3)]
    # Ballon aérien contrôlé 1 s après la passe, puis vraie touche 5 s après
    touches = [(105, 115, 2), (180, 215, 2)]
    assert touches_possibles(touches, liste, FPS) == [(180, 215, 2)]
    assert touches_possibles([(5, 10, 2)], [], FPS) == [(5, 10, 2)]


def test_ballon_lance_d_une_touche_ne_sort_pas_en_vol(reglages):
    n = 400
    positions = np.repeat(JOUEURS[None], n, axis=0)
    positions[:, 2] = 60.0, -0.3
    ballon_m = np.full((n, 2), 30.0)
    ballon_m[310:320] = 60.0, -2.0  # en l'air, il paraît derrière la ligne
    vu, geste = np.ones(n, dtype=bool), (250, 300, 2)
    liste = [(0, 50, 1), geste, (330, 399, 3)]
    sens = sens_attaque(positions, EQUIPES, TERRAIN[0])
    reste = (EQUIPES, positions, ballon_m, vu, sens, TERRAIN, FPS, reglages)
    dehors = [a["image"] for a in actions(liste, *reste, [geste]) if a["type"] == "sortie"]
    assert len(dehors) == 1 and dehors[0] < 250


def test_une_touche_vers_le_but_n_est_pas_un_tir(reglages):
    n = 400
    positions = np.repeat(JOUEURS[None], n, axis=0)
    positions[:, 2] = 20.0, -0.3
    ballon_m = np.repeat([[20.0, -0.3]], n, axis=0)
    ballon_m[300:340] = np.linspace([20.0, -0.3], [1.0, 34.0], 40)  # lancé droit vers le but
    liste = [(0, 50, 1), (250, 300, 2), (345, 399, 0)]
    sens = sens_attaque(positions, EQUIPES, TERRAIN[0])
    reste = (EQUIPES, positions, ballon_m, np.ones(n, dtype=bool), sens, TERRAIN, FPS, reglages)
    assert "tir" not in [a["type"] for a in actions(liste, *reste, [liste[1]])]


def test_but_deduit_de_l_engagement(reglages):
    """Tir à l'image 100, puis tout le monde dans son camp et l'équipe 1 au centre à 1000."""
    equipes = np.repeat([0, 1], 8)
    jeu = np.column_stack([np.r_[np.full(8, 80.0), np.full(8, 90.0)], np.linspace(5, 60, 16)])
    place = np.column_stack([np.r_[np.full(8, 40.0), np.full(8, 65.0)], np.linspace(5, 60, 16)])
    place[8] = 53.0, 34.0
    positions = np.repeat(jeu[None], 1200, axis=0)
    positions[950:1001] = place
    sens = {0: 1, 1: -1}
    assert engagements(positions, equipes, sens, TERRAIN, FPS, reglages["engagement"]) == [
        (1000, 1)
    ]
    tir = {"type": "tir", "image": 100, "equipe": 0, "joueur": 3, "depart": jeu[3]}
    absent = np.full((1200, 2), np.nan)
    suite = (sens, TERRAIN, FPS, reglages)
    trouves = buts([tir], equipes, positions, absent, *suite)
    assert [(b["image"], b["equipe"], b["joueur"]) for b in trouves] == [(100, 0, 3)]
    # Tir non vu : le but est là quand même, sans buteur
    trouves = buts([], equipes, positions, absent, *suite)
    assert [(b["image"], b["joueur"]) for b in trouves] == [(1000 - 31 * FPS, None)]
    # Ballon vu dans le but : il date le but
    filets = absent.copy()
    filets[[20, 130, 300]] = 104.0, 35.0
    trouves = buts([], equipes, positions, filets, *suite)
    assert [(b["image"], b["joueur"]) for b in trouves] == [(20, None)]
    filets[20] = np.nan
    assert buts([], equipes, positions, filets, *suite)[0]["image"] == 130
    assert buts([tir], equipes, positions, filets, *suite)[0]["joueur"] == 3
    # Un but est aussi un tir, même si personne n'a vu la frappe
    trouvees = actions([], equipes, positions, absent, np.zeros(1200, bool), *suite)
    assert [(a["type"], a["image"]) for a in trouvees] == [("tir", 225), ("but", 225)]
    # Frappe refusée par le réseau : le but prouve que c'était un tir
    liste = [(90, 100, 3), (110, 115, 4)]
    avis = {"lances": {liste[0]}, "tirs": {liste[0]}, "refuses": {liste[0]}}
    trouvees = actions(liste, equipes, positions, absent, np.zeros(1200, bool), *suite, **avis)
    assert [(a["type"], a["image"], a["joueur"]) for a in trouvees] == [
        ("tir", 100, 3),
        ("but", 100, 3),
    ]
    sans_but = actions(
        liste, equipes, positions[:500], absent[:500], np.zeros(500, bool), *suite, **avis
    )
    assert "tir" not in [a["type"] for a in sans_but]
    # Engagement au début de l'extrait : coup d'envoi, pas un but
    assert buts([], equipes, positions[940:], absent[940:], *suite) == []


def test_tir_deduit_du_six_metres(reglages):
    """L'équipe 0 perd le ballon à 15 m du but, le gardien adverse joue un six mètres."""
    positions = np.repeat(JOUEURS[None], 600, axis=0)
    positions[:, 1] = 90.0, 34.0
    liste = [(80, 100, 1), (500, 520, 3)]
    genres = [None, "six_metres"]
    passe = {"type": "passe", "image": 100, "equipe": 0}
    autour = (EQUIPES, positions, {0: 1, 1: -1}, TERRAIN, FPS, reglages)
    trouvees = tirs_deduits(liste, genres, [passe], *autour)
    assert [(a["type"], a["image"], a["joueur"], a["deduit"]) for a in trouvees] == [
        ("tir", 100, 1, True)
    ]
    refuses = {(80, 100, 1)}  # le réseau y voit un centre
    assert tirs_deduits(liste, genres, [passe], *autour, refuses) == [passe]
    # Tir déjà vu, ou dernière action loin du but : rien à ajouter
    tir = {"type": "tir", "image": 100, "equipe": 0}
    assert tirs_deduits(liste, genres, [tir], *autour) == [tir]
    positions[:, 1] = 60.0, 34.0
    assert tirs_deduits(liste, genres, [passe], *autour) == [passe]


def test_tir_deduit_du_ballon_garde_par_la_defense(reglages):
    """Attaque à 15 m du but, puis le gardien garde le ballon 8 s dans sa surface : tir arrêté."""
    positions = np.repeat(JOUEURS[None], 600, axis=0)
    positions[:, 1] = 90.0, 34.0
    autour = (EQUIPES, positions, {0: 1, 1: -1}, TERRAIN, FPS, reglages)
    longue, courte = [(80, 100, 1), (120, 300, 3)], [(80, 100, 1), (120, 180, 3)]
    assert [a["image"] for a in tirs_deduits(longue, [None, None], [], *autour)] == [100]
    assert tirs_deduits(courte, [None, None], [], *autour) == []  # relancé aussitôt
    positions[:, 3] = 80.0, 34.0
    assert tirs_deduits(longue, [None, None], [], *autour) == []  # hors de sa surface
