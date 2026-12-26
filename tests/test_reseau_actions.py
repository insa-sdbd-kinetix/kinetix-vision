"""Tests du réseau d'actions : entrées, lecture des notes et entraînement, sur un jeu fabriqué."""

import numpy as np
import pytest
import torch

from entrainement.actions_match import assembler, augmenter, auteurs, cibles, entrainer
from vision.modules.actions.actions import actions, sens_attaque, taille_pres_du_ballon
from vision.modules.actions.reseau import (
    FENETRE,
    GENRES,
    VOISINS,
    ReseauActions,
    charger_reseau,
    fenetre,
    lire_actions,
    noter,
    preparer,
    sommets,
    suite_de_joueurs,
    touches_de_balle,
)

TERRAIN = (105.0, 68.0)
RANG = {genre: k for k, genre in enumerate(GENRES)}
REGLAGES = {
    "lance": 0.3,
    "conduite": 0.3,
    "defense": 0.35,
    "tir": 0.4,
    "portee": 2.0,
    "tir_max_m": 40.0,
    "tir_min": 0.05,
}


def jeu(n=500, joueurs=6):
    """Tableaux de `analyser` : joueurs alignés, ballon qui va du premier au dernier."""
    x = np.linspace(20, 80, joueurs)
    positions = np.tile(np.stack([x, np.full(joueurs, 30.0)], -1), (n, 1, 1))
    boites = np.concatenate([positions * 20, np.tile([20.0, 50.0], (n, joueurs, 1))], -1)
    ballon = np.stack([np.linspace(20, 80, n), np.full(n, 30.0)], -1)
    return {
        "images": np.arange(n),
        "equipes": np.arange(joueurs) % 2,
        "boites": boites,
        "positions": positions,
        "ballon_px": ballon * 20 + [10, 45],
        "ballon_m": ballon,
        "confiances": np.full(n, 0.8),
        "interpole": np.zeros(n, dtype=bool),
    }


def entrees(t):
    sens = sens_attaque(t["positions"], t["equipes"], TERRAIN[0])
    taille = taille_pres_du_ballon(t["boites"], t["ballon_px"])
    return sens, taille, preparer(t, sens, taille, TERRAIN)


def test_entrees_sans_trou_meme_si_ballon_ou_joueur_absent():
    t = jeu()
    t["ballon_px"][100:150] = np.nan
    t["ballon_m"][100:150] = np.nan
    t["boites"][200:220, 2] = np.nan
    t["positions"][200:220, 2] = np.nan
    _, _, (joueurs, ballon, distances) = entrees(t)
    assert all(np.isfinite(v).all() for v in (joueurs, ballon, distances))
    assert joueurs[210, 2].tolist() == [0.0] * joueurs.shape[-1]  # absent
    assert ballon[120, 0] == 0 and ballon[90, 0] == 1
    assert (distances[100:150] == 99).all()


@pytest.mark.parametrize("n", [50, FENETRE, 1000])
def test_notes_pour_toute_longueur_d_extrait(n):
    _, _, (joueurs, ballon, distances) = entrees(jeu(n))
    genres, qui = noter(ReseauActions().eval(), joueurs, ballon, distances)
    assert genres.shape == (n, len(GENRES)) and qui.shape == (n, 6)
    assert np.allclose(qui.sum(axis=1), 1, atol=1e-3)


def test_fenetre_garde_les_plus_proches():
    _, _, (joueurs, ballon, distances) = entrees(jeu(500, 14))
    x, _, rangs = fenetre(joueurs, ballon, distances, 0)
    assert x.shape[1] == len(rangs) == VOISINS
    assert 0 in rangs and 13 not in rangs  # le ballon n'arrive au 14e qu'à la fin


def test_sommets_un_seul_par_action():
    notes = np.exp(-0.5 * ((np.arange(100)[:, None] - [30, 60]) / 4.0) ** 2) @ [0.9, 0.25]
    assert sommets(notes, 0.3).tolist() == [30]
    assert sommets(notes, 0.2).tolist() == [30, 60]


def test_suite_de_joueurs_corrige_un_contact_douteux():
    """Le joueur 0 conduit puis lance : l'adversaire à côté, à peine mieux noté, est écarté."""
    contacts = [(0, "lance"), (40, "conduite"), (60, "lance"), (100, "conduite")]
    parts = np.array([[0.05, 0.05, 0.9], [0.9, 0.1, 0], [0.45, 0.55, 0], [0.05, 0.05, 0.9]])
    assert suite_de_joueurs(contacts, parts, np.array([0, 1, 0])).tolist() == [2, 0, 0, 2]
    assert suite_de_joueurs([], np.zeros((0, 3)), np.array([0, 1, 0])).tolist() == []


def test_suite_de_joueurs_garde_une_recuperation_nette():
    """L'adversaire est nettement mieux noté que l'équipier : le ballon a changé de camp."""
    contacts = [(0, "lance"), (40, "conduite"), (60, "lance")]
    parts = np.array([[0.9, 0.05, 0.05], [0.05, 0.3, 0.65], [0.05, 0.3, 0.65]])
    assert suite_de_joueurs(contacts, parts, np.array([0, 0, 1])).tolist() == [0, 2, 2]


def test_possessions_lues_dans_les_notes():
    n = 300
    genres, qui = np.zeros((n, len(GENRES))), np.zeros((n, 3))
    distances = np.full((n, 3), 0.1)
    for image, genre, joueur in ((50, "conduite", 0), (80, "lance", 0), (120, "conduite", 2)):
        genres[image, RANG[genre]] = 0.9
        qui[image - 2 : image + 3, joueur] = 1
    genres[150, RANG["conduite"]] = 0.9  # ballon trop loin de tout le monde
    qui[148:153, 1] = 1
    distances[148:153] = 5.0
    genres[200, RANG["lance"]] = genres[203, RANG["tir"]] = 0.9
    qui[198:203, 2] = 1
    *lues, refuses = touches_de_balle(genres, qui, distances, np.array([0, 1, 0]), REGLAGES)
    assert lues == [[(50, 80, 0), (120, 200, 2)], {(50, 80, 0), (120, 200, 2)}, {(120, 200, 2)}]
    assert refuses == {(50, 80, 0)}


def test_la_note_de_tir_suffit_a_une_frappe():
    """Ballon caché dans la surface : le tir est vu, pas le lancer."""
    genres, qui = np.zeros((200, len(GENRES))), np.ones((200, 1))
    genres[50, RANG["tir"]] = 0.9
    genres[150, RANG["lance"]] = 0.9
    lues = touches_de_balle(genres, qui, np.full((200, 1), 0.1), np.array([0]), REGLAGES)
    assert lues[0] == [(50, 50, 0), (150, 150, 0)] and lues[2] == {(50, 50, 0)}


def test_plusieurs_reseaux_dans_un_fichier(tmp_path):
    t = jeu(400)
    joueurs, ballon, distances = preparer(t, *entrees(t)[:2], TERRAIN)
    poids = [ReseauActions().state_dict() for _ in range(2)]
    notes = []
    for k, contenu in enumerate((poids[0], poids[1:], poids)):
        torch.save(contenu, tmp_path / f"{k}.pt")
        notes.append(noter(charger_reseau(tmp_path / f"{k}.pt"), joueurs, ballon, distances))
    for seul, autre, ensemble in zip(*notes, strict=True):
        assert np.allclose((seul + autre) / 2, ensemble, atol=1e-3)


def test_les_tirs_ont_leurs_propres_reseaux(tmp_path):
    t = jeu(400)
    joueurs, ballon, distances = preparer(t, *entrees(t)[:2], TERRAIN)
    for nom in ("a", "b"):
        torch.save(ReseauActions().state_dict(), tmp_path / f"{nom}.pt")
    assembler(tmp_path / "ab.pt", [tmp_path / "a.pt"], tirs=[tmp_path / "b.pt"])
    (genres_a, qui_a), (genres_b, _), (genres, qui) = (
        noter(charger_reseau(tmp_path / f"{nom}.pt"), joueurs, ballon, distances)
        for nom in ("a", "b", "ab")
    )
    attendu = genres_a.copy()
    attendu[:, RANG["tir"]] = genres_b[:, RANG["tir"]]
    assert not np.allclose(genres_a, genres_b, atol=1e-3)
    assert np.allclose(genres, attendu, atol=1e-3) and np.allclose(qui, qui_a, atol=1e-3)


def test_un_defenseur_ne_tire_pas_devant_son_but():
    """Le défenseur 1 est mieux noté que l'attaquant 0, mais il est à 95 m du but adverse."""
    n = 100
    genres, qui = np.zeros((n, len(GENRES))), np.tile([0.3, 0.7], (n, 1))
    genres[50, [RANG["lance"], RANG["tir"]]] = 0.9
    distances, du_but = np.full((n, 2), 0.1), np.tile([15.0, 95.0], (n, 1))
    lire = (genres, qui, distances, np.array([0, 1]), REGLAGES)
    assert touches_de_balle(*lire, du_but)[2] == {(50, 50, 0)}
    qui[:, 0] = 0  # personne d'autre près du ballon : un dégagement, pas un tir
    assert touches_de_balle(*lire, du_but)[1:3] == ({(50, 50, 1)}, set())


def test_cadence_ramenee_a_25_images_par_seconde(monkeypatch):
    t = jeu(1000)  # 20 s à 50 images par seconde
    sens, taille, _ = entrees(t)
    vues = []

    def fausses_notes(_, joueurs, ballon, distances):
        n = len(ballon)
        vues.append(n)
        genres, qui = np.zeros((n, len(GENRES))), np.zeros(distances.shape)
        genres[100, RANG["lance"]], qui[:, 0] = 0.9, 1
        genres[300, RANG["sortie"]] = 0.9
        return genres, qui

    monkeypatch.setattr("vision.modules.actions.reseau.noter", fausses_notes)
    liste, lances, *_, sortie = lire_actions(None, t, sens, taille, TERRAIN, 50.0, REGLAGES)
    assert vues == [500] and liste == [(200, 200, 0)] and lances == set(liste)
    assert len(sortie) == 1000 and sortie.argmax() == 600


def test_passes_du_reseau_meme_courtes_ou_manquees():
    """Avec le réseau, un lancer est une passe ; un contact sans lancer n'en est pas une."""
    import yaml

    with open("configs/football.yaml", encoding="utf-8") as fichier:
        reglages = yaml.safe_load(fichier)["actions"]
    t = jeu()
    liste = [(10, 20, 0), (60, 80, 2), (150, 160, 4), (300, 300, 4), (400, 410, 1)]
    lances = {liste[0], liste[2], liste[3]}
    sens = sens_attaque(t["positions"], t["equipes"], TERRAIN[0])
    reste = (t["equipes"], t["positions"], t["ballon_m"], np.ones(500, dtype=bool), sens)
    trouvees = actions(liste, *reste, TERRAIN, 25.0, reglages, (), lances)
    passes = [(a["image"], a["receveur"], a["reussie"]) for a in trouvees if a["type"] == "passe"]
    assert passes == [(20, 2, True), (160, None, True), (300, 1, False)]


def test_cibles_et_auteurs():
    evenements = [
        {"image": 50, "label": "PASS", "team": "left"},
        {"image": 200, "label": "OUT", "team": "left"},
    ]
    notes = cibles(evenements, 300)
    assert notes[50, RANG["lance"]] == 1 and 0 < notes[54, RANG["lance"]] < 1
    assert notes[200, RANG["sortie"]] == 1 and notes[70:, RANG["lance"]].max() == 0
    distances = np.tile([0.1, 0.4, 3.0], (300, 1))  # le plus proche est un adversaire
    qui = auteurs(evenements, distances, np.array(["right", "left", "left"]))
    assert qui[50] == 1 and qui[200] == -1 and (qui >= 0).sum() == 5


def test_entrainement_sans_les_videos_de_mesure(tmp_path):
    _, _, (joueurs, ballon, distances) = entrees(jeu(600))
    evenements = [{"image": k, "label": "PASS", "team": "left"} for k in range(50, 550, 100)]
    match = {"joueurs": joueurs, "ballon": ballon, "distances": distances}
    match["cibles"] = cibles(evenements, 600)
    match["auteurs"] = np.full(600, 1)
    x, y, _ = fenetre(joueurs, ballon, distances, 0)
    augmenter(x, y, np.random.default_rng(0))
    assert np.isfinite(x).all() and np.isfinite(y).all()
    np.savez(tmp_path / "118575_1_a.npz", **match)
    entrainer(tmp_path, tmp_path / "actions.pt", pas=2)
    assert (tmp_path / "actions.pt").exists()
    (tmp_path / "publics").mkdir()
    np.savez(tmp_path / "publics" / "J03WMX_1_0.npz", **match)
    suite = {"pas": 2, "publics": tmp_path / "publics", "pas_publics": 2}
    entrainer(tmp_path, tmp_path / "publics.pt", **suite)
    assembler(tmp_path / "tous.pt", [tmp_path / "actions.pt", tmp_path / "publics.pt"])
    assert len(charger_reseau(tmp_path / "tous.pt").reseaux) == 2
    np.savez(tmp_path / "117093_1_a.npz", **match)
    with pytest.raises(SystemExit):
        entrainer(tmp_path, tmp_path / "actions.pt", pas=2)
