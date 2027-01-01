"""Tests de l'avis des joueurs sur le ballon, sur des déplacements et des réseaux inventés."""

import numpy as np
import torch

import run
from vision.modules.ballon import avis_joueurs
from vision.modules.ballon.avis_joueurs import (
    FENETRE,
    HAUTEURS,
    PLACES,
    Devin,
    choisir_places,
    corriger_confiances,
    log_densite,
    mesurer,
    noter_candidats,
    peser_hauteurs,
    place_retenue,
    places_possibles,
    reperer_immobiles,
)

TERRAIN = (105.0, 68.0)


class SurLePremier(torch.nn.Module):
    """Faux réseau : le ballon est toujours aux pieds du joueur de la première place."""

    def __init__(self):
        super().__init__()
        self.rien = torch.nn.Parameter(torch.zeros(1))

    def forward(self, mesures, presents):
        poids = torch.full(presents.shape, -50.0)
        poids[..., 0] = 0.0
        return poids, torch.zeros(*presents.shape, 2), torch.ones(presents.shape)


def joueurs(n, m=4):
    """Joueur j à (10 + 20 j, 30), qui avance de 4 cm par image."""
    positions = np.zeros((n, m, 2), np.float32)
    positions[..., 0] = 10 + 20 * np.arange(m) + 0.04 * np.arange(n)[:, None]
    positions[..., 1] = 30
    return positions


def test_choisir_places_garde_les_joueurs_les_plus_presents():
    positions = joueurs(FENETRE, 30)
    positions[10:, 3] = np.nan
    positions[:, 7] = np.nan
    places, cotes = choisir_places(positions, np.arange(30) % 2)
    assert places.shape == (FENETRE, PLACES, 2)
    assert np.isfinite(places).all()  # assez de joueurs toujours là : le 3 et le 7 restent dehors
    assert not np.isin(positions[0, [3, 7], 0], places[0, :, 0]).any()
    assert cotes[0] == 0 and cotes[1] == 1


def test_mesurer_vitesse_et_absents():
    positions = joueurs(10, 2)
    positions[:, 1] = np.nan
    mesures, presents = mesurer(positions, np.array([0, 1]))
    assert presents[:, 0].all() and not presents[:, 1].any()
    assert np.allclose(mesures[1:-1, 0, 2], 0.04 * 5 / 5, atol=1e-4)  # 0,2 m/s, divisé par 5
    assert (mesures[:, 1, :6] == 0).all()
    assert (mesures[:, 0, 6] == 1).all() and (mesures[:, 1, 6] == -1).all()


def test_devin_est_une_densite():
    torch.manual_seed(0)
    places, cotes = choisir_places(joueurs(FENETRE), np.array([0, 0, 1, 1]))
    mesures, presents = mesurer(places, cotes)
    with torch.no_grad():
        bosses = Devin().eval()(torch.from_numpy(mesures)[None], torch.from_numpy(presents)[None])
    bosses = [b[0, 50] for b in bosses]
    x, y = torch.meshgrid(torch.arange(-200, 300.0), torch.arange(-200, 300.0), indexing="ij")
    grille = torch.stack([x, y], dim=-1)
    total = log_densite(bosses, torch.from_numpy(places[50]), grille).exp().sum()
    assert 0.95 < float(total) < 1.02


def test_noter_candidats_prefere_le_ballon_pres_du_joueur_designe():
    n = 1000  # 40 s : plusieurs fenêtres
    positions = joueurs(n)
    points = [np.array([[*positions[t, 0]], [90.0, 5.0]]) for t in range(n)]
    points[7] = np.zeros((0, 2))
    notes = noter_candidats(SurLePremier(), positions, np.array([0, 0, 1, 1]), points, 25, TERRAIN)
    assert [len(x) for x in notes] == [0 if t == 7 else 2 for t in range(n)]
    pleines = np.array([x for x in notes if len(x)])
    assert (pleines[:, 0] > -2.5).all() and (pleines[:, 1] < -15).all()


def test_noter_candidats_sur_un_autre_terrain_et_un_court_extrait():
    positions = joueurs(30) * np.array([100 / 105, 64 / 68], np.float32)
    points = [positions[t, :1].copy() for t in range(30)]
    notes = noter_candidats(
        SurLePremier(), positions, np.array([0, 0, 1, 1]), points, 50, (100.0, 64.0)
    )
    assert min(x[0] for x in notes) > -2.5


def test_noter_candidats_sans_joueur_ne_dit_rien():
    points = [np.array([[10.0, 10.0]])] * 5
    vides = np.full((5, 2, 2), np.nan, np.float32)
    notes = noter_candidats(SurLePremier(), vides, np.array([0, 1]), points, 25, TERRAIN)
    assert np.isnan(np.concatenate(notes)).all()
    notes = noter_candidats(SurLePremier(), vides[:, :0], np.zeros(0), points, 25, TERRAIN)
    assert np.isnan(np.concatenate(notes)).all()


def test_corriger_confiances():
    reglages = {"poids": 1.0, "neutre": -6.0, "malus_max": 4.0, "bonus_max": 2.5}
    avant = np.array([0.5, 0.5, 0.5, 0.5, 0.0])
    notes = np.array([-6.0, -2.0, -30.0, np.nan, -2.0])
    apres = corriger_confiances(avant, notes, **reglages)
    attendu = 1 / (1 + np.exp([0.0, -2.5, 4.0, 0.0]))
    assert np.allclose(apres[:4], attendu)
    assert 0 < apres[4] < 0.05


def test_corriger_confiances_menage_un_ballon_net():
    reglages = {"poids": 1.0, "neutre": -7.0, "malus_max": 4.0, "bonus_max": 2.5}
    avant, notes = np.array([0.8, 0.4, 0.8]), np.array([-30.0, -30.0, -2.0])
    apres = corriger_confiances(avant, notes, **reglages, nets=avant > 0.5)
    sans = corriger_confiances(avant, notes, **reglages)
    assert np.isclose(apres[0], 0.8) and sans[0] < 0.1
    assert np.allclose(apres[1:], sans[1:]) and apres[2] > 0.95


def test_places_possibles_et_hauteur_retenue():
    camera, hauteur = np.array([50.0, 100.0]), 10.0
    # Ballon à 2,2 m au-dessus de (50, 40) : il se projette au sol bien plus loin de la caméra
    loin = 60 / (1 - 2.2 / hauteur)
    places = places_possibles(np.array([[0.0, -1.0]]), np.array([1 / loin]), camera, hauteur)
    assert places.shape == (1, len(HAUTEURS), 2)
    assert np.allclose(places[0, 0], [50, 100 - loin])
    assert np.allclose(places[0, 4], [50, 40])
    assert np.isnan(places[0, HAUTEURS > hauteur]).all()  # regard vers le sol, sous la caméra

    notes = np.where(np.isfinite(places[..., 0]), -14.0, np.nan)
    notes[0, 4] = -3.0  # un joueur juste dessous
    pesees = peser_hauteurs(notes, 0.3, 4.0)
    assert np.isclose(np.exp(peser_hauteurs(np.zeros_like(notes), 0.3, 4.0)).sum(), 1)
    assert np.allclose(place_retenue(pesees, places, 0.5)[0], [50, 40])
    notes[0, 0] = -3.0  # aussi plausible au sol : il y reste
    assert np.isnan(place_retenue(peser_hauteurs(notes, 0.3, 4.0), places, 0.5)).all()


def test_places_possibles_au_dessus_de_l_horizon():
    places = places_possibles(np.array([[0.0, -1.0]]), np.array([-0.01]), np.zeros(2), 8.5)
    connues = np.isfinite(places[0, :, 0])
    assert (connues == (HAUTEURS > 8.5)).all()


def test_reperer_immobiles():
    fixe, mobile = [100.0, 100, 8, 8, 0.9], [300.0, 50, 8, 8, 0.9]
    candidats = [np.array([fixe, [300.0 + 5 * t, *mobile[1:]]]) for t in range(30)]
    candidats[29] = np.zeros((0, 5))
    immobiles = reperer_immobiles(candidats, pas=10, rayon_px=6.0)
    assert all(im.tolist() == [True, False] for im in immobiles[:19])
    assert immobiles[19].tolist() == [False, False]  # rien à l'image 29
    assert len(immobiles[29]) == 0


def scene(monkeypatch, ballons):
    """60 images : 4 joueurs alignés à y = 30 m, caméra à 9 m de haut derrière la touche."""
    monkeypatch.setattr(avis_joueurs, "charger_modele", lambda chemin: SurLePremier())
    monkeypatch.setattr(run, "situer_camera", lambda *args: (np.array([52.5, 90.0]), 9.0))
    y, x = np.mgrid[0:680, 0:1050] / 10
    pistes = np.array([[100.0 + 200 * j, 260, 20, 40, j, 0.9, 0] for j in range(4)])
    images = [
        {
            "numero": t,
            "pistes": pistes.copy(),
            "roles": np.array([0, 0, 1, 1]),
            "candidats_ballon": np.array(ballons, dtype=float),
        }
        for t in range(60)
    ]
    reglages = {"modele": "x", "poids": 1.0, "neutre": -6.0, "malus_max": 4.0, "bonus_max": 2.5}
    reglages["en_l_air"] = {"part": 0.3, "echelle_m": 4.0, "marge": 0.5}
    reglages["arret"] = {"perte": 4.0, "conf": 0.1, "marge": 0.3}
    reglages["net"] = {"conf": 0.5, "pas": 10, "rayon_px": 6.0, "bord_m": 1.0}
    cfg = {
        "terrain": {"longueur_m": 105.0, "largeur_m": 68.0},
        "ballon": {"avis_joueurs": reglages},
    }
    return images, cfg, np.dstack([x, y]).astype(np.float32)


def test_ecouter_joueurs_change_la_confiance_des_candidats(monkeypatch):
    ballons = [[106.0, 292, 8, 8, 0.4], [900.0, 40, 8, 8, 0.4], [900.0, 40, 8, 8, 0.8]]
    images, cfg, table = scene(monkeypatch, ballons)
    corriges = run.ecouter_joueurs(images, cfg, table, 25)
    confiances = np.array([c[:, 4] for c in corriges])
    assert (images[0]["candidats_ballon"] == ballons).all()  # le détecteur garde la sienne
    assert (confiances[:, 0] > 0.8).all() and (confiances[:, 1] < 0.05).all()
    assert np.allclose(confiances[:, 2], 0.8)  # net, sur le terrain : rien à perdre
    assert cfg["ballon"]["avis_joueurs"]["modele"] == "x"  # la config n'est pas modifiée


def test_ecouter_joueurs_ne_menage_pas_un_ballon_de_reserve(monkeypatch):
    images, cfg, table = scene(monkeypatch, [[900.0, 40, 8, 8, 0.8]])
    corriges = run.ecouter_joueurs(images, cfg, table - np.array([0, 8.0], np.float32), 25)
    assert all(c[0, 4] < 0.2 for c in corriges)  # y = -3 m


def test_rendre_confiances():
    bruts = [np.array([[10.0, 10, 8, 8, 0.05], [90.0, 10, 8, 8, 0.4]]), np.zeros((0, 5))]
    vu, relie = np.array([10.0, 10, 8, 8, 0.7]), np.array([50.0, 10, 8, 8, 0.0])
    rendue = run.rendre_confiances({100: (vu, False), 101: (relie, True)}, [100, 101], bruts)
    assert rendue[100][0].tolist() == [10, 10, 8, 8, 0.05] and not rendue[100][1]
    assert rendue[101][0].tolist() == relie.tolist() and rendue[101][1]


def test_sol_ballon_ramene_un_ballon_de_la_tete_sous_le_joueur(monkeypatch):
    # Joueur de la place 0 en (11, 30). Vu d'une caméra à 9 m, un ballon à 1,7 m au-dessus de lui
    # se projette plus loin sur la même ligne.
    camera, pied = np.array([52.5, 90.0]), np.array([11.0, 30.0])
    vu = camera + (pied - camera) / (1 - 1.7 / 9)
    images, cfg, table = scene(monkeypatch, [[vu[0] * 10 - 4, vu[1] * 10 - 8, 8, 8, 0.9]])
    run.ecouter_joueurs(images, cfg, table, 25)
    for im in images:
        im["ballon"] = im["candidats_ballon"][0]
    assert np.linalg.norm(run.sol_ballon(images, table)[30] - pied) < 1.5
    images[30]["ballon_interpole"] = True
    images[31]["appui_ballon"] = np.array([500.0, 400.0])  # posé ailleurs par une autre étape
    au_sol = run.sol_ballon(images, table)
    assert np.allclose(au_sol[30], vu, atol=0.2) and np.allclose(au_sol[31], [50, 40], atol=0.2)


def test_ecouter_joueurs_sans_les_deux_equipes_ne_change_rien():
    images = [
        {
            "numero": 0,
            "pistes": np.array([[100.0, 260, 20, 40, 1, 0.9, 0]]),
            "roles": np.array([0]),
            "candidats_ballon": np.array([[106.0, 292, 8, 8, 0.4]]),
        }
    ]
    cfg = {"terrain": {"longueur_m": 105.0, "largeur_m": 68.0}, "ballon": {}}
    assert run.ecouter_joueurs(images, cfg, None, 25)[0][0, 4] == 0.4
