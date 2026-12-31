"""Tests de l'entraînement du vérificateur de ballon, sur des candidats fabriqués."""

import numpy as np
import pytest
import torch

from entrainement.verificateur_ballon import (
    augmenter,
    ballons_poses,
    entrainer,
    exemples_annotes,
    exemples_suivis,
    poids_tirage,
    refuser_reserves,
)
from vision.modules.ballon.verificateur import COTE, Verificateur

JOUEUR = np.array([[500.0, 500.0, 30.0, 80.0, 0.9]])


def boite(x, y, confiance):
    """Candidat de 10 px centré en (x, y)."""
    return [x - 5, y - 5, 10, 10, confiance]


def cache_de_match(n=60):
    """Ballon bien vu qui avance, mal vu à l'image 21, et une chaussure faible à l'écart."""
    cache = {}
    for k in range(n):
        ballon = boite(100 + 5 * k, 200, 0.1 if k == 21 else 0.8)
        cache[k] = {
            "personnes": JOUEUR,
            "ballons": np.array([ballon, boite(300 + 7 * (k % 9), 50, 0.05)]),
        }
    return cache


def test_exemples_suivis():
    exemples = exemples_suivis(cache_de_match(), np.random.default_rng(0))
    assert (150.0, 200.0, 1) in exemples[10]
    assert any(y == 50 and vrai == 0 for _, y, vrai in exemples[10])
    # Ballon mal vu entre deux images sûres : gardé comme vrai, sans exiger la confiance
    assert exemples[21] == [(205.0, 200.0, 1)]


def test_exemples_annotes_suivent_l_annotation():
    cache = cache_de_match(8)
    exemples = exemples_annotes(cache, {4: (120.0, 200.0)}, np.random.default_rng(0))
    assert list(exemples) == [4]
    vrais = [ligne for ligne in exemples[4] if ligne[2] == 1]
    assert vrais == [(120.0, 200.0, 1)] and len(exemples[4]) > 1


def test_ballons_poses_au_lieu_de_la_reprise():
    y, x = np.mgrid[0:300, 0:400]
    table = np.dstack([x, y]) / 10.0
    pose = np.array([boite(100, 95, 0.1), boite(300, 200, 0.9)])
    cache = {k: {"ballons": pose} for k in range(100)}
    trouves = ballons_poses(cache, table, [(-999, 90, (10.0, 10.0)), (-999, 95, (39.0, 5.0))])
    assert list(trouves) == [90]
    assert all(lignes == [(100.0, 95.0, 1)] for lignes in trouves[90].values())


def test_tirage_equilibre():
    etiquettes = np.array([1, 0, 0, 0, 1, 1])
    sources = np.array(["match"] * 4 + ["pose"] * 2)
    poids = poids_tirage(etiquettes, sources)
    np.testing.assert_allclose(poids, [1, 1 / 3, 1 / 3, 1 / 3, 0.15, 0.15])


def test_videos_de_mesure_refusees():
    refuser_reserves(["118576", "F_20200220_1_0030_0060_0.npz"])
    with pytest.raises(SystemExit, match="F_20220220_1_1230"):
        refuser_reserves(["118576", "F_20220220_1_1230_1260_0.npz"])


def test_entrainement_de_bout_en_bout(tmp_path):
    rng = np.random.default_rng(0)
    for nom, source in (("a", "match"), ("b", "teamtrack"), ("a_valid", "match")):
        np.savez(
            tmp_path / f"{nom}.npz",
            vignettes=rng.integers(0, 255, (12, COTE, COTE, 15), dtype=np.uint8),
            etiquettes=np.arange(12, dtype=np.uint8) % 2,
            source=source,
        )
    entrainer(tmp_path, tmp_path / "v.pt", ["valid"], pas=2, lot=4)
    Verificateur().load_state_dict(torch.load(tmp_path / "v.pt", weights_only=True))
    # Reprise d'un réseau déjà appris
    entrainer(tmp_path, tmp_path / "w.pt", ["valid"], pas=2, lot=4, depart=tmp_path / "v.pt")
    assert (tmp_path / "w.pt").exists()
    x = augmenter(torch.randint(0, 255, (3, 15, COTE, COTE), dtype=torch.uint8))
    assert x.shape == (3, 15, COTE, COTE) and torch.isfinite(x).all()
