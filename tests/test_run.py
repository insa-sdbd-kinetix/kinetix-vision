"""Fonctions utilitaires de run.py (cache des détections, réglages du suivi)."""

import numpy as np

from run import charger_cache, lire_reglages, sauver_cache


def test_reglages_lus_comme_en_yaml():
    reglages = lire_reglages(["track_buffer=90", "match_thresh=0.9", "with_reid=True"])
    assert reglages == {"track_buffer": 90, "match_thresh": 0.9, "with_reid": True}


def test_cache_aller_retour(tmp_path):
    cache = {
        400: {"personnes": np.ones((3, 5), np.float32), "ballons": np.zeros((0, 5), np.float32)},
        401: {"personnes": np.zeros((1, 5), np.float32), "ballons": np.ones((1, 5), np.float32)},
    }
    chemin = tmp_path / "cache.npz"
    sauver_cache(cache, chemin)
    relu = charger_cache(chemin)
    assert sorted(relu) == [400, 401]
    np.testing.assert_array_equal(relu[400]["personnes"], cache[400]["personnes"])
    assert relu[400]["ballons"].shape == (0, 5)
