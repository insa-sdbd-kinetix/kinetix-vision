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


def test_config_du_match(tmp_path):
    from run import charger_config

    (tmp_path / "matchs").mkdir()
    (tmp_path / "foot.yaml").write_text(
        'match: "1"\nequipes:\n  vote_fenetre_s: 0\n', encoding="utf-8"
    )
    (tmp_path / "matchs" / "1.yaml").write_text(
        "arbitre: noir\ncalibration:\n  table: t1.npy\n", encoding="utf-8"
    )
    (tmp_path / "matchs" / "2.yaml").write_text(
        "arbitre: null\ncalibration:\n  table: t2.npy\n", encoding="utf-8"
    )
    defaut = charger_config(tmp_path / "foot.yaml")
    assert defaut["equipes"]["arbitre"] == "noir" and defaut["calibration"]["table"] == "t1.npy"
    autre = charger_config(tmp_path / "foot.yaml", "2")
    assert autre["match"] == "2" and autre["equipes"]["arbitre"] is None
