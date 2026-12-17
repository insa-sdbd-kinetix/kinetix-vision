"""Fonctions utilitaires de run.py (cache des détections, réglages du suivi)."""

import numpy as np

from run import charger_cache, filtre_joueur_ballon, lire_reglages, sauver_cache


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


class FausseVideo:
    """Remplace cv2.VideoCapture : rend des images numérotées par leur valeur."""

    def __init__(self, n):
        self.images = [np.full((2, 2, 3), k, np.uint8) for k in range(n)]
        self.k = 0

    def read(self):
        if self.k >= len(self.images):
            return False, None
        self.k += 1
        return True, self.images[self.k - 1]


def test_lire_images_voisins():
    """Avec un écart de 2, chaque image vient avec celles de -2 et +2 (bords : elle-même)."""
    from run import lire_images

    lecteur = lire_images(FausseVideo(6), 0, 6, 2)
    lues = [(n, a[0, 0, 0], i[0, 0, 0], p[0, 0, 0]) for n, i, a, p in lecteur]
    assert [n for n, *_ in lues] == list(range(6))
    assert lues[0] == (0, 0, 0, 2)
    assert lues[3] == (3, 1, 3, 5)
    assert lues[5] == (5, 3, 5, 5)


def test_lire_images_sans_ecart_et_video_courte():
    from run import lire_images

    assert [n for n, *_ in lire_images(FausseVideo(3), 0, 10, 0)] == [0, 1, 2]


def test_filtre_joueur_par_detecteur():
    commun = {"part_haute": 0.7, "conf_min": 0.3}
    cfg = {"ballon": {"methode": "kinetix", "filtre_joueur": commun, "kinetix": {}}}
    assert filtre_joueur_ballon(cfg) == commun
    cfg["ballon"]["kinetix"]["filtre_joueur"] = {"part_haute": 0.0}
    assert filtre_joueur_ballon(cfg) == {"part_haute": 0.0}
    cfg["ballon"]["methode"] = "soccana"
    assert filtre_joueur_ballon(cfg) == commun
