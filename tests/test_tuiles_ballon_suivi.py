"""Tests des tuiles tirées de nos trajectoires, sur une vidéo fabriquée."""

import cv2
import numpy as np

from entrainement.tuiles_ballon_suivi import (
    ambigu,
    ecrire_tuiles,
    exemples_trajectoire,
    tirer,
)


def cache_simple():
    """Ballon à +3 px par image, mal vu à l'image 10, chaussure loin de là à l'image 12."""
    cache = {}
    for n in range(20):
        conf = 0.1 if n == 10 else 0.8
        cache[n] = {"ballons": np.array([[100.0 + 3 * n, 50.0, 8.0, 8.0, conf]])}
    chaussure = [[400.0, 200.0, 8.0, 8.0, 0.2]]
    cache[12]["ballons"] = np.concatenate([cache[12]["ballons"], chaussure])
    return cache


def test_ballon_mal_vu_entre_deux_surs_et_faux():
    vrais, faux = exemples_trajectoire(cache_simple())
    mal_vus = vrais[vrais[:, 6] == 1]
    assert mal_vus[:, 0].tolist() == [10]
    np.testing.assert_allclose(mal_vus[0, 1:5], [130, 50, 8, 8])
    assert faux[:, 0].tolist() == [12] and faux[0, 1] == 400


def test_candidat_hors_de_la_ligne_ignore():
    cache = cache_simple()
    cache[10]["ballons"][0, 1] += 30
    vrais, _ = exemples_trajectoire(cache)
    assert 10 not in vrais[:, 0]


def test_tirer_un_par_groupe():
    exemples = np.arange(40.0)[:, None]
    choisis = tirer(exemples, np.ones(40, bool), 100, np.random.default_rng(0))
    assert len(choisis) == 10 and len(set(choisis[:, 0] // 4)) == 10
    assert len(tirer(exemples, exemples[:, 0] < 8, 100, np.random.default_rng(0))) == 2


def test_ambigu_si_autre_candidat_fort():
    cible = np.array([100.0, 100.0, 8.0, 8.0])
    boites = np.array([[100.0, 100.0, 8.0, 8.0, 0.9], [150.0, 100.0, 8.0, 8.0, 0.5]])
    assert ambigu(boites, cible, 50, 50, 200)
    assert not ambigu(boites[:1], cible, 50, 50, 200)
    assert not ambigu(boites, cible, 50, 50, 80)


def test_ecrire_tuiles_suit_l_avis(tmp_path):
    chemin = str(tmp_path / "essai.avi")
    video = cv2.VideoWriter(chemin, cv2.VideoWriter_fourcc(*"MJPG"), 25, (640, 360))
    for _ in range(20):
        video.write(np.full((360, 640, 3), 90, np.uint8))
    video.release()
    cache = cache_simple()
    vrais, faux = exemples_trajectoire(cache)
    vrais = vrais[vrais[:, 6] == 1]
    rng = np.random.default_rng(0)

    def avis(images, boite):
        assert len(images) == 5
        return 0.9 if boite[0] < 300 else 0.1

    assert ecrire_tuiles(chemin, vrais, faux, cache, avis, tmp_path, 160, rng) == 2
    labels = {p.stem[-1]: p.read_text() for p in (tmp_path / "labels/train").glob("*.txt")}
    assert labels["v"].startswith("0 ") and labels["f"] == ""
    assert len(list((tmp_path / "images/train").glob("*.jpg"))) == 2
    # Avis contraire : rien n'est écrit
    assert ecrire_tuiles(chemin, vrais, faux, cache, lambda *_: 0.45, tmp_path, 160, rng) == 0
