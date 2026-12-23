"""Nom du cache refait par entrainement/cache_ballons.py (doit suivre run.chemin_cache)."""

from entrainement.cache_ballons import nom_cache

SOURCE = "donnees/cache/detections/128057_0-5976_yolo11n_2560_ballon-kinetix-t320x640-v3_e3.npz"
TUILES = {"taille": 320, "imgsz": 640}


def test_nom_nouveau_ballon():
    nom = nom_cache(SOURCE, poids_ballon="essais/v3s_e6.pt", tuiles=TUILES, conf=0.01)
    assert nom == "128057_0-5976_yolo11n_2560_ballon-kinetix-t320x640-v3s_e6-c0.01.npz"


def test_nom_nouveaux_joueurs():
    nom = nom_cache(SOURCE, joueurs="essais/joueurs_s.pt")
    assert nom == "128057_0-5976_joueurs_s_2560_ballon-kinetix-t320x640-v3_e3.npz"
