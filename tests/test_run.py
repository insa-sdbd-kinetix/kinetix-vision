"""Fonctions utilitaires de run.py (cache des détections, réglages du suivi)."""

import numpy as np
import pytest

from run import charger_cache, chercher_ballons, filtre_joueur_ballon, lire_reglages, sauver_cache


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
    (tmp_path / "foot.yaml").write_text('match: "1"\nequipes: {}\n', encoding="utf-8")
    (tmp_path / "matchs" / "1.yaml").write_text("calibration:\n  table: t1.npy\n", encoding="utf-8")
    (tmp_path / "matchs" / "2.yaml").write_text("calibration:\n  table: t2.npy\n", encoding="utf-8")
    defaut = charger_config(tmp_path / "foot.yaml")
    assert defaut["calibration"]["table"] == "t1.npy"
    autre = charger_config(tmp_path / "foot.yaml", "2")
    assert autre["match"] == "2" and autre["calibration"]["table"] == "t2.npy"


class FausseVideo:
    """Remplace cv2.VideoCapture : rend des images numérotées par leur valeur."""

    def __init__(self, n):
        self.images = [np.full((2, 2, 3), k, np.uint8) for k in range(n)]
        self.k = 0

    def set(self, _, k):
        self.k = k

    def read(self):
        if self.k >= len(self.images):
            return False, None
        self.k += 1
        return True, self.images[self.k - 1]


def test_lire_images_voisins():
    """Avec un écart de 2, chaque image vient avec celles de -2 et +2 (bords : elle-même)."""
    from run import lire_images

    lecteur = lire_images(FausseVideo(6), 0, 6, (-2, 2))
    lues = [(n, v[-2][0, 0, 0], i[0, 0, 0], v[2][0, 0, 0]) for n, i, v in lecteur]
    assert [n for n, *_ in lues] == list(range(6))
    assert lues[0] == (0, 0, 0, 2)
    assert lues[3] == (3, 1, 3, 5)
    assert lues[5] == (5, 3, 5, 5)


def test_lire_images_voisines_hors_de_l_extrait():
    """Un extrait découpé lit les voisines de l'autre côté de la coupure."""
    from run import lire_images

    lues = list(lire_images(FausseVideo(9), 4, 6, (-4, -2, 2, 4)))
    assert [n for n, *_ in lues] == [4, 5]
    assert [int(im[0, 0, 0]) for im in lues[0][2].values()] == [0, 2, 6, 8]
    assert [int(im[0, 0, 0]) for im in lues[1][2].values()] == [1, 3, 7, 5]


def test_vignette_du_verificateur_a_l_echelle_des_tuiles():
    from run import ecarts_lus, reglages_avis

    kinetix = {"tuiles": {"taille": 448}, "avis": {"poids_avis": 0.4}, "verificateur": "v.pt"}
    cfg = {"ballon": {"methode": "kinetix", "kinetix": kinetix}}
    assert reglages_avis(cfg) == {"cote": 90, "poids_avis": 0.4}
    assert ecarts_lus(cfg) == (-4, -2, 2, 4)
    kinetix["pas_avis"] = 2  # vidéo à 50 images/s
    assert ecarts_lus(cfg) == (-8, -4, 4, 8)
    kinetix["verificateur"] = None
    assert ecarts_lus(cfg) == ()


def test_lire_images_sans_ecart_et_video_courte():
    from run import lire_images

    assert [n for n, *_ in lire_images(FausseVideo(3), 0, 10)] == [0, 1, 2]


def test_filtre_joueur_par_detecteur():
    commun = {"part_haute": 0.7, "conf_min": 0.3}
    cfg = {"ballon": {"methode": "kinetix", "filtre_joueur": commun, "kinetix": {}}}
    assert filtre_joueur_ballon(cfg) == commun
    cfg["ballon"]["kinetix"]["filtre_joueur"] = {"part_haute": 0.0}
    assert filtre_joueur_ballon(cfg) == {"part_haute": 0.0}
    cfg["ballon"]["methode"] = "soccana"
    assert filtre_joueur_ballon(cfg) == commun


def test_video_sans_config(tmp_path):
    """Une vidéo inconnue : calibration automatique, rien à écrire dans configs/matchs."""
    from run import charger_config, match_de_la_video

    (tmp_path / "matchs").mkdir()
    (tmp_path / "foot.yaml").write_text('match: "1"\n', encoding="utf-8")
    (tmp_path / "matchs" / "1234.yaml").write_text("calibration: {}\n", encoding="utf-8")
    (tmp_path / "1234_1ere_mi-temps.mp4").write_bytes(b"abc")
    assert match_de_la_video(tmp_path / "1234_1ere_mi-temps.mp4", tmp_path / "foot.yaml") == "1234"
    (tmp_path / "derby.mp4").write_bytes(b"abc")
    match = match_de_la_video(tmp_path / "derby.mp4", tmp_path / "foot.yaml")
    # Une autre vidéo du même nom n'hérite pas de la caméra de la première
    (tmp_path / "derby.mp4").write_bytes(b"abcdef")
    assert match_de_la_video(tmp_path / "derby.mp4", tmp_path / "foot.yaml") != match
    calibration = charger_config(tmp_path / "foot.yaml", match)["calibration"]
    assert calibration["type"] == "auto" and "derby" in calibration["camera"]


def test_reglages_adaptes_a_la_video():
    """Mêmes réglages pour les vidéos de référence, suivant la taille et la cadence ailleurs."""
    from run import adapter_reglages, lire_yaml

    cfg = lire_yaml("configs/football.yaml")
    imgsz, tuile = cfg["detection"]["imgsz"], cfg["ballon"]["kinetix"]["tuiles"]["taille"]
    v_max, trou = cfg["ballon"]["trajectoire"]["v_max_px"], cfg["ballon"]["ponts"]["trou_max"]
    for hauteur, largeur in ((53, 4096), (39, 3840)):  # les 2 clips de test
        cfg = lire_yaml("configs/football.yaml")
        assert adapter_reglages(cfg, hauteur, largeur, 25.0) == {"echelle": 1.0, "cadence": 1.0}
        assert cfg == lire_yaml("configs/football.yaml")
        assert cfg["detection"]["imgsz"] == imgsz

    cfg = lire_yaml("configs/football.yaml")
    echelle = adapter_reglages(cfg, 22.5, 2048, 50.0)  # joueurs deux fois plus petits, 50 im/s
    assert echelle == {"echelle": 0.5, "cadence": 2.0}
    assert cfg["ballon"]["kinetix"]["tuiles"]["taille"] == tuile / 2
    assert cfg["ballon"]["trajectoire"]["v_max_px"] == v_max / 4
    assert cfg["ballon"]["ponts"]["trou_max"] == trou * 2
    assert cfg["ballon"]["kinetix"]["pas_avis"] == 2
    assert cfg["detection"]["imgsz"] == imgsz


def test_zones_ou_un_ballon_peut_etre_pose():
    """2 : six mètres et corner ; 1 : au pied du poteau, touche ; 0 : loin des lignes, ciel."""
    from run import zones_ballon_pose

    cfg = {
        "terrain": {"longueur_m": 105.0, "largeur_m": 68.0},
        "ballon": {"retrait_pose_m": 1.0, "bord_m": 5.0},
    }
    points = [(5.5, 30.0), (0.2, 0.3), (105.3, 68.2), (0.3, 29.0), (-0.8, 38.0), (50.0, -4.0)]
    points += [(50.0, -7.0), (np.nan, 0.0)]
    table = np.array([points], np.float32)
    assert zones_ballon_pose(table, cfg).tolist() == [[2, 2, 2, 1, 1, 1, 0, 0]]


@pytest.mark.parametrize("trouvee", [{"accord": 0.5, "parametres": [0.0]}, {"accord": 0.2}, None])
def test_camera_mal_trouvee_refusee(tmp_path, monkeypatch, trouvee):
    """Lignes mal suivies, ou aucune caméra possible : on demande des points, sans rien garder."""
    import run

    monkeypatch.setattr(run, "fond_video", lambda video: None)
    monkeypatch.setattr(run, "observer_joueurs", lambda *a: np.ones((30, 4)))
    monkeypatch.setattr(run, "calibrer", lambda *a: trouvee)
    cfg = {
        "match": "essai",
        "calibration": {"type": "auto", "camera": tmp_path / "camera.json"},
        "terrain": {
            "longueur_m": 105.0,
            "largeur_m": 68.0,
            "accord_min": 0.35,
            "taille_joueurs_m": [1.4, 2.3],
        },
    }
    if trouvee and trouvee["accord"] > 0.35:
        assert run.trouver_camera(cfg, "essai.mp4", None) == trouvee
    else:
        with pytest.raises(ValueError, match="mal reconnues"):
            run.trouver_camera(cfg, "essai.mp4", None)
    assert (tmp_path / "camera.json").exists() == bool(trouvee and trouvee["accord"] > 0.35)


def test_chercher_ballons_fouille_partout_une_image_sur_pas():
    image = np.zeros((50, 80, 3), np.uint8)
    candidat = np.array([[10.0, 10.0, 4.0, 4.0, 0.9]])
    appels = []

    def fouiller(im, voisins, zone):
        appels.append(zone is None)
        return candidat

    lecteur = ((n, image, {}) for n in range(8))
    rendues = list(chercher_ballons(lecteur, fouiller, {"pas": 3, "rayon_px": 5}))
    assert [n for n, *_ in rendues] == list(range(8))
    # Images 0, 3, 6 et la dernière en entier ; les autres une fois leurs voisines connues
    assert appels == [True, True, False, False, True, False, False, True]
    # Cache incomplet : les images sortent quand même dans l'ordre
    lecteur = ((n, image, {}) for n in range(6))
    rendues = list(chercher_ballons(lecteur, fouiller, {"pas": 3, "rayon_px": 5}, {2}))
    assert [n for n, *_ in rendues] == list(range(6))
    lecteur = ((n, image, {}) for n in range(3))
    assert [b is None for *_, b in chercher_ballons(lecteur, fouiller, {"pas": 1}, {1})] == [
        False,
        True,
        False,
    ]


def test_extrait_decoupe_entre_processus():
    """Tout l'extrait, une seule fois, chaque morceau sur une image fouillée en entier."""
    from run import decouper_extrait

    for debut, fin, processus in ((0, 5976, 10), (400, 1150, 4), (0, 7, 5), (0, 100, 1)):
        morceaux = decouper_extrait(debut, fin, processus, 3)
        assert len(morceaux) <= processus
        assert [k for a, b in morceaux for k in range(a, b)] == list(range(debut, fin))
        assert all((a - debut) % 3 == 0 for a, _ in morceaux)
        tailles = [b - a for a, b in morceaux]
        assert max(tailles) - min(tailles) <= 5


def test_ballon_pose_au_corner():
    """Pendant un corner, le ballon est au point de corner, un faux ballon est remplacé."""
    from run import poser_ballons_corners
    from vision.modules.equipes.equipes import ARBITRE

    y, x = np.mgrid[0:690, 0:1060]
    table = (np.dstack([x, y]) / 10.0).astype(np.float32)  # 10 px par mètre
    surface = [[50 + 10 * k, 300 + 10 * k, 4, 20] for k in range(10)]
    images = []
    for k in range(300):
        tireur = [5, 655, 4, 20] if 50 <= k < 140 or k >= 200 else [200, 655, 4, 20]
        juge = [[0, 660, 4, 20]]
        pistes = np.array([[*b, i, 0.9, 0] for i, b in enumerate([*surface, tireur, *juge])], float)
        faux = np.array([60.0, 340.0, 8.0, 8.0, 0.2]) if k % 2 else None
        images.append(
            {
                "numero": k,
                "pistes": pistes,
                "roles": np.array([0] * 11 + [ARBITRE]),
                "ballon": faux,
                "ballon_interpole": False,
                "candidats_ballon": np.zeros((0, 5)),
            }
        )
    reglages = {"surface_m": [16.5, 40.3], "surface_min": 8, "rayon_m": 2.5, "conf_sure": 0.5}
    cfg = {
        "ballon": {"corners": reglages},
        "terrain": {"longueur_m": 105.0, "largeur_m": 68.0},
    }
    assert poser_ballons_corners(images, cfg, table, 25.0) == [(50, 200, (0.0, 68.0))]
    np.testing.assert_allclose(images[60]["ballon"], [2, 670, 8, 8, 0])
    assert images[61]["ballon_interpole"] and images[61]["ballon"][1] == 670
    assert images[40]["ballon"] is None and images[201]["ballon"][1] == 340


def test_passe_complete_avec_le_ballon_tenu_par_le_gardien(tmp_path, monkeypatch):
    """Lecture, équipes, suivi et ballon enchaînés sur des détections inventées."""
    import argparse
    from types import SimpleNamespace

    import cv2

    import run

    y, x = np.mgrid[0:680, 0:1060]
    table = (np.dstack([x, y]) / 10.0).astype(np.float32)  # 10 px par mètre
    chemin = str(tmp_path / "match.avi")
    video = cv2.VideoWriter(chemin, cv2.VideoWriter_fourcc(*"MJPG"), 25.0, (1060, 680))
    places = [(40, 320)] + [(200 + 80 * (k // 2), 100 + 90 * (k % 5)) for k in range(16)]
    cache = {}
    for t in range(75):
        image = np.full((680, 1060, 3), (60, 140, 60), np.uint8)
        personnes = []
        for k, (px, py) in enumerate(places):
            couleur = (0, 200, 230) if k == 0 else [(220, 60, 30), (240, 240, 240)][k % 2]
            cv2.rectangle(image, (px + t // 5, py), (px + t // 5 + 16, py + 40), couleur, -1)
            personnes.append([px + t // 5, py, 16, 40, 0.9])
        video.write(image)
        # Ballon vu au pied du gardien, puis plus rien : il l'a pris dans ses mains
        ballons = [[60 + t // 5, 352, 8, 8, 0.9]] if t < 20 else np.zeros((0, 5))
        avis = [*personnes[0][:4], 0.95 if t >= 20 else 0.05]
        cache[t] = {
            "personnes": np.array(personnes, np.float32),
            "autres": np.zeros((0, 5), np.float32),
            "ballons": np.array(ballons, np.float32),
            "tenus": np.array([avis], np.float32),
        }
    video.release()
    monkeypatch.setattr(run, "modele_mains", lambda cfg: "mains.pt")
    monkeypatch.setattr(run, "charger_mains", lambda chemin: None)
    # Sans cela, la zone vient de la caméra du vrai match, absente du dépôt
    monkeypatch.setattr(run, "charger_zone_ballon", lambda *_: np.ones((680, 1060), bool))
    cfg = run.charger_config("configs/football.yaml")
    cfg.pop("jeu_en_cours")  # personne ne bouge : ses poids, s'ils sont là, y verraient un arrêt
    args = argparse.Namespace(video=chemin, debut=0, fin=75, tracker="bytetrack", reglage_suivi=[])
    modele = SimpleNamespace(names={0: "player", 1: "other"})
    images, *_ = run.une_passe(args, cfg, modele, table, set(), cache)
    assert len(images) == 75 and all(len(im["pistes"]) == 17 for im in images[5:])
    for im in images[30:70]:
        bx, by, bw, bh = im["ballon"][:4]
        assert abs(bx + bw / 2 - 48 - im["numero"] // 5) < 2 and abs(by + bh / 2 - 335) < 2
        assert im["appui_ballon"][1] == 360  # aux pieds du gardien
