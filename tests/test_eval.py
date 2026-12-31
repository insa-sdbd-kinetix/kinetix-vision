"""Mesures et chargeurs de eval/, sur données synthétiques."""

import json

import numpy as np

from eval.chargeurs import charger_ballon, charger_evenements, charger_points_calibration
from eval.mesures import (
    mesures_suivi,
    part_hors_terrain,
    part_vitesses_aberrantes,
    taux_ballon,
)
from eval.rendu_video import photographier_equipes, suivre_le_jeu


def _vt(n=20):
    # 2 joueurs immobiles, ids 1 et 2
    return {f: (np.array([1, 2]), np.array([[0.0, 0.0], [10.0, 0.0]])) for f in range(n)}


def test_prediction_parfaite():
    m, _ = mesures_suivi(_vt(), _vt(), list(range(20)), fps=25)
    assert m["rappel"] == 1 and m["precision"] == 1 and m["idf1"] == 1
    assert m["id_switch"] == 0 and m["erreur_pos_med_m"] == 0


def test_seuil_2m_et_changement_d_id():
    pred = {}
    for f in range(20):
        ids = [7, 8] if f < 10 else [9, 8]  # changement d'id du 1er joueur à l'image 10
        pred[f] = (np.array(ids), np.array([[1.5, 0.0], [10.0, 3.0]]))  # 2e joueur à 3 m : raté
    m, _ = mesures_suivi(_vt(), pred, list(range(20)), fps=25)
    assert m["rappel"] == 0.5 and m["precision"] == 0.5
    assert m["id_switch"] == 1
    np.testing.assert_allclose(m["erreur_pos_med_m"], 1.5)


def test_hors_terrain_et_vitesses():
    assert part_hors_terrain([[0, 0], [55, 0], [0, 35.5]], 105, 68) == 1 / 3
    pistes = {1: [(0, 0, 0), (1, 0.2, 0), (2, 1.0, 0)]}  # 5 m/s puis 20 m/s à 25 im/s
    assert part_vitesses_aberrantes(pistes, fps=25) == 0.5


def test_taux_ballon():
    taux, n = taux_ballon({1: (0, 0), 2: (5, 5)}, {1: (0.5, 0), 2: (0, 0), 3: (0, 0)}, [1, 2, 3])
    assert n == 3 and taux == 1 / 3


def test_chargeurs(tmp_path):
    np.savez(
        tmp_path / "b.npz",
        frame=np.array([1, 2]),
        x=np.array([0.0, 1.0]),
        y=np.array([0.0, 2.0]),
        status=np.array([-1, 2]),
        y_flipped=False,
    )
    b = charger_ballon(str(tmp_path / "b.npz"))
    assert b["image"].tolist() == [0, 1] and b["status"].tolist() == [-1, 2]
    (tmp_path / "e.json").write_text(
        json.dumps(
            {
                "actions": [
                    {"gameTime": "1 - 0:01", "label": "PASS", "frame": 39},
                    {"gameTime": "2 - 0:01", "label": "PASS", "frame": 50},
                ]
            }
        )
    )
    assert [e["image"] for e in charger_evenements(str(tmp_path / "e.json"))] == [38]
    (tmp_path / "k.json").write_text(json.dumps({"(0,68)": [105.0, 599.0], "(5.5,0)": [1, 2]}))
    px, m = charger_points_calibration(str(tmp_path / "k.json"))
    assert m.tolist() == [[0, 68], [5.5, 0]] and px.tolist() == [[105, 599], [1, 2]]


def test_pixels_iou_05():
    from eval.mesures import mesures_suivi_pixels

    vt = {0: (np.array([1, 2]), np.array([[0, 0, 10, 20], [100, 0, 10, 20]]))}
    # 1re boîte décalée de 2 px (IoU 0,67 : correcte), 2e décalée de 6 px (IoU 0,25 : ratée)
    pred = {0: (np.array([5, 6]), np.array([[2, 0, 10, 20], [106, 0, 10, 20]]))}
    m, apparies = mesures_suivi_pixels(vt, pred, [0], fps=25)
    assert m["rappel"] == 0.5 and m["precision"] == 0.5
    assert len(apparies) == 1 and apparies.iloc[0]["OId"] == 1


def test_correspondance_et_erreurs_position():
    from eval.mesures import correspondance_identifiants, erreurs_position, mesures_suivi_pixels

    # Joueurs MOT 1 et 2, joueurs GSR 7 et 8 (même ordre de position, à 0,5 m près)
    mot = {f: (np.array([1, 2]), np.array([[0.0, 0.0], [10.0, 0.0]])) for f in range(3)}
    gsr = {f: (np.array([8, 7]), np.array([[10.5, 0.0], [0.5, 0.0]])) for f in range(3)}
    correspondance = correspondance_identifiants(mot, gsr, [0, 1, 2])
    assert correspondance == {1: 7, 2: 8}

    boites = {0: (np.array([1]), np.array([[0, 0, 10, 20]]))}
    _, apparies = mesures_suivi_pixels(boites, boites, [0], fps=25)
    erreurs = erreurs_position(apparies, {(0, 1): [0.0, 3.0]}, {(0, 7): [0.0, 0.0]}, correspondance)
    np.testing.assert_allclose(erreurs, [3.0])


def test_synthese_ajout_sans_perte(tmp_path):
    from eval.evaluer import COLONNES, ajouter_a_la_synthese

    chemin = tmp_path / "synthese.csv"
    # Ancien fichier avec moins de colonnes : les lignes doivent être gardées
    chemin.write_text("nom,rappel\nancien,0.5\n", encoding="utf-8")
    ajouter_a_la_synthese({"nom": "nouveau", "rappel": 0.9}, str(chemin))
    lignes = chemin.read_text(encoding="utf-8").splitlines()
    assert lignes[0] == ",".join(COLONNES)
    assert len(lignes) == 3
    assert not (tmp_path / "synthese.csv.tmp").exists()


def test_infos_extrait():
    from eval.chargeurs import infos_extrait

    videos = {
        "matchs": {"7": {"source": "clip7.mp4", "mot": "7.txt"}},
        "videos": {"v9": {"match": "7", "debut": 10, "fin": 20}},
    }
    extrait = infos_extrait(videos, "v9")
    assert extrait["source"] == "clip7.mp4" and extrait["debut"] == 10 and extrait["match"] == "7"


def test_vue_agrandie_suit_le_ballon_sans_sortir_de_l_image():
    joueur = {"type": "player", "video_bbox_px": [500, 300, 8, 20]}
    ballons = [[{"type": "ball", "video_bbox_px": [x, 300, 10, 10]}] for x in range(0, 4000, 10)]
    ballons[200] = []  # ballon perdu une image : la vue ne saute pas vers le joueur
    frames = [{"objects": [joueur, *ballon]} for ballon in ballons]
    coins, taille = suivre_le_jeu(frames, (4000, 1000), 25)
    np.testing.assert_allclose(taille, [640, 640 / 3])  # joueurs de 20 px montrés à 60 px
    assert (coins >= 0).all() and (coins + taille <= [4000, 1000]).all()
    assert abs(coins[100, 0] + taille[0] / 2 - 1005) < 5
    assert np.abs(np.diff(coins[:, 0])).max() < 60


def test_photo_du_joueur_isole_le_plus_grand():
    class Video:
        """Fausse vidéo : l'image k est unie, de couleur k."""

        def set(self, _, numero):
            self.numero = numero

        def read(self):
            return True, np.full((400, 600, 3), self.numero, np.uint8)

    def joueur(equipe, *boite):
        return {"type": "player", "team": equipe, "video_bbox_px": boite, "state": "detected"}

    colles = [joueur("home", 100, 100, 60, 160), joueur("away", 120, 110, 60, 150)]
    seuls = [joueur("home", 100, 100, 30, 80), joueur("away", 300, 100, 20, 50)]
    frames = [{"frame_index": k, "objects": o} for k, o in ((5, colles), (9, seuls))]
    photos = photographier_equipes(frames, Video())
    assert set(photos) == {"home", "away"}
    assert all(photo.shape[0] == 130 and (photo == 9).all() for photo in photos.values())


def test_soccertrack_compte_les_22_joueurs():
    from evaluer_externe import evaluer_soccertrack

    mot = np.array([[t, p, 50.0 * p, 10, 20, 40] for t in range(3) for p in range(1, 23)])
    frames = [
        {
            "frame_index": t,
            "objects": [
                {
                    "id": f"player_{p}",
                    "type": "player",
                    "team": "home",
                    "video_bbox_px": [50.0 * p, 10, 20, 40],
                    "position_m": [1.0, 1.0],
                    "state": "detected",
                }
                for p in range(1, 23)
            ],
        }
        for t in range(3)
    ]
    mesures = evaluer_soccertrack({"metadata": {"fps": 25.0}, "frames": frames}, mot)
    assert mesures["rappel"] == mesures["precision"] == mesures["idf1"] == 1.0


def test_ballon_invente_pendant_un_arret():
    from eval.evaluer_actions import ballon_invente

    evenements = [
        {"image": 0, "label": "PASS"},
        {"image": 100, "label": "OUT"},
        {"image": 300, "label": "THROW IN"},
    ]
    vraies = {100: np.array([50.0, 0.0]), 300: np.array([52.0, 0.0])}
    positions = {i: (50.0, 40.0) for i in range(150)}  # faux pendant 25 images d'arrêt
    positions.update({i: (51.0, 1.0) for i in range(150, 300)})  # posé pour la touche
    assert ballon_invente(positions, evenements, vraies, 25, (105, 68)) == (150, 25)


def test_pixels_gsr():
    """Terrain -> image corrigée -> image brute, même avec plus de positions que cv2.remap."""
    from eval.stabiliser_gsr import pixels_gsr

    y, x = np.mgrid[0:70, 0:110]
    carte = np.dstack([x + 3.0, 2.0 * y])  # image brute : décalée de 3 px, deux fois plus haute
    positions = np.tile([[10.5, 20.0], [50.0, 30.5]], (20000, 1))
    pixels = pixels_gsr(positions, carte, np.eye(3))
    np.testing.assert_allclose(pixels[:2], [[13.5, 40.0], [53.0, 61.0]])
    assert len(pixels) == 40000


def test_une_faute_n_est_pas_une_sortie():
    from eval.evaluer_actions import sorties_vraies

    suite = ["PASS", "OUT", "THROW IN", "OUT", "FREE KICK", "SHOT", "OUT"]
    evenements = [{"image": 100 * k, "label": label} for k, label in enumerate(suite)]
    assert [e["image"] for e in sorties_vraies(evenements)] == [100, 600]
