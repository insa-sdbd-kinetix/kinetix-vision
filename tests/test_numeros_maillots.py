import json

import cv2
import numpy as np
import torch
from PIL import ImageFont

import entrainement.numeros_maillots as numeros_maillots
from entrainement.numeros_maillots import (
    au_centre,
    boite_du_joueur,
    convertir,
    extraire,
    fenetre_large,
    numeros_au_sol,
    perte,
    poser,
    tirage_egal,
    varier,
)
from vision.modules.suivi.numeros import DIZAINES, UNITES, decouper_dos


def gsr(numero, x, y, image=0):
    """Ligne du GSR compact : un joueur de champ, position depuis le centre du terrain."""
    return [image, 1, 0, 0, numero, 0, 0, 0, 0, x - 52.5, y - 34]


def test_fenetre_large_a_la_vignette_du_dos_en_son_centre():
    alea = np.random.default_rng(0)
    image = cv2.resize(alea.integers(0, 255, (30, 20, 3), dtype=np.uint8), (200, 300))
    boite = [60, 80, 60, 150]
    centre = au_centre(fenetre_large(image, boite)[None])[0].astype(int)
    assert np.abs(centre - decouper_dos(image, boite)).mean() < 8


def test_numeros_au_sol_demande_un_accord_mutuel():
    positions = np.array([[10.0, 10.0], [11.0, 10.0], [50.0, 30.0], [80.0, 5.0]])
    verite = np.array([gsr(7, 10.2, 10), gsr(4, 50, 31), gsr(9, 70, 60)])
    assert numeros_au_sol(positions, verite).tolist() == [7, 0, 4, 0]
    assert numeros_au_sol(positions, verite[:0]).tolist() == [0, 0, 0, 0]


def test_perte_recompense_le_bon_numero_et_le_doute():
    def scores(numero, force=9.0):
        d, u = torch.zeros(1, 11), torch.zeros(1, 11)
        d[0, DIZAINES[numero - 1]], u[0, UNITES[numero - 1]] = force, force
        return d, u

    assert perte(*scores(23), torch.tensor([23])) < 0.1
    assert perte(*scores(28), torch.tensor([23])) > 2
    lot = [torch.cat(x) for x in zip(scores(23), scores(5), strict=True)]
    doute = [torch.cat(x) for x in zip(scores(23), scores(5, 0.0), strict=True)]
    numeros = torch.tensor([23, 0])  # la seconde vignette est illisible
    assert perte(*doute, numeros) < perte(*lot, numeros)


def test_varier_garde_la_forme_et_les_bornes():
    torch.manual_seed(0)
    x = varier(torch.randint(0, 256, (6, 80, 80, 3), dtype=torch.uint8))
    assert x.shape == (6, 3, 64, 64)
    assert x.min() >= 0 and x.max() <= 255


def test_extraire_ne_garde_que_les_joueurs_connus_et_visibles(tmp_path):
    video = cv2.VideoWriter(
        str(tmp_path / "match.avi"), cv2.VideoWriter_fourcc(*"MJPG"), 25, (320, 240)
    )
    for _ in range(12):
        video.write(np.full((240, 320, 3), 90, np.uint8))
    video.release()

    def objet(x, position, genre="player"):
        return {"type": genre, "video_bbox_px": [x, 50, 30, 80], "position_m": position}

    objets = [
        objet(20, [10, 10]),
        objet(100, [40, 20]),
        objet(110, [90, 60]),  # collé au précédent : aucun des deux n'est lisible
        objet(200, [60, 50]),  # inconnu du GSR
        objet(280, [10, 10], "ball"),
    ]
    images = [{"frame_index": k, "objects": objets} for k in range(12)]
    (tmp_path / "r.json").write_text(json.dumps({"frames": images}), "utf-8")
    lignes = [gsr(n, x, y, k) for k in range(12) for n, x, y in ((7, 10, 10), (4, 40, 20))]
    np.save(tmp_path / "gsr.npy", np.array(lignes, np.float32))
    extraire(tmp_path / "r.json", tmp_path / "gsr.npy", tmp_path / "match.avi", tmp_path / "a_1")
    assert np.load(tmp_path / "a_1.npy").shape == (2, 80, 80, 3)  # images 0 et 10
    assert np.load(tmp_path / "a_1_numeros.npy").tolist() == [7, 7]


def test_boite_du_joueur_recadre_les_gros_plans():
    numero = np.array([[0.4, 0.3], [0.4, 0.4], [0.6, 0.4], [0.6, 0.3]])
    assert boite_du_joueur((100, 40, 3), numero) == (0, 0, 40, 100)  # joueur en pied
    assert boite_du_joueur((100, 40, 3), None) == (0, 0, 40, 100)
    assert boite_du_joueur((100, 90, 3), None) is None  # gros plan, numéro on ne sait où
    x, y, w, h = boite_du_joueur((200, 200, 3), numero)
    assert h > 100 and x < 100 < x + w and y < 70 < y + h


def test_convertir_lit_les_deux_sortes_d_etiquettes(tmp_path):
    for part in ("train", "test"):
        for genre in ("pos", "neg"):
            (tmp_path / part / f"{part}_{genre}_image").mkdir(parents=True)
        (tmp_path / part / f"{part}_pos_label.txt").write_text("")
    for nom in ("pos_image/0", "pos_image/1", "neg_image/9"):
        cv2.imwrite(str(tmp_path / f"train/train_{nom}.jpg"), np.full((100, 40, 3), 90, np.uint8))
    coins = "0.4 0.3 0.4 0.4 0.6 0.4 0.6 0.3"
    (tmp_path / "train/train_pos_label.txt").write_text(f"0.jpg 7 10\n1.jpg 1 0 {coins}\n")
    convertir(tmp_path, tmp_path / "sjn")
    assert np.load(tmp_path / "sjn_numeros.npy").tolist() == [7, 10, 0]
    assert np.load(tmp_path / "sjn.npy").shape == (3, 80, 80, 3)


def test_poser_dessine_au_milieu_du_dos(monkeypatch):
    police = ImageFont.load_default(60)
    monkeypatch.setattr(numeros_maillots.ImageFont, "truetype", lambda *_: police)
    dos = np.full((80, 80, 3), 60, np.uint8)
    ecart = np.abs(poser(np.random.default_rng(1), dos, 35, ["x"]).astype(int) - 60).sum(axis=2)
    assert ecart[20:55, 20:60].max() > 60
    assert ecart[:8].max() < 10 and ecart[70:].max() < 10


def test_tirage_egal_ne_favorise_pas_un_numero_porte_dans_plusieurs_matchs():
    match = np.repeat([1, 2, 3, 3], 100)
    numeros = np.repeat([55, 55, 55, 35], 100)
    tires = numeros[tirage_egal(np.random.default_rng(0), match * 100 + numeros, numeros)(4000)]
    assert 0.45 < (tires == 35).mean() < 0.55
