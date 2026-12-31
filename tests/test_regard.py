"""Tests du réseau qui regarde l'image autour du ballon, sur une vidéo et un jeu fabriqués."""

import cv2
import numpy as np
import pytest
import torch

from analyser import ecrire_regard, lire_regard
from entrainement import regard_contacts
from vision.modules.actions import regard
from vision.modules.actions.reseau import GENRES, melanger

BALLON = (0, 200, 255)


def jeu(n=80):
    """Ballon qui traverse l'image, un joueur de chaque équipe de part et d'autre."""
    ballon = np.column_stack([np.linspace(200, 440, n), np.full(n, 180.0)])
    boites = np.zeros((n, 2, 4))
    boites[:, 0] = np.column_stack([ballon - [40, 40], np.full((n, 2), [20.0, 50.0])])
    boites[:, 1] = np.column_stack([ballon + [20, -40], np.full((n, 2), [20.0, 50.0])])
    return {
        "images": np.arange(n) + 5,
        "equipes": np.array([0, 1]),
        "boites": boites,
        "ballon_px": ballon,
        "interpole": np.zeros(n, dtype=bool),
    }


@pytest.fixture(scope="module")
def video(tmp_path_factory):
    chemin = str(tmp_path_factory.mktemp("regard") / "jeu.avi")
    t = jeu()
    ecriture = cv2.VideoWriter(chemin, cv2.VideoWriter_fourcc(*"MJPG"), 25, (640, 360))
    for k in range(-5, 80):
        image = np.full((360, 640, 3), (40, 120, 40), np.uint8)
        x, y = t["ballon_px"][max(k, 0)]
        cv2.circle(image, (round(x), round(y)), 5, BALLON, -1)
        ecriture.write(image)
    ecriture.release()
    return chemin


def test_cadre_suit_le_ballon_meme_perdu():
    t = jeu()
    entier = t["ballon_px"].copy()
    t["ballon_px"][30:40] = np.nan
    centres, cotes = regard.cadrer(t, 25.0)
    np.testing.assert_allclose(centres, entier, atol=1e-6)
    np.testing.assert_allclose(cotes, 50 * regard.HAUTEURS)
    t["ballon_px"][:] = np.nan  # ballon jamais vu : rien à regarder, mais pas d'erreur
    assert np.isfinite(regard.cadrer(t, 25.0)[0]).all()


def test_ballon_au_milieu_et_equipes_dans_leur_couche(video):
    t = jeu()
    centres, cotes = regard.cadrer(t, 25.0)
    rangs = np.arange(0, 80, 2)
    images, couches = regard.lire_morceau(video, t["images"], t, centres, cotes, rangs)
    milieu = images[:, regard.COTE // 2, regard.COTE // 2].astype(int)
    assert np.abs(milieu - BALLON).max() < 40
    quart = regard.COTE // 4
    gauche, droite, ballon = couches[20]
    assert gauche[:, :quart].any() and not gauche[:, quart:].any()
    assert droite[:, quart:].any() and not droite[:, :quart].any()
    assert ballon[quart, quart] == 255
    t["interpole"][:] = True  # ballon deviné : le réseau doit le savoir
    assert not regard.lire_morceau(video, t["images"], t, centres, cotes, rangs[:2])[1][:, 2].any()


def test_glisse_vers_les_images_voisines():
    couche = regard.Glisse(torch.nn.Identity())
    x = torch.zeros(regard.FENETRE, 8, 1, 1)
    x[10] = 1
    sortie = couche(x)[:, :, 0, 0]
    assert sortie[9].tolist() == [1, 0, 0, 0, 0, 0, 0, 0]
    assert sortie[10].tolist() == [0, 0, 1, 1, 1, 1, 1, 1]
    assert sortie[11].tolist() == [0, 1, 0, 0, 0, 0, 0, 0]


def test_regarder_ecrire_puis_relire(video, tmp_path):
    torch.manual_seed(0)
    chemin = tmp_path / "regard.pt"
    torch.save([regard.Regard().state_dict()], chemin)
    assert regard.charger_regard(tmp_path / "absent.pt") is None
    t = jeu()
    notes = regard.regarder(regard.charger_regard(chemin), video, t, 25.0, fils=2, fenetres=1)
    assert notes["images"].tolist() == list(range(0, 80, 2))
    assert notes["genres"].shape == (40, len(GENRES))
    assert ((notes["genres"] > 0) & (notes["genres"] < 1)).all()

    genres, equipe = lire_regard(ecrire_regard(notes, t["images"]), t["images"])
    assert genres.shape == (80, len(GENRES)) and equipe.shape == (80,)
    # La note de l'image 20 vaut pour 20 et 21
    np.testing.assert_allclose(genres[20:22].mean(axis=0), notes["genres"][10], atol=2e-3)
    assert lire_regard(None, t["images"]) is None
    assert lire_regard({"labels": ["autre"]}, t["images"]) is None


def test_melanger_choisit_l_equipe_vue_dans_l_image():
    genres = np.full((3, len(GENRES)), 0.2)
    qui = np.tile([0.3, 0.3, 0.4], (3, 1))
    equipes = np.array([0, 0, 1])
    vu = np.full((3, len(GENRES)), 0.8), np.array([0.5, 0.95, 0.02])
    sans = melanger(genres, qui, equipes, vu, {"image": 0.0, "image_equipe": 0.0})
    np.testing.assert_allclose(sans[0], genres)
    np.testing.assert_allclose(sans[1], qui)
    notes, parts = melanger(genres, qui, equipes, vu, {"image": 0.5, "image_equipe": 1.0})
    np.testing.assert_allclose(notes, 0.5)  # à mi-chemin entre 0,2 et 0,8
    np.testing.assert_allclose(parts.sum(axis=1), 1.0)
    np.testing.assert_allclose(parts[0], qui[0])
    assert parts[1].argmax() == 2 and parts[1, 2] > 0.9
    assert parts[2, 2] < 0.05


def resultat(t):
    """Le même jeu, écrit comme par `run.py`."""
    images = []
    for k, numero in enumerate(t["images"]):
        joueurs = [
            {
                "id": f"player_{j}",
                "type": "player",
                "team": ("home", "away")[j],
                "video_bbox_px": t["boites"][k, j].tolist(),
                "position_m": [30.0 + 40 * j, 34.0],
                "confidence": 0.9,
                "state": "detected",
            }
            for j in range(2)
        ]
        x, y = t["ballon_px"][k]
        ballon = {
            "id": "ball",
            "type": "ball",
            "team": None,
            "video_bbox_px": [x - 5, y - 5, 10, 10],
            "position_m": [50.0, 34.0],
            "confidence": 0.8,
            "state": "detected",
        }
        images.append({"frame_index": int(numero), "objects": [*joueurs, ballon]})
    return {"frames": images}


def test_preparer_puis_entrainer(video, tmp_path):
    evenements = [
        {"image": 20, "label": "PASS", "team": "left"},
        {"image": 61, "label": "PASS", "team": "right"},
        {"image": 70, "label": "OUT", "team": "right"},
    ]
    extrait = regard_contacts.preparer(resultat(jeu()), evenements, video)
    assert len(extrait["fins"]) == 40
    assert extrait["genres"][[10, 30], 0].min() > 0.9
    assert sorted({int(e) for e in extrait["equipe"]}) == [-1, 0, 1]
    assert extrait["equipe"][10] != extrait["equipe"][30]
    np.savez(tmp_path / "118576_1_essai.npz", **extrait)
    np.savez(tmp_path / "118577_1_essai.npz", **extrait)

    images, couches, genres, equipe = regard_contacts.exemple(extrait, 0, np.random.default_rng(3))
    assert images.shape == (64, 176, 176, 3) and couches.shape == (64, 3, 88, 88)
    ligne, colonne = np.argwhere(couches[5, 2]).mean(axis=0) * 2
    jaune = images[5, round(ligne), round(colonne)].astype(int)
    assert jaune[2] > jaune[0] + 60  # le ballon dessiné est bien sur le ballon de l'image
    assert not images[45:, 80:96, 80:96, 2].std()  # après la fin de la vidéo : rien

    poids = tmp_path / "g0.pt"
    regard_contacts.entrainer(tmp_path, poids, sans=["118577"], pas=1, depart=None, fils=0, lot=1)
    regard_contacts.assembler(tmp_path / "regard.pt", [poids, poids])
    assert len(regard.charger_regard(tmp_path / "regard.pt")) == 2


def test_videos_de_mesure_refusees(tmp_path):
    np.savez(tmp_path / "128057_1_essai.npz", fins=np.arange(3))
    with pytest.raises(SystemExit, match="128057"):
        regard_contacts.entrainer(tmp_path, tmp_path / "x.pt")
