import numpy as np
import pytest
from ultralytics.engine.results import Boxes

from vision.modules.suivi.suivi import creer_tracker, suivre


def test_deux_objets_gardent_leur_identifiant():
    tracker = creer_tracker("bytetrack")
    image = np.zeros((200, 400, 3), np.uint8)
    ids_par_image = []
    for k in range(10):
        det = np.array([[50 + 3 * k, 50, 20, 40, 0.9], [300 - 3 * k, 100, 20, 40, 0.9]])
        sortie = suivre(tracker, det, image)
        ids_par_image.append(sorted(sortie[:, 4].astype(int).tolist()))
    assert all(ids == ids_par_image[-1] for ids in ids_par_image[1:])
    assert len(ids_par_image[-1]) == 2


def test_penalite_equipe_seulement_entre_equipes_sures():
    """Une piste de l'équipe 0 : relier une détection sûre de l'équipe 1 coûte la pénalité,
    une détection d'équipe inconnue (0,5) ne coûte rien de plus."""
    tracker = creer_tracker("bytetrack", penalite_equipe=0.3)
    boite = np.array([[100, 50, 20, 40, 0.9]])
    for _ in range(5):
        suivre(tracker, boite, equipes=np.array([0.0]))
    donnees = np.array([[100, 50, 120, 90, 0.9, c] for c in (0.0, 1.0, 0.5)], np.float32)
    detections = tracker.init_track(Boxes(donnees, (1, 1)))
    distances = tracker.get_dists(tracker.tracked_stracks, detections)[0]
    assert distances[1] - distances[0] == pytest.approx(0.3, abs=1e-5)
    assert distances[2] == pytest.approx(distances[0], abs=1e-5)


def test_sans_detection():
    assert suivre(
        creer_tracker("botsort"), np.zeros((0, 5)), np.zeros((10, 10, 3), np.uint8)
    ).shape == (0, 7)
