import numpy as np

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


def test_sans_detection():
    assert suivre(
        creer_tracker("botsort"), np.zeros((0, 5)), np.zeros((10, 10, 3), np.uint8)
    ).shape == (0, 7)
