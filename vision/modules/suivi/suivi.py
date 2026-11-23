"""Suivi multi-objets avec les trackers intégrés à Ultralytics (ByteTrack, BoT-SORT).

On appelle le tracker image par image sur nos propres détections. Ça permet de retirer les
détections hors terrain entre la détection et le suivi.
"""

import numpy as np
from ultralytics.engine.results import Boxes
from ultralytics.trackers.bot_sort import BOTSORT
from ultralytics.trackers.byte_tracker import BYTETracker
from ultralytics.utils import YAML, IterableSimpleNamespace
from ultralytics.utils.checks import check_yaml

TRACKERS = {"bytetrack": BYTETracker, "botsort": BOTSORT}


def creer_tracker(nom, **reglages):
    """Crée un tracker à partir de la config Ultralytics par défaut.

    Parameters
    ----------
    nom : str
        "bytetrack" ou "botsort".
    **reglages
        Clés de la config à remplacer, par exemple `track_buffer=60`.

    Returns
    -------
    BYTETracker or BOTSORT
        Le tracker, prêt à recevoir des détections.
    """
    config = YAML.load(check_yaml(nom + ".yaml"))
    config.update(reglages)
    classe_tracker = TRACKERS[nom]
    return classe_tracker(args=IterableSimpleNamespace(**config))


def suivre(tracker, detections, image):
    """Met à jour le tracker avec les détections d'une image.

    Parameters
    ----------
    tracker : BYTETracker or BOTSORT
        Tracker créé par `creer_tracker`.
    detections : np.ndarray
        Détections (n, 5) : x, y, largeur, hauteur, confiance, en pixels.
    image : np.ndarray or None
        Image BGR. BoT-SORT s'en sert pour compenser le mouvement de la caméra.

    Returns
    -------
    np.ndarray
        Pistes (m, 7) : x, y, largeur, hauteur, id, confiance, index de la détection.
    """
    detections = np.asarray(detections, dtype=np.float32).reshape(-1, 5)

    # Le tracker attend des boîtes [x1, y1, x2, y2, confiance, classe]
    donnees = np.zeros((len(detections), 6), dtype=np.float32)
    donnees[:, 0] = detections[:, 0]
    donnees[:, 1] = detections[:, 1]
    donnees[:, 2] = detections[:, 0] + detections[:, 2]
    donnees[:, 3] = detections[:, 1] + detections[:, 3]
    donnees[:, 4] = detections[:, 4]

    if image is not None:
        forme = image.shape[:2]
    else:
        forme = (1, 1)
    sortie = tracker.update(Boxes(donnees, forme), image)
    if len(sortie) == 0:
        return np.zeros((0, 7), dtype=np.float32)

    # Sortie du tracker : [x1, y1, x2, y2, id, confiance, classe, index]
    sortie = np.asarray(sortie, dtype=np.float32)
    pistes = np.zeros((len(sortie), 7), dtype=np.float32)
    pistes[:, 0] = sortie[:, 0]
    pistes[:, 1] = sortie[:, 1]
    pistes[:, 2] = sortie[:, 2] - sortie[:, 0]
    pistes[:, 3] = sortie[:, 3] - sortie[:, 1]
    pistes[:, 4] = sortie[:, 4]
    pistes[:, 5] = sortie[:, 5]
    pistes[:, 6] = sortie[:, 7]
    return pistes
