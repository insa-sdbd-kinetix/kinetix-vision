"""Ballon : baseline simple, on garde la détection `sports ball` la plus confiante."""

import numpy as np


def choisir_ballon(ballons):
    """Choisit le ballon le plus confiant de l'image.

    Parameters
    ----------
    ballons : np.ndarray
        Détections de ballon (m, 5) : x, y, largeur, hauteur, confiance.

    Returns
    -------
    np.ndarray or None
        La ligne la plus confiante, ou None s'il n'y a aucune détection.
    """
    if len(ballons) == 0:
        return None
    meilleur = int(np.argmax(ballons[:, 4]))
    return ballons[meilleur]
