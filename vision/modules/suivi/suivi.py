"""Suivi multi-objets avec les trackers intégrés à Ultralytics (ByteTrack, BoT-SORT).

On appelle le tracker image par image sur nos propres détections. Ça permet de retirer les
détections hors terrain entre la détection et le suivi.

Option `penalite_equipe` : chaque détection porte son équipe (0, 1, ou 0,5 si sa couleur est
incertaine) et chaque piste retient l'équipe de ses détections (moyenne glissante). Associer
une piste à une détection sûre de l'autre équipe coûte `penalite_equipe` de plus (la distance
de ByteTrack vaut 1 - IoU) : le tracker ne relie plus deux joueurs d'équipes différentes qui se
croisent. Sur C1 et C2 (journal du 17/12), la pénalité 0,3 fait passer l'IDF1 de 0,43 à 0,46
et de 0,30 à 0,34.
"""

import numpy as np
from ultralytics.engine.results import Boxes
from ultralytics.trackers.bot_sort import BOTSORT
from ultralytics.trackers.byte_tracker import BYTETracker, STrack
from ultralytics.utils import YAML, IterableSimpleNamespace
from ultralytics.utils.checks import check_yaml

# Poids de la dernière détection dans l'équipe retenue par une piste
ALPHA_EQUIPE = 0.1
# Une piste est sûre de son équipe quand sa moyenne est à plus de 0,25 de 0,5
CONFIANCE_PISTE = 0.25


def maj_equipe(piste, classe):
    """Met à jour l'équipe retenue par une piste avec la classe (équipe) d'une détection."""
    if classe in (0.0, 1.0):
        if piste.equipe is None:
            piste.equipe = classe
        else:
            piste.equipe = (1 - ALPHA_EQUIPE) * piste.equipe + ALPHA_EQUIPE * classe


def classe_piste(base):
    """Classe de piste Ultralytics (`STrack`) qui retient son équipe."""

    class PisteEquipe(base):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.equipe = None

        def activate(self, *args, **kwargs):
            super().activate(*args, **kwargs)
            maj_equipe(self, float(self.cls))

        def update(self, new_track, frame_id):
            super().update(new_track, frame_id)
            maj_equipe(self, float(new_track.cls))

        def re_activate(self, new_track, frame_id, new_id=False):
            super().re_activate(new_track, frame_id, new_id)
            maj_equipe(self, float(new_track.cls))

    return PisteEquipe


def classe_tracker(base, classe_de_piste):
    """Tracker Ultralytics dont le coût d'association tient compte de l'équipe."""

    class TrackerEquipe(base):
        # Utilisé par ByteTrack ; BoT-SORT crée ses pistes lui-même (pas de pénalité d'équipe)
        track_class = classe_de_piste

        def __init__(self, args, penalite_equipe=0.0):
            super().__init__(args)
            self.penalite_equipe = penalite_equipe

        def get_dists(self, tracks, detections):
            distances = super().get_dists(tracks, detections)
            if not self.penalite_equipe or len(tracks) == 0 or len(detections) == 0:
                return distances
            equipe_piste = np.array(
                [np.nan if getattr(t, "equipe", None) is None else t.equipe for t in tracks]
            )
            equipe_detection = np.array([float(d.cls) for d in detections])
            piste_sure = np.abs(equipe_piste - 0.5) > CONFIANCE_PISTE
            detection_sure = (equipe_detection == 0) | (equipe_detection == 1)
            differente = np.round(equipe_piste)[:, None] != equipe_detection[None, :]
            penalite = piste_sure[:, None] & detection_sure[None, :] & differente
            return distances + self.penalite_equipe * penalite

    return TrackerEquipe


TRACKERS = {
    "bytetrack": classe_tracker(BYTETracker, classe_piste(STrack)),
    "botsort": classe_tracker(BOTSORT, classe_piste(STrack)),
}


def creer_tracker(nom, penalite_equipe=0.0, **reglages):
    """Crée un tracker à partir de la config Ultralytics par défaut.

    Parameters
    ----------
    nom : str
        "bytetrack" ou "botsort".
    penalite_equipe : float, optional
        Coût ajouté pour associer une piste à une détection sûre de l'autre équipe (0 = sans).
    **reglages
        Clés de la config à remplacer, par exemple `track_buffer=60`.

    Returns
    -------
    BYTETracker or BOTSORT
        Le tracker, prêt à recevoir des détections.
    """
    config = YAML.load(check_yaml(nom + ".yaml"))
    if nom == "botsort":
        # Caméra fixe (règle de tournage du projet) et suivi sans image : pas de compensation
        config["gmc_method"] = "none"
    config.update(reglages)
    return TRACKERS[nom](IterableSimpleNamespace(**config), penalite_equipe)


def suivre(tracker, detections, image=None, equipes=None):
    """Met à jour le tracker avec les détections d'une image.

    Parameters
    ----------
    tracker : BYTETracker or BOTSORT
        Tracker créé par `creer_tracker`.
    detections : np.ndarray
        Détections (n, 5) : x, y, largeur, hauteur, confiance, en pixels.
    image : np.ndarray or None, optional
        Image BGR (ré-identification de BoT-SORT) ; inutile pour ByteTrack.
    equipes : np.ndarray or None, optional
        Équipe (n,) de chaque détection : 0, 1, ou 0,5 si incertaine.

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
    donnees[:, 5] = 0.5 if equipes is None else np.asarray(equipes, dtype=np.float32)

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
