"""Tests de « le jeu est-il en cours ? », sur des déplacements et des réseaux inventés."""

import numpy as np
import torch

import analyser
import run
from tests.test_avis_joueurs import scene
from vision.modules.actions.reseau import GENRES, ecarter_arrets
from vision.modules.ballon import jeu_en_cours
from vision.modules.ballon.avis_joueurs import corriger_confiances, reperer_pieds
from vision.modules.ballon.jeu_en_cours import SANS_JOUEUR, Jeu, chance_de_jeu, noter_jeu


class Vitesse(torch.nn.Module):
    """Faux réseau : le jeu est en cours quand les joueurs courent."""

    def __init__(self):
        super().__init__()
        self.poids = torch.nn.Parameter(torch.zeros(1))

    def forward(self, mesures, presents):
        allure = mesures[..., 2:4].norm(dim=-1).sum(dim=2) / presents.sum(dim=2).clamp(min=1)
        return 20 * (allure - 0.2)


def course_puis_arret(n=1500):
    """Vingt joueurs qui courent à 3 m/s pendant une moitié de l'extrait, puis s'arrêtent."""
    x = np.minimum(np.arange(n), n // 2) * 3 / 25
    positions = np.zeros((n, 20, 2), np.float32)
    positions[..., 0] = 5 + x[:, None]
    positions[..., 1] = np.linspace(4, 64, 20)
    return positions, np.repeat([0, 1], 10)


def test_noter_jeu_voit_l_arret():
    positions, equipes = course_puis_arret()
    notes = noter_jeu(Vitesse(), positions, equipes, 25, (105, 68))
    assert notes.shape == (1500,)
    assert (notes[50:700] > 0).all() and (notes[800:] < 0).all()


def test_noter_jeu_suit_la_cadence_et_la_taille_du_terrain():
    positions, equipes = course_puis_arret()
    notes = noter_jeu(Vitesse(), positions[::2], equipes, 12.5, (105, 68))
    assert len(notes) == 750 and (notes[30:340] > 0).all() and (notes[400:] < 0).all()
    petites = noter_jeu(Vitesse(), positions / 2, equipes, 25, (52.5, 34))
    assert np.allclose(petites, noter_jeu(Vitesse(), positions, equipes, 25, (105, 68)), atol=1e-3)


def test_noter_jeu_sans_joueur():
    rien = np.full((60, 3, 2), np.nan, np.float32)
    assert (noter_jeu(Jeu().eval(), rien, np.array([0, 1, 1]), 25, (105, 68)) == SANS_JOUEUR).all()
    assert (noter_jeu(Jeu(), rien[:, :0], np.zeros(0), 25, (105, 68)) == SANS_JOUEUR).all()
    assert len(noter_jeu(Jeu(), rien[:0], np.zeros(3), 25, (105, 68))) == 0


def test_chance_de_jeu_reprend_en_avance():
    notes = np.r_[np.full(100, 9.0), np.full(200, -9.0), np.full(100, 9.0)]
    en_jeu = chance_de_jeu(notes, 25, 2.0, 2.0, 0.4) > 0.5
    assert en_jeu[:110].all() and not en_jeu[110:250].any() and en_jeu[250:].all()
    assert (chance_de_jeu(np.full(50, -1.0), 25, 2.0, 2.0, 0.4) > 0.5).all()  # pas assez sûr


def test_corriger_confiances_pendant_un_arret():
    reglages = {"poids": 1.0, "neutre": -7.0, "malus_max": 4.0, "bonus_max": 3.5, "arret": 4.0}
    chaussure = np.array([0.3, 0.3])
    joue, arrete = corriger_confiances(
        chaussure, np.array([-3.0, -3.0]), **reglages, en_jeu=np.array([1.0, 0.0])
    )
    assert joue > 0.9 and arrete < 0.02


def test_ecouter_joueurs_se_mefie_pendant_un_arret(monkeypatch, tmp_path):
    au_pied, seul = [106.0, 292, 8, 8, 0.4], [600.0, 300, 8, 8, 0.4]
    images, cfg, table = scene(monkeypatch, [au_pied, seul])
    avant = run.ecouter_joueurs(images, cfg, table, 25)
    poids = tmp_path / "jeu.pt"
    poids.touch()
    cfg["jeu_en_cours"] = {"modele": str(poids), "prudence": 2.0, "avant_s": 2.0, "apres_s": 0.5}
    monkeypatch.setattr(jeu_en_cours, "charger_jeu", lambda _: None)
    monkeypatch.setattr(jeu_en_cours, "noter_jeu", lambda _, p, *a: np.full(len(p), -9.0))
    pendant = run.ecouter_joueurs(images, cfg, table, 25)
    assert all(a[0, 4] > 0.8 and p[0, 4] < 0.05 for p, a in zip(pendant, avant, strict=True))
    assert all(np.allclose(p[1, 4], 0.4) for p in pendant)  # ballon posé loin des joueurs


def test_reperer_pieds():
    boites = np.array([[100.0, 100, 20, 60, 1]])
    milieux = np.array([[110.0, 158], [110, 110], [124, 150], [140, 158], [110, 175]])
    candidats = np.c_[milieux - 4, np.full((5, 2), 8.0)]
    assert reperer_pieds(candidats, boites, 0.3).tolist() == [True, False, True, False, False]
    assert not reperer_pieds(candidats, boites[:0], 0.3).any()
    assert len(reperer_pieds(candidats[:0], boites, 0.3)) == 0


def test_ecarter_arrets_garde_les_sorties():
    genres = np.full((3, len(GENRES)), 0.5)
    notes = ecarter_arrets(genres, np.array([1.0, 0.5, 0.0]), 1.0)
    sortie = list(GENRES).index("sortie")
    assert np.allclose(notes[:, sortie], 0.5) and np.allclose(notes[0], 0.5)
    autres = np.delete(notes, sortie, axis=1)
    assert np.allclose(autres[1], 1 / 3) and (autres[2] < 0.01).all()


def test_lire_arrets(monkeypatch, tmp_path):
    positions, equipes = course_puis_arret()
    positions[:, 10:, 0] = 105 - positions[:, 10:, 0]  # l'autre équipe part de l'autre but
    t = {"positions": positions, "equipes": equipes}
    poids = tmp_path / "jeu.pt"
    cfg = {"jeu_en_cours": {"modele": str(poids), "prudence": 2.0, "avant_s": 2.0, "apres_s": 0.5}}
    assert analyser.lire_arrets(t, 25, (105, 68), cfg) == (None, None)  # pas de poids
    poids.touch()
    monkeypatch.setattr(analyser, "charger_jeu", lambda _: Vitesse())
    notes, en_jeu = analyser.lire_arrets(t, 25, (105, 68), cfg)
    assert abs((notes > 0).mean() - 0.5) < 0.05
    assert (en_jeu[:700] > 0.9).all() and (en_jeu[900:1400] < 0.2).all()
    t["equipes"] = np.zeros(20, int)
    assert analyser.lire_arrets(t, 25, (105, 68), cfg) == (None, None)
