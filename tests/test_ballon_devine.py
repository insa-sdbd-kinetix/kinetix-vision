"""Apprentissage du ballon deviné par les joueurs, sur des matchs inventés."""

import json

import numpy as np
import torch

from entrainement.ballon_devine import (
    Exemples,
    charger,
    ecrire,
    entrainer,
    entrainer_jeu,
    exemple,
    lire_metrica,
)
from vision.modules.ballon.avis_joueurs import FENETRE, MESURES, PLACES, Devin, charger_modele
from vision.modules.ballon.jeu_en_cours import charger_jeu


def mi_temps(dossier, nom, n=200):
    """Quatre joueurs ; le ballon suit le premier, et sort du terrain à la fin."""
    hasard = np.random.default_rng(0)
    positions = np.cumsum(hasard.normal(0, 0.2, (n, 4, 2)), axis=0) + [50, 30]
    ballon = np.c_[positions[:, 0], np.zeros(n)]
    ballon[-1, 0] = 200
    vu = np.ones(n, bool)
    vu[:20] = False
    ecrire(dossier / nom, positions, [0, 0, 1, 1], ballon, vu, 1)
    return dossier / nom


def test_charger_ramene_le_ballon_au_bord(tmp_path):
    donnees = charger(mi_temps(tmp_path, "A_1.npz"))
    assert donnees["ballon"][-1, 0] == 108
    assert donnees["vu"].sum() == 180


def test_exemple_retourne_joueurs_et_ballon_ensemble(tmp_path):
    donnees = charger(mi_temps(tmp_path, "A_1.npz"))
    donnees["ballon"][-1] = donnees["positions"][-1, 0]
    for graine in range(8):
        mesures, presents, places, ballon, connu = exemple(donnees, np.random.default_rng(graine))
        assert mesures.shape == (FENETRE, PLACES, MESURES)
        assert presents[:, 4:].sum() == 0  # quatre joueurs seulement
        ecarts = np.linalg.norm(places - ballon[:, None], axis=2)
        proche = np.nanmedian(ecarts[:, :4], axis=0).min()
        assert proche < 1.0  # le ballon reste aux pieds de son joueur
        # Équipe et côté retournés ensemble : le signe du sens d'attaque suit
        assert set(np.unique(mesures[:, :4, 6])) == {-1.0, 1.0}


def test_exemples_ne_changent_pas_pour_une_graine(tmp_path):
    donnees = charger(mi_temps(tmp_path, "A_1.npz"))
    un, deux = Exemples([donnees], 3, 5), Exemples([donnees], 3, 5)
    assert np.array_equal(un[1][0], deux[1][0]) and not np.array_equal(un[1][0], un[2][0])


def test_entrainer_ecrit_un_reseau_lisible(tmp_path, capsys):
    mi_temps(tmp_path, "A_1.npz")
    mi_temps(tmp_path, "B_1.npz")
    torch.manual_seed(0)
    entrainer(tmp_path, tmp_path / "devin.pt", sans=["B"], pas=2, lot=2, ouvriers=0, juges=4)
    sortie = capsys.readouterr().out
    assert "1 mi-temps, 1 retirées" in sortie and "écart médian" in sortie
    assert sum(p.numel() for p in charger_modele(tmp_path / "devin.pt").parameters()) > 1e5


def test_entrainer_jeu_ecrit_un_reseau_lisible(tmp_path, capsys):
    mi_temps(tmp_path, "J03AAA_1.npz")
    mi_temps(tmp_path, "J03BBB_1.npz")
    mi_temps(tmp_path, "1886347_1.npz")  # pas annotée « en jeu » : laissée de côté
    torch.save(Devin().state_dict(), tmp_path / "devin.pt")
    poids = tmp_path / "jeu.pt"
    entrainer_jeu(tmp_path, tmp_path / "devin.pt", poids, ["J03BBB"], pas=2, lot=2, ouvriers=0)
    sortie = capsys.readouterr().out
    assert "1 mi-temps, 1 retirées" in sortie and "instants justes" in sortie
    assert sum(p.numel() for p in charger_jeu(poids).parameters()) > 1e5


def test_lire_metrica_csv_et_epts(tmp_path):
    n = 500
    for cote, x in (("Home", 0.75), ("Away", 0.25)):  # l'équipe qui reçoit commence à droite
        entete = "\n".join([",,,Home"] * 3)
        lignes = [
            f"{1 if k < n // 2 else 2},{k},{k / 25},{x},0.5,NaN,NaN,"
            + ("NaN,NaN" if k < 10 else "0.5,0.25")
            for k in range(n)
        ]
        texte = entete + "\n" + "\n".join(lignes)
        (tmp_path / f"g1_RawTrackingData_{cote}_Team.csv").write_text(texte)
    lues = list(lire_metrica(tmp_path, "1"))
    assert [numero for numero, *_ in lues] == [1, 2]
    _, positions, equipes, ballon, vu = lues[0]
    assert positions.shape == (n // 2, 2, 2)  # la colonne vide est retirée
    assert list(equipes) == [1, 0]
    assert np.allclose(ballon[20], [52.5, 17])
    assert vu.sum() == n // 2 - 10

    joueurs = ";".join(["0.2,0.5"] * 11 + ["0.8,0.5"] * 11)
    lignes = [f"{k}:{joueurs}:0.5,0.5" for k in range(1, n + 1)]
    (tmp_path / "Sample_Game_3_tracking.txt").write_text("\n".join(lignes))
    actions = {
        "data": [{"period": 1, "start": {"frame": 1}}, {"period": 2, "start": {"frame": 300}}]
    }
    (tmp_path / "Sample_Game_3_events.json").write_text(json.dumps(actions))
    premiere, seconde = lire_metrica(tmp_path, "3")
    assert len(premiere[1]) == 274 and len(seconde[1]) == n - 274
    assert list(premiere[2]) == [0] * 11 + [1] * 11
