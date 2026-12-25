"""Matchs publics simulés, sur des trajectoires inventées."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from entrainement.actions_match import perte, tirage  # noqa: E402
from entrainement.matchs_publics import (  # noqa: E402
    caler,
    camera,
    lire_actions,
    lire_positions,
    preparer_mi_temps,
    simuler,
    sorties,
)
from vision.modules.actions.reseau import GENRES  # noqa: E402

N = 600


def scene():
    """Deux joueurs immobiles ; le ballon part du premier à l'image 200, sort à 400."""
    joueurs = np.empty((N, 2, 2))
    joueurs[:, 0], joueurs[:, 1] = (50, 30), (70, 30)
    x = np.r_[np.full(200, 50.0), np.linspace(50, 105, 200), np.full(200, 105.2)]
    jeu = np.arange(N) < 400
    return np.c_[x, np.full(N, 30.0), np.zeros(N), jeu], joueurs


def test_camera_aller_retour():
    vers_image, vers_sol = camera(15.0, 20.0, 52.5, 1400.0)
    places = np.array([[0.0, 0.0], [52.5, 34.0], [105.0, 68.0]])
    assert np.allclose(vers_sol(vers_image(places, 0.0)), places)
    # Un ballon en l'air paraît plus loin de la caméra qu'il n'est
    assert vers_sol(vers_image(places, 3.0))[1, 1] < 34.0


def test_contact_retrouve_malgre_une_date_fausse():
    ballon, joueurs = scene()
    ((image, nom, joueur),) = caler([(188.0, "PASS", 0)], ballon[:, :3], joueurs)
    assert (nom, joueur) == ("PASS", 0) and abs(image - 200) <= 4
    # Un joueur loin du ballon : action laissée de côté
    assert caler([(100.0, "PASS", 1)], ballon[:, :3], joueurs)[0][1] is None


def test_sortie_datee_par_l_arret():
    assert sorties(scene()[0]).tolist() == [399]


def test_simulation_proche_du_vrai():
    ballon, joueurs = scene()
    vue = simuler(ballon, joueurs, np.random.default_rng(0))
    ecarts = np.linalg.norm(vue["positions"] - joueurs, axis=2)
    assert np.nanmedian(ecarts) < 1.0
    assert vue["boites"].shape == (N, 2, 4)
    vu = np.isfinite(vue["ballon_px"][:, 0])
    assert 0 < vu.sum() < N and (vue["confiances"][~vu] == 0).all()


def test_notes_inconnues_non_apprises():
    ballon, joueurs = scene()
    positions = {
        "debut": 1000.0,
        "ballon": ballon,
        "joueurs": {"a": ("rouges", joueurs[:, 0]), "b": ("bleus", joueurs[:, 1])},
    }
    actions = [(1008.0, "PASS", "a"), (1020.0, None, None)]
    m = preparer_mi_temps(positions, actions, "rouges", np.random.default_rng(0))
    genres = list(GENRES)
    lance = m["cibles"][:, genres.index("lance")]
    image = int(np.nanargmax(lance))
    assert abs(image - 200) <= 4 and m["auteurs"][image] == 0
    assert np.isnan(lance[500]) and np.isnan(m["cibles"][:, genres.index("conduite")]).all()
    assert np.nanmax(m["cibles"][:, genres.index("sortie")]) == 1


def test_perte_ignore_les_notes_inconnues():
    sorties_reseau = torch.zeros(1, 10, len(GENRES))
    notes = torch.zeros(1, 10, len(GENRES))
    pleine = perte(sorties_reseau, notes)
    notes[0, 5:] = float("nan")
    assert 0 < perte(sorties_reseau, notes) < pleine


def test_tirage_selon_la_part():
    court, long = {"ballon": np.zeros(100)}, {"ballon": np.zeros(300)}
    assert np.allclose(tirage([court, long], [long], 0.4), [0.15, 0.45, 0.4])
    assert np.allclose(tirage([court, long], [], 0.4), [0.25, 0.75])


def test_lecture_des_fichiers(tmp_path):
    tete = '<FrameSet GameSection="firstHalf" MatchId="m" TeamId="{}" PersonId="{}">\n'
    frame = '<Frame N="{}" T="2023-05-27T13:30:12.600+00:00" X="{}" Y="0.00"{} M="1"{}/>\n'
    texte = tete.format("BALL", "b")
    texte += "".join(frame.format(k, k - 10, ' Z="0.50"', ' BallStatus="1"') for k in (10, 11, 12))
    texte += "</FrameSet>\n" + tete.format("rouges", "a") + frame.format(11, 5, "", "")
    (tmp_path / "p.xml").write_text(texte, encoding="utf-8")
    ici = lire_positions(tmp_path / "p.xml")[1]
    assert np.allclose(ici["ballon"][:, 0], [52.5, 53.5, 54.5])
    equipe, places = ici["joueurs"]["a"]
    assert equipe == "rouges" and np.isnan(places[0, 0]) and places[1, 0] == 57.5

    date = "2023-05-27T15:30:1{}.000+02:00"
    (tmp_path / "a.xml").write_text(
        f"""<R><Event EventTime="{date.format(2)}"><KickOff GameSection="firstHalf"
        TeamLeft="rouges"><Play Player="a" Height="flat"><Pass/></Play></KickOff></Event>
        <Event EventTime="{date.format(5)}"><ShotAtGoal Player="c"/></Event>
        <Event EventTime="{date.format(4)}"><Play Player="b" Height="high"><Cross/></Play></Event>
        <Event EventTime="{date.format(6)}"><Foul/></Event></R>""",
        encoding="utf-8",
    )
    actions, a_gauche = lire_actions(tmp_path / "a.xml")
    assert [a[1:] for a in actions] == [("PASS", "a"), ("CROSS", "b"), ("SHOT", "c")]
    assert a_gauche == {1: "rouges"}
