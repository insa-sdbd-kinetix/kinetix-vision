"""Tests de la vérité ballon au pixel (eval/verite_pixel.py), sur des données inventées."""

from eval.verite_pixel import comparer, construire_verite, lire_notes


def test_lire_notes_et_construire(tmp_path):
    notes = tmp_path / "notes.txt"
    notes.write_text("# commentaire\n10 2\n20 0\n30 M 250 125\n", encoding="utf-8")
    lues = lire_notes(notes)
    assert lues == {10: 2, 20: 0, 30: (250.0, 125.0)}
    fiches = [
        {"image": 10, "gsr_px": [0, 0], "candidats": [{"x": 1, "y": 1}, {"x": 50, "y": 60}]},
        {"image": 20, "gsr_px": [0, 0], "candidats": []},
        {"image": 30, "gsr_px": [1000, 500], "candidats": []},
    ]
    verite = construire_verite(lues, fiches)
    assert verite[10] == [50, 60]
    assert 20 not in verite
    # Le coin de la zone est à (1000 - 250, 500 - 125) : le point (250, 125) en est le centre
    assert verite[30] == [1000, 500]


def test_comparer():
    verite = {1: (100, 100), 2: (200, 200), 3: (300, 300)}
    ballons = {1: (105, 100), 2: (260, 200)}  # 1 juste, 2 faux, 3 manqué
    bilan = comparer(verite, ballons)
    assert (bilan["justes"], bilan["faux"], bilan["manques"]) == (1, 1, 1)
    assert bilan["precision"] == 0.5
