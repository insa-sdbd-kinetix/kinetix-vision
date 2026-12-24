"""Bilan court d'une vidéo de test, sur un résultat fabriqué."""

from tester import bilan


def test_bilan_en_six_lignes():
    joueur = {"id": "player_1", "type": "player"}
    images = [{"objects": [joueur, {"id": "ball", "type": "ball"}]}, {"objects": [joueur]}]
    equipe = {"passes": 3, "passes_completed": 2, "possession": 0.5, "shots": 1, "goals": 0}
    lignes = bilan(
        {"frames": images}, {"teams": {"home": equipe, "away": equipe | {"possession": None}}}
    )
    assert len(lignes) == 6
    assert "1.0 par image, 1 identités" in lignes[0]
    assert "50 %" in lignes[1]
    assert lignes[2] == "Passes : 6 (bleus 3, oranges 3), dont 4 réussies"
    assert lignes[3].endswith("oranges ?")
