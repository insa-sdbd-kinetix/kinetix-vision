"""Benchmark sur un dossier de vidéos : tout sauf le calcul du modèle, sur des données fausses."""

import csv

import numpy as np

from eval.benchmark import (
    chercher_verites,
    comparer_verites,
    ecrire,
    indicateurs,
    lire_positions,
    match_connu,
    mesurer_sol,
    statut_vue,
    videos_du_dossier,
)

RESERVES = ["128057", "F_20200220_1_0540"]


def resultat_fabrique(n=4):
    """Deux joueurs immobiles, un par équipe, et le ballon en (100, 100) une image sur deux."""
    frames = []
    for image in range(n):
        objets = [
            {
                "id": f"player_{piste}",
                "type": "player",
                "team": equipe,
                "position_m": [0.0, 0.0],
                "video_bbox_px": [x, 50.0, 20.0, 40.0],
            }
            for piste, equipe, x in ((1, "home", 10.0), (2, "away", 200.0))
        ]
        if image % 2 == 0:
            objets.append(
                {
                    "id": "ball",
                    "type": "ball",
                    "state": "detected",
                    "position_m": [0.0, 0.0],
                    "video_bbox_px": [95.0, 95.0, 10.0, 10.0],
                }
            )
        frames.append({"frame_index": image, "objects": objets})
    return {"metadata": {"fps": 2.0}, "frames": frames}


def test_statut_vue():
    assert statut_vue("128057", RESERVES).startswith("en partie : clip jamais appris")
    assert statut_vue("128057_2", RESERVES).startswith("oui : 2e mi-temps")
    assert statut_vue("F_20200220_1_0540_0570", RESERVES).startswith("en partie : clip de mesure")
    assert statut_vue("alfheim_anzhi_1", RESERVES).startswith("oui : caméra")
    assert statut_vue("117093", ["117093"]) == "en partie : validation (réglages)"
    assert statut_vue("autre_reserve", ["autre"]) == "oui (réservée)"
    assert statut_vue("118575_extrait", RESERVES).startswith("NON")
    assert statut_vue("F_20200220_1_0060_0090", RESERVES).startswith("NON ?")
    assert statut_vue("match_amateur", RESERVES) == "oui ? inconnue du dépôt"


def test_match_connu_prend_le_plus_long():
    assert match_connu("128057_clip", {"128057": {}, "12805": {}}) == "128057"
    assert match_connu("video", {"128057": {}}) is None


def test_videos_du_dossier(tmp_path):
    for nom in ("b.MP4", "a.mkv", "a.txt", "notes.md"):
        (tmp_path / nom).write_text("")
    assert [p.name for p in videos_du_dossier(tmp_path)] == ["a.mkv", "b.MP4"]


def test_chercher_verites(tmp_path):
    video = tmp_path / "clip.mp4"
    video.write_text("")
    assert chercher_verites(video, {}, tmp_path) == {}
    (tmp_path / "clip.txt").write_text("")
    (tmp_path / "clip.ballon.txt").write_text("")
    verites = chercher_verites(video, {}, tmp_path)
    assert verites == {"mot": tmp_path / "clip.txt", "ballon": tmp_path / "clip.ballon.txt"}


def test_chercher_verites_match_connu(tmp_path):
    (tmp_path / "ev.json").write_text("")
    (tmp_path / "b.npz").write_text("")
    (tmp_path / "m.txt").write_text("")
    video = tmp_path / "128057.mp4"
    fiche = {"mot": "m.txt", "evenements": "ev.json", "ballon": "b.npz", "debut_clip": 10}
    verites = chercher_verites(video, {"128057": fiche}, tmp_path)
    assert verites["match"] == "128057"
    assert verites["match_mot"] == tmp_path / "m.txt"
    assert verites["match_actions"]["evenements"] == str(tmp_path / "ev.json")
    assert verites["match_actions"]["debut_clip"] == 10
    # Fichiers absents (données pas téléchargées) : seulement le match
    assert chercher_verites(video, {"128057": fiche | {"ballon": "x.npz"}}, tmp_path).keys() == {
        "match",
        "match_mot",
    }


def test_indicateurs():
    analyse = {"passes": 3, "possession": 0.6, "shots": 1, "goals": 0}
    ligne = indicateurs(
        resultat_fabrique(),
        {"teams": {"home": analyse, "away": analyse | {"possession": 0.4}}},
        {"temps_total_s": 12.5, "energie_wh": 0.8},
    )
    assert ligne == {
        "duree_s": 2.0,
        "joueurs_par_image": 2.0,
        "identites": 2,
        "ballon_montre": 0.5,
        "temps_s": 12.5,
        "energie_wh": 0.8,
        "passes": 6,
        "possession_bleus": 0.6,
        "tirs": 2,
        "buts": 0,
    }
    assert "passes" not in indicateurs(resultat_fabrique(), None, None)


def test_ballon_image_x_y(tmp_path):
    # Image 0 : juste ; image 2 : ballon ailleurs ; image 1 : pas de ballon montré
    chemin = tmp_path / "clip.ballon.txt"
    np.savetxt(chemin, [[0, 100, 100], [1, 100, 100], [2, 300, 300]])
    ligne, utilisees, remarques = comparer_verites(resultat_fabrique(), {"ballon": chemin}, {})
    assert utilisees == ["ballon (image x y)"] and remarques == []
    assert ligne["ballon_images"] == 3
    assert ligne["ballon_juste"] == ligne["ballon_faux"] == ligne["ballon_absent"] == 0.333
    assert ligne["ballon_precision"] == 0.5


def test_mot_teamtrack(tmp_path):
    # Pistes 0 et 11 : les deux joueurs, aux mêmes boîtes ; piste 22 : le ballon
    lignes = []
    for image in range(4):
        lignes.append([image, 0, 10, 50, 20, 40, -1, -1, -1, -1])
        lignes.append([image, 11, 200, 50, 20, 40, -1, -1, -1, -1])
        lignes.append([image, 22, 95, 95, 10, 10, -1, -1, -1, -1])
    chemin = tmp_path / "clip.txt"
    np.savetxt(chemin, lignes, delimiter=",")
    ligne, utilisees, remarques = comparer_verites(resultat_fabrique(), {"mot": chemin}, {})
    assert utilisees == ["MOT"] and remarques == []
    assert ligne["joueurs_rappel"] == ligne["joueurs_precision"] == ligne["idf1"] == 1.0
    assert ligne["ballon_juste"] == ligne["ballon_absent"] == 0.5


def test_verite_cassee_ne_bloque_pas(tmp_path):
    chemin = tmp_path / "clip.ballon.txt"
    chemin.write_text("pas des nombres\n")
    ligne, utilisees, remarques = comparer_verites(resultat_fabrique(), {"ballon": chemin}, {})
    assert ligne == {} and utilisees == []
    assert remarques[0].startswith("ballon (image x y) : ValueError")


def test_ecrire(tmp_path):
    lignes = [
        {"video": "a", "verite": "aucune", "ballon_montre": 0.5, "remarques": "x | y"},
        {"video": "b", "verite": "MOT", "idf1": 0.4567},
    ]
    ecrire(lignes, tmp_path)
    md = (tmp_path / "benchmark.md").read_text(encoding="utf-8")
    assert "| a | – | – | aucune | – | – | – | – | 50 % |" in md
    assert "| b | – | – | 46 % |" in md  # seule la vidéo annotée dans le 2e tableau
    assert "x / y" not in md.split("## Comparaison")[1]
    with open(tmp_path / "benchmark.csv", encoding="utf-8") as f:
        rangs = list(csv.DictReader(f))
    assert [r["video"] for r in rangs] == ["a", "b"] and rangs[1]["idf1"] == "0.4567"


def test_chercher_positions_et_gsr(tmp_path):
    video = tmp_path / "128057_2.mp4"
    video.write_text("")
    (tmp_path / "128057_2.positions.txt").write_text("")
    (tmp_path / "g.npy").write_text("")
    fiche = {"gsr_compact": "g.npy", "debut_clip": 5}
    verites = chercher_verites(video, {"128057_2": fiche, "128057": {}}, tmp_path)
    assert verites["positions"] == tmp_path / "128057_2.positions.txt"
    assert verites["match"] == "128057_2"
    assert verites["match_gsr"] == tmp_path / "g.npy" and verites["match_debut"] == 5


def resultat_au_sol(n=60, fps=25.0):
    """Trois joueurs qui avancent en x, positions en mètres (origine au coin)."""
    frames = []
    for image in range(n):
        objets = [
            {"id": f"player_{piste}", "type": "player", "position_m": [10.0 + image * 0.1, y]}
            for piste, y in ((1, 10.0), (2, 30.0), (3, 50.0))
        ]
        frames.append({"frame_index": image, "objects": objets})
    meta = {"fps": fps, "pitch_dimensions_m": {"length": 105.0, "width": 68.0}}
    return {"metadata": meta, "frames": frames}


def test_mesurer_sol_retrouve_sens_et_decalage(tmp_path):
    # Deux des trois joueurs, terrain dans l'autre sens, horloge en retard de 4 images, 30 cm
    resultat = resultat_au_sol()
    lignes = []
    for image in range(4, 60):
        for piste, y in ((7, 10.0), (8, 30.0)):
            x = 10.0 + image * 0.1
            lignes.append((image - 4, piste, 105.0 - x, y + 0.3))
    chemin = tmp_path / "v.positions.txt"
    np.savetxt(
        chemin, lignes, fmt=["%d", "%d", "%.3f", "%.3f"], header="une_equipe recaler | essai"
    )
    verite, complete, recaler = lire_positions(chemin)
    assert not complete and recaler and len(verite) == 56
    ligne = mesurer_sol(resultat, verite, complete, recaler)
    assert ligne["sol_rappel"] == 1.0
    assert ligne["sol_erreur_med_m"] == 0.3
    assert ligne["sol_recalage"] == "sens x, +0.16 s"
    assert "sol_precision" not in ligne  # une seule équipe annotée


def test_mesurer_sol_complet_sans_recalage():
    resultat = resultat_au_sol(n=10)
    verite = {
        image: (np.array([1, 2]), np.array([[10.0 + image * 0.1, 10.0], [60.0, 60.0]]))
        for image in range(10)
    }
    ligne = mesurer_sol(resultat, verite, True, False)
    assert ligne["sol_rappel"] == 0.5 and ligne["sol_precision"] == round(1 / 3, 3)
    assert ligne["sol_recalage"] == "sens aucune, +0.00 s"
