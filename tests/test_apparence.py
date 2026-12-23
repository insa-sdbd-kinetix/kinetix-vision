import numpy as np

from vision.modules.suivi.apparence import ModeleApparence, decouper, decrire, recouvrements


def test_recouvrements_part_de_la_boite_cachee():
    boites = np.array([[0, 0, 10, 10], [5, 0, 10, 10], [50, 50, 10, 10]], dtype=float)
    assert np.allclose(recouvrements(boites), [0.5, 0.5, 0])


def test_decouper_convertit_en_rgb_et_reste_dans_l_image():
    image = np.zeros((50, 50, 3), np.uint8)
    image[:, :, 0] = 200  # bleu en BGR
    vignette = decouper(image, [-5, 30, 20, 40])
    assert vignette.shape == (128, 64, 3)
    assert (vignette[:, :, 2] == 200).all()
    assert (decouper(image, [100, 100, 5, 5]) == 0).all()


def test_decrire_donne_des_vecteurs_de_longueur_1():
    modele = ModeleApparence(3).eval()
    vignettes = [np.random.default_rng(k).integers(0, 255, (128, 64, 3), np.uint8) for k in (0, 1)]
    vecteurs, autre = decrire(modele, vignettes)
    assert autre.shape == (2,)
    assert vecteurs.shape == (2, 512)
    assert np.allclose(np.linalg.norm(vecteurs, axis=1), 1, atol=1e-4)
    assert decrire(modele, [])[0].shape == (0, 512)
