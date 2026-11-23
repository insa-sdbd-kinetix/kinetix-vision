import numpy as np

from vision.modules.ballon.ballon import choisir_ballon


def test_garde_le_plus_confiant():
    b = np.array([[0, 0, 5, 5, 0.2], [10, 10, 5, 5, 0.7]])
    assert choisir_ballon(b)[0] == 10
    assert choisir_ballon(np.zeros((0, 5))) is None
