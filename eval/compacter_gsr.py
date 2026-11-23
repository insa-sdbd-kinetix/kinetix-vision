"""Copie compacte du GSR : python eval/compacter_gsr.py <gsr.json> <sortie.npy>

Lit le JSON en flux (peu de RAM) et garde un tableau float32, voir chargeurs.GSR_COLONNES.
Le fichier brut (2,7 Go) peut ensuite être supprimé : il se retélécharge.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from chargeurs import compacter_gsr  # noqa: E402


def main():
    parseur = argparse.ArgumentParser()
    parseur.add_argument("source", help="fichier GSR JSON d'une mi-temps")
    parseur.add_argument("sortie", help="fichier .npy à écrire")
    args = parseur.parse_args()

    tableau = compacter_gsr(args.source)
    np.save(args.sortie, tableau)

    n_images = int(tableau[:, 0].max()) + 1
    n_pistes = len(np.unique(tableau[:, 1]))
    print(f"{len(tableau)} lignes, {n_images} images, {n_pistes} pistes")


if __name__ == "__main__":
    main()
