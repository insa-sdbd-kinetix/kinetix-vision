"""Lisse les positions d'un result.json déjà calculé, sans relancer la détection.

Exemple :
    python eval/lisser_resultat.py eval/resultats/<essai>.json [--duree 0.5]
    -> eval/resultats/<essai>_lisse.json (+ .essai.json), à passer ensuite à eval/evaluer.py

Utilise la même fonction que run.py (`lisser_positions`) : le résultat est le même que si
l'essai avait tourné avec le lissage activé.
"""

import argparse
import json
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE))
from eval.chargeurs import lire_json  # noqa: E402
from run import lisser_positions  # noqa: E402


def ecrire(donnees, chemin, indent=None):
    """Écrit un fichier JSON terminé par un retour à la ligne.

    Parameters
    ----------
    donnees : dict
        Données à écrire.
    chemin : Path
        Chemin du fichier.
    indent : int or None, optional
        Indentation.
    """
    with open(chemin, "w", encoding="utf-8") as f:
        json.dump(donnees, f, indent=indent)
        f.write("\n")


def main():
    parseur = argparse.ArgumentParser()
    parseur.add_argument("resultat")
    parseur.add_argument("--duree", type=float, default=0.5, help="fenêtre en secondes")
    args = parseur.parse_args()

    source = Path(args.resultat).resolve()
    resultat = lire_json(source)
    essai = lire_json(source.with_suffix(".essai.json"))
    lisser_positions(resultat, args.duree)

    sortie = source.with_name(source.stem + "_lisse.json")
    essai["nom"] = essai["nom"] + "_lisse"
    essai["resultat"] = str(sortie.relative_to(RACINE))
    essai["lissage_s"] = args.duree
    ecrire(resultat, sortie)
    ecrire(essai, sortie.with_suffix(".essai.json"), indent=2)
    print(sortie)


if __name__ == "__main__":
    main()
