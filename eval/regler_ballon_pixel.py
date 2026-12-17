"""Règle le choix du ballon hors ligne, contre la vérité au pixel (SCRUM-203).

Rejoue, à partir des détections gardées en cache par `run.py --cache-detections`, les étapes
qui suivent la détection du ballon : filtre hors terrain, filtre « sur un joueur », retrait
des candidats immobiles, trajectoire et repli au pied du joueur. Le suivi des joueurs n'est
pas rejoué : le repli utilise les personnes détectées. Chaque variante change des clés de la
section `ballon` de la config (clés pointées), et on compare à `eval/verite_ballon/`.

Exemple :
    python eval/regler_ballon_pixel.py --match 128057 \
        --cache donnees/cache/detections/<fichier>.npz \
        --variante base: --variante avec_filtre:kinetix.filtre_joueur.part_haute=0.7

Les caches viennent du détecteur kinetix : le filtre « sur un joueur » est celui de
`ballon.kinetix.filtre_joueur` s'il existe, comme dans `run.py`.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval.verite_pixel import comparer  # noqa: E402
from vision.modules.ballon.ballon import (  # noqa: E402
    centres,
    combler_avec_joueurs,
    retirer_immobiles,
    sur_un_joueur,
    trajectoire_ballon,
    trajectoire_par_fenetres,
)


def appliquer(section, texte):
    """Applique `cle.sous=valeur,...` (valeurs lues en YAML) à une copie de `section`."""
    section = json.loads(json.dumps(section))
    for morceau in filter(None, texte.split(",")):
        cle, valeur = morceau.split("=", 1)
        cible = section
        *chemin, derniere = cle.split(".")
        for c in chemin:
            cible = cible.setdefault(c, {})
        cible[derniere] = yaml.safe_load(valeur)
    return section


def plus_confiant(numeros, candidats):
    """Candidat le plus confiant de chaque image : {numéro: (x, y, False)}."""
    choix = {}
    for n, c in zip(numeros, candidats, strict=True):
        if len(c):
            k = int(np.argmax(c[:, 4]))
            choix[n] = (*centres(c[k : k + 1])[0], False, float(c[k, 4]))
    return choix


def choisir(numeros, candidats, personnes, reglages, simple=False):
    """Ballon de chaque image, comme `run.choisir_ballons_extrait`.

    `reglages["choix"]` (essais) : `mode` = trajectoire (défaut), simple_imm (le plus
    confiant après retrait des immobiles) ou hybride (trajectoire, mais le plus confiant
    gagne quand sa confiance dépasse `seuil`).

    Returns
    -------
    dict
        {numéro: (x, y, interpolé)} centre du ballon choisi.
    """
    if simple:
        return {n: c[:3] for n, c in plus_confiant(numeros, candidats).items()}
    gardes, _ = retirer_immobiles(candidats, **reglages.get("immobiles", {}))
    mode = reglages.get("choix", {}).get("mode", "trajectoire")
    if mode == "simple_imm":
        return {n: c[:3] for n, c in plus_confiant(numeros, gardes).items()}
    fenetre = reglages.get("fenetre_images")
    if fenetre:
        trajectoire = trajectoire_par_fenetres(
            numeros, gardes, reglages.get("trajectoire"), fenetre
        )
    else:
        trajectoire = trajectoire_ballon(numeros, gardes, reglages.get("trajectoire"))
    if reglages.get("repli_joueur"):
        trajectoire = combler_avec_joueurs(
            numeros, trajectoire, personnes, **reglages["repli_joueur"]
        )
    choix = {
        n: (*centres(np.asarray(b)[None, :5])[0], interpole)
        for n, (b, interpole) in trajectoire.items()
    }
    if mode == "hybride":
        seuil = reglages["choix"].get("seuil", 0.5)
        for n, c in plus_confiant(numeros, gardes).items():
            if c[3] >= seuil:
                choix[n] = c[:3]
    return choix


def main():
    parseur = argparse.ArgumentParser()
    parseur.add_argument("--match", required=True)
    parseur.add_argument("--cache", required=True)
    parseur.add_argument("--variante", action="append", required=True, help="nom:cle=val,...")
    parseur.add_argument("--config", default="configs/football.yaml")
    parseur.add_argument("--debut", type=int, default=0)
    parseur.add_argument("--fin", type=int, default=5976)
    args = parseur.parse_args()

    from eval.verite_pixel import charger_verite
    from run import (
        charger_cache,
        charger_config,
        charger_table,
        filtre_joueur_ballon,
        filtre_terrain,
    )

    cfg = charger_config(args.config, args.match)
    table = charger_table(cfg)
    cache = charger_cache(args.cache)
    verite = charger_verite(args.match)
    numeros = [n for n in range(args.debut, args.fin) if n in cache]

    personnes = []
    for n in numeros:
        p = cache[n]["personnes"]
        personnes.append(p[filtre_terrain(p, table, cfg)])

    for texte in args.variante:
        nom, reglage = texte.split(":", 1)
        simple = reglage.startswith("simple")
        reglages = appliquer(cfg["ballon"], reglage.removeprefix("simple").lstrip(","))
        marge = reglages.get("marge_m")
        bruts = [cache[n]["ballons"] for n in numeros]
        bruts = [b[filtre_terrain(b, table, cfg, marge)] for b in bruts]
        filtre = filtre_joueur_ballon({"ballon": {**reglages, "methode": "kinetix"}})
        candidats = [
            b[~sur_un_joueur(b, p, **filtre)] if filtre.get("part_haute", 1) > 0 else b
            for b, p in zip(bruts, personnes, strict=True)
        ]
        choix = choisir(numeros, candidats, personnes, reglages, simple)
        tous = comparer(verite, {n: c[:2] for n, c in choix.items()})
        detectes = comparer(verite, {n: c[:2] for n, c in choix.items() if not c[2]})
        print(
            f"{args.match} {nom:18s} juste {tous['taux_juste']:.3f} "
            f"(j {tous['justes']} f {tous['faux']} m {tous['manques']}) | "
            f"détectés seuls juste {detectes['taux_juste']:.3f} f {detectes['faux']} | "
            f"images avec ballon {len(choix) / len(numeros):.2f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
