"""Identités : quelle personne est derrière chaque détection, sur tout l'extrait.

ByteTrack suit de proche en proche : il perd un joueur caché plus d'une seconde, et échange
parfois deux coéquipiers qui se croisent. Une fois l'extrait suivi, on reprend tout avec
l'apparence (`apparence.py`) :

1. `equipe_par_apparence` : équipe 0, équipe 1 ou non-joueur le long de chaque piste.
2. `couper_croisements` : pistes coupées là où deux coéquipiers se recouvrent.
3. `comparer` puis `regrouper` : probabilité que deux morceaux soient le même joueur
   (ressemblance, déplacement, place dans l'équipe), puis réunion des morceaux les plus sûrs.
   Deux morceaux présents en même temps ne sont jamais réunis.
4. `intrus` : personnes comptées comme joueurs à tort (arbitre, remplaçant, second gardien).
5. `rattacher` : les morceaux restés seuls sont rendus au joueur absent à ce moment.
6. `reunir_blocs` : un joueur coupé en deux longs groupes est réuni, puis `rattacher` de nouveau.

Les coefficients de la probabilité sont appris par `entrainement/identites.py`.
Idée de départ : GTA-Link (Sun et al., 2024, https://github.com/sjc042/gta-link).
"""

import numpy as np

from vision.modules.equipes.equipes import equipe_cote_gauche
from vision.modules.suivi.numeros import cumuler, meme_numero, probabilites

AUTRE = 2  # non-joueur, même valeur que equipes.ARBITRE
VIGNETTES_JOUEUR = 100  # vues ailleurs dans le match, pour connaître un joueur
FENETRE_S = 0.5  # durée utilisée pour la vitesse au bout d'un morceau


def normaliser(vecteurs):
    """Ramène chaque ligne à une longueur de 1 (les lignes nulles restent nulles)."""
    return vecteurs / np.maximum(np.linalg.norm(vecteurs, axis=1, keepdims=True), 1e-6)


def separer_maillots(moyennes, etiquettes, regularisation=10.0, tours=10):
    """Direction qui sépare les deux maillots, apprise sur l'extrait (analyse discriminante).

    On part des équipes données par la couleur, fausses pour certains joueurs (ombre, soleil),
    et on alterne : chercher la direction, reclasser. La forte régularisation évite de
    s'attacher à un détail personnel (chaussures rouges d'un joueur bleu, match 117093).

    Parameters
    ----------
    moyennes : np.ndarray
        Descripteurs (n, d), un par bout de piste.
    etiquettes : np.ndarray
        Équipe (n,) de départ, 0 ou 1.

    Returns
    -------
    direction : np.ndarray
        Vecteur (d,).
    seuil : float
        `descripteur @ direction > seuil` : équipe 1.
    """
    for _ in range(tours):
        centres = np.array([moyennes[etiquettes == k].mean(axis=0) for k in (0, 1)])
        reste = moyennes - centres[etiquettes]
        covariance = reste.T @ reste / len(reste)
        d = len(covariance)
        covariance += regularisation * np.trace(covariance) / d * np.eye(d)
        direction = np.linalg.solve(covariance, centres[1] - centres[0])
        seuil = float(direction @ centres.mean(axis=0))
        nouvelles = (moyennes @ direction > seuil).astype(int)
        if (nouvelles == etiquettes).all() or len(np.unique(nouvelles)) < 2:
            break
        etiquettes = nouvelles
    return direction, seuil


def lisser_etats(couts, penalite):
    """Suite d'états la moins chère (Viterbi) ; chaque changement coûte `penalite`.

    `penalite` : un nombre, ou un par ligne (n,) pour le changement juste avant cette ligne.
    """
    n, k = couts.shape
    penalite = np.broadcast_to(penalite, n)
    cumul, retour = couts[0].copy(), np.zeros((n, k), dtype=int)
    for t in range(1, n):
        mieux = cumul.min() + penalite[t]
        retour[t] = np.where(cumul <= mieux, np.arange(k), cumul.argmin())
        cumul = np.minimum(cumul, mieux) + couts[t]
    etats = np.empty(n, dtype=int)
    etats[-1] = cumul.argmin()
    for t in range(n - 1, 0, -1):
        etats[t - 1] = retour[t, etats[t]]
    return etats


def plus_proches(references, valeurs):
    """Rang dans `references` (triées) de la plus proche de chaque valeur."""
    apres = np.searchsorted(references, valeurs).clip(0, len(references) - 1)
    avant = np.clip(apres - 1, 0, None)
    return np.where(
        np.abs(references[avant] - valeurs) <= np.abs(references[apres] - valeurs), avant, apres
    )


def changement_possible(images, vues, touche, marge):
    """Une piste a-t-elle pu passer d'une personne à une autre avant chacune de ses vignettes ?

    Seulement si sa boîte en a touché une autre, ou si la piste a eu un trou, à `marge` images
    près. Sinon c'est la même personne, même si le détecteur change d'avis en cours de route.

    Parameters
    ----------
    images : np.ndarray
        Images (n,) d'une piste, dans l'ordre.
    vues : np.ndarray
        Images (m,) qui ont une vignette, dans l'ordre.
    touche : np.ndarray
        Booléens (n,) : la boîte en touche une autre.
    marge : int

    Returns
    -------
    np.ndarray
        Booléens (m,).
    """
    trous = np.flatnonzero(np.diff(images) > 1)
    doutes = np.sort(np.concatenate([images[touche], images[trous], images[trous + 1]]))
    precedentes = np.concatenate([vues[:1], vues[:-1]])
    return np.searchsorted(doutes, vues + marge, "right") > np.searchsorted(
        doutes, precedentes - marge, "left"
    )


def equipe_par_apparence(images, ids, boites, apparences, autre, rangs, roles, fps, penalite):
    """Équipe ou non-joueur de chaque détection, constante par morceaux le long des pistes.

    Parameters
    ----------
    images, ids : np.ndarray
        Image et piste (n,) de chaque détection.
    boites : np.ndarray
        Boîtes (n, 4) : x, y, largeur, hauteur.
    apparences, autre : np.ndarray
        Descripteurs (m, d) et probabilité « pas un joueur » (m,) des vignettes.
    rangs : np.ndarray
        Vignette (n,) de chaque détection, -1 si elle n'en a pas.
    roles : np.ndarray
        Rôle (n,) donné par la couleur (`equipes.roles_et_equipes`) : point de départ, et rôle
        des pistes sans vignette.
    fps : float
        Images par seconde.
    penalite : float
        Coût d'un changement d'équipe le long d'une piste, là où il est possible (voir
        `changement_possible`).

    Returns
    -------
    np.ndarray
        Rôle (n,) : 0, 1 ou AUTRE.
    """
    etats = np.empty(len(ids), dtype=int)
    vues = np.flatnonzero(rangs >= 0)
    a, p = apparences[rangs[vues]], autre[rangs[vues]]
    # Maillots appris sur des moyennes par piste sur 2 s, joueurs probables seulement
    cles = ids[vues].astype(np.int64) * 10**6 + images[vues] // int(2 * fps)
    _, groupe = np.unique(cles, return_inverse=True)
    taille = np.bincount(groupe)
    moyennes = np.zeros((len(taille), a.shape[1]), np.float32)
    np.add.at(moyennes, groupe, a)
    moyennes /= taille[:, None]
    couleur = np.column_stack([np.bincount(groupe, roles[vues] == k) for k in (0, 1)])
    utiles = (np.bincount(groupe, p) / taille < 0.5) & (couleur.sum(axis=1) > 0)
    depart = couleur[utiles].argmax(axis=1)
    if len(np.unique(depart)) < 2:
        return np.array(roles)
    direction, seuil = separer_maillots(moyennes[utiles], depart)
    marge = a @ direction - seuil
    proba_1 = 1 / (1 + np.exp(-np.clip(2 * marge / max(np.median(np.abs(marge)), 1e-6), -4, 4)))
    joueur = np.clip(1 - p, 0.03, 0.97)
    couts = -np.log(np.column_stack([joueur * (1 - proba_1), joueur * proba_1, 1 - joueur]))

    touche = dans_un_croisement(images, boites, np.zeros(len(ids)), 0.01)
    rang_vue = np.full(len(ids), -1)
    rang_vue[vues] = np.arange(len(vues))
    for piste in np.unique(ids):
        lignes = np.flatnonzero(ids == piste)
        lignes = lignes[np.argsort(images[lignes], kind="stable")]
        avec = lignes[rang_vue[lignes] >= 0]
        if len(avec) == 0:
            etats[lignes] = np.bincount(roles[lignes], minlength=3).argmax()
            continue
        possible = changement_possible(images[lignes], images[avec], touche[lignes], int(fps))
        suite = lisser_etats(couts[rang_vue[avec]], np.where(possible, penalite, np.inf))
        etats[lignes] = suite[plus_proches(images[avec], images[lignes])]
    return etats


def dans_un_croisement(images, boites, equipes, part_min):
    """Détections dont la boîte (x, y, largeur, hauteur) recouvre celle d'un coéquipier.

    `part_min` : surface commune minimale, en part de la plus petite des deux boîtes.
    """
    resultat = np.zeros(len(images), dtype=bool)
    ordre = np.argsort(images, kind="stable")
    for groupe in np.split(ordre, np.flatnonzero(np.diff(images[ordre])) + 1):
        b = boites[groupe]
        haut = np.maximum(b[:, None, :2], b[None, :, :2])
        bas = np.minimum(b[:, None, :2] + b[:, None, 2:], b[None, :, :2] + b[None, :, 2:])
        aires = b[:, 2:].prod(axis=1)
        part = np.clip(bas - haut, 0, None).prod(axis=2)
        part /= np.maximum(np.minimum(aires[:, None], aires[None]), 1e-6)
        part *= equipes[groupe][:, None] == equipes[groupe][None]
        np.fill_diagonal(part, 0)
        resultat[groupe] = part.max(axis=1) > part_min
    return resultat


def couper_croisements(images, ids, croisement, marge, longueur_min):
    """Coupe les pistes aux croisements et aux trous de plus de 12 images.

    Parameters
    ----------
    images, ids : np.ndarray
        Image et piste (n,) de chaque détection.
    croisement : np.ndarray
        Booléens (n,) de `dans_un_croisement`.
    marge : int
        Détections retirées de chaque côté d'un croisement (boîtes peu sûres).
    longueur_min : int
        Un morceau plus court n'est pas gardé.

    Returns
    -------
    morceaux : np.ndarray
        Morceau (n,) de chaque détection, -1 si elle n'est dans aucun.
    pistes : np.ndarray
        Piste d'origine de chaque morceau. Une piste a toujours au moins un morceau.
    """
    morceaux = np.full(len(ids), -1)
    pistes = []
    for piste in np.unique(ids):
        lignes = np.flatnonzero(ids == piste)
        lignes = lignes[np.argsort(images[lignes], kind="stable")]
        flou = croisement[lignes]
        if marge and len(flou) > 2 * marge:
            flou = np.convolve(flou, np.ones(2 * marge + 1), "same") > 0
        coupures = np.flatnonzero((np.diff(flou.astype(int)) != 0) | (np.diff(images[lignes]) > 12))
        gardes = [
            k
            for k in np.split(np.arange(len(lignes)), coupures + 1)
            if not flou[k[0]] and len(k) >= longueur_min
        ]
        for k in gardes or [np.arange(len(lignes))]:
            morceaux[lignes[k]] = len(pistes)
            pistes.append(piste)
    return morceaux, np.array(pistes)


def bouts(images, positions, fenetre):
    """Position et vitesse (par image) au début et à la fin d'un morceau, par droite ajustée."""
    resultat = []
    for tranche, bord in ((slice(0, fenetre), 0), (slice(-fenetre, None), -1)):
        t, p = images[tranche].astype(float), positions[tranche]
        if len(t) < 5:
            resultat += [p.mean(axis=0), np.zeros(2)]
        else:
            pente, origine = np.polyfit(t - t[bord], p, 1)
            resultat += [origine, pente]
    return resultat


def traits_individuels(apparences, rangs, equipes, morceaux, regularisation=0.3):
    """Descripteurs où il ne reste que ce qui distingue un joueur de ses coéquipiers.

    On retire la moyenne de l'équipe (le maillot), puis on réduit les directions qui varient
    beaucoup à l'intérieur d'un même morceau (pose, ombre) : blanchiment.
    """
    traits = np.array(apparences, dtype=np.float32)
    for equipe in np.unique(equipes):
        r = rangs[(equipes == equipe) & (rangs >= 0)]
        if len(r):
            traits[r] -= traits[r].mean(axis=0)
    utiles = (rangs >= 0) & (morceaux >= 0)
    if utiles.sum() < 2:
        return normaliser(traits)
    _, groupe = np.unique(morceaux[utiles], return_inverse=True)
    x = traits[rangs[utiles]]
    moyennes = np.zeros((groupe.max() + 1, x.shape[1]), np.float32)
    np.add.at(moyennes, groupe, x)
    reste = x - (moyennes / np.bincount(groupe)[:, None])[groupe]
    valeurs, axes = np.linalg.eigh(reste.T @ reste / len(reste))
    echelle = np.sqrt(np.maximum(valeurs, 0) + regularisation * valeurs.mean() + 1e-9)
    return normaliser(traits @ axes / echelle)


def resumer(images, positions, equipes, morceaux, pistes, apparences, rangs, fps):
    """Ce qu'il faut savoir de chaque morceau pour les comparer (dict de tableaux)."""
    n = len(pistes)
    traits = traits_individuels(apparences, rangs, equipes, morceaux)
    # Place dans l'équipe : position moins le centre de l'équipe à la même image
    cles = images.astype(np.int64) * 2 + equipes
    taille = np.maximum(np.bincount(cles), 1)
    centre = np.column_stack([np.bincount(cles, positions[:, k]) / taille for k in (0, 1)])
    places = positions - centre[cles]

    m = {cle: np.zeros(n) for cle in ("debut", "fin", "equipe", "longueur", "vignettes")}
    m |= {cle: np.zeros((n, 2)) for cle in ("p_debut", "v_debut", "p_fin", "v_fin", "place")}
    m["piste"] = pistes
    m["traits"] = np.zeros((n, traits.shape[1]), np.float32)
    ordre = np.lexsort((images, morceaux))
    ordre = ordre[morceaux[ordre] >= 0]
    for k, g in enumerate(np.split(ordre, np.flatnonzero(np.diff(morceaux[ordre])) + 1)):
        m["debut"][k], m["fin"][k] = images[g[0]], images[g[-1]]
        m["equipe"][k], m["longueur"][k] = equipes[g[0]], len(g)
        m["p_debut"][k], m["v_debut"][k], m["p_fin"][k], m["v_fin"][k] = bouts(
            images[g], positions[g], int(FENETRE_S * fps)
        )
        r = rangs[g][rangs[g] >= 0]
        m["vignettes"][k] = len(r)
        m["traits"][k] = traits[r].sum(axis=0)
        m["place"][k] = np.median(places[g], axis=0)
    return m


def comparer(m, fps, lignes=slice(None)):
    """Indices que le morceau j (colonne) est la suite du morceau i (ligne).

    `lignes` : morceaux i à comparer à tous les autres. Une mi-temps a des milliers de morceaux :
    tout comparer d'un coup ne tiendrait pas en mémoire.

    Returns
    -------
    indices : np.ndarray
        Tableau (k, n, 10), dans l'ordre des `coefficients` de la config.
    possible : np.ndarray
        Booléens (k, n) : j commence après i, même équipe, atteignable en courant.
    """
    a = {cle: valeur[lignes] for cle, valeur in m.items()}
    trou = m["debut"][None] - a["fin"][:, None]
    s = np.clip(trou, 0, None) / fps
    # Vitesse amortie : un joueur ne garde pas sa course pendant tout le trou
    amorti = 0.3 * fps
    avance = (amorti * (1 - np.exp(-np.clip(trou, 0, None) / 2 / amorti)))[..., None]
    arrivee = a["p_fin"][:, None] + a["v_fin"][:, None] * avance
    depart = m["p_debut"][None] - m["v_debut"][None] * avance
    ecart = np.linalg.norm(arrivee - depart, axis=2)

    def confiance(cle, assez):
        return np.sqrt(np.minimum(np.minimum(a[cle][:, None], m[cle][None]) / assez, 1))

    vues = confiance("vignettes", 20)
    duree = confiance("longueur", 10 * fps)
    place = np.linalg.norm(a["place"][:, None] - m["place"][None], axis=2)
    meme_piste = a["piste"][:, None] == m["piste"][None]
    recent, tres_recent = np.exp(-s / 8), np.exp(-s / 2)
    indices = np.stack(
        [
            normaliser(a["traits"]) @ normaliser(m["traits"]).T * vues,
            vues,
            np.minimum(ecart / (1.5 + 3 * s), 4) * recent,
            recent,
            tres_recent,
            np.minimum(ecart / (1 + s), 6) * tres_recent,
            np.minimum(place, 25) / 10 * duree,
            duree,
            meme_piste * tres_recent,
            meme_piste * (s < 1.5),
        ],
        axis=2,
    )
    possible = (
        (trou >= -fps)
        & (m["debut"][None] > a["debut"][:, None])
        & (m["fin"][None] > a["fin"][:, None])
        & (a["equipe"][:, None] == m["equipe"][None])
        & (ecart < 8 + 8 * s)
    )
    return indices, possible


def peser(m, fps, reglages):
    """Preuves entre tous les morceaux, pour `regrouper` et `rattacher`.

    Returns
    -------
    somme, poids : np.ndarray
        Tableaux (n, n) : `somme / poids` est la preuve que deux morceaux sont le même joueur. Les
        morceaux longs et proches dans le temps pèsent plus ; poids 0 : on n'en sait rien.
    interdit : np.ndarray
        Booléens (n, n) : présents en même temps, ou pas dans la même équipe.
    """
    n = len(m["debut"])
    preuve, possible = np.zeros((n, n)), np.zeros((n, n), dtype=bool)
    for k in range(0, n, 256):
        bloc = slice(k, k + 256)
        indices, possible[bloc] = comparer(m, fps, bloc)
        points = indices @ np.array(reglages["coefficients"]) + reglages["constante"]
        preuve[bloc] = np.where(possible[bloc], points, 0)
    preuve, possible = preuve + preuve.T, possible | possible.T
    debut, fin, longueur = m["debut"], m["fin"], m["longueur"]
    commun = np.minimum(fin[:, None], fin[None]) - np.maximum(debut[:, None], debut[None]) + 1
    interdit = (commun > fps) | (m["equipe"][:, None] != m["equipe"][None])
    trou = np.maximum(debut[None] - fin[:, None], debut[:, None] - fin[None])
    poids = np.sqrt(np.minimum(longueur[:, None], longueur[None])) * possible
    poids = poids * np.exp(-np.clip(trou, 0, None) / fps / reglages["memoire_s"])
    return poids * preuve, poids, interdit


def regrouper(matrices, reglages, lus=None):
    """Réunit les morceaux d'un même joueur, du plus sûr au moins sûr.

    Entre deux groupes, la preuve est la moyenne de celles de leurs morceaux (`matrices`, voir
    `peser`). `lus` : numéros lus sur chaque morceau, voir `numeros.cumuler`. Contrairement à la
    position, un numéro reste vrai tout le match : il s'additionne dans le groupe et ne perd pas
    de poids avec le temps. None = pas de lecteur.

    Returns
    -------
    np.ndarray
        Numéro de groupe (n,) de chaque morceau.
    """
    somme, poids, interdit = (tableau.copy() for tableau in matrices)
    np.fill_diagonal(interdit, True)
    n = len(somme)
    groupe = np.arange(n)
    maillots = np.zeros_like(somme)
    if lus is not None:
        lus = lus.copy()
        p = probabilites(lus)
        maillots = reglages["poids_numero"] * meme_numero(p, p)

    def noter(lignes):
        permis = ~interdit[lignes] & (poids[lignes] > 0)
        moyenne = somme[lignes] / np.maximum(poids[lignes], 1e-9)
        return np.where(permis, moyenne + maillots[lignes], -np.inf)

    # Meilleur partenaire de chaque groupe, gardé d'un tour à l'autre : réunir deux groupes n'en
    # change que quelques-uns. Tout rechercher à chaque tour prendrait des heures sur un match.
    score = noter(slice(None))
    partenaire = score.argmax(axis=1) if n else groupe
    while n:
        meilleur = score[np.arange(n), partenaire]
        a = int(meilleur.argmax())
        b = int(partenaire[a])
        if meilleur[a] < reglages["preuve_min"]:
            break
        for tableau in (somme, poids):
            tableau[a] += tableau[b]
            tableau[:, a] = tableau[a]
        if lus is not None:
            lus[a] += lus[b]
            p[a] = probabilites(lus[a])
            maillots[a] = reglages["poids_numero"] * meme_numero(p[a : a + 1], p)[0]
            maillots[:, a] = maillots[a]
        interdit[a] |= interdit[b]
        interdit[b] = interdit[:, b] = True  # le groupe b n'existe plus
        interdit[:, a] = interdit[a]
        interdit[a, a] = interdit[a, b] = True
        groupe[groupe == b] = a
        score[b] = score[:, b] = -np.inf
        score[a] = score[:, a] = noter(a)
        change = (partenaire == a) | (partenaire == b)
        change[a] = True
        gagne = ~change & (
            (score[:, a] > meilleur) | ((score[:, a] == meilleur) & (a < partenaire))
        )
        partenaire[gagne] = a
        partenaire[change] = score[change].argmax(axis=1)
    return groupe


def rattacher(
    groupes, matrices, longueurs, fps, reglages, lus=None, ecartes=(), tours=10, avis=None
):
    """Rend chaque morceau au joueur le plus probable parmi ceux qu'on ne voit pas ailleurs.

    `regrouper` laisse des morceaux seuls, qui deviennent des joueurs en trop. Or une équipe a
    onze joueurs : un morceau isolé est presque toujours celui des onze qui manque à ce moment.
    Chaque morceau, du plus court au plus long, va donc au groupe où sa preuve moyenne est la
    meilleure, avec un avantage aux joueurs vus longtemps (`poids_presence`).

    Parameters
    ----------
    groupes : np.ndarray
        Résultat (n,) de `regrouper`.
    matrices : tuple of np.ndarray
        Résultat de `peser`.
    longueurs : np.ndarray
        Nombre d'images (n,) de chaque morceau.
    fps : float
        Images par seconde.
    reglages : dict
        Section `identites` de la config.
    lus : np.ndarray or None, optional
        Numéros lus sur chaque morceau.
    ecartes : iterable of int, optional
        Groupes qui ne sont pas des joueurs : ils ne donnent et ne reçoivent rien.
    tours : int, optional
        Passages au plus sur tous les morceaux.
    avis : np.ndarray or None, optional
        Résultat (n, g) de `ressembler_au_reste`, ajouté à la preuve.

    Returns
    -------
    np.ndarray
        Numéro de groupe (n,) de chaque morceau.
    """
    somme, poids, interdit = matrices
    a_part = np.isin(groupes, list(ecartes))
    interdit = (interdit | a_part[:, None] | a_part[None]).astype(float)
    np.fill_diagonal(interdit, 0)
    noms, g = np.unique(groupes, return_inverse=True)
    appartient = np.eye(len(noms))[g]
    # Totaux de chaque morceau vers chaque groupe, tenus à jour à chaque déplacement
    totaux = [(tableau, tableau @ appartient) for tableau in (somme, poids, interdit)]
    preuve, poids_groupe, genes = (total for _, total in totaux)
    durees = longueurs / fps
    presence = durees @ appartient
    maillots = None if lus is None else appartient.T @ lus
    for _ in range(tours):
        deplaces = 0
        for i in np.argsort(longueurs, kind="stable"):
            ici = g[i]
            reste = presence.copy()
            reste[ici] -= durees[i]
            score = np.full(len(noms), float(reglages["preuve_min"]))
            connu = poids_groupe[i] > 1e-9
            score[connu] = preuve[i, connu] / poids_groupe[i, connu]
            score += reglages["poids_presence"] * np.log1p(np.maximum(reste, 0))
            if avis is not None:
                score += avis[i]
            if lus is not None:
                autres = maillots.copy()
                autres[ici] -= lus[i]
                p = probabilites(lus[i : i + 1])
                score += reglages["poids_numero"] * meme_numero(p, probabilites(autres))[0]
            libre = (genes[i] == 0) & (reste > 1e-6)
            libre[ici] = reste[ici] > 1e-6
            score[~libre] = -np.inf
            la = int(score.argmax())
            if la == ici or score[la] <= max(score[ici], reglages["preuve_min"]):
                continue
            for tableau, total in totaux:
                total[:, ici] -= tableau[:, i]
                total[:, la] += tableau[:, i]
            presence[ici] -= durees[i]
            presence[la] += durees[i]
            if lus is not None:
                maillots[ici] -= lus[i]
                maillots[la] += lus[i]
            g[i] = la
            deplaces += 1
        if not deplaces:
            break
    return noms[g]


def ressembler_au_reste(sommes, vignettes, equipes, milieux, groupes, reglages, ecartes=()):
    """Compare chaque morceau à ce que chaque joueur montre dans le reste du match.

    `regrouper` compare les morceaux deux à deux. Une fois les groupes faits, chaque joueur a des
    centaines de vignettes : on apprend alors, dans chaque équipe, ce qui le distingue de ses
    coéquipiers (analyse discriminante). Un morceau n'est jamais jugé sur son propre moment du
    match : une erreur de suite ne peut pas se confirmer elle-même.

    Parameters
    ----------
    sommes : np.ndarray
        Somme (n, d) des descripteurs des vignettes de chaque morceau.
    vignettes, equipes, milieux : np.ndarray
        Nombre de vignettes, équipe et milieu en secondes (n,) de chaque morceau.
    groupes, ecartes
        Voir `rattacher`.
    reglages : dict
        Section `reste` des réglages : `bloc_s`, `poids`, `ecart_max`.

    Returns
    -------
    np.ndarray
        Avis (n, g) de chaque morceau sur chaque groupe, dans l'ordre de `np.unique(groupes)` :
        0 pour le plus ressemblant, négatif pour les autres.
    """
    noms, g = np.unique(groupes, return_inverse=True)
    avis = np.zeros((len(groupes), len(noms)))
    moyennes = sommes / np.maximum(vignettes, 1)[:, None]
    blocs = (milieux // reglages["bloc_s"]).astype(int)
    appris = (vignettes > 0) & ~np.isin(groupes, list(ecartes))
    for equipe, bloc in {(e, b) for e, b in zip(equipes, blocs, strict=True)}:
        ailleurs = np.flatnonzero(appris & (equipes == equipe) & (blocs != bloc))
        juges = np.flatnonzero((vignettes > 0) & (equipes == equipe) & (blocs == bloc))
        total = np.bincount(g[ailleurs], vignettes[ailleurs], len(noms))
        connus = np.flatnonzero(total >= VIGNETTES_JOUEUR)
        if len(connus) < 2:
            continue
        centres = np.zeros((len(noms), sommes.shape[1]))
        np.add.at(centres, g[ailleurs], sommes[ailleurs])
        centres /= np.maximum(total, 1)[:, None]
        # Ce qui change d'un morceau à l'autre chez un même joueur : pose, ombre, distance
        poids = np.minimum(vignettes[ailleurs], 50)
        reste = (moyennes[ailleurs] - centres[g[ailleurs]]) * np.sqrt(poids)[:, None]
        dispersion = reste.T @ reste / poids.sum()
        ajout = 0.3 * np.trace(dispersion) / len(dispersion) + 1e-9
        dispersion += ajout * np.eye(len(dispersion))
        base = np.linalg.cholesky(np.linalg.inv(dispersion))
        x, y = moyennes[juges] @ base, centres[connus] @ base
        carres = (x**2).sum(axis=1)[:, None] + (y**2).sum(axis=1)[None] - 2 * x @ y.T
        ecart = np.minimum((carres - carres.min(axis=1)[:, None]) / 2, reglages["ecart_max"])
        ecart *= np.sqrt(np.minimum(vignettes[juges] / 20, 1))[:, None]
        # Joueur trop peu vu pour être connu, un remplaçant par exemple : avis moyen
        lignes = np.repeat(-ecart.mean(axis=1)[:, None], len(noms), axis=1)
        lignes[:, connus] = -ecart
        avis[juges] = reglages["poids"] * lignes
    return avis


def reunir_blocs(groupes, matrices, longueurs, reglages, lus=None, ecartes=()):
    """Réunit deux groupes du même joueur que quelques morceaux mal placés tiennent séparés.

    `regrouper` refuse d'unir deux groupes présents ensemble, même une seconde, et `rattacher`
    déplace un morceau à la fois : ceux d'un même groupe se retiennent entre eux. Ici, le groupe le
    plus court rejoint d'un coup le plus long si ses morceaux compatibles font au moins
    `part_bloc` de son temps et si leur preuve moyenne dépasse `preuve_min`. Les autres morceaux
    restent où ils sont : `rattacher` les replace ensuite.

    Parameters
    ----------
    groupes, matrices, longueurs, reglages, lus, ecartes
        Voir `rattacher`.

    Returns
    -------
    np.ndarray
        Numéro de groupe (n,) de chaque morceau.
    """
    somme, poids, interdit = matrices
    groupes = groupes.copy()
    for _ in range(len(np.unique(groupes))):
        noms, g = np.unique(groupes, return_inverse=True)
        appartient = np.eye(len(noms))[g]
        preuve, poids_groupe, genes = (
            tableau.astype(float) @ appartient for tableau in (somme, poids, interdit)
        )
        presence = longueurs @ appartient
        joueur = ~np.isin(noms, list(ecartes))
        maillots = np.zeros((len(noms), len(noms)))
        if lus is not None:
            p = probabilites(appartient.T @ lus)
            maillots = reglages["poids_numero"] * meme_numero(p, p)
        meilleur, deplacement = reglages["preuve_min"], None
        for a in np.flatnonzero(joueur):
            siens = np.flatnonzero(g == a)
            libre = genes[siens] == 0
            part = (longueurs[siens][:, None] * libre).sum(axis=0) / presence[a]
            total = (poids_groupe[siens] * libre).sum(axis=0)
            permis = joueur & (presence > presence[a]) & (part >= reglages["part_bloc"])
            permis &= total > 1e-6
            if not permis.any():
                continue
            score = (preuve[siens] * libre).sum(axis=0) / np.maximum(total, 1e-9) + maillots[a]
            score[~permis] = -np.inf
            b = int(score.argmax())
            if score[b] > meilleur:
                meilleur, deplacement = score[b], (siens[libre[:, b]], noms[b])
        if deplacement is None:
            break
        groupes[deplacement[0]] = deplacement[1]
    return groupes


def suites(images, ids, etats):
    """Numéro (n,) de chaque suite de détections d'une même piste avec le même rôle."""
    ordre = np.lexsort((images, ids))
    change = (np.diff(ids[ordre]) != 0) | (np.diff(etats[ordre]) != 0)
    numeros = np.empty(len(ids), dtype=int)
    numeros[ordre] = np.r_[0, np.cumsum(change)]
    return numeros


def dans_le_jeu(positions, dimensions, retrait_m=5.0):
    """Booléens (n,) : à plus de `retrait_m` mètres des lignes, donc ni staff ni juge de touche."""
    return np.minimum(positions, np.asarray(dimensions) - positions).min(axis=1) >= retrait_m


def rappeler_joueurs(
    images,
    pistes,
    etats,
    positions,
    gardiens,
    apparences,
    autre,
    rangs,
    dimensions,
    joueurs_max,
    etrangete_max=1.79,
    etrangete_sure=1.35,
):
    """Rend à son équipe un joueur que le détecteur prend un moment pour un arbitre.

    Il n'est rendu que s'il manque quelqu'un à son équipe à ce moment-là. L'étrangeté d'une
    personne est sa distance au maillot (1 = joueur médian) plus la probabilité, d'après le
    détecteur, qu'elle ne soit pas un joueur.

    - Près des lignes (2 à 5 m), un juge de touche est possible : étrangeté de `etrangete_max`
      au plus.
    - Au milieu du jeu, il n'y a qu'un arbitre, l'arbitre central ; les autres sont des joueurs,
      sauf si le détecteur est sûr à 90 % du contraire (juge de touche entré sur le terrain).
      L'arbitre central est d'abord celui dont le détecteur est sûr ou dont l'équipe la plus
      ressemblante est complète, puis celui qu'on voit longtemps et qui ressemble le moins à un
      joueur. Sa piste est souvent coupée : il compte comme présent dès la moitié du temps.
    - L'arbitre central a pu être pris pour un joueur. Si une personne de l'équipe est douteuse
      (étrangeté de plus de `etrangete_sure`), présente en même temps que le candidat et plus
      loin du maillot que lui (0,1 au moins), les deux échangent leur rôle.

    Returns
    -------
    np.ndarray
        Rôle (n,), copie corrigée de `etats`.
    """
    etats = etats.copy()
    au_milieu = dans_le_jeu(positions, dimensions)
    dedans = dans_le_jeu(positions, dimensions, retrait_m=2.0)
    centres, normales, effectifs = [], [], []
    for equipe in (0, 1):
        ici = (etats == equipe) & (rangs >= 0) & ~gardiens
        if not ici.any():
            return etats
        a = apparences[rangs[ici]]
        centres.append(a.mean(axis=0))
        distances = np.linalg.norm(a - centres[-1], axis=1)
        _, groupe = np.unique(pistes[ici], return_inverse=True)
        normales.append(np.median(np.bincount(groupe, distances) / np.bincount(groupe)))
        effectifs.append(np.bincount(images[etats == equipe], minlength=images.max() + 1))
    candidats, douteux = [], []
    for piste in np.unique(pistes[dedans & ~gardiens]):
        lignes = np.flatnonzero(pistes == piste)
        vues = rangs[lignes[rangs[lignes] >= 0]]
        if len(vues) < 3 or dedans[lignes].mean() < 0.5:
            continue
        loin = [
            np.linalg.norm(apparences[vues] - centres[e], axis=1).mean() / max(normales[e], 1e-6)
            for e in (0, 1)
        ]
        refus, role = autre[vues].mean(), etats[lignes[0]]
        milieu = au_milieu[lignes].mean() >= 0.5
        if role == AUTRE:
            etrangete, equipe = min(loin) + refus, int(np.argmin(loin))
            if milieu or etrangete <= etrangete_max:
                candidats.append((etrangete, min(loin), refus, equipe, milieu, lignes))
        elif milieu and loin[role] + refus > etrangete_sure:
            douteux.append((loin[role], role, lignes))

    def ordre(candidat):
        etrangete, _, refus, equipe, milieu, lignes = candidat
        if not milieu or etrangete <= etrangete_sure:
            return 0, 0, etrangete
        manque = np.median(effectifs[equipe][images[lignes]]) < joueurs_max
        return 1, manque and refus < 0.9, -np.sqrt(len(lignes)) * (etrangete - 1)

    candidats.sort(key=ordre)
    arbitre_central = np.zeros(images.max() + 1, dtype=bool)

    def ecarter(lignes, equipe):
        etats[lignes] = AUTRE
        effectifs[equipe][images[lignes]] -= 1
        arbitre_central[images[lignes]] = True

    for etrangete, loin, refus, equipe, milieu, lignes in candidats:
        quand = images[lignes]
        seul = arbitre_central[quand].mean() <= 0.5
        complete = np.median(effectifs[equipe][quand]) >= joueurs_max
        if milieu and refus < 0.9 and (complete or seul):
            rivaux = [
                (d, k)
                for k, (d, e, siennes) in enumerate(douteux)
                if e == equipe
                and d > loin + 0.1
                and np.isin(quand, images[siennes]).mean() > 0.5
                and etats[siennes[0]] == equipe
            ]
            if rivaux:
                ecarter(douteux[max(rivaux)[1]][2], equipe)
                seul = False
        est_arbitre = refus >= 0.9 or (seul and etrangete > etrangete_sure)
        if milieu and est_arbitre:
            arbitre_central[quand] = True
        elif np.median(effectifs[equipe][quand]) < joueurs_max:
            etats[lignes] = equipe
            effectifs[equipe][quand] += 1
        elif milieu:
            arbitre_central[quand] = True
    return etats


def preparer(
    images,
    ids,
    positions,
    boites,
    roles,
    gardiens,
    apparences,
    autre,
    rangs,
    fps,
    regl,
    dimensions=(105.0, 68.0),
):
    """Étapes 1 et 2 : rôles, joueurs, morceaux et leur résumé (voir `identifier`)."""
    etats = equipe_par_apparence(
        images, ids, boites, apparences, autre, rangs, roles, fps, regl["penalite_equipe"]
    )
    # Le gardien ne porte pas la couleur de son équipe : il est du côté où elle défend. Côté relu
    # ici, car l'apparence vient de corriger des maillots que la couleur seule confondait.
    exclus = gardiens | (etats == AUTRE)
    gauche = equipe_cote_gauche(images, positions, etats, exclus, dimensions)
    for piste in np.unique(ids[gardiens]):
        lui = gardiens & (ids == piste)
        a_gauche = np.median(positions[lui, 0]) < dimensions[0] / 2
        etats[lui] = gauche if a_gauche else 1 - gauche
    # Une piste qui change d'équipe devient plusieurs pistes
    pistes = suites(images, ids, etats)
    etats = rappeler_joueurs(
        images,
        pistes,
        etats,
        positions,
        gardiens,
        apparences,
        autre,
        rangs,
        dimensions,
        regl.get("joueurs_max", 11),
    )
    pistes = suites(images, ids, etats)

    j = np.flatnonzero(etats != AUTRE)
    if len(j) == 0:
        return etats, pistes, j, j, None
    croisement = dans_un_croisement(images[j], boites[j], etats[j], regl["part_croisement"])
    morceaux, origines = couper_croisements(
        images[j], pistes[j], croisement, regl["marge_croisement"], regl["morceau_min"]
    )
    resume = resumer(
        images[j], positions[j], etats[j], morceaux, origines, apparences, rangs[j], fps
    )
    return etats, pistes, j, morceaux, resume


def attribuer(images, pistes, morceaux, groupes, debuts):
    """Identifiant de chaque détection à partir du groupe de son morceau.

    Une détection de croisement prend le morceau de sa piste le plus proche dans le temps. Une
    seule boîte par joueur et par image : -1 pour les autres.
    """
    morceaux = morceaux.copy()
    for piste in np.unique(pistes[morceaux < 0]):
        lignes = np.flatnonzero(pistes == piste)
        lignes = lignes[np.argsort(images[lignes], kind="stable")]
        sures, floues = lignes[morceaux[lignes] >= 0], lignes[morceaux[lignes] < 0]
        morceaux[floues] = morceaux[sures[plus_proches(images[sures], images[floues])]]
    ids = groupes[morceaux]
    ordre = np.lexsort((-debuts[morceaux], ids, images))
    double = (np.diff(images[ordre]) == 0) & (np.diff(ids[ordre]) == 0)
    ids[ordre[1:][double]] = -1
    return ids


def intrus(
    images,
    ids,
    equipes,
    positions,
    gardiens,
    apparences,
    autre,
    rangs,
    seuil,
    fps,
    arbitre_present,
    dimensions=(105.0, 68.0),
    joueurs_max=11,
):
    """Personnes comptées comme joueurs à tort : décision par personne, sur tout l'extrait.

    - Gardiens : un seul par but. Une autre personne présente en même temps près du même but
      (ramasseur, remplaçant derrière la ligne) n'est pas un gardien.
    - Autres : distance moyenne au maillot de l'équipe (1 = joueur médian) plus probabilité
      « pas un joueur » au-dessus de `seuil`, pour quelqu'un qui ne porte pas le maillot
      (distance de plus de 1,15). Sauf s'il est au milieu du jeu alors que l'arbitre central y
      est déjà (`arbitre_present`, un booléen par image) et que l'équipe n'est pas trop
      nombreuse : c'est un joueur.
    - Équipe de plus de `joueurs_max` personnes en même temps (médiane sur les images de la
      personne) : on écarte la plus loin du maillot parmi les douteuses (0,1 sous le seuil).
      Un joueur mal vu, souvent au premier plan, passe ainsi après l'arbitre.

    Returns
    -------
    list of int
        Identifiants à écarter.
    """
    personnes = np.unique(ids[ids >= 0])
    lignes = {i: np.flatnonzero(ids == i) for i in personnes}
    dedans = dans_le_jeu(positions, dimensions)
    au_but = {i: gardiens[lignes[i]].mean() > 0.5 for i in personnes}
    ecartes, titulaires = [], []
    milieu = np.median(positions[:, 0])
    for cote in (True, False):
        candidats = [
            i
            for i in personnes
            if au_but[i] and (np.median(positions[lignes[i], 0]) < milieu) == cote
        ]
        candidats.sort(key=lambda i: -len(lignes[i]))
        titulaires += candidats[:1]
        for i in candidats[1:]:
            communes = np.isin(images[lignes[i]], images[lignes[candidats[0]]]).sum()
            if communes > fps:
                ecartes.append(i)
            else:
                titulaires.append(i)
    for equipe in (0, 1):
        etrangete = {}
        ici = (equipes == equipe) & (rangs >= 0) & ~gardiens & (ids >= 0)
        if not ici.any():
            continue
        centre = apparences[rangs[ici]].mean(axis=0)
        distances = np.linalg.norm(apparences[rangs[ici]] - centre, axis=1)
        for i in personnes:
            miennes = ids[ici] == i
            if i not in titulaires and miennes.any():
                etrangete[i] = distances[miennes].mean(), autre[rangs[ici]][miennes].mean()
        if etrangete:
            normale = np.median([d for d, _ in etrangete.values()])
            loin = {i: d / normale for i, (d, _) in etrangete.items()}
            etrangete = {i: loin[i] + a for i, (_, a) in etrangete.items()}
            presents = (equipes == equipe) & (ids >= 0) & ~np.isin(ids, ecartes)
            effectif = np.bincount(images[presents], minlength=images.max() + 1)
            surs = {i: loin[i] > 1.15 and etrangete[i] > seuil for i in loin}
            for i in sorted(loin, key=lambda i: (surs[i], loin[i]), reverse=True):
                siennes = images[presents & (ids == i)]
                if etrangete[i] <= seuil - 0.1 or not len(siennes):
                    continue
                en_trop = np.median(effectif[siennes]) > joueurs_max
                en_jeu = dedans[lignes[i]].mean() > 0.5 and arbitre_present[siennes].mean() > 0.8
                if en_trop or (surs[i] and not en_jeu):
                    ecartes.append(i)
                    effectif[siennes] -= 1
    return ecartes


def identifier(
    images,
    ids,
    positions,
    boites,
    roles,
    gardiens,
    apparences,
    autre,
    rangs,
    fps,
    reglages,
    dimensions=(105.0, 68.0),
    lectures=None,
):
    """Rôle et identifiant de chaque détection, revus sur tout l'extrait.

    Parameters
    ----------
    images, ids : np.ndarray
        Image et piste ByteTrack (n,) de chaque détection.
    positions, boites : np.ndarray
        Positions (n, 2) en mètres ; boîtes (n, 4) : x, y, largeur, hauteur en pixels.
    roles : np.ndarray
        Rôle (n,) d'après la couleur, voir `equipes.roles_et_equipes`.
    gardiens : np.ndarray
        Booléens (n,) : détections des pistes de gardien.
    apparences, autre, rangs : np.ndarray
        Voir `equipe_par_apparence`.
    fps : float
        Images par seconde.
    reglages : dict
        Section `identites` de la config.
    dimensions : tuple of float, optional
        (longueur, largeur) du terrain, en mètres.
    lectures : np.ndarray or None, optional
        Numéros de maillot lus sur chaque vignette (v, 99), voir `numeros.lire`.

    Returns
    -------
    nouveaux_ids : np.ndarray
        Identifiant (n,), à partir de 1 dans l'ordre d'apparition ; les non-joueurs viennent
        après les joueurs. -1 : boîte en double, à retirer.
    roles : np.ndarray
        Rôle (n,) : 0, 1 ou AUTRE.
    """
    etats, pistes, j, morceaux, resume = preparer(
        images,
        ids,
        positions,
        boites,
        roles,
        gardiens,
        apparences,
        autre,
        rangs,
        fps,
        reglages,
        dimensions,
    )
    bruts = pistes + len(ids)  # non-joueurs : leur piste, numérotée après tous les groupes
    if len(j):
        lus = None
        if lectures is not None:
            n_morceaux = len(resume["debut"])
            lus = cumuler(lectures, rangs[j], morceaux, n_morceaux, reglages["redite_numero"])
        matrices = peser(resume, fps, reglages)
        groupes = regrouper(matrices, reglages, lus)
        bruts[j] = attribuer(images[j], pistes[j], morceaux, groupes, resume["debut"])
        arbitre_present = np.zeros(images.max() + 1, dtype=bool)
        arbitre_present[images[(etats == AUTRE) & dans_le_jeu(positions, dimensions)]] = True
        ecartes = intrus(
            images[j],
            bruts[j],
            etats[j],
            positions[j],
            gardiens[j],
            apparences,
            autre,
            rangs[j],
            reglages["etrangete_max"],
            fps,
            arbitre_present,
            dimensions,
            reglages.get("joueurs_max", 11),
        )
        longueurs = resume["longueur"]
        groupes = rattacher(groupes, matrices, longueurs, fps, reglages, lus, ecartes)
        groupes = reunir_blocs(groupes, matrices, longueurs, reglages, lus, ecartes)
        groupes = rattacher(groupes, matrices, longueurs, fps, reglages, lus, ecartes)
        if "reste" in reglages:
            utiles = (rangs[j] >= 0) & (morceaux >= 0)
            sommes = np.zeros((len(longueurs), apparences.shape[1]))
            np.add.at(sommes, morceaux[utiles], apparences[rangs[j][utiles]])
            milieux = (resume["debut"] + resume["fin"]) / 2 / fps
            decrits = (sommes, resume["vignettes"], resume["equipe"], milieux)
            for _ in range(reglages["reste"]["tours"]):
                avis = ressembler_au_reste(*decrits, groupes, reglages["reste"], ecartes)
                groupes = rattacher(
                    groupes, matrices, longueurs, fps, reglages, lus, ecartes, avis=avis
                )
        bruts[j] = attribuer(images[j], pistes[j], morceaux, groupes, resume["debut"])
        ecartees = j[np.isin(bruts[j], ecartes)]
        etats[ecartees] = AUTRE
        bruts[ecartees] = pistes[ecartees] + len(ids)
    nouveaux = np.full(len(ids), -1)
    gardees = np.flatnonzero(bruts >= 0)
    gardees = gardees[np.lexsort((images[gardees], etats[gardees] == AUTRE))]
    uniques, premiers, inverse = np.unique(bruts[gardees], return_index=True, return_inverse=True)
    rang = np.empty(len(uniques), dtype=int)
    rang[np.argsort(premiers)] = np.arange(1, len(uniques) + 1)
    nouveaux[gardees] = rang[inverse]
    return nouveaux, etats


def combler_trous(images, ids, boites, trou_max):
    """Boîtes manquantes d'une piste interrompue peu de temps, en ligne droite.

    Parameters
    ----------
    images, ids : np.ndarray
        Image et piste (n,) de chaque détection.
    boites : np.ndarray
        Boîtes (n, 4) : x, y, largeur, hauteur, en pixels.
    trou_max : int
        Nombre maximal d'images manquantes à combler.

    Returns
    -------
    images, origines, boites : np.ndarray
        Image (m,), ligne (m,) de la détection juste avant le trou, et boîte (m, 4) ajoutée.
    """
    ordre = np.lexsort((images, ids))
    avant, apres = ordre[:-1], ordre[1:]
    manquantes = images[apres] - images[avant] - 1
    trous = np.flatnonzero((ids[avant] == ids[apres]) & (manquantes > 0) & (manquantes <= trou_max))
    nouvelles, origines, comblees = [], [], []
    for k in trous:
        a, b = avant[k], apres[k]
        t = np.arange(1, manquantes[k] + 1)
        part = (t / (manquantes[k] + 1))[:, None]
        nouvelles.append(images[a] + t)
        origines.append(np.full(len(t), a))
        comblees.append((1 - part) * boites[a] + part * boites[b])
    if not nouvelles:
        return np.zeros(0, dtype=int), np.zeros(0, dtype=int), np.zeros((0, 4))
    return np.concatenate(nouvelles), np.concatenate(origines), np.concatenate(comblees)
