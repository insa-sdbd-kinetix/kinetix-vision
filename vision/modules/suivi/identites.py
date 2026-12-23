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

Les coefficients de la probabilité sont appris par `entrainement/identites.py`.
Idée de départ : GTA-Link (Sun et al., 2024, https://github.com/sjc042/gta-link).
"""

import numpy as np

AUTRE = 2  # non-joueur, même valeur que equipes.ARBITRE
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
    """Suite d'états la moins chère (Viterbi) ; chaque changement coûte `penalite`."""
    n, k = couts.shape
    cumul, retour = couts[0].copy(), np.zeros((n, k), dtype=int)
    for t in range(1, n):
        mieux = cumul.min() + penalite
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


def equipe_par_apparence(images, ids, apparences, autre, rangs, roles, fps, penalite):
    """Équipe ou non-joueur de chaque détection, constante par morceaux le long des pistes.

    Parameters
    ----------
    images, ids : np.ndarray
        Image et piste (n,) de chaque détection.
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
        Coût d'un changement d'équipe le long d'une piste.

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

    rang_vue = np.full(len(ids), -1)
    rang_vue[vues] = np.arange(len(vues))
    for piste in np.unique(ids):
        lignes = np.flatnonzero(ids == piste)
        lignes = lignes[np.argsort(images[lignes], kind="stable")]
        avec = lignes[rang_vue[lignes] >= 0]
        if len(avec) == 0:
            etats[lignes] = np.bincount(roles[lignes], minlength=3).argmax()
            continue
        suite = lisser_etats(couts[rang_vue[avec]], penalite)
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


def comparer(m, fps):
    """Indices que le morceau j (colonne) est la suite du morceau i (ligne).

    Returns
    -------
    indices : np.ndarray
        Tableau (n, n, 10), dans l'ordre des `coefficients` de la config.
    possible : np.ndarray
        Booléens (n, n) : j commence après i, même équipe, atteignable en courant.
    """
    debut, fin = m["debut"], m["fin"]
    trou = debut[None] - fin[:, None]
    s = np.clip(trou, 0, None) / fps
    # Vitesse amortie : un joueur ne garde pas sa course pendant tout le trou
    amorti = 0.3 * fps
    avance = (amorti * (1 - np.exp(-np.clip(trou, 0, None) / 2 / amorti)))[..., None]
    arrivee = m["p_fin"][:, None] + m["v_fin"][:, None] * avance
    depart = m["p_debut"][None] - m["v_debut"][None] * avance
    ecart = np.linalg.norm(arrivee - depart, axis=2)

    def confiance(quantite, assez):
        return np.sqrt(np.minimum(np.minimum(quantite[:, None], quantite[None]) / assez, 1))

    directions = normaliser(m["traits"])
    vues = confiance(m["vignettes"], 20)
    duree = confiance(m["longueur"], 10 * fps)
    place = np.linalg.norm(m["place"][:, None] - m["place"][None], axis=2)
    meme_piste = m["piste"][:, None] == m["piste"][None]
    recent, tres_recent = np.exp(-s / 8), np.exp(-s / 2)
    indices = np.stack(
        [
            directions @ directions.T * vues,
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
        & (debut[None] > debut[:, None])
        & (fin[None] > fin[:, None])
        & (m["equipe"][:, None] == m["equipe"][None])
        & (ecart < 8 + 8 * s)
    )
    return indices, possible


def regrouper(m, fps, reglages):
    """Réunit les morceaux d'un même joueur, du plus sûr au moins sûr.

    Returns
    -------
    np.ndarray
        Numéro de groupe (n,) de chaque morceau.
    """
    indices, possible = comparer(m, fps)
    preuve = np.where(possible, indices @ np.array(reglages["coefficients"]), 0)
    preuve = np.where(possible, preuve + reglages["constante"], 0)
    preuve, possible = preuve + preuve.T, possible | possible.T
    debut, fin, longueur = m["debut"], m["fin"], m["longueur"]
    commun = np.minimum(fin[:, None], fin[None]) - np.maximum(debut[:, None], debut[None]) + 1
    interdit = (commun > fps) | (m["equipe"][:, None] != m["equipe"][None])
    np.fill_diagonal(interdit, True)
    # Entre deux groupes : moyenne des preuves, les morceaux longs et proches comptant plus
    trou = np.maximum(debut[None] - fin[:, None], debut[:, None] - fin[None])
    poids = np.sqrt(np.minimum(longueur[:, None], longueur[None])) * possible
    poids = poids * np.exp(-np.clip(trou, 0, None) / fps / reglages["memoire_s"])
    somme = poids * preuve
    groupe, actif = np.arange(len(debut)), np.ones(len(debut), dtype=bool)
    while True:
        permis = ~interdit & actif[:, None] & actif[None] & (poids > 0)
        score = np.where(permis, somme / np.maximum(poids, 1e-9), -np.inf)
        a, b = np.unravel_index(score.argmax(), score.shape)
        if score[a, b] < reglages["preuve_min"]:
            return groupe
        for tableau in (somme, poids):
            tableau[a] += tableau[b]
            tableau[:, a] = tableau[a]
        interdit[a] |= interdit[b]
        interdit[:, a] = interdit[a]
        interdit[a, a] = True
        actif[b] = False
        groupe[groupe == b] = a


def preparer(images, ids, positions, boites, roles, gardiens, apparences, autre, rangs, fps, regl):
    """Étapes 1 et 2 : rôles, joueurs, morceaux et leur résumé (voir `identifier`)."""
    etats = equipe_par_apparence(
        images, ids, apparences, autre, rangs, roles, fps, regl["penalite_equipe"]
    )
    # Le gardien ne porte pas la couleur de son équipe : on garde celle de `roles_et_equipes`
    etats[gardiens] = roles[gardiens]
    # Une piste qui change d'équipe devient plusieurs pistes
    ordre = np.lexsort((images, ids))
    change = (np.diff(ids[ordre]) != 0) | (np.diff(etats[ordre]) != 0)
    pistes = np.empty(len(ids), dtype=int)
    pistes[ordre] = np.r_[0, np.cumsum(change)]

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


def intrus(images, ids, equipes, positions, gardiens, apparences, autre, rangs, seuil, fps):
    """Personnes comptées comme joueurs à tort : décision par personne, sur tout l'extrait.

    - Gardiens : un seul par but. Une autre personne présente en même temps près du même but
      (ramasseur, remplaçant derrière la ligne) n'est pas un gardien.
    - Autres : distance moyenne au maillot de l'équipe (1 = joueur médian) plus probabilité
      « pas un joueur » au-dessus de `seuil`.

    Returns
    -------
    list of int
        Identifiants à écarter.
    """
    personnes = np.unique(ids[ids >= 0])
    lignes = {i: np.flatnonzero(ids == i) for i in personnes}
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
            ecartes += [i for i, (d, a) in etrangete.items() if d / normale + a > seuil]
    return ecartes


def identifier(
    images, ids, positions, boites, roles, gardiens, apparences, autre, rangs, fps, reglages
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

    Returns
    -------
    nouveaux_ids : np.ndarray
        Identifiant (n,), à partir de 1 dans l'ordre d'apparition ; les non-joueurs viennent
        après les joueurs. -1 : boîte en double, à retirer.
    roles : np.ndarray
        Rôle (n,) : 0, 1 ou AUTRE.
    """
    etats, pistes, j, morceaux, resume = preparer(
        images, ids, positions, boites, roles, gardiens, apparences, autre, rangs, fps, reglages
    )
    bruts = pistes + len(ids)  # non-joueurs : leur piste, numérotée après tous les groupes
    if len(j):
        groupes = regrouper(resume, fps, reglages)
        bruts[j] = attribuer(images[j], pistes[j], morceaux, groupes, resume["debut"])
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
        )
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
