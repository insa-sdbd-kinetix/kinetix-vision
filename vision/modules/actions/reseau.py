"""Qui touche le ballon et comment : un petit réseau lit les trajectoires (25/12).

Les règles de `actions.py` manquent une passe sur trois alors que le ballon est bien vu : une
déviation ou un duel ne se résume pas à une distance. Ce réseau (moins d'un million de poids)
regarde 15 s de trajectoires autour de chaque instant et répond à deux questions :

- que se passe-t-il à cette image : ballon lancé, conduit, contré, sorti, tiré ?
- quel joueur l'a fait, parmi les dix plus proches du ballon ?

Il ne voit jamais l'image, seulement les boîtes et les positions : il marche donc avec toute caméra
et tout maillot. `regard.py`, lui, regarde l'image, et `melanger` réunit leurs notes.
`touches_de_balle` en tire les possessions que lit `actions.actions`.
Entraînement : `entrainement/actions_match.py`.
"""

import numpy as np
import torch
from scipy.special import expit, logit
from torch import nn

from vision.modules.actions.actions import sommets

FPS = 25.0  # cadence apprise : une autre vidéo y est ramenée
FENETRE = 384
VOISINS = 10
# Ce que le réseau note à chaque image, et les actions annotées de SoccerTrack v2 qui l'apprennent
GENRES = {
    "lance": ("PASS", "HIGH PASS", "CROSS", "THROW IN", "FREE KICK", "HEADER", "SHOT", "GOAL"),
    "conduite": ("DRIVE",),
    "sortie": ("OUT",),
    "defense": ("BALL PLAYER BLOCK", "PLAYER SUCCESSFUL TACKLE"),
    "tir": ("SHOT", "GOAL"),
    "touche": ("THROW IN",),
    "centre": ("CROSS",),
    "long": ("HIGH PASS",),
}
JOUEUR, BALLON = 13, 13  # nombre de mesures par joueur et pour le ballon
# Qui fait l'action suivante : le même joueur, un équipier, un adversaire. Parts mesurées sur 9 651
# enchaînements annotés de 5 matchs ; l'annotation donne l'équipe, le partage entre le même joueur
# et un équipier est estimé.
ENCHAINEMENTS = {
    "lance": (0.02, 0.79, 0.19),
    "conduite": (0.88, 0.04, 0.08),
    "defense": (0.35, 0.35, 0.30),
}
COEQUIPIERS = 4  # parmi les dix joueurs proches du ballon
# Suivre ces parts à la lettre efface les vrais changements d'équipe. Depuis que l'image dit quelle
# équipe touche le ballon : 51 % des récupérations trouvées à 0,2 contre 49 % à 0,4, aussi justes
FORCE_ENCHAINEMENTS = 0.2


def pente(valeurs, k):
    """Variation par image de `valeurs` (n, ...), entre `k` images avant et `k` après."""
    resultat = np.full_like(valeurs, np.nan)
    resultat[k:-k] = (valeurs[2 * k :] - valeurs[: -2 * k]) / (2 * k)
    return resultat


def preparer(t, sens, taille, dimensions):
    """Mesures lues par le réseau, à 25 images par seconde.

    Parameters
    ----------
    t : dict
        Voir `analyser.tableaux`.
    sens : dict
        Voir `actions.sens_attaque`.
    taille : np.ndarray
        Voir `actions.taille_pres_du_ballon`.
    dimensions : tuple of float
        (longueur, largeur) du terrain.

    Returns
    -------
    joueurs : np.ndarray
        (n, m, JOUEUR) : distance au ballon, place par rapport à lui, vitesses, équipe, sens
        d'attaque, présence.
    ballon : np.ndarray
        (n, BALLON) : vu, confiance, interpolé, place sur le terrain, vitesses, distance aux lignes.
    distances : np.ndarray
        (n, m) distance au ballon en tailles de joueur, 99 si absent.
    """
    boites, places, centre, au_sol = t["boites"], t["positions"], t["ballon_px"], t["ballon_m"]
    hauteurs = boites[..., 3]
    pieds = np.stack([boites[..., 0] + boites[..., 2] / 2, boites[..., 1] + hauteurs], -1)
    ecarts = np.maximum(boites[..., :2] - centre[:, None], 0)
    ecarts = np.maximum(ecarts, centre[:, None] - boites[..., :2] - boites[..., 2:])
    distances = np.linalg.norm(ecarts, axis=2) / hauteurs
    n, m = distances.shape
    attaque = np.array([sens[int(e)] for e in t["equipes"]], np.float32)
    equipe = np.where(t["equipes"] == 0, 1.0, -1.0)
    present = np.isfinite(hauteurs)
    joueurs = np.concatenate(
        [
            np.minimum(distances, 6)[..., None] / 2,
            np.exp(-2 * distances)[..., None],
            np.clip((centre[:, None] - pieds) / hauteurs[..., None], -6, 6) / 2,
            np.clip(places - au_sol[:, None], -40, 40) / 10,
            np.clip(pente(places, 5) * FPS, -10, 10) / 5,
            np.clip(pente(pieds, 3) / hauteurs[..., None], -1, 1) * 5,
            np.broadcast_to(equipe[None, :, None], (n, m, 1)),
            np.broadcast_to(attaque[None, :, None], (n, m, 1)),
        ],
        -1,
    )
    joueurs = np.nan_to_num(np.where(present[..., None], joueurs, 0))
    joueurs = np.concatenate([joueurs, present[..., None]], -1).astype(np.float32)

    taille = np.maximum(taille, 5)[:, None]
    milieu = np.array(dimensions) / 2
    ballon = np.concatenate(
        [
            np.isfinite(centre[:, :1]),
            t["confiances"][:, None],
            t["interpole"][:, None],
            np.nan_to_num(au_sol - milieu) / milieu,
            np.clip(np.nan_to_num(pente(centre, 1) / taille), -1, 1) * 4,
            np.clip(np.nan_to_num(pente(centre, 3) / taille), -1, 1) * 4,
            np.clip(np.nan_to_num(pente(au_sol, 3) * FPS), -35, 35) / 10,
            np.nan_to_num(np.clip(np.minimum(au_sol, np.array(dimensions) - au_sol), -5, 10)) / 5,
        ],
        -1,
    ).astype(np.float32)
    distances = np.where(present & np.isfinite(distances), distances, 99.0).astype(np.float32)
    return joueurs, ballon, distances


def voisins(distances):
    """Rangs des VOISINS joueurs les plus proches du ballon pendant la fenêtre."""
    ordre = np.argsort(distances.min(axis=0) + 0.02 * distances.mean(axis=0), kind="stable")
    return ordre[:VOISINS]


def fenetre(joueurs, ballon, distances, debut):
    """Entrée du réseau à partir de l'image `debut`, complétée par des zéros au besoin."""
    morceau = slice(debut, debut + FENETRE)
    rangs = voisins(distances[morceau])
    x = np.zeros((FENETRE, VOISINS, JOUEUR), np.float32)
    y = np.zeros((FENETRE, BALLON), np.float32)
    ici = joueurs[morceau][:, rangs]
    x[: len(ici), : len(rangs)] = ici
    y[: len(ici)] = ballon[morceau]
    return x, y, rangs


class Bloc(nn.Module):
    """Convolution dilatée dans le temps, avec raccourci."""

    def __init__(self, canaux, dilatation):
        super().__init__()
        self.temps = nn.Conv1d(canaux, canaux, 5, padding=2 * dilatation, dilation=dilatation)
        self.melange = nn.Conv1d(canaux, canaux, 1)
        self.norme = nn.GroupNorm(8, canaux)
        self.oubli = nn.Dropout(0.1)

    def forward(self, x):
        return x + self.oubli(self.melange(nn.functional.gelu(self.temps(self.norme(x)))))


class ReseauActions(nn.Module):
    """Joueurs lus un par un, résumés par attention, puis suivis dans le temps avec le ballon."""

    def __init__(self, par_joueur=48, canaux=128, tetes=4):
        super().__init__()
        self.tetes = tetes
        self.joueur = nn.Sequential(
            nn.Conv1d(JOUEUR + BALLON, par_joueur, 1), *[Bloc(par_joueur, d) for d in (1, 2, 4, 8)]
        )
        self.attention = nn.Conv1d(par_joueur, tetes, 1)
        self.scene = nn.Sequential(
            nn.Conv1d(BALLON + par_joueur * (tetes + 1), canaux, 1),
            *[Bloc(canaux, d) for d in (1, 2, 4, 8, 16, 1, 2, 4)],
        )
        self.genres = nn.Conv1d(canaux, len(GENRES), 1)
        nn.init.constant_(self.genres.bias, -4.0)  # une action est rare
        self.qui_joueur = nn.Conv1d(par_joueur, 64, 1)
        self.qui_scene = nn.Conv1d(canaux, 64, 1)
        self.qui = nn.Conv1d(64, 1, 1)

    def forward(self, joueurs, ballon):
        """(b, t, k, JOUEUR) et (b, t, BALLON) -> genres (b, t, GENRES) et joueur (b, t, k)."""
        b, t, k, _ = joueurs.shape
        absent = 1e4 * (1 - joueurs[..., -1].permute(0, 2, 1))  # (b, k, t)
        x = torch.cat([joueurs, ballon[:, :, None].expand(b, t, k, BALLON)], -1)
        x = self.joueur(x.permute(0, 2, 3, 1).reshape(b * k, JOUEUR + BALLON, t))
        poids = (self.attention(x).view(b, k, self.tetes, t) - absent[:, :, None]).softmax(1)
        par_joueur = x.view(b, k, -1, t)
        resumes = [(par_joueur * poids[:, :, i : i + 1]).sum(1) for i in range(self.tetes)]
        resumes.append((par_joueur - absent[:, :, None]).amax(1).clamp(min=-20))
        scene = self.scene(torch.cat([ballon.permute(0, 2, 1), *resumes], 1))
        accord = self.qui_joueur(x) + self.qui_scene(scene).repeat_interleave(k, 0)
        qui = self.qui(torch.tanh(accord)).view(b, k, t) - absent
        return self.genres(scene).permute(0, 2, 1), qui.permute(0, 2, 1)


class Reseaux(nn.Module):
    """Plusieurs réseaux appris séparément : leurs notes sont moyennées, plus stables qu'une seule.

    Tous tiennent dans un même fichier, et restent petits (moins d'un million de poids chacun).
    """

    def __init__(self, poids, tirs=()):
        super().__init__()
        self.reseaux, self.tirs = (
            nn.ModuleList(ReseauActions() for _ in liste) for liste in (poids, tirs)
        )
        for reseau, valeurs in zip([*self.reseaux, *self.tirs], [*poids, *tirs], strict=True):
            reseau.load_state_dict(valeurs)

    def forward(self, joueurs, ballon):
        genres, qui = zip(*(reseau(joueurs, ballon) for reseau in self.reseaux), strict=True)
        genres = torch.stack([g.sigmoid() for g in genres]).mean(0)
        if len(self.tirs):
            tir = list(GENRES).index("tir")
            notes = [reseau(joueurs, ballon)[0][..., tir].sigmoid() for reseau in self.tirs]
            genres[..., tir] = torch.stack(notes).mean(0)
        qui = torch.stack([q.softmax(-1) for q in qui]).mean(0)
        # `noter` attend des scores, pas des parts
        return torch.logit(genres, eps=1e-6), qui.clamp(min=1e-9).log()


def charger_reseau(chemin):
    """Réseau prêt à servir, sur le GPU s'il y en a un.

    Le fichier contient un réseau, une liste, ou un dict `reseaux` et `tirs`.
    """
    appareil = "cuda" if torch.cuda.is_available() else "cpu"
    poids = torch.load(chemin, map_location="cpu", weights_only=True)
    if isinstance(poids, dict) and "reseaux" in poids:
        ensemble = Reseaux(poids["reseaux"], poids["tirs"])
    else:
        ensemble = Reseaux(poids if isinstance(poids, list) else [poids])
    return ensemble.to(appareil).eval()


@torch.no_grad()
def noter(reseau, joueurs, ballon, distances, lot=32):
    """Note de chaque genre (n, GENRES) et part de chaque joueur (n, m), à chaque image.

    Les fenêtres se recouvrent aux trois quarts ; leur milieu compte plus que leurs bords.
    """
    appareil = next(reseau.parameters()).device
    n = len(ballon)
    genres, qui, total = np.zeros((n, len(GENRES))), np.zeros(distances.shape), np.zeros((n, 1))
    cloche = np.hanning(FENETRE)[:, None] + 0.01
    debuts = sorted({*range(0, max(n - FENETRE, 0) + 1, FENETRE // 4), max(n - FENETRE, 0)})
    for i in range(0, len(debuts), lot):
        entrees = [fenetre(joueurs, ballon, distances, d) for d in debuts[i : i + lot]]
        x, y = (torch.from_numpy(np.stack([e[k] for e in entrees])).to(appareil) for k in (0, 1))
        g, q = reseau(x, y)
        g, q = g.sigmoid().cpu().numpy(), q.softmax(-1).cpu().numpy()
        for k, (_, _, rangs) in enumerate(entrees):
            debut, notes, parts = debuts[i + k], g[k], q[k]
            long = min(FENETRE, n - debut)
            ici = slice(debut, debut + long)
            genres[ici] += notes[:long] * cloche[:long]
            total[ici] += cloche[:long]
            qui[np.ix_(np.arange(n)[ici], rangs)] += parts[:long, : len(rangs)] * cloche[:long]
    return genres / total, qui / total


def melanger(genres, qui, equipes, regard, reglages):
    """Notes des trajectoires corrigées par celles de l'image (`regard.regarder`).

    Parameters
    ----------
    genres, qui
        Voir `noter`.
    equipes : np.ndarray
        Équipe (m,) de chaque joueur.
    regard : tuple of np.ndarray
        Notes (n, GENRES) de l'image et chance (n,) que l'équipe 1 touche le ballon.
    reglages : dict
        `image` : part de l'image dans les notes ; `image_equipe` : son poids pour désigner
        l'équipe. Dans un duel, les trajectoires se trompent de camp deux fois plus souvent.
    """
    notes, equipe_1 = regard
    scores = [logit(np.clip(n, 1e-6, 1 - 1e-6)) for n in (genres, notes)]
    genres = expit((1 - reglages["image"]) * scores[0] + reglages["image"] * scores[1])
    camp_1 = expit(reglages["image_equipe"] * logit(np.clip(equipe_1, 1e-6, 1 - 1e-6)))[:, None]
    total = qui.sum(axis=1, keepdims=True)
    qui = qui * np.where(equipes == 1, camp_1, 1 - camp_1)
    return genres, qui * total / np.maximum(qui.sum(axis=1, keepdims=True), 1e-9)


def ecarter_arrets(genres, en_jeu, arret):
    """Baisse les notes en plein arrêt de jeu, où un contact n'est pas une action.

    `en_jeu` : chance (n,) que le jeu soit en cours, voir `ballon/jeu_en_cours.py`. `arret` : sa
    part, en log des chances. La note « sortie » ne change pas : c'est elle qui arrête le jeu.
    """
    notes = expit(
        logit(np.clip(genres, 1e-6, 1 - 1e-6)) + arret * np.log(np.clip(en_jeu, 1e-4, 1))[:, None]
    )
    sortie = list(GENRES).index("sortie")
    notes[:, sortie] = genres[:, sortie]
    return notes


def suite_de_joueurs(contacts, parts, equipes, oubli=250):
    """Joueur de chaque contact : la suite la plus probable de tout l'extrait (Viterbi).

    Un contact jugé seul se trompe souvent d'équipe dans un duel. La suite, elle, est régulière :
    voir ENCHAINEMENTS.

    Parameters
    ----------
    contacts : list of tuple
        (image, genre), dans l'ordre.
    parts : np.ndarray
        (contacts, m) : part de chaque joueur selon le réseau, 0 s'il ne peut pas toucher le ballon.
    equipes : np.ndarray
        Équipe (m,) de chaque joueur.
    oubli : int, optional
        Au-delà de ce nombre d'images, un contact ne dit plus rien du suivant.

    Returns
    -------
    np.ndarray
        Rang (contacts,) du joueur.
    """
    if not contacts:
        return np.zeros(0, dtype=int)
    meme_equipe = equipes[:, None] == equipes[None]
    meme_joueur = np.eye(len(equipes), dtype=bool)
    notes = np.log(parts + 1e-6)
    total, origines = notes[0], []
    for k in range(1, len(contacts)):
        (image_avant, genre), (image, _) = contacts[k - 1], contacts[k]
        if image - image_avant > oubli:
            passage = np.zeros(meme_equipe.shape)
        else:
            lui, equipier, adversaire = ENCHAINEMENTS[genre]
            chances = np.where(meme_equipe, equipier / COEQUIPIERS, adversaire / (COEQUIPIERS + 1))
            passage = FORCE_ENCHAINEMENTS * np.log(np.where(meme_joueur, lui, chances))
        choix = total[:, None] + passage
        origines.append(choix.argmax(axis=0))
        total = choix.max(axis=0) + notes[k]
    joueurs = [int(total.argmax())]
    for origine in reversed(origines):
        joueurs.append(int(origine[joueurs[-1]]))
    return np.array(joueurs[::-1])


def touches_de_balle(genres, qui, distances, equipes, reglages, du_but=None):
    """Possessions lues dans les notes du réseau.

    Un contact est un sommet de « lance », « conduite » ou « defense ». Des contacts successifs du
    même joueur font une seule possession, jusqu'à ce qu'il lance le ballon. Dans la surface, le
    ballon est souvent caché à la frappe : un sommet de « tir » suffit alors à faire un lancer.

    Parameters
    ----------
    genres, qui
        Voir `noter`.
    distances : np.ndarray
        Voir `actions.distances_ballon`.
    equipes : np.ndarray
        Équipe (m,) de chaque joueur.
    reglages : dict
        `lance`, `conduite`, `defense`, `tir` (seuils) et `portee` (un contact qui n'est pas un
        lancer est refusé si le ballon est plus loin du joueur, en tailles de joueur), `tir_max_m`
        et `tir_min`, note de tir sous laquelle aucune autre règle ne peut annoncer un tir.
    du_but : np.ndarray, optional
        Distance (n, m) de chaque joueur au but qu'il attaque, en mètres. Un tir part à moins de
        `tir_max_m` : sans cela, le défenseur le plus proche du ballon « tire » devant son but.

    Returns
    -------
    liste : list of tuple
        (début, fin, joueur), voir `actions.possessions`.
    lances : set of tuple
        Les possessions de `liste` finies par un ballon lancé.
    tirs : set of tuple
        Celles dont le lancer est un tir.
    refuses : set of tuple
        Les possessions de `liste` qui ne finissent sûrement pas par un tir.
    """
    colonnes = {genre: k for k, genre in enumerate(GENRES)}
    contacts = sorted(
        (int(image), genre)
        for genre in ("lance", "conduite", "defense")
        for image in sommets(genres[:, colonnes[genre]], reglages[genre])
    )
    notes_tir = genres[:, colonnes["tir"]]
    lancers = [image for image, genre in contacts if genre == "lance"]
    contacts += [
        (int(image), "lance")
        for image in sommets(notes_tir, reglages["tir"], ecart=25)
        if not any(abs(image - lancer) <= 8 for lancer in lancers)
    ]
    contacts.sort()

    def note_de_tir(image):
        return notes_tir[max(image - 8, 0) : image + 9].max()

    if du_but is None:
        du_but = np.zeros(distances.shape)
    parts = np.zeros((len(contacts), len(equipes)))
    for k, (image, genre) in enumerate(contacts):
        autour = slice(max(image - 2, 0), image + 3)
        parts[k] = qui[autour].mean(axis=0)
        if genre != "lance":
            parts[k, distances[autour].min(axis=0) > reglages["portee"]] = 0
        elif note_de_tir(image) >= reglages["tir"]:
            tireurs = np.where(du_but[image] < reglages["tir_max_m"], parts[k], 0)
            if tireurs.max() > 0.05:
                parts[k] = tireurs
    gardes = parts.max(axis=1, initial=0) > 0.05
    contacts, parts = [c for c, g in zip(contacts, gardes, strict=True) if g], parts[gardes]
    liste = []
    for (image, genre), joueur in zip(
        contacts, suite_de_joueurs(contacts, parts, equipes).tolist(), strict=True
    ):
        if liste and liste[-1][3] != "lance":
            if liste[-1][2] == joueur:
                liste[-1][1], liste[-1][3] = image, genre
                continue
        if liste and genre != "lance" and image - liste[-1][1] <= 5:
            continue  # même contact, vu par deux genres
        liste.append([image, image, joueur, genre])
    lances = {tuple(possession[:3]) for possession in liste if possession[3] == "lance"}
    liste = [tuple(possession[:3]) for possession in liste]
    tirs = {
        p
        for p in lances
        if note_de_tir(p[1]) >= reglages["tir"] and du_but[p[1], p[2]] < reglages["tir_max_m"]
    }
    refuses = {p for p in liste if note_de_tir(p[1]) < reglages["tir_min"]}
    return liste, lances, tirs, refuses


def lire_actions(reseau, t, sens, taille, dimensions, fps, reglages, en_jeu=None):
    """`touches_de_balle` d'un extrait, quelle que soit sa cadence, et note « sortie » par image.

    Parameters
    ----------
    reseau : ReseauActions
    t, sens, taille, dimensions
        Voir `preparer`.
    fps : float
    reglages : dict
        Voir `touches_de_balle`.
    en_jeu : np.ndarray or None, optional
        Voir `ecarter_arrets`.
    """
    n = len(t["images"])
    lues = np.unique(np.round(np.arange(0, n, fps / FPS)).astype(int).clip(0, n - 1))
    par_image = ("boites", "positions", "ballon_px", "ballon_m", "confiances", "interpole")
    extrait = {**t, **{cle: t[cle][lues] for cle in par_image}}
    joueurs, ballon, distances = preparer(extrait, sens, taille[lues], dimensions)
    genres, qui = noter(reseau, joueurs, ballon, distances)
    if t.get("regard") is not None:
        genres, qui = melanger(genres, qui, t["equipes"], [x[lues] for x in t["regard"]], reglages)
    if en_jeu is not None:
        genres = ecarter_arrets(genres, en_jeu[lues], reglages["arret"])
    buts = np.array([dimensions[0] if sens[int(e)] > 0 else 0.0 for e in t["equipes"]])
    places = extrait["positions"]
    du_but = np.hypot(places[..., 0] - buts, places[..., 1] - dimensions[1] / 2)
    liste, *groupes = touches_de_balle(genres, qui, distances, t["equipes"], reglages, du_but)
    vers = {p: (int(lues[p[0]]), int(lues[p[1]]), p[2]) for p in liste}
    # Joueur non vu à cette image : on ne saurait pas d'où part le ballon
    vus = [p for p in liste if np.isfinite(t["positions"][[*vers[p][:2]], p[2], 0]).all()]
    note_sortie = np.interp(np.arange(n), lues, genres[:, list(GENRES).index("sortie")])
    groupes = [{vers[p] for p in vus if p in groupe} for groupe in groupes]
    return [vers[p] for p in vus], *groupes, note_sortie
