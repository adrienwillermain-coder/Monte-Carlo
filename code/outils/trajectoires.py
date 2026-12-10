"""
Visualisation des trajets des neutrons (simulation analogique), histoire par histoire, dans une fenêtre.

Terminal (depuis code/) : python outils/trajectoires.py
Rien n'est écrit sur le disque.

Principe : chaque histoire h a sa propre graine (SEED0 + h) et est suivie par tracer (même boucle que
suivre_neutron en analogique, avec l'enregistrement de chaque événement). On garde N_HASARD histoires prises au
hasard et, parmi les N_CLASSEES premières, au plus N_PAR_CAT histoires de chaque catégorie (capture dans la
cible, entrée dans D, absorption dans le fer). Une figure par configuration, une case par catégorie.
"""
# ============================ Paramètres =============================================
CONFIGS = [("Sans sphère", None), ("Sphère R_ext = 14.5 cm", 14.5)]   # (nom, R_ext)
N_CLASSEES = 200_000      # histoires parcourues pour trouver les catégories
N_HASARD = 30             # histoires « au hasard » affichées
N_PAR_CAT = 10            # histoires affichées par catégorie
SEED0 = 1000
# ======================================================================================

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import math
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle
from numba import njit

from modele.donnees import charger_donnees, VIDE, PE, PE_BORE, CD, FE, W186, DET, TUE
from algorithmes.source import construire_table_F, sample_source, init_rng
from algorithmes.transport import transport
from algorithmes.collision import collision, ABS, ELAS
from algorithmes.thermique import thermique, E_C
from algorithmes.elastique import elastique
from algorithmes.inelastique import inelastique
from modele.geometrie import dist_to_frontiere, milieu, disques, cercles, RECTANGLES, X_LINES, Y_LINES, EPS

SOURCE, COLLISION, ABSORPTION, FRONTIERE, ENTREE_D, PERDU = 0, 1, 2, 3, 4, 5   # types d'événements
NMAX = 100_000            # événements enregistrés au plus par histoire
COULEURS_MILIEUX = {VIDE: "white", PE: "#cfe8cf", PE_BORE: "#9fd29f", CD: "#4a7fd4", FE: "#b0b0b0",
                    W186: "#d62728", DET: "#ffbf00"}


@njit(cache=True)
def tracer(x, y, E, phi, donnees, disques_config, cercles_config, rectangles, x_lines, y_lines, points):
    """
    Suit un neutron (analogique) en enregistrant chaque événement : points[k] = (x, y, type, milieu).
    output : nombre d'événements enregistrés
    """
    k = 0
    M = milieu(x, y, disques_config, rectangles)
    points[k, 0], points[k, 1], points[k, 2], points[k, 3] = x, y, SOURCE, M
    k += 1
    while k < points.shape[0]:
        s = transport(M, E, donnees)
        d = dist_to_frontiere(x, y, phi, x_lines, y_lines, cercles_config)
        if s < d:
            x += s * math.cos(phi)
            y += s * math.sin(phi)
            n, r = collision(M, E, donnees)
            if r == ABS:
                points[k, 0], points[k, 1], points[k, 2], points[k, 3] = x, y, ABSORPTION, M
                return k + 1
            if r == ELAS:
                if E < E_C:
                    E, phi = thermique()
                else:
                    E, phi = elastique(n, E, phi, donnees)
            else:
                E, phi = inelastique(n, E, phi, donnees)
            points[k, 0], points[k, 1], points[k, 2], points[k, 3] = x, y, COLLISION, M
            k += 1
        else:
            x += d * math.cos(phi)
            y += d * math.sin(phi)
            M = milieu(x + EPS * math.cos(phi), y + EPS * math.sin(phi), disques_config, rectangles)
            t = PERDU if M == TUE else (ENTREE_D if M == DET else FRONTIERE)
            points[k, 0], points[k, 1], points[k, 2], points[k, 3] = x, y, t, M
            k += 1
            if M == TUE:
                return k
    return k


@njit(cache=True)
def suivre(h, seed0, table_E, table_F, donnees, disques_config, cercles_config, rectangles, x_lines, y_lines, points):
    """Histoire h (graine seed0 + h) : tire la source puis appelle tracer."""
    init_rng(seed0 + h)
    (x, y), E, phi = sample_source(table_E, table_F)
    return tracer(x, y, E, phi, donnees, disques_config, cercles_config, rectangles, x_lines, y_lines, points)


def dessiner_geometrie(ax, disques_config):
    """Rectangles puis disques, du plus grand au plus petit (l'ordre inverse de la recherche du milieu)."""
    for xmin, xmax, ymin, ymax, M in RECTANGLES[::-1]:
        ax.add_patch(Rectangle((xmin, ymin), xmax - xmin, ymax - ymin, facecolor=COULEURS_MILIEUX[int(M)],
                               edgecolor="none", zorder=0))
    for cx, cy, R, M in disques_config[::-1]:
        ax.add_patch(Circle((cx, cy), R, facecolor=COULEURS_MILIEUX[int(M)], edgecolor="none", zorder=0))
    ax.set_xlim(-52, 82)
    ax.set_ylim(-52, 52)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])


donnees, _ = charger_donnees()
table_E, table_F = construire_table_F()
points = np.zeros((NMAX, 4))
for nom, R_ext in CONFIGS:
    disques_config, cercles_config = disques(R_ext), cercles(R_ext)
    categories = {"Au hasard": [], "Capture dans la cible": [], "Entrée dans le détecteur D": [],
                  "Absorption dans le fer": []}
    for h in range(N_CLASSEES):
        k = suivre(h, SEED0, table_E, table_F, donnees, disques_config, cercles_config, RECTANGLES, X_LINES, Y_LINES, points)
        trajet = points[:k].copy()
        if h < N_HASARD:
            categories["Au hasard"].append(trajet)
        dernier_type, dernier_milieu = int(trajet[-1, 2]), int(trajet[-1, 3])
        if dernier_type == ABSORPTION and dernier_milieu == W186 and len(categories["Capture dans la cible"]) < N_PAR_CAT:
            categories["Capture dans la cible"].append(trajet)
        if (trajet[:, 2] == ENTREE_D).any() and len(categories["Entrée dans le détecteur D"]) < N_PAR_CAT:
            categories["Entrée dans le détecteur D"].append(trajet)
        if dernier_type == ABSORPTION and dernier_milieu == FE and len(categories["Absorption dans le fer"]) < N_PAR_CAT:
            categories["Absorption dans le fer"].append(trajet)

    fig, axes = plt.subplots(2, 2, figsize=(11, 8.5))
    fig.canvas.manager.set_window_title(f"Trajectoires - {nom}")
    fig.suptitle(f"{nom} : trajets des neutrons (analogique, {N_CLASSEES:.0e} histoires parcourues)")
    for ax, (categorie, trajets) in zip(axes.flat, categories.items()):
        dessiner_geometrie(ax, disques_config)
        for trajet in trajets:
            ax.plot(trajet[:, 0], trajet[:, 1], lw=0.6, alpha=0.8)
            ax.plot(trajet[-1, 0], trajet[-1, 1], "kx", ms=3)        # fin de l'histoire
        ax.plot(0.0, 45.0, "r*", ms=8)                                 # source S
        ax.set_title(f"{categorie} ({len(trajets)} histoires)", fontsize=10)
    fig.tight_layout()
plt.show()
