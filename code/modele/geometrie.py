"""
Géométrie : milieu en un point (milieu) et distance à la prochaine frontière (dist_to_frontiere).

Repère centré sur la cible T, x vers la trappe, y vers la source, en cm.

milieu(x, y) : liste ordonnée de zones (disques puis rectangles), la première qui contient
le point l'emporte ; sinon zone tuée (TUE). Les petites zones (cible, sphère, D, Cd...) sont
donc placées avant les grandes, sans avoir à définir les grandes « en creux ».

dist_to_frontiere : rayon r(t) = (x, y) + t (cos phi, sin phi), intersection avec
  - les droites verticales   x = c :  t = (c - x) / ux
  - les droites horizontales y = c :  t = (c - y) / uy
  - les cercles de centre (cx, cy) et de rayon R : t^2 + 2 b t + (|r'|^2 - R^2) = 0,
    r' = r - (cx, cy), b = r'.u   (cible, sphère et D)
et on garde le plus petit t > EPS.
Les droites sont prises sur toute leur longueur : une droite qui ne sépare pas
deux milieux à cet endroit donne une « fausse » frontière (M' = M), sans effet
sur le résultat (absence de mémoire de l'exponentielle), juste un tour de boucle.
"""
# ============================ Paramètres géométriques (cm) ==========================
R_D_DEFAUT = 1.27   # rayon du détecteur D par défaut (exemples, outils) ; la simulation utilise R_D en tête de main.py
X_FE, EP_FE = 45.0, 10.0              # fer de la trappe : face avant (côté cavité) et épaisseur (face arrière en x = 55)
X_D, Y_D = 60.0, 0.0                  # centre du détecteur D
R_CIBLE = 0.05      # cible W-186 : disque de 1 mm de diamètre
R_INT = 1.25        # rayon intérieur des sphères (set4)
R_EXT_SET4 = (2.0, 4.5, 12.0, 14.5)   # rayons extérieurs des sphères (set4)
X_MAX = 80.0        # bord droit de la zone non tuée derrière la trappe
EPS = 1e-8          # cm, pour ne pas retrouver la frontière sur laquelle on est posé
# ======================================================================================

if __name__ == "__main__":      # lancement direct du fichier (bouton Run) : rendre le dossier code/ importable
    import os as _os, sys as _sys
    _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

import math
import numpy as np
from numba import njit

from modele.donnees import VIDE, PE, PE_BORE, CD, FE, W186, DET, TUE


X_LINES = np.array([-50.0, -40.1, -40.0, -5.1, -5.0, 5.0, 5.1,
                    40.0, 40.1, 45.0, 50.0, 55.0, X_MAX])
Y_LINES = np.array([-50.0, -40.1, -40.0, -20.0, 20.0, 40.0, 40.1, 50.0])

# Rectangles (xmin, xmax, ymin, ymax, milieu), testés dans cet ordre, après les disques
RECTANGLES = np.array([
    # Cd 1 mm, côté cavité
    [-40.1, -40.0, -40.1, 40.1, CD],     # paroi gauche
    [40.0, 40.1, -40.1, 40.1, CD],       # paroi droite (y compris devant la trappe)
    [-40.1, 40.1, -40.1, -40.0, CD],     # paroi du bas
    [5.0, 40.1, 40.0, 40.1, CD],         # paroi du haut, à droite du logement
    [-40.1, -5.0, 40.0, 40.1, CD],       # paroi du haut, à gauche du logement
    [5.0, 5.1, 40.0, 50.0, CD],          # côtés du logement de la source
    [-5.1, -5.0, 40.0, 50.0, CD],
    # logement de la source, trappe
    [-5.0, 5.0, 40.0, 50.0, VIDE],       # logement (S en (0, 45))
    [40.0, 45.0, -20.0, 20.0, PE_BORE],  # trappe : PE boré
    [45.0, 55.0, -20.0, 20.0, FE],       # trappe : fer
    # grandes zones
    [-40.0, 40.0, -40.0, 40.0, VIDE],    # cavité
    [-50.0, 50.0, -50.0, 50.0, PE_BORE], # paroi
    [50.0, X_MAX, -20.0, 20.0, VIDE],    # zone non tuée derrière la trappe
], dtype=np.float64)


def disques(R_ext=None, r_D=R_D_DEFAUT, sans_cible=False):
    """Disques (cx, cy, R, milieu), testés avant les rectangles ; R_ext = None : sans sphère.
    sans_cible = True (spectre à la position de la cible) : cible retirée ; disque de vide de rayon R_INT en T (zone de mesure
    du spectre ; avec une sphère, c'est sa cavité intérieure)."""
    L = [] if sans_cible else [[0.0, 0.0, R_CIBLE, W186]]
    if R_ext is not None:
        L += [[0.0, 0.0, R_INT, VIDE], [0.0, 0.0, R_ext, PE]]
    elif sans_cible:
        L += [[0.0, 0.0, R_INT, VIDE]]
    L += [[X_D, Y_D, r_D, DET]]
    return np.array(L, dtype=np.float64)


def cercles(R_ext=None, r_D=R_D_DEFAUT, sans_cible=False):
    """Cercles frontières (cx, cy, R) = bords des disques."""
    return disques(R_ext, r_D, sans_cible)[:, :3].copy()


@njit(cache=True)
def milieu(x, y, disques, rectangles):
    """
    Milieu au point (x, y) : première zone (disque puis rectangle) qui contient le point.
    input  : (x, y) (cm), disques (cx, cy, R, M), rectangles (xmin, xmax, ymin, ymax, M)
    output : M (numéro du milieu, TUE hors de toutes les zones)
    """
    for i in range(disques.shape[0]):
        dx = x - disques[i, 0]
        dy = y - disques[i, 1]
        if dx * dx + dy * dy < disques[i, 2] * disques[i, 2]:
            return int(disques[i, 3])
    for i in range(rectangles.shape[0]):
        if rectangles[i, 0] < x < rectangles[i, 1] and rectangles[i, 2] < y < rectangles[i, 3]:
            return int(rectangles[i, 4])
    return TUE


@njit(cache=True)
def dist_to_frontiere(x, y, phi, x_lines, y_lines, cercles):
    """
    Distance jusqu'à la prochaine frontière le long de la direction phi.
    input  : (x, y) position (cm), phi direction (rad), x_lines, y_lines, cercles (cx, cy, R)
    output : d (cm)
    """
    ux = math.cos(phi)
    uy = math.sin(phi)
    d = np.inf
    for c in x_lines:
        if ux != 0.0:
            t = (c - x) / ux
            if EPS < t < d:
                d = t
    for c in y_lines:
        if uy != 0.0:
            t = (c - y) / uy
            if EPS < t < d:
                d = t
    for i in range(cercles.shape[0]):
        x_rel = x - cercles[i, 0]
        y_rel = y - cercles[i, 1]
        R = cercles[i, 2]
        b = x_rel * ux + y_rel * uy
        Delta = b * b - (x_rel * x_rel + y_rel * y_rel - R * R)
        if Delta >= 0.0:
            racine_Delta = math.sqrt(Delta)
            t = -b - racine_Delta
            if EPS < t < d:
                d = t
            t = -b + racine_Delta
            if EPS < t < d:
                d = t
    return d


# --- Exemple : lancement direct du fichier -------------------------------------
if __name__ == "__main__":
    from modele.donnees import NOMS_MILIEUX
    cercles_config, disques_config = cercles(12.0), disques(12.0)
    for (x, y, phi_deg) in ((20, 0, 0), (20, 0, 30), (0, 45, -90), (0, 0, 17), (-20, 0, 0), (56, 0, 0)):
        d = dist_to_frontiere(x, y, math.radians(phi_deg), X_LINES, Y_LINES, cercles_config)
        M = milieu(float(x), float(y), disques_config, RECTANGLES)
        print(f"r = ({x:>4}, {y:>3}) [{NOMS_MILIEUX[M] if M >= 0 else 'tué'}], phi = {phi_deg:>4} deg  ->  d = {d:.6g} cm")
