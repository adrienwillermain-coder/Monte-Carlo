"""
Algorithm 5 : Diffusion élastique (2D, monde plat).

Choc élastique sur le nucléide n, isotrope dans le centre de masse, directions dans le plan.
Notation : "in" = avant le choc, "out" = après (dans les notes d'Englebert, le prime désigne l'avant).
    theta_c = 2 pi xi                                   (angle de déviation dans le CM, uniforme)
    E_out   = E_in (A^2 + 1 + 2 A cos theta_c) / (A + 1)^2
    theta_L = atan2(A sin theta_c, 1 + A cos theta_c)   (angle de déviation dans le labo)
    phi_out = phi_in + theta_L
atan2 = version 2D de l'éq. (7.4) d'Englebert : theta_L = sign(sin theta_c) arccos(...), mais sans
souci si sin theta_c = 0 (choc frontal), si 1 + A cos theta_c = 0 (H, theta_c = pi) ou d'arrondi.
Un seul tirage : le même theta_c sert pour l'énergie et la direction.
Appelé seulement si r = s (Algo 3) et E_in >= E_c (sinon : thermique, Algo 4). La position ne change pas.
A = nombre de masse (get_A). phi_out n'est pas ramené dans [0, 2 pi[ (seuls cos et sin servent ensuite).
"""
if __name__ == "__main__":      # lancement direct du fichier (bouton Run) : rendre le dossier code/ importable
    import os as _os, sys as _sys
    _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

import math
from numba import njit

from algorithmes.source import rng
from modele.donnees import get_A


@njit(cache=True)
def elastique(n, E_in, phi_in, donnees):
    """
    input  : n (numéro du nucléide heurté), E_in (MeV), phi_in (rad), donnees (tables)
    output : (E_out, phi_out)
    """
    A = get_A(n, donnees)
    xi = rng()
    theta_c = 2.0 * math.pi * xi                                    # angle CM, p(theta_c) = 1/(2 pi)
    E_out = E_in * (A * A + 1.0 + 2.0 * A * math.cos(theta_c)) / (A + 1.0) ** 2
    theta_L = math.atan2(A * math.sin(theta_c), 1.0 + A * math.cos(theta_c))   # angle labo
    phi_out = phi_in + theta_L
    return E_out, phi_out


# --- Exemple : lancement direct du fichier -------------------------------------
if __name__ == "__main__":
    from modele.donnees import charger_donnees
    from algorithmes.source import init_rng
    donnees, noms = charger_donnees()
    init_rng(1)
    for nom in ("H1", "C12", "Fe56", "W186"):
        n = noms.index(nom)
        tirages = [elastique(n, 2.0, 0.0, donnees) for _ in range(4)]
        print(f"{nom:5s} (A = {get_A(n, donnees):.0f}) E_in = 2 MeV, phi_in = 0 : " +
              ", ".join(f"({E:.3f} MeV, {math.degrees(p):+.1f}°)" for E, p in tirages))
