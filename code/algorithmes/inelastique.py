"""
Algorithm 6 : Diffusion inélastique (2D, monde plat).

Choc inélastique sur le nucléide n : le noyau passe dans son 1er niveau excité E_1, la diffusion
est isotrope dans le centre de masse (comme l'élastique), directions dans le plan.
Notation : "in" = avant le choc, "out" = après.
Le niveau prend E_1 à l'énergie du mouvement relatif A/(A+1) E_in : la vitesse relative est
multipliée par gamma, et les formules de l'élastique restent valables avec A -> A gamma
(annexe "Formules", éq. cin_inel) :
    gamma   = sqrt(1 - E_s / E_in),   E_s = (A+1)/A E_1   (seuil, get_seuil_inel)
    theta_c = 2 pi xi
    E_out   = E_in (A^2 gamma^2 + 1 + 2 A gamma cos theta_c) / (A + 1)^2
    theta_L = atan2(A gamma sin theta_c, 1 + A gamma cos theta_c)
    phi_out = phi_in + theta_L
Appelé seulement si r = in (Algo 3). sigma_in = 0 pour E <= E_s (donnees.py), donc E_in > E_s
et gamma est réel ; max(0, .) ne sert que de sécurité d'arrondi. Un seul tirage par appel.
La position ne change pas ; phi_out n'est pas ramené dans [0, 2 pi[.
"""
if __name__ == "__main__":      # lancement direct du fichier (bouton Run) : rendre le dossier code/ importable
    import os as _os, sys as _sys
    _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

import math
from numba import njit

from algorithmes.source import rng
from modele.donnees import get_A, get_seuil_inel


@njit(cache=True)
def inelastique(n, E_in, phi_in, donnees):
    """
    input  : n (numéro du nucléide heurté), E_in (MeV), phi_in (rad), donnees (tables)
    output : (E_out, phi_out)
    """
    A = get_A(n, donnees)
    E_s, _ = get_seuil_inel(n, donnees)
    gamma = math.sqrt(max(0.0, 1.0 - E_s / E_in))                 # recul : v_r -> gamma v_r
    A_gamma = A * gamma
    xi = rng()
    theta_c = 2.0 * math.pi * xi                                    # angle CM, p(theta_c) = 1/(2 pi)
    E_out = E_in * (A_gamma * A_gamma + 1.0 + 2.0 * A_gamma * math.cos(theta_c)) / (A + 1.0) ** 2
    theta_L = math.atan2(A_gamma * math.sin(theta_c), 1.0 + A_gamma * math.cos(theta_c))   # angle labo
    phi_out = phi_in + theta_L
    return E_out, phi_out


# --- Exemple : lancement direct du fichier -------------------------------------
if __name__ == "__main__":
    from modele.donnees import charger_donnees
    from algorithmes.source import init_rng
    donnees, noms = charger_donnees()
    init_rng(1)
    for nom in ("C12", "Fe56", "W186"):
        n = noms.index(nom)
        E_s, E_1 = get_seuil_inel(n, donnees)
        E_in = max(2.0, 1.2 * E_s)
        tirages = [inelastique(n, E_in, 0.0, donnees) for _ in range(4)]
        print(f"{nom:5s} (E_1 = {E_1:.3f} MeV) E_in = {E_in:.2f} MeV, phi_in = 0 : " +
              ", ".join(f"({E:.3f} MeV, {math.degrees(p):+.1f}°)" for E, p in tirages))
