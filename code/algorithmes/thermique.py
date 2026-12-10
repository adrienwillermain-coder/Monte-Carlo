"""
Algorithm 4 : Diffusion thermique (coupure maxwellienne).

Données à 0 K sans S(alpha, beta) : sous E_c, un choc de diffusion "thermalise" le neutron.
Après le choc, E_out est tiré dans la maxwellienne du flux à T = 293 K :
    M(E) = E / (kT)^2 * exp(-E/kT)       (loi Gamma(2, kT), <E> = 2 kT)
et la direction est isotrope dans le plan (monde plat) :
    E_out   = -kT ln((1 - xi_1)(1 - xi_2))   (somme de deux exponentielles de moyenne kT)
    phi_out = 2 pi xi_3
1 - xi (et non xi) pour que l'argument du log soit dans ]0, 1] : rng() renvoie [0, 1[.
Appelé seulement si r = s (Algo 3) et E_in < E_c. Ni E_in, ni phi_in, ni le nucléide n'interviennent
(la thermalisation efface la mémoire du neutron). La position ne change pas.
Unités : MeV.
"""
if __name__ == "__main__":      # lancement direct du fichier (bouton Run) : rendre le dossier code/ importable
    import os as _os, sys as _sys
    _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

import math
from numba import njit

from algorithmes.source import rng

KT = 0.0253e-6         # MeV, kT à T = 293 K
E_C = 0.4e-6           # MeV, énergie de coupure : diffusion thermique si E_in < E_C


@njit(cache=True)
def thermique():
    """
    input  : aucun (kT constante)
    output : (E_out, phi_out)   E_out en MeV, phi_out en rad
    """
    xi1 = rng()
    xi2 = rng()
    E_out = -KT * math.log((1.0 - xi1) * (1.0 - xi2))        # E_out ~ M(E) = E/(kT)^2 e^{-E/kT}
    xi3 = rng()
    phi_out = 2.0 * math.pi * xi3                              # direction isotrope dans le plan
    return E_out, phi_out


# --- Exemple : lancement direct du fichier -------------------------------------
if __name__ == "__main__":
    from algorithmes.source import init_rng
    init_rng(1)
    for _ in range(5):
        E, p = thermique()
        print(f"E_out = {E * 1e6:.4f} eV, phi_out = {math.degrees(p):6.1f}°")
