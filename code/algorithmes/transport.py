"""
Algorithm 2 : Transport.

Tirage de la distance de vol s jusqu'à la prochaine collision.
Loi exponentielle de paramètre Sigma_t^M(E), tirée par inversion de la CDF :
    F(s) = 1 - exp(-Sigma_t s)  ->  s = -ln(1 - xi) / Sigma_t,   xi dans [0, 1[
Sigma_t^M(E) = sum_i N_i sigma_t,i(E), sigma_t,i interpolée linéairement (lin-lin) dans les tables.
Le calcul de d (distance à la frontière) et le test s < d ne sont pas ici (géométrie).
"""
if __name__ == "__main__":      # lancement direct du fichier (bouton Run) : rendre le dossier code/ importable
    import os as _os, sys as _sys
    _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

import math
import numpy as np
from numba import njit

from algorithmes.source import rng
from modele.donnees import VIDE, DET, get_noyaux_milieu, get_tables_noyau


@njit(cache=True)
def sigma_micro(n, E, donnees):
    """sigma_t du nucléide n à l'énergie E (MeV), en barn. Interpolation lin-lin."""
    energies, sigma_t, _, _, _ = get_tables_noyau(n, donnees)
    if E <= energies[0]:                    # hors grille : valeur au bord
        return sigma_t[0]
    if E >= energies[-1]:
        return sigma_t[-1]
    i = np.searchsorted(energies, E, side="right") - 1      # E_i <= E < E_{i+1}
    poids = (E - energies[i]) / (energies[i + 1] - energies[i])
    return sigma_t[i] + poids * (sigma_t[i + 1] - sigma_t[i])


@njit(cache=True)
def Sigma_t_milieu(M, E, donnees):
    """Sigma_t^M(E) = sum_i N_i sigma_t,i(E), en cm^-1."""
    numeros_noyaux, densites = get_noyaux_milieu(M, donnees)
    Sigma_t_M = 0.0
    for j in range(len(numeros_noyaux)):
        Sigma_t_M += densites[j] * sigma_micro(numeros_noyaux[j], E, donnees)
    return Sigma_t_M


# --- Algorithm 2 --------------------------------------------------------------
@njit(cache=True)
def transport(M, E, donnees):
    """
    Tire la distance de vol jusqu'à la prochaine collision.
    input  : M (numéro du milieu), E (MeV), donnees (tables N_i et sigma_t,i)
    output : s (cm)
    """
    if M == VIDE or M == DET:            # pas de collision dans le vide ni dans D
        s = np.inf
    else:
        Sigma_t = Sigma_t_milieu(M, E, donnees)
        xi = rng()
        s = -math.log(1.0 - xi) / Sigma_t
    return s


# --- Exemple : lancement direct du fichier -------------------------------------
if __name__ == "__main__":
    from modele.donnees import charger_donnees, NOMS_MILIEUX
    from algorithmes.source import init_rng
    donnees, _ = charger_donnees()
    init_rng(1)
    for M in range(len(NOMS_MILIEUX)):
        for E in (2.0, 1e-6):
            print(f"{NOMS_MILIEUX[M]:8s} E = {E:.1e} MeV   s = {transport(M, E, donnees):.4g} cm")
