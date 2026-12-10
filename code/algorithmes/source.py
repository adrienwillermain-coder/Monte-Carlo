"""
Algorithm 1 : Sample source (Cf-252, source ponctuelle S).

Spectre de Watt du Cf-252 approché par une maxwellienne :
    chi(E) = C sqrt(E) exp(-E/T),  T = 1.4 MeV,  C = 2 / (sqrt(pi) T^(3/2))
CDF analytique (x = E/T) :
    F(E) = erf(sqrt(x)) - 2/sqrt(pi) * sqrt(x) * exp(-x)
F n'est pas inversible analytiquement -> table (E_j, F_j) construite une fois,
puis inversion par interpolation linéaire (corde) entre E_j et E_{j+1}.
"""
if __name__ == "__main__":      # lancement direct du fichier (bouton Run) : rendre le dossier code/ importable
    import os as _os, sys as _sys
    _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

import math
import numpy as np
from numba import njit

# --- Paramètres de la source -------------------------------------------------
T_SOURCE = 1.4               # MeV, température de la maxwellienne (Cf-252)
E_MAX = 20.0                 # MeV, borne haute des données de sections efficaces
R_SOURCE = (0.0, 45.0)       # cm, position fixe de S (repère centré sur la cible T)


def chi(E, T=T_SOURCE):
    """Spectre d'émission normalisé sur [0, inf[ (MeV^-1)."""
    C = 2.0 / (math.sqrt(math.pi) * T**1.5)
    return C * np.sqrt(E) * np.exp(-E / T)


def F_analytique(E, T=T_SOURCE):
    """CDF exacte de chi : F(E) = erf(sqrt(x)) - 2/sqrt(pi) sqrt(x) e^{-x}."""
    x = np.asarray(E, dtype=float) / T
    erf = np.vectorize(math.erf)
    return erf(np.sqrt(x)) - 2.0 / math.sqrt(math.pi) * np.sqrt(x) * np.exp(-x)


# --- Initialisation (une seule fois, au début du code) -----------------------
def construire_table_F(n=10_000, E_max=E_MAX, T=T_SOURCE):
    """Grille E_0=0 < ... < E_n=E_max et F_j normalisée (F_n = 1)."""
    table_E = np.linspace(0.0, E_max, n + 1)
    table_F = F_analytique(table_E, T)
    table_F /= table_F[-1]          # coupure à E_max : la table finit exactement à 1
    return table_E, table_F


@njit(cache=True)
def intervalle(xi, table_F):
    """Indice j tel que F_j <= xi < F_{j+1} (recherche dichotomique)."""
    j = np.searchsorted(table_F, xi, side="right") - 1
    return min(max(j, 0), len(table_F) - 2)


# --- Générateur aléatoire (état interne de numba) ----------------------------
@njit(cache=True)
def init_rng(seed):
    """Fixe la graine du générateur utilisé dans les fonctions compilées."""
    np.random.seed(seed)


@njit(cache=True)
def rng():
    """xi uniforme sur [0, 1[."""
    return np.random.random()


# --- Algorithm 1 --------------------------------------------------------------
@njit(cache=True)
def sample_source(table_E, table_F, r=R_SOURCE):
    """
    Tire l'état initial d'un neutron de source.
    input  : table_E, table_F, position r
    output : (r, E, phi)   r en cm, E en MeV, phi en rad
    """
    xi1 = rng()
    phi = 2.0 * math.pi * xi1

    xi2 = rng()
    j = intervalle(xi2, table_F)
    F_j, F_j1 = table_F[j], table_F[j + 1]
    E_j, E_j1 = table_E[j], table_E[j + 1]
    E = E_j + (xi2 - F_j) / (F_j1 - F_j) * (E_j1 - E_j)

    return r, E, phi


# --- Exemple : lancement direct du fichier -------------------------------------
if __name__ == "__main__":
    table_E, table_F = construire_table_F()
    init_rng(1)
    print("5 neutrons de source :")
    for _ in range(5):
        r, E, phi = sample_source(table_E, table_F)
        print(f"  r = {r} cm   E = {E:7.4f} MeV   phi = {phi:6.4f} rad")
