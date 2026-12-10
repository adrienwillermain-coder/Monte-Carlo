"""
Algorithm 1: Sample source (Cf-252, point source S).

Watt spectrum of Cf-252 approximated by a Maxwellian:
    chi(E) = C sqrt(E) exp(-E/T),  T = 1.4 MeV,  C = 2 / (sqrt(pi) T^(3/2))
Analytical CDF (x = E/T):
    F(E) = erf(sqrt(x)) - 2/sqrt(pi) * sqrt(x) * exp(-x)
F cannot be inverted analytically -> table (E_j, F_j) built once,
then inversion by linear interpolation (chord) between E_j and E_{j+1}.
"""
import math
import numpy as np
from numba import njit

# --- Source parameters --------------------------------------------------------
T_SOURCE = 1.4               # MeV, temperature of the Maxwellian (Cf-252)
E_MAX = 20.0                 # MeV, upper bound of the cross-section data
R_SOURCE = (0.0, 45.0)       # cm, fixed position of S (frame centred on the target T)


def chi(E, T=T_SOURCE):
    """Emission spectrum normalised on [0, inf[ (MeV^-1)."""
    C = 2.0 / (math.sqrt(math.pi) * T**1.5)
    return C * np.sqrt(E) * np.exp(-E / T)


def F_analytical(E, T=T_SOURCE):
    """Exact CDF of chi: F(E) = erf(sqrt(x)) - 2/sqrt(pi) sqrt(x) e^{-x}."""
    x = np.asarray(E, dtype=float) / T
    erf = np.vectorize(math.erf)
    return erf(np.sqrt(x)) - 2.0 / math.sqrt(math.pi) * np.sqrt(x) * np.exp(-x)


# --- Initialisation (once, at the start of the code) --------------------------
def build_F_table(n=10_000, E_max=E_MAX, T=T_SOURCE):
    """Grid E_0=0 < ... < E_n=E_max and normalised F_j (F_n = 1)."""
    table_E = np.linspace(0.0, E_max, n + 1)
    table_F = F_analytical(table_E, T)
    table_F /= table_F[-1]          # cut at E_max: the table ends exactly at 1
    return table_E, table_F


@njit(cache=True)
def interval(xi, table_F):
    """Index j such that F_j <= xi < F_{j+1} (binary search)."""
    j = np.searchsorted(table_F, xi, side="right") - 1
    return min(max(j, 0), len(table_F) - 2)


# --- Random number generator (numba internal state) ---------------------------
@njit(cache=True)
def init_rng(seed):
    """Sets the seed of the generator used in the compiled functions."""
    np.random.seed(seed)


@njit(cache=True)
def rng():
    """xi uniform on [0, 1[."""
    return np.random.random()


# --- Algorithm 1 --------------------------------------------------------------
@njit(cache=True)
def sample_source(table_E, table_F, r=R_SOURCE):
    """
    Samples the initial state of a source neutron.
    input  : table_E, table_F, position r
    output : (r, E, phi)   r in cm, E in MeV, phi in rad
    """
    xi1 = rng()
    phi = 2.0 * math.pi * xi1

    xi2 = rng()
    j = interval(xi2, table_F)
    F_j, F_j1 = table_F[j], table_F[j + 1]
    E_j, E_j1 = table_E[j], table_E[j + 1]
    E = E_j + (xi2 - F_j) / (F_j1 - F_j) * (E_j1 - E_j)

    return r, E, phi
