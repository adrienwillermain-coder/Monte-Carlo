"""
Algorithm 2: Transport.

Sampling of the flight distance s to the next collision.
Exponential law of parameter Sigma_t^M(E), sampled by inversion of the CDF:
    F(s) = 1 - exp(-Sigma_t s)  ->  s = -ln(1 - xi) / Sigma_t,   xi in [0, 1[
Sigma_t^M(E) = sum_i N_i sigma_t,i(E), sigma_t,i linearly interpolated (lin-lin) in the tables.
The computation of d (distance to the boundary) and the test s < d are not here (geometry).
"""
import math
import numpy as np
from numba import njit

from algorithms.source import rng
from model.nuclear_data import VOID, DET, get_medium_nuclides, get_nuclide_tables


@njit(cache=True)
def sigma_micro(n, E, data):
    """sigma_t of nuclide n at energy E (MeV), in barn. Lin-lin interpolation."""
    energies, sigma_t, _, _, _ = get_nuclide_tables(n, data)
    if E <= energies[0]:                    # outside the grid: value at the edge
        return sigma_t[0]
    if E >= energies[-1]:
        return sigma_t[-1]
    i = np.searchsorted(energies, E, side="right") - 1      # E_i <= E < E_{i+1}
    weight = (E - energies[i]) / (energies[i + 1] - energies[i])
    return sigma_t[i] + weight * (sigma_t[i + 1] - sigma_t[i])


@njit(cache=True)
def Sigma_t_medium(M, E, data):
    """Sigma_t^M(E) = sum_i N_i sigma_t,i(E), in cm^-1."""
    nuclide_numbers, densities = get_medium_nuclides(M, data)
    Sigma_t_M = 0.0
    for j in range(len(nuclide_numbers)):
        Sigma_t_M += densities[j] * sigma_micro(nuclide_numbers[j], E, data)
    return Sigma_t_M


# --- Algorithm 2 --------------------------------------------------------------
@njit(cache=True)
def transport(M, E, data):
    """
    Samples the flight distance to the next collision.
    input  : M (medium number), E (MeV), data (tables N_i and sigma_t,i)
    output : s (cm)
    """
    if M == VOID or M == DET:            # no collision in the void nor in D
        s = np.inf
    else:
        Sigma_t = Sigma_t_medium(M, E, data)
        xi = rng()
        s = -math.log(1.0 - xi) / Sigma_t
    return s
