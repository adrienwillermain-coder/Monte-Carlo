"""
Cross sections of a medium and of a nuclide at energy E (used by the Collision Algo).

- Sigma_t_nuclides(M, E, data): array of the Sigma_t,j(E) = N_j sigma_t,j(E) (cm^-1) for the
  nuclides j of medium M, in the order of nuclear_data.py. Their sum is Sigma_t^M(E)
  (= Sigma_t_medium of transport.py). Used for the choice of the nucleus.
- nuclide_cross_sections(n, E, data): (sigma_t, sigma_s, sigma_a, sigma_in) of nuclide n (barn). Used for
  the choice of the reaction. sigma_in comes from the table sigma_in_tab (nuclear_data.py), cleaned of the
  rounding noise of the data at the grid points (TAU).

Lin-lin interpolation, identical to sigma_micro (transport.py): being linear, it conserves
the sums (sigma_t = sigma_s + sigma_a + sigma_in between two grid points as on the
grid). A single interval search and a single weight w for the four cross sections, since the
MTs of a nuclide share the same grid.
"""
import numpy as np
from numba import njit

from model.nuclear_data import get_medium_nuclides, get_nuclide_tables


@njit(cache=True)
def nuclide_cross_sections(n, E, data):
    """
    input  : n (nuclide number), E (MeV), data (tables)
    output : sigma_t, sigma_s, sigma_a, sigma_in of nuclide n at energy E (barn)
    """
    energies, sigma_t, sigma_s, sigma_a, sigma_in = get_nuclide_tables(n, data)
    if E <= energies[0]:                              # outside the grid: value at the edge
        return sigma_t[0], sigma_s[0], sigma_a[0], sigma_in[0]
    if E >= energies[-1]:
        return sigma_t[-1], sigma_s[-1], sigma_a[-1], sigma_in[-1]
    i = np.searchsorted(energies, E, side="right") - 1                # E_i <= E < E_{i+1}
    weight = (E - energies[i]) / (energies[i + 1] - energies[i])    # lin-lin weight, 0 <= weight < 1
    sigma_t_E = sigma_t[i] + weight * (sigma_t[i + 1] - sigma_t[i])
    sigma_s_E = sigma_s[i] + weight * (sigma_s[i + 1] - sigma_s[i])
    sigma_a_E = sigma_a[i] + weight * (sigma_a[i + 1] - sigma_a[i])
    sigma_in_E = sigma_in[i] + weight * (sigma_in[i + 1] - sigma_in[i])
    return sigma_t_E, sigma_s_E, sigma_a_E, sigma_in_E


@njit(cache=True)
def Sigma_t_nuclides(M, E, data):
    """
    input  : M (medium number), E (MeV), data (tables)
    output : Sigma_t_per_nucleus[j] = N_j sigma_t,j(E) (cm^-1), j = position of the nuclide in
             medium M (its number is get_medium_nuclides(M, data)[0][j])
    """
    nuclide_numbers, densities = get_medium_nuclides(M, data)
    Sigma_t_per_nucleus = np.empty(len(nuclide_numbers))
    for j in range(len(nuclide_numbers)):
        sigma_t_E, _, _, _ = nuclide_cross_sections(nuclide_numbers[j], E, data)
        Sigma_t_per_nucleus[j] = densities[j] * sigma_t_E
    return Sigma_t_per_nucleus
