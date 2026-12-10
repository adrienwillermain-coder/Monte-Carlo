"""
Nuclear data and media.

- Cross sections sigma_i(E) (ENDF/B-VIII.0, JANIS) read from ../data/, converted to MeV
  (energy) and kept in barn: total (MT=1), elastic (MT=2), absorption = MT=102
  (+ MT=107 for B-10). The MTs of the same nuclide share the same grid (checked at loading).
- Atomic densities N_i in atoms/(barn.cm): N_i = rho w_i N_A / M_i * 1e-24,
  so that Sigma = N_i sigma_i is directly in cm^-1.
- Everything is stored in "flat" numpy arrays (readable by numba):
    E_tab, sigma_t_tab            : grids of all nuclides put end to end (sigma_t_tab = sigma_t)
    sigma_s_tab, sigma_a_tab      : sigma_s (MT2) and sigma_a (MT102 + MT107) on the same grid
    sigma_in_tab                  : sigma_in = sigma_t - sigma_s - sigma_a at the grid points,
                                    set to 0 if < TAU sigma_t (rounding noise of the tables, ~1e-6 sigma_t)
    E_threshold_tab, E1_tab       : inelastic threshold E_s and energy of the 1st level E_1 = A/(A+1) E_s of
                                    nuclide n (inf if no inelastic, e.g. H1). Below the threshold
                                    (E <= E_s), the "remainder" is not inelastic: it is moved
                                    into sigma_a (sigma_a += sigma_in, sigma_in = 0), see below.
    nuc_start, nuc_end            : indices [start, end[ of nuclide k in E_tab / sigma_t_tab
    med_start, med_end            : indices [start, end[ of the nuclides of medium M in med_nuclides / med_densities
    med_nuclides, med_densities   : nuclide number and atomic density N_i
    A_tab                         : mass number A of nuclide n (read from its name, "Fe56" -> 56)

Inelastic threshold. By default, E_s = last grid point where sigma_in = 0 before the region
sigma_in > 0 (taken from the data): lin-lin interpolation then gives sigma_in > 0 exactly for
E > E_s. Exceptions: B-10 and Fe-54, whose "remainder" is non-zero below the 1st level because of
reactions without an outgoing neutron ((n,p), (n,t)2alpha, (n,alpha): up to 1e-2 and 7e-4 sigma_t).
For them, E_s = (A+1)/A E_1 with E_1 from the level scheme (E1_LEVEL), snapped to the grid point of
the ENDF threshold (doubled point). Below E_s, this remainder is an absorption (the neutron disappears):
it is added to sigma_a. The sum sigma_t = sigma_s + sigma_a + sigma_in is conserved, so
Algos 2 and 3 remain consistent and Algo 3 never samples "in" below the threshold (E_out = E_in - E_1 > 0).

To read these arrays without handling the start/end indices, use the access functions
at the bottom of the file: get_medium_nuclides(M, data), get_nuclide_tables(n, data), get_A(n, data).
"""
import os
import re
from collections import namedtuple
import numpy as np
from numba import njit

DATA_FOLDER = os.path.join(os.path.dirname(__file__), "..", "..", "data")
N_A = 6.02214076e23
TAU = 1e-5                        # tolerance on sigma_in (relative to sigma_t), see sigma_in_tab
E1_LEVEL = {"B10": 0.71835, "Fe54": 1.4085}   # MeV, 1st excited level (threshold not in the data)

# --- Medium numbers -----------------------------------------------------------
VOID, PE, BORATED_PE, CD, FE, W186, DET = 0, 1, 2, 3, 4, 5, 6
MEDIUM_NAMES = ["void", "PE", "borated PE", "Cd", "Fe", "W-186", "detector D"]
KILLED = -1                       # killed zone (beyond the red lines): not a medium, end of history

# --- Molar masses (g/mol) -----------------------------------------------------
M_H, M_C, M_B, M_CD, M_FE, M_W186 = 1.008, 12.011, 10.811, 112.414, 55.845, 185.954
M_PE = 2 * M_C + 4 * M_H          # C2H4 unit


def compositions():
    """List of media: for each, list of (nuclide, N_i in atoms/(barn.cm))."""
    def atomic_density(rho, w, M):            # atoms/(barn.cm) of an element of mass fraction w
        return rho * w * N_A / M * 1e-24

    def pe_nuclides(rho_pe):              # rho_pe: mass of PE per cm^3
        N_unit = rho_pe * N_A / M_PE * 1e-24
        return [("H1", 4 * N_unit), ("C12", 2 * N_unit * 0.989), ("C13", 2 * N_unit * 0.011)]

    rho_borated_pe, w_boron = 1.00, 0.05
    N_boron = atomic_density(rho_borated_pe, w_boron, M_B)
    abundances_cd = {"Cd106": 1.25, "Cd108": 0.89, "Cd110": 12.49, "Cd111": 12.80,
                     "Cd112": 24.13, "Cd113": 12.22, "Cd114": 28.73, "Cd116": 7.49}
    abundances_fe = {"Fe54": 5.85, "Fe56": 91.75, "Fe57": 2.12, "Fe58": 0.28}
    N_cd, N_fe = atomic_density(8.65, 1.0, M_CD), atomic_density(7.874, 1.0, M_FE)
    return [
        [],                                                              # VOID
        pe_nuclides(0.95),                                               # PE
        pe_nuclides(rho_borated_pe * (1 - w_boron)) + [("B10", 0.199 * N_boron), ("B11", 0.801 * N_boron)],  # BORATED_PE
        [(nuclide, abundance / 100 * N_cd) for nuclide, abundance in abundances_cd.items()],   # CD
        [(nuclide, abundance / 100 * N_fe) for nuclide, abundance in abundances_fe.items()],   # FE
        [("W186", atomic_density(19.5, 1.0, M_W186))],                   # W186
        [],                                                              # DET: no collision (like the void)
    ]


Data = namedtuple("Data", "E_tab sigma_t_tab nuc_start nuc_end med_start med_end med_nuclides med_densities "
                          "sigma_s_tab sigma_a_tab sigma_in_tab A_tab E_threshold_tab E1_tab")


def read_sigma(nuclide, MT=1):
    """(E in MeV, sigma in barn) from ../data/<nuclide>_MT<MT>.csv."""
    table = np.loadtxt(os.path.join(DATA_FOLDER, f"{nuclide}_MT{MT}.csv"), delimiter=",", skiprows=1)
    return table[:, 0] * 1e-6, table[:, 1]


def load_data():
    """Builds the flat arrays (once, at the start of the code)."""
    media = compositions()
    names = []                                  # nuclides, in order of appearance
    for composition in media:
        for nuclide, _ in composition:
            if nuclide not in names:
                names.append(nuclide)
    list_E, list_sigma_t, list_sigma_s, list_sigma_a, list_sigma_in, start, end, index = [], [], [], [], [], [], [], 0
    list_E_s, list_E_1 = [], []
    for nuclide in names:
        E, sigma_t = read_sigma(nuclide, 1)
        E_2, sigma_s = read_sigma(nuclide, 2)                        # elastic
        E_102, sigma_a = read_sigma(nuclide, 102)                    # capture (n,gamma)
        assert np.array_equal(E, E_2) and np.array_equal(E, E_102), f"different MT grids: {nuclide}"
        if os.path.exists(os.path.join(DATA_FOLDER, f"{nuclide}_MT107.csv")):   # (n,alpha), B-10
            E_107, sigma_107 = read_sigma(nuclide, 107)
            assert np.array_equal(E, E_107), f"different MT107 grid: {nuclide}"
            sigma_a = sigma_a + sigma_107
        remainder = sigma_t - sigma_s - sigma_a                              # "remainder" = inelastic
        sigma_in = np.where(remainder >= TAU * sigma_t, remainder, 0.0)      # rounding noise -> 0
        A = float(re.search(r"\d+", nuclide).group())
        E_s = inelastic_threshold(nuclide, A, E, sigma_in)
        below = E <= E_s                                 # below the threshold: remainder = absorption
        sigma_a = sigma_a + np.where(below, sigma_in, 0.0)
        sigma_in = np.where(below, 0.0, sigma_in)
        list_E_s.append(E_s); list_E_1.append(A / (A + 1) * E_s)
        list_E.append(E); list_sigma_t.append(sigma_t); list_sigma_s.append(sigma_s); list_sigma_a.append(sigma_a); list_sigma_in.append(sigma_in)
        start.append(index); index += len(E); end.append(index)
    med_start, med_end, med_nuclides, med_densities, medium_index = [], [], [], [], 0
    for composition in media:
        med_start.append(medium_index)
        for nuclide, density in composition:
            med_nuclides.append(names.index(nuclide)); med_densities.append(density); medium_index += 1
        med_end.append(medium_index)
    data = Data(np.concatenate(list_E), np.concatenate(list_sigma_t),
                np.array(start, np.int64), np.array(end, np.int64),
                np.array(med_start, np.int64), np.array(med_end, np.int64),
                np.array(med_nuclides, np.int64), np.array(med_densities, np.float64),
                np.concatenate(list_sigma_s), np.concatenate(list_sigma_a), np.concatenate(list_sigma_in),
                np.array([int(re.search(r"\d+", nuclide).group()) for nuclide in names], np.float64),
                np.array(list_E_s, np.float64), np.array(list_E_1, np.float64))
    return data, names


def inelastic_threshold(nuclide, A, E, sigma_in):
    """
    Inelastic threshold E_s (MeV) of nuclide k, on its grid E.
    - k in E1_LEVEL: E_s = (A+1)/A E_1, snapped to the first grid point >= E_s
      (tolerance 1e-4: the ENDF threshold is a doubled point of the grid).
    - otherwise: last point where sigma_in = 0 before the first point where sigma_in > 0.
    - no inelastic (H1): inf.
    """
    if nuclide in E1_LEVEL:
        E_s = (A + 1) / A * E1_LEVEL[nuclide]
        return E[np.searchsorted(E, E_s * (1 - 1e-4))]
    index = np.nonzero(sigma_in > 0)[0]
    if len(index) == 0:
        return np.inf
    return E[max(index[0] - 1, 0)]


# --- Data access functions (usable inside @njit functions) ---------------------
# They hide the start/end indices. The slices [a:b] do not copy the arrays.

@njit(cache=True)
def get_medium_nuclides(M, data):
    """
    input  : M (medium number), data (tables)
    output : nuclide_numbers (numbers n of the nuclides of medium M),
             densities (corresponding N_i, atoms/(barn.cm)), in the same order
    e.g. Fe: nuclide_numbers = [13, 14, 15, 16] (Fe54...Fe58)
    """
    start, end = data.med_start[M], data.med_end[M]
    nuclide_numbers = data.med_nuclides[start:end]
    densities = data.med_densities[start:end]
    return nuclide_numbers, densities


@njit(cache=True)
def get_nuclide_tables(n, data):
    """
    input  : n (nuclide number), data (tables)
    output : energies (MeV), sigma_t, sigma_s, sigma_a, sigma_in (barn) of nuclide n,
             all on the same energy grid
    """
    start, end = data.nuc_start[n], data.nuc_end[n]
    energies = data.E_tab[start:end]
    sigma_t = data.sigma_t_tab[start:end]
    sigma_s = data.sigma_s_tab[start:end]
    sigma_a = data.sigma_a_tab[start:end]
    sigma_in = data.sigma_in_tab[start:end]
    return energies, sigma_t, sigma_s, sigma_a, sigma_in


@njit(cache=True)
def get_A(n, data):
    """Mass number A of nuclide n."""
    return data.A_tab[n]


@njit(cache=True)
def get_inel_threshold(n, data):
    """
    input  : n (nuclide number), data (tables)
    output : E_s (inelastic threshold, MeV), E_1 = A/(A+1) E_s (1st level, MeV) ; inf if none
    """
    return data.E_threshold_tab[n], data.E1_tab[n]
