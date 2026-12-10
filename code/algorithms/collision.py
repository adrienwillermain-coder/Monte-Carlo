"""
Algorithm 3: Collision.

Choice of the struck nucleus, then of the reaction, by inversion of two discrete laws.
- Nucleus  : p_j = Sigma_t^j(E) / Sigma_t^M(E),  Sigma_t^j = N_j sigma_t,j(E) ;
             first k such that F_{k-1} <= xi1 < F_k,  F_k = sum_{j<=k} p_j,  F_0 = 0.
- Reaction on nucleus k: r in {a, s, in} (in this order),
             p_r = sigma_r,k / (sigma_a,k + sigma_s,k + sigma_in,k) ;  F_{r-1} <= xi2 < F_r.
  sigma_a = MT102 (+ MT107 for B-10) ; sigma_in = sigma_t - sigma_s - sigma_a, computed at the
  grid points at loading and set to 0 if < TAU sigma_t (rounding noise of the tables,
  ~1e-6 sigma_t, of random sign), then interpolated like the others (table sigma_in_tab).
Never called in the void (Algorithm 2: s = inf).
Next step in the main: a -> end of the history (capture counted if W-186) ; s -> thermal (Algo 4)
if E < E_c, otherwise elastic (Algo 5) ; in -> inelastic (Algo 6).
"""
from numba import njit

from algorithms.source import rng
from model.cross_sections import Sigma_t_nuclides, nuclide_cross_sections
from model.nuclear_data import get_medium_nuclides

ABS, ELAS, INEL = 0, 1, 2           # numbers of the reactions a, s, in
REACTION_NAMES = ["absorption", "elastic", "inelastic"]


@njit(cache=True)
def choose_nucleus(M, E, data):
    """
    First half of Algorithm 3 (also used alone with implicit capture).
    input  : M (medium number, not VOID), E (MeV), data (tables)
    output : n = number of the struck nuclide (index in `names`), sampled with p_j = Sigma_t^j / Sigma_t^M
    """
    Sigma_t_per_nucleus = Sigma_t_nuclides(M, E, data)  # Sigma_t^j(E), j = position of the nucleus in M
    nb_nuclei = len(Sigma_t_per_nucleus)
    Sigma_t_M = 0.0
    for j in range(nb_nuclei):
        Sigma_t_M += Sigma_t_per_nucleus[j]
    xi1 = rng()
    F = 0.0                                         # F_0 = 0
    j_chosen = nb_nuclei - 1                        # safety: last nucleus if xi1 >= F_n (rounding)
    for j in range(nb_nuclei):
        F += Sigma_t_per_nucleus[j] / Sigma_t_M     # F_j = sum_{i<=j} p_i
        if xi1 < F:                                 # F_{j-1} <= xi1 < F_j
            j_chosen = j
            break
    nuclide_numbers, _ = get_medium_nuclides(M, data)
    return nuclide_numbers[j_chosen]                # position in M -> global number of the nuclide


@njit(cache=True)
def collision(M, E, data):
    """
    input  : M (medium number, not VOID), E (MeV), data (tables)
    output : (n, r)  n = number of the struck nuclide (index in `names`), r = ABS / ELAS / INEL
    """
    n = choose_nucleus(M, E, data)                  # --- Choice of the nucleus ---

    # --- Choice of the reaction ---
    sigma_t, sigma_s, sigma_a, sigma_in = nuclide_cross_sections(n, E, data)  # sigma_in cleaned (TAU)
    total = sigma_a + sigma_s + sigma_in            # normalisation: sum_r p_r = 1
    xi2 = rng()
    if xi2 < sigma_a / total:
        r = ABS
    elif xi2 < (sigma_a + sigma_s) / total:
        r = ELAS
    else:
        r = INEL
    return n, r
