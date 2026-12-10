"""
Algorithm 6: Inelastic scattering (2D, flat world).

Inelastic collision on nuclide n: the nucleus goes to its 1st excited level E_1, the scattering
is isotropic in the centre of mass (like the elastic one), directions in the plane.
Notation: "in" = before the collision, "out" = after.
The level takes E_1 from the energy of the relative motion A/(A+1) E_in: the relative velocity is
multiplied by gamma, and the elastic formulas remain valid with A -> A gamma
(appendix "Formulas", eq. cin_inel):
    gamma   = sqrt(1 - E_s / E_in),   E_s = (A+1)/A E_1   (threshold, get_inel_threshold)
    theta_c = 2 pi xi
    E_out   = E_in (A^2 gamma^2 + 1 + 2 A gamma cos theta_c) / (A + 1)^2
    theta_L = atan2(A gamma sin theta_c, 1 + A gamma cos theta_c)
    phi_out = phi_in + theta_L
Called only if r = in (Algo 3). sigma_in = 0 for E <= E_s (nuclear_data.py), so E_in > E_s
and gamma is real; max(0, .) is only a rounding safeguard. A single random number per call.
The position does not change; phi_out is not brought back into [0, 2 pi[.
"""
import math
from numba import njit

from algorithms.source import rng
from model.nuclear_data import get_A, get_inel_threshold


@njit(cache=True)
def inelastic(n, E_in, phi_in, data):
    """
    input  : n (number of the struck nuclide), E_in (MeV), phi_in (rad), data (tables)
    output : (E_out, phi_out)
    """
    A = get_A(n, data)
    E_s, _ = get_inel_threshold(n, data)
    gamma = math.sqrt(max(0.0, 1.0 - E_s / E_in))                 # recoil: v_r -> gamma v_r
    A_gamma = A * gamma
    xi = rng()
    theta_c = 2.0 * math.pi * xi                                    # CM angle, p(theta_c) = 1/(2 pi)
    E_out = E_in * (A_gamma * A_gamma + 1.0 + 2.0 * A_gamma * math.cos(theta_c)) / (A + 1.0) ** 2
    theta_L = math.atan2(A_gamma * math.sin(theta_c), 1.0 + A_gamma * math.cos(theta_c))   # lab angle
    phi_out = phi_in + theta_L
    return E_out, phi_out
