"""
Algorithm 5: Elastic scattering (2D, flat world).

Elastic collision on nuclide n, isotropic in the centre of mass, directions in the plane.
Notation: "in" = before the collision, "out" = after (in Englebert's notes, the prime denotes "before").
    theta_c = 2 pi xi                                   (deflection angle in the CM, uniform)
    E_out   = E_in (A^2 + 1 + 2 A cos theta_c) / (A + 1)^2
    theta_L = atan2(A sin theta_c, 1 + A cos theta_c)   (deflection angle in the lab)
    phi_out = phi_in + theta_L
atan2 = 2D version of Englebert's eq. (7.4): theta_L = sign(sin theta_c) arccos(...), but without
trouble if sin theta_c = 0 (head-on collision), if 1 + A cos theta_c = 0 (H, theta_c = pi) or rounding.
A single random number: the same theta_c is used for the energy and the direction.
Called only if r = s (Algo 3) and E_in >= E_c (otherwise: thermal, Algo 4). The position does not change.
A = mass number (get_A). phi_out is not brought back into [0, 2 pi[ (only cos and sin are used afterwards).
"""
import math
from numba import njit

from algorithms.source import rng
from model.nuclear_data import get_A


@njit(cache=True)
def elastic(n, E_in, phi_in, data):
    """
    input  : n (number of the struck nuclide), E_in (MeV), phi_in (rad), data (tables)
    output : (E_out, phi_out)
    """
    A = get_A(n, data)
    xi = rng()
    theta_c = 2.0 * math.pi * xi                                    # CM angle, p(theta_c) = 1/(2 pi)
    E_out = E_in * (A * A + 1.0 + 2.0 * A * math.cos(theta_c)) / (A + 1.0) ** 2
    theta_L = math.atan2(A * math.sin(theta_c), 1.0 + A * math.cos(theta_c))   # lab angle
    phi_out = phi_in + theta_L
    return E_out, phi_out
