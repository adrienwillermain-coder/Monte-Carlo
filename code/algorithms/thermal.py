"""
Algorithm 4: Thermal scattering (Maxwellian cut-off).

Data at 0 K without S(alpha, beta): below E_c, a scattering collision "thermalises" the neutron.
After the collision, E_out is sampled from the Maxwellian of the flux at T = 293 K:
    M(E) = E / (kT)^2 * exp(-E/kT)       (Gamma(2, kT) law, <E> = 2 kT)
and the direction is isotropic in the plane (flat world):
    E_out   = -kT ln((1 - xi_1)(1 - xi_2))   (sum of two exponentials of mean kT)
    phi_out = 2 pi xi_3
1 - xi (and not xi) so that the argument of the log is in ]0, 1]: rng() returns [0, 1[.
Called only if r = s (Algo 3) and E_in < E_c. Neither E_in, nor phi_in, nor the nuclide n play a role
(thermalisation erases the memory of the neutron). The position does not change.
Units: MeV.
"""
import math
from numba import njit

from algorithms.source import rng

KT = 0.0253e-6         # MeV, kT at T = 293 K
E_C = 0.4e-6           # MeV, cut-off energy: thermal scattering if E_in < E_C


@njit(cache=True)
def thermal():
    """
    input  : none (kT constant)
    output : (E_out, phi_out)   E_out in MeV, phi_out in rad
    """
    xi1 = rng()
    xi2 = rng()
    E_out = -KT * math.log((1.0 - xi1) * (1.0 - xi2))        # E_out ~ M(E) = E/(kT)^2 e^{-E/kT}
    xi3 = rng()
    phi_out = 2.0 * math.pi * xi3                              # isotropic direction in the plane
    return E_out, phi_out
