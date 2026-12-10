"""
Variance reduction: implicit capture and Russian roulette (flowchart_VR).

Implicit capture (replaces the 2nd half of Algorithm 3, after choose_nucleus): on nucleus k,
  p_a = sigma_a,k / (sigma_a,k + sigma_s,k + sigma_in,k)   (same normalisation as Algorithm 3) ;
  absorbed part (scored as an expected value) = W p_a ;   new weight  W <- W (1 - p_a) ;
  reaction sampled among {s, in} only: s if xi < sigma_s,k / (sigma_s,k + sigma_in,k), otherwise in.
  Unbiased: P_analog(k, s) W = (Sigma_t^k / Sigma_t) (1 - p_a) sigma_s,k / (sigma_s,k + sigma_in,k) W.
  Target W-186: sigma_a = sigma_(n,gamma) (MT102 only), so the absorbed part is the capture (n, gamma).
Track length in the target (course, slides 31-33): at each flight in the target (W-186), of length
  l = s (flight ended by a collision) or l = d (flight ended on a boundary, medium before the boundary),
  tally W Sigma_a(E) l, Sigma_a = sum_i N_i sigma_a,i (cm^-1) ; E[sum Sigma_a l] = int_V Sigma_a phi dV.
  Replaces the scoring of the target at collisions (otherwise counted twice).
Splitting and importance roulette in the door (course, slides 17-20): the door (40 < x < 55, |y| < 20) is
  divided into n vertical slices of importance I_i = 2^i (i = 0 ... n - 1) ; the void behind the door (x > 55,
  |y| < 20, with D) has importance 2^(n - 1) ; elsewhere I = 1. When crossing a boundary I -> I':
  I' > I: m = I'/I copies of weight W/m (m - 1 on the stack) ; I' < I: survival with probability I'/I and
  W <- W I/I', otherwise killed. E[weight] is conserved in both cases.
Russian roulette (course, slide 18), right after implicit capture: if W < W_0, sample xi ;
  xi < W_0: survival with W <- W / W_0 ; otherwise the neutron is killed (W = 0). E[W after] = W_0 (W / W_0) = W.
"""
from numba import njit

from algorithms.source import rng
from algorithms.collision import ELAS, INEL
from model.cross_sections import nuclide_cross_sections
from model.nuclear_data import get_medium_nuclides


@njit(cache=True)
def implicit_capture(n, E, weight, data):
    """
    input  : n (struck nuclide, sampled by choose_nucleus), E (MeV), weight W before the collision, data (tables)
    output : (weight_after, r, absorbed_part)  weight_after = W (1 - p_a) ; r = ELAS / INEL ; absorbed_part = W p_a
    """
    sigma_t, sigma_s, sigma_a, sigma_in = nuclide_cross_sections(n, E, data)
    total = sigma_a + sigma_s + sigma_in
    absorption_probability = sigma_a / total
    absorbed_part = weight * absorption_probability          # absorption scored as an expected value
    weight_after = weight * (1.0 - absorption_probability)
    xi = rng()                                               # reaction among {s, in}
    if sigma_s + sigma_in <= 0.0 or xi < sigma_s / (sigma_s + sigma_in):
        r = ELAS
    else:
        r = INEL
    return weight_after, r, absorbed_part


@njit(cache=True)
def russian_roulette(weight, W_0):
    """
    input  : weight W, threshold W_0 (also survival probability)
    output : new weight (W if W >= W_0 ; W / W_0 if it survives ; 0 if killed)
    """
    if weight >= W_0:
        return weight
    if rng() < W_0:
        return weight / W_0
    return 0.0


@njit(cache=True)
def Sigma_a_medium(M, E, data):
    """Macroscopic absorption cross section of medium M: Sigma_a^M(E) = sum_i N_i sigma_a,i(E), in cm^-1."""
    nuclide_numbers, densities = get_medium_nuclides(M, data)
    Sigma_a_M = 0.0
    for j in range(len(nuclide_numbers)):
        sigma_t, sigma_s, sigma_a, sigma_in = nuclide_cross_sections(nuclide_numbers[j], E, data)
        Sigma_a_M += densities[j] * sigma_a
    return Sigma_a_M


@njit(cache=True)
def track_length(weight, M, E, length, data):
    """
    input  : weight W during the flight, medium M of the flight, E (MeV), length l of the flight in M (cm), data
    output : contribution W Sigma_a^M(E) l to the target score
    """
    return weight * Sigma_a_medium(M, E, data) * length


X_DOOR, X_DOOR_END, Y_DOOR = 40.0, 55.0, 20.0      # door: 40 < x < 55, |y| < 20 (borated PE then iron)


@njit(cache=True)
def importance(x, y, n_door_slices):
    """Importance I of the point (x, y): 2^i in slice i of the door, 2^(n-1) behind the door, 1 elsewhere."""
    if abs(y) < Y_DOOR and x > X_DOOR:
        if x >= X_DOOR_END:
            return 2.0 ** (n_door_slices - 1)
        i = int((x - X_DOOR) / ((X_DOOR_END - X_DOOR) / n_door_slices))
        return 2.0 ** min(i, n_door_slices - 1)
    return 1.0


def door_planes(n_door_slices):
    """Abscissae of the planes between the slices of the door (false boundaries), excluding the edges x = 40 and x = 55."""
    width = (X_DOOR_END - X_DOOR) / n_door_slices
    return [X_DOOR + i * width for i in range(1, n_door_slices)]
