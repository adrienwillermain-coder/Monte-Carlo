"""
History of a neutron (global flowchart and pseudo-code of the main in the appendix of the report) and loop over N histories.

One history: Sample source (Algo 1) -> loop { Transport (Algo 2), d = dist_to_boundary ;
  s < d: collision (Algo 3) -> absorption (end) / thermal (Algo 4) / elastic (Algo 5) / inelastic (Algo 6) ;
  s >= d: move to the boundary, M -> M' ; killed zone: lost (end) ; M' = D: count }.

Weight W (= 1 in analog mode). With implicit_capture_on (flowchart_VR): implicit capture + Russian roulette
(algorithms/variance_reduction.py), absorptions scored as expected values W p_a in the target and the iron ;
target_track_length: target scored by W Sigma_a l at each flight in W-186 ; door_splitting: splitting /
importance roulette in the door, copies waiting on a stack (same history).
Analog estimators, multiplied by W:
  - target (1a)   : +1 per capture (n, gamma) in W-186 (absorption in the medium W186) ;
  - D (1b)        : +1 with probability eps(E) at each entry into D (efficiency: 0.9 / 0.1 / 0.001),
                    or + eps(E) if detector_expectation ;
  - iron (1c)     : +1 in the depth slice containing x (N_slices slices of width dx_fe, from X_FE to
                    X_FE + TH_FE) per absorption in Fe.
Functions: follow_neutron (one history) ; history_loop (N histories, sums of the scores).
The adjustable parameters (N_slices, N_evt_max) come from the main, as arguments.
"""
import math
import numpy as np
from numba import njit

from model.nuclear_data import FE, W186, DET, KILLED
from model.geometry import dist_to_boundary, medium, EPS, X_FE, R_INT
from algorithms.source import sample_source, rng
from algorithms.transport import transport
from algorithms.collision import collision, choose_nucleus, ABS, ELAS
from algorithms.variance_reduction import implicit_capture, russian_roulette, track_length, importance
from algorithms.thermal import thermal, E_C
from algorithms.elastic import elastic
from algorithms.inelastic import inelastic


@njit(cache=True)
def eps(E):
    """Efficiency of detector D (assignment); E in MeV."""
    if E < 0.125e-6:
        return 0.9
    if E < 10e-6:
        return 0.1
    return 0.001


# Spectrum at the target position: track length W l in the void disk of radius R_INT at T
# (target removed), per logarithmic energy bin, 10 bins per decade from E_MIN_SPECTRUM to 20 MeV.
E_MIN_SPECTRUM = 1e-11                 # MeV (1e-5 eV)
BINS_PER_DECADE = 10
N_BINS = int(math.ceil(BINS_PER_DECADE * math.log10(20.0 / E_MIN_SPECTRUM)))


@njit(cache=True)
def energy_bin(E):
    """Energy bin of the spectrum containing E (0 ... N_BINS - 1)."""
    g = int(BINS_PER_DECADE * math.log10(E / E_MIN_SPECTRUM))
    return min(max(g, 0), N_BINS - 1)


@njit(cache=True)
def iron_slice(x, dx_fe, N_slices):
    """Number of the depth slice of the iron containing x (0 ... N_slices - 1), slices of width dx_fe."""
    j = int((x - X_FE) / dx_fe)
    return min(max(j, 0), N_slices - 1)


@njit(cache=True)
def follow_neutron(x, y, E, phi, data, config_disks, config_circles, rectangles, x_lines, y_lines,
                   dx_fe, N_slices, N_evt_max, slice_scores, implicit_capture_on, detector_expectation, W_0,
                   target_track_length, door_splitting, n_door_slices, stack, history_fates,
                   spectrum_on, history_spectrum):
    """
    Follows a neutron and all its copies (splitting) until the end of its history (global flowchart ;
    flowchart_VR with the variance reduction options).
    slice_scores: array (N_slices) reset to zero by the caller, filled with the iron scores of the history.
    implicit_capture_on: implicit capture + Russian roulette (threshold W_0) ; detector_expectation: + W eps(E)
    at the entry into D instead of + W with probability eps(E) ; target_track_length: target scored by
    W Sigma_a l at each flight in W-186 (and no longer at collisions) ; door_splitting: splitting / importance
    roulette in the door (n_door_slices slices) ; stack: array (capacity, 7) of the waiting copies
    (x, y, E, phi, W, M, I) ; history_fates (4): fates of the neutrons of the history (absorbed, lost, cut, killed),
    reset to zero by the caller ; spectrum_on: tally W l per energy bin in the disk of radius R_INT at T
    (history_spectrum, reset to zero by the caller).
    output : (target_score, D_score, nb_events, nb_collisions, nb_target_contributions, nb_copies)
    """
    target_score, D_score, nb_collisions, nb_target_contributions = 0.0, 0.0, 0, 0
    nb_events, nb_stack, nb_copies = 0, 0, 0
    weight = 1.0                                                       # W = 1 at the source
    I = importance(x, y, n_door_slices) if door_splitting else 1.0
    M = medium(x, y, config_disks, rectangles)
    while True:
        fate = 2                                                       # cut if N_evt_max is reached
        while nb_events < N_evt_max:
            nb_events += 1
            s = transport(M, E, data)                                  # Algo 2
            d = dist_to_boundary(x, y, phi, x_lines, y_lines, config_circles)
            if target_track_length and M == W186:            # flight in the target, medium before the boundary
                target_score += track_length(weight, M, E, min(s, d), data)
                nb_target_contributions += 1
            if spectrum_on:                                  # flight in the measurement disk (midpoint of the flight)
                length = min(s, d)
                x_mid = x + 0.5 * length * math.cos(phi)
                y_mid = y + 0.5 * length * math.sin(phi)
                if x_mid * x_mid + y_mid * y_mid < R_INT * R_INT:
                    history_spectrum[energy_bin(E)] += weight * length
            if s < d:
                # --- Collision in M ---
                x += s * math.cos(phi)
                y += s * math.sin(phi)
                nb_collisions += 1
                if implicit_capture_on:
                    n = choose_nucleus(M, E, data)                     # 1st half of Algo 3
                    weight, r, absorbed_part = implicit_capture(n, E, weight, data)
                    if M == W186 and not target_track_length:
                        target_score += absorbed_part             # capture (n, gamma) as an expected value
                        nb_target_contributions += 1
                    if M == FE:
                        slice_scores[iron_slice(x, dx_fe, N_slices)] += absorbed_part
                    weight = russian_roulette(weight, W_0)
                    if weight == 0.0:
                        fate = 3                                  # killed by the Russian roulette
                        break
                else:
                    n, r = collision(M, E, data)                       # Algo 3
                    if r == ABS:
                        if M == W186 and not target_track_length:
                            target_score += weight                # capture (n, gamma) in the target
                            nb_target_contributions += 1
                        if M == FE:
                            slice_scores[iron_slice(x, dx_fe, N_slices)] += weight
                        fate = 0                                  # absorbed
                        break
                if r == ELAS:
                    if E < E_C:
                        E, phi = thermal()                        # Algo 4
                    else:
                        E, phi = elastic(n, E, phi, data)              # Algo 5
                else:
                    E, phi = inelastic(n, E, phi, data)                # Algo 6
            else:
                # --- Boundary ---
                x += d * math.cos(phi)
                y += d * math.sin(phi)
                M = medium(x + EPS * math.cos(phi), y + EPS * math.sin(phi), config_disks, rectangles)   # M -> M'
                if M == KILLED:
                    fate = 1                                      # red line: lost
                    break
                elif M == DET:                                    # entry into D
                    if detector_expectation:
                        D_score += weight * eps(E)                # count as an expected value
                    elif rng() < eps(E):
                        D_score += weight                         # counted with probability eps(E)
                elif door_splitting:
                    I_after = importance(x + EPS * math.cos(phi), y + EPS * math.sin(phi), n_door_slices)
                    if I_after > I:                               # splitting: m copies of weight W/m
                        m = int(I_after / I + 0.5)
                        copy_weight = weight / m
                        weight = copy_weight
                        for c in range(m - 1):
                            if nb_stack < stack.shape[0]:
                                stack[nb_stack, 0], stack[nb_stack, 1], stack[nb_stack, 2] = x, y, E
                                stack[nb_stack, 3], stack[nb_stack, 4], stack[nb_stack, 5], stack[nb_stack, 6] = phi, copy_weight, M, I_after
                                nb_stack += 1
                                nb_copies += 1
                            else:
                                weight += copy_weight             # full stack: the copy stays in the followed neutron
                        I = I_after
                    elif I_after < I:                             # importance roulette
                        if rng() < I_after / I:
                            weight *= I / I_after
                            I = I_after
                        else:
                            fate = 3                              # killed by the importance roulette
                            break
        history_fates[fate] += 1
        if nb_stack == 0:                                         # empty stack: end of the history
            break
        nb_stack -= 1                                             # take a copy back from the stack
        x, y, E, phi, weight = stack[nb_stack, 0], stack[nb_stack, 1], stack[nb_stack, 2], stack[nb_stack, 3], stack[nb_stack, 4]
        M, I = int(stack[nb_stack, 5]), stack[nb_stack, 6]
    return target_score, D_score, nb_events, nb_collisions, nb_target_contributions, nb_copies


@njit(cache=True)
def history_loop(N, table_E, table_F, data, config_disks, config_circles, rectangles, x_lines, y_lines,
                 dx_fe, N_slices, N_evt_max, implicit_capture_on, detector_expectation, W_0,
                 target_track_length, door_splitting, n_door_slices, spectrum_on):
    """
    N histories. output: sums of the scores and of their squares (target, D, total iron), sums and sums of squares
    of the scores per iron slice (score of one history squared), numbers of contributions per slice,
    fates of the neutrons, copies included (absorbed, lost, cut, killed), total numbers of events, of collisions,
    of contributions in the target and of copies created by splitting.
    """
    sum_target = sum_sq_target = sum_D = sum_sq_D = sum_fe = sum_sq_fe = 0.0
    sum_slices = np.zeros(N_slices)
    sum_sq_slices = np.zeros(N_slices)
    contributions_slices = np.zeros(N_slices)
    slice_scores = np.zeros(N_slices)                          # iron scores of the current history
    stack = np.zeros((1000, 7))                                # waiting copies (splitting)
    fates = np.zeros(4, dtype=np.int64)
    history_fates = np.zeros(4, dtype=np.int64)
    history_spectrum = np.zeros(N_BINS)                        # track lengths W l of the history, per bin
    sum_spectrum = np.zeros(N_BINS)
    sum_sq_spectrum = np.zeros(N_BINS)
    total_events = total_collisions = total_target_contributions = total_copies = 0
    for h in range(N):
        (x, y), E, phi = sample_source(table_E, table_F)      # Algo 1
        slice_scores[:] = 0.0
        history_fates[:] = 0
        if spectrum_on:
            history_spectrum[:] = 0.0
        target_score, D_score, nb_events, nb_collisions, nb_target_contributions, nb_copies = follow_neutron(
            x, y, E, phi, data, config_disks, config_circles, rectangles, x_lines, y_lines, dx_fe, N_slices,
            N_evt_max, slice_scores, implicit_capture_on, detector_expectation, W_0, target_track_length,
            door_splitting, n_door_slices, stack, history_fates, spectrum_on, history_spectrum)
        sum_target += target_score
        sum_sq_target += target_score * target_score
        sum_D += D_score
        sum_sq_D += D_score * D_score
        iron_score = 0.0
        for j in range(N_slices):
            if slice_scores[j] != 0.0:
                sum_slices[j] += slice_scores[j]
                sum_sq_slices[j] += slice_scores[j] * slice_scores[j]
                contributions_slices[j] += 1.0
                iron_score += slice_scores[j]
        sum_fe += iron_score
        sum_sq_fe += iron_score * iron_score
        fates += history_fates
        if spectrum_on:
            for g in range(N_BINS):
                if history_spectrum[g] != 0.0:
                    sum_spectrum[g] += history_spectrum[g]
                    sum_sq_spectrum[g] += history_spectrum[g] * history_spectrum[g]
        total_events += nb_events
        total_collisions += nb_collisions
        total_target_contributions += nb_target_contributions
        total_copies += nb_copies
    return (sum_target, sum_sq_target, sum_D, sum_sq_D, sum_fe, sum_sq_fe,
            sum_slices, sum_sq_slices, contributions_slices, fates,
            total_events, total_collisions, total_target_contributions, total_copies,
            sum_spectrum, sum_sq_spectrum)
