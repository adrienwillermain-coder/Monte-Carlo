"""
Run of a configuration: N histories (history_loop, simulation/history.py), then means and uncertainties.

Uncertainty: for each estimator, x_h = score of history h ; total = sum of the x_h,
total_sq = sum of the x_h^2 ; mean = total / N, standard deviation of the mean
sqrt((total_sq / N - mean^2) / (N - 1)).
Iron profile: same formula slice by slice (score of one history in the slice, squared per history).
Results per source neutron (int chi dE = 1 n/s: also per second).
"""
import math
import time
import numpy as np

from model.nuclear_data import load_data
from model.geometry import disks, circles, RECTANGLES, X_LINES, Y_LINES, R_D_DEFAULT, TH_FE, R_INT
from algorithms.source import build_F_table, init_rng
from algorithms.variance_reduction import door_planes
from simulation.history import history_loop, N_BINS, E_MIN_SPECTRUM, BINS_PER_DECADE


def mean_and_error(total, total_sq, N):
    """Mean per history and standard deviation of the mean."""
    mean = total / N
    variance = max(total_sq / N - mean * mean, 0.0)     # variance of one history
    return mean, math.sqrt(variance / (N - 1))


def progress_bar(done, N, elapsed):
    """Progress bar on one line (rewritten with \\r), with estimated remaining time."""
    fraction = done / N
    remaining = elapsed * (1 - fraction) / fraction if fraction > 0 else 0.0
    text = f"{remaining:.0f} s" if remaining < 120 else (f"{remaining / 60:.0f} min" if remaining < 7200 else f"{remaining / 3600:.1f} h")
    print(f"\r  [{'#' * int(30 * fraction):<30s}] {100 * fraction:5.1f} %  - ~{text} left   ", end="", flush=True)
    if done == N:
        print("\r" + " " * 60 + "\r", end="", flush=True)      # erase the bar once finished


def run(N, R_ext=None, r_D=R_D_DEFAULT, N_slices=20, N_evt_max=10_000_000, seed=1,
        data=None, source_tables=None, name=None, bar=False,
        implicit_capture=False, detector_expectation=False, W_0=0.05, target_track_length=False,
        door_splitting=False, n_door_slices=8, spectrum=False):
    """
    One configuration (R_ext = None: no sphere): N histories, detector radius r_D, N_slices slices
    in the iron, at most N_evt_max events per history, seed seed. Variance reduction: implicit_capture
    (+ Russian roulette of threshold W_0), detector_expectation, target_track_length, door_splitting (n_door_slices
    slices of importance 1, 2, 4, ... in the door). spectrum: target removed, spectrum in the disk of radius R_INT
    at T. Returns a dict of results.
    """
    if data is None:
        data, _ = load_data()
    if source_tables is None:
        source_tables = build_F_table()
    table_E, table_F = source_tables
    init_rng(seed)
    dx_fe = TH_FE / N_slices                                # width of an iron slice (cm)
    config_disks, config_circles = disks(R_ext, r_D, spectrum), circles(R_ext, r_D, spectrum)
    x_lines = np.sort(np.concatenate((X_LINES, door_planes(n_door_slices)))) if door_splitting else X_LINES
    # simulation in batches (100 at most) to display a progress bar; the generator
    # continues from one batch to the next: same results as in a single call
    sums = np.zeros(6)                                      # target, target², D, D², iron, iron²
    sum_slices, sum_sq_slices = np.zeros(N_slices), np.zeros(N_slices)
    contributions_slices, fates = np.zeros(N_slices), np.zeros(4, dtype=np.int64)
    nb_events = nb_collisions = nb_target_contributions = nb_copies = 0
    sum_spectrum, sum_sq_spectrum = np.zeros(N_BINS), np.zeros(N_BINS)
    nb_batches = min(100, N)
    t_start = time.perf_counter()
    done = 0
    for k in range(nb_batches):
        batch_size = N * (k + 1) // nb_batches - done
        batch = history_loop(batch_size, table_E, table_F, data, config_disks, config_circles,
                             RECTANGLES, x_lines, Y_LINES, dx_fe, N_slices, N_evt_max,
                             implicit_capture, detector_expectation, W_0, target_track_length,
                             door_splitting, n_door_slices, spectrum)
        sums += np.array(batch[0:6])
        sum_slices += batch[6]; sum_sq_slices += batch[7]
        contributions_slices += batch[8]; fates += batch[9]
        nb_events += batch[10]; nb_collisions += batch[11]; nb_target_contributions += batch[12]
        nb_copies += batch[13]
        sum_spectrum += batch[14]; sum_sq_spectrum += batch[15]
        done += batch_size
        if bar:
            progress_bar(done, N, time.perf_counter() - t_start)
    elapsed = time.perf_counter() - t_start
    target_captures, sigma_target = mean_and_error(sums[0], sums[1], N)
    D_count, sigma_D = mean_and_error(sums[2], sums[3], N)
    iron_absorptions, sigma_iron = mean_and_error(sums[4], sums[5], N)     # iron, all slices
    mean_slices = sum_slices / N                            # absorptions per source neutron, per slice
    variance_slices = np.maximum(sum_sq_slices / N - mean_slices ** 2, 0.0)
    sigma_slices = np.sqrt(variance_slices / (N - 1))
    # spectrum: flux per bin phi_g = sum(W l) / (N A) (cm^-1 per source neutron, 2D), then E phi(E) = phi_g / Delta(ln E)
    disk_area = math.pi * R_INT ** 2
    bin_flux = sum_spectrum / N / disk_area
    variance_spectrum = np.maximum(sum_sq_spectrum / N - (sum_spectrum / N) ** 2, 0.0)
    sigma_bin_flux = np.sqrt(variance_spectrum / (N - 1)) / disk_area
    ln_width = math.log(10.0) / BINS_PER_DECADE
    E_edges = E_MIN_SPECTRUM * 10.0 ** (np.arange(N_BINS + 1) / BINS_PER_DECADE)
    if name is None:
        name = "no sphere" if R_ext is None else f"R_ext = {R_ext:g} cm"
    return dict(N=N, R_ext=R_ext, r_D=r_D, name=name, time=elapsed, N_slices=N_slices, dx_fe=dx_fe,
                implicit_capture=implicit_capture, detector_expectation=detector_expectation, W_0=W_0,
                target_track_length=target_track_length, door_splitting=door_splitting,
                n_door_slices=n_door_slices, copies=nb_copies, spectrum=spectrum, E_edges=E_edges,
                E_phi=bin_flux / ln_width, sigma_E_phi=sigma_bin_flux / ln_width,
                target_captures=target_captures, sigma_target=sigma_target,
                D_count=D_count, sigma_D=sigma_D,
                iron_absorptions=iron_absorptions, sigma_iron=sigma_iron, iron_counts=contributions_slices,
                profile=mean_slices / dx_fe, sigma_profile=sigma_slices / dx_fe,    # per cm of depth
                nb_captures=nb_target_contributions, absorbed=int(fates[0]), lost=int(fates[1]),
                cut=int(fates[2]), killed=int(fates[3]),
                events_per_history=nb_events / N, collisions_per_history=nb_collisions / N)
