"""
Main: conductor of the simulation (flowchart Main_orchestre in the appendix of the report).

No function is defined here, and all adjustable parameters are below: the main runs the
configurations of the chosen task and displays the results (terminal and windows; nothing is written to disk).
Organisation of the code/ folder:
  algorithms/ : Algos 1 to 6 (source, transport, collision, thermal, elastic, inelastic), variance reduction
  model/      : description of the problem (nuclear data and media, cross sections, geometry)
  simulation/ : history.py (follow_neutron: one history ; history_loop: N histories),
                run.py (run: one configuration, means and uncertainties), output.py (terminal, figures)
  tools/      : scans of W_0 and of the number of door slices (VR settings), neutron path visualisation
The cross sections are read from ../data/.

Terminal (from code/): python main.py 1e6 target     (N histories per configuration, task ; otherwise values below)
"""
# ============================ Parameters ==============================================
N_HISTORIES = 1e7                       # number of histories per configuration
TASK = "global"                         # "spectrum" (spectrum at the target position, target removed: no sphere and 12 cm),
                                        # "target" (1a, 5 configurations), "detector" (1b, no sphere and largest sphere),
                                        # "iron" (1c, no sphere), "global" (5 configurations, everything)
SEED = 1                                # seed of the generator (same results at every run)
R_D = 1.27                              # radius of detector D (cm). Typical values (He-3 tubes): 0.65, 1.27 (1 inch),
                                        # 2.54 (2 inches) ; R_D < 5 cm is required (iron face at x = 55)
N_SLICES = 20                           # iron slices in depth (10 cm): more slices = finer profile,
                                        # but fewer counts per slice (relative uncertainty ~ 1/sqrt(counts))
N_EVT_MAX = 10_000_000                  # safety: maximum number of events per history
# --- Variance reduction (flowchart_VR): all False = analog (global flowchart) ---
IMPLICIT_CAPTURE = True                 # implicit capture + Russian roulette
W_0 = 0.05                              # threshold (and survival probability) of the Russian roulette (chosen by a scan, tools/scan_W0.py)
DETECTOR_EXPECTATION = True             # D: + W eps(E) instead of + W with probability eps(E)
TARGET_TRACK_LENGTH = True              # target: + W Sigma_a l at each flight in W-186 (instead of the collisions)
DOOR_SPLITTING = True                   # splitting / importance roulette in the door (towards D)
N_DOOR_SLICES = 8                       # slices of the door, importances 1, 2, 4, ... 2^(n-1)
# ======================================================================================

import sys
import time
import matplotlib.pyplot as plt

from model.nuclear_data import load_data
from model.geometry import R_EXT_SET4
from algorithms.source import build_F_table
from simulation.run import run
from simulation.output import display, plot_iron_profile, duration, plot_spectra

CONFIGS = [("No sphere", None)] + [(f"Sphere R_ext = {R:g} cm", R) for R in R_EXT_SET4]
TASK_CONFIGS = {"target": CONFIGS, "global": CONFIGS,
                "detector": [CONFIGS[0], CONFIGS[-1]],      # assignment 1b: no sphere or with the largest one
                "iron": [CONFIGS[0]],                       # 1c: the sphere around T does not touch the door
                "spectrum": [CONFIGS[0], CONFIGS[3]]}       # no sphere and 12 cm sphere, target removed

N = int(float(sys.argv[1])) if len(sys.argv) > 1 else int(N_HISTORIES)
task = sys.argv[2] if len(sys.argv) > 2 else TASK
assert task in TASK_CONFIGS, f"unknown task: {task} (target, detector, iron, global, spectrum)"
settings = dict(r_D=R_D, N_slices=N_SLICES, N_evt_max=N_EVT_MAX, implicit_capture=IMPLICIT_CAPTURE,
                W_0=W_0, detector_expectation=DETECTOR_EXPECTATION, target_track_length=TARGET_TRACK_LENGTH,
                door_splitting=DOOR_SPLITTING, n_door_slices=N_DOOR_SLICES)
techniques = ([f"implicit capture + Russian roulette (W_0 = {W_0:g})"] if IMPLICIT_CAPTURE else []) + \
             (["expected value at the detector"] if DETECTOR_EXPECTATION else []) + \
             (["track length in the target"] if TARGET_TRACK_LENGTH else []) + \
             ([f"splitting in the door ({N_DOOR_SLICES} slices)"] if DOOR_SPLITTING else [])
mode = "with variance reduction: " + ", ".join(techniques) if techniques else "analog"

t_start = time.perf_counter()
data, _ = load_data()
source_tables = build_F_table()
run(10, None, data=data, source_tables=source_tables, **settings)   # numba compilation (time not counted)
print(f"\nSimulation {mode}, task \"{task}\": N = {N:.0e} histories per configuration, r_D = {R_D} cm, "
      f"seed {SEED}\n")

config_results = []
for name, R_ext in TASK_CONFIGS[task]:
    print(f"=== {name}: simulation running ===", end="\r", flush=True)
    results = run(N, R_ext, seed=SEED, data=data, source_tables=source_tables, name=name, bar=True,
                  spectrum=(task == "spectrum"), **settings)
    display(results, task)
    config_results.append(results)

# --- Iron profile (1c): one window per configuration -------------------------------------------------
if task in ("iron", "global"):
    for results in config_results:
        plot_iron_profile(results)

# --- Spectrum at the target position: target removed, void disk of radius 1.25 cm at T -----------------
if task == "spectrum":
    plot_spectra(config_results)

total_time = time.perf_counter() - t_start
print(f"Total time: {duration(total_time)}, including data loading and numba compilation")
plt.show()                                      # figures in windows
