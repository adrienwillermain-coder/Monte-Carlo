"""
Scan of the number of door slices for the splitting: efficiency E = 1/(r^2 T) of the count in D (1b),
no sphere, with the full variance reduction (implicit capture + roulette, expected value in D, track
length in the target, splitting in the door). n = 0: no splitting (reference). Same seed, same machine.

Terminal (from code/): python tools/scan_slices.py
Results printed in the terminal, then a figure in a window (nothing is written to disk).
"""
# ============================ Parameters ==============================================
N_HISTORIES = 2_000_000                 # histories per point (~1 min per point)
N_VALUES = [0, 4, 6, 8, 10, 12]         # numbers of slices tested (0 = no splitting)
W_0 = 0.05                              # threshold of the Russian roulette (value chosen with the W_0 scan)
SEED = 1
# ======================================================================================

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import matplotlib.pyplot as plt

from model.nuclear_data import load_data
from algorithms.source import build_F_table
from simulation.run import run

settings = dict(implicit_capture=True, detector_expectation=True, target_track_length=True, W_0=W_0)
data, _ = load_data()
source_tables = build_F_table()
run(10, None, data=data, source_tables=source_tables, door_splitting=True, **settings)   # compilation

print(f"Scan of the number of slices (no sphere): N = {N_HISTORIES:.0e} histories per point, W_0 = {W_0:g}, seed {SEED}")
print("  n slices   time (s)  copies/history | 1b: value, rel. error, E (s^-1)", flush=True)
efficiencies = []
for n_slices in N_VALUES:
    results = run(N_HISTORIES, None, seed=SEED, data=data, source_tables=source_tables, bar=True,
                  door_splitting=n_slices > 0, n_door_slices=max(n_slices, 1), **settings)
    elapsed = results["time"]
    mean, sigma = results["D_count"], results["sigma_D"]
    relative_error = sigma / mean if mean > 0 else float("nan")
    efficiencies.append(1 / (relative_error ** 2 * elapsed))
    print(f"{n_slices:10d} {elapsed:10.1f} {results['copies'] / N_HISTORIES:15.2f} | {mean:.3e} "
          f"{100 * relative_error:5.1f} % {efficiencies[-1]:8.3g}", flush=True)

fig, ax = plt.subplots(figsize=(5.5, 3.5))
fig.canvas.manager.set_window_title("Scan of the number of slices")
ax.plot(N_VALUES, efficiencies, "o-", color="k")
ax.set_xlabel("Number of door slices $n$ (0: no splitting)")
ax.set_ylabel("Efficiency of 1b $E = 1/(r^2 T)$ (s$^{-1}$)")
ax.grid(True, lw=0.3, alpha=0.5)
fig.tight_layout()
plt.show()
