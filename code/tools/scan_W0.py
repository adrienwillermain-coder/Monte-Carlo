"""
Scan of the Russian roulette threshold W_0: efficiency E = 1/(r^2 T) of 1a, 1b and 1c for each W_0, with the
full variance reduction (implicit capture + roulette, expected value in D, track length in the target,
splitting in the door). Same seed for each W_0, same machine.

Terminal (from code/): python tools/scan_W0.py
Results printed in the terminal, then a figure in a window (nothing is written to disk).
"""
# ============================ Parameters ==============================================
N_HISTORIES = 2_000_000                 # histories per point (~1 min per point)
W0_VALUES = [0.01, 0.02, 0.03, 0.05, 0.1, 0.2, 0.5]   # thresholds tested
CONFIGS = [("No sphere", None), ("Sphere 12 cm", 12.0)]   # 1b (no sphere) ; 1a and 1c (12 cm sphere)
N_DOOR_SLICES = 8                       # slices of the door for the splitting
SEED = 1
# ======================================================================================

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import matplotlib.pyplot as plt

from model.nuclear_data import load_data
from algorithms.source import build_F_table
from simulation.run import run

QUANTITIES = [("1a (target)", "target_captures", "sigma_target"), ("1b (detector D)", "D_count", "sigma_D"),
              ("1c (iron)", "iron_absorptions", "sigma_iron")]
settings = dict(implicit_capture=True, detector_expectation=True, target_track_length=True,
                door_splitting=True, n_door_slices=N_DOOR_SLICES)
data, _ = load_data()
source_tables = build_F_table()
run(10, None, data=data, source_tables=source_tables, **settings)      # numba compilation (not counted)

print(f"Scan of W_0: N = {N_HISTORIES:.0e} histories per point, seed {SEED}, splitting {N_DOOR_SLICES} slices")
print("configuration    W_0    time (s) | 1a: value, rel. error, E (s^-1) | 1b: same | 1c: same", flush=True)
efficiencies = {(name, quantity): [] for name, _ in CONFIGS for quantity, _, _ in QUANTITIES}
for name, R_ext in CONFIGS:
    for W_0 in W0_VALUES:
        results = run(N_HISTORIES, R_ext, seed=SEED, data=data, source_tables=source_tables,
                      name=name, bar=True, W_0=W_0, **settings)
        elapsed = results["time"]
        line = f"{name:15s} {W_0:5.2f} {elapsed:9.1f}"
        for quantity, mean_key, sigma_key in QUANTITIES:
            mean, sigma = results[mean_key], results[sigma_key]
            if mean > 0 and sigma > 0:
                relative_error = sigma / mean
                efficiency = 1 / (relative_error ** 2 * elapsed)
                line += f" | {mean:.3e} {100 * relative_error:5.1f} % {efficiency:8.3g}"
            else:
                efficiency = float("nan")
                line += " | no score"
            efficiencies[(name, quantity)].append(efficiency)
        print(line, flush=True)

fig, axes = plt.subplots(1, len(QUANTITIES), figsize=(11, 3.5))
fig.canvas.manager.set_window_title("Scan of W_0")
for ax, (quantity, _, _) in zip(axes, QUANTITIES):
    for name, _ in CONFIGS:
        ax.plot(W0_VALUES, efficiencies[(name, quantity)], "o-", label=name)
    ax.set_xscale("log")
    ax.set_xlabel("$W_0$")
    ax.set_title(quantity)
    ax.grid(True, lw=0.3, alpha=0.5)
axes[0].set_ylabel("Efficiency $E = 1/(r^2 T)$ (s$^{-1}$)")
axes[0].legend(fontsize=8)
fig.tight_layout()
plt.show()
