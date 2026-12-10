# Monte Carlo simulation of neutron transport in a cavity (MATH-H410)

This is my project for the course MATH-H410 *Monte Carlo Methods* (ULB, 2026-2027) — Adrien Willermain.

The methods (flowcharts, pseudo-code, formulas) are described in the report.

## Installation

Python 3 with `numpy`, `numba` and `matplotlib`:

```
pip install numpy numba matplotlib
```

## Usage

From the `code/` folder:

```
python main.py                  # parameters at the top of main.py (N = 1e7 histories, task "global")
python main.py 1e6 target       # N histories per configuration, then the task
```

Tasks: `target` (1a), `detector` (1b), `iron` (1c), `global` (1a, 1b and 1c, 5 configurations), `spectrum`.
Results are printed in the terminal and figures are shown in windows: nothing is written to disk.
Variance reduction (implicit capture + Russian roulette, expected value at the detector, track length in the
target, splitting in the door) is switched on or off at the top of `main.py` (all `False`: analog simulation).
Iron profile of the report (1c): analog simulation, `N_SLICES = 200` (0.05 cm slices; default 20) and `python main.py 5e8 iron` (long run, about 2.5 h).

Indicative run time: about 1 min for $10^6$ histories per configuration.

Tools (from `code/`):
```
python tools/scan_W0.py              # efficiency as a function of the Russian roulette threshold W_0
python tools/scan_slices.py          # efficiency of 1b as a function of the number of slices in the door
python tools/trajectories.py         # paths of a few neutrons in the geometry
```

`trajectories.py` sorts the analog histories of two configurations (no sphere, 14.5 cm sphere): capture in the
target, entry into detector D, absorption in the iron. It then replays a few histories of each category and writes
their paths to `tools/trajectories.html` (about 1 min; the only file written, inside the project folder).
Open this file in a web browser, for example on Windows:
```
start tools\trajectories.html
```

## Organisation

```
code/
  main.py         parameters and run of the configurations of the chosen task
  algorithms/     algorithms 1 to 6 (source, transport, collision, thermal, elastic, inelastic)
                  and variance reduction
  model/          nuclear data and media, cross sections, geometry
  simulation/     one history and N histories, means and uncertainties, display
  tools/          scans of the variance-reduction settings, neutron path visualisation (HTML page)
data/             ENDF/B-VIII.0 cross sections (JANIS, OECD/NEA), see data/README.txt
```
