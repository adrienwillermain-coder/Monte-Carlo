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
python main.py 1e6 cible        # N histories per configuration, then the task
```

Tasks: `cible` (1a, target), `detecteur` (1b, detector), `fer` (1c, iron), `global` (1a, 1b and 1c, 5 configurations),
`spectre` (spectrum).
Results are printed in the terminal and figures are shown in windows: nothing is written to disk.
Variance reduction (implicit capture + Russian roulette, expected value at the detector, track length in the
target, splitting in the door) is switched on or off at the top of `main.py` (all `False`: analog simulation).

Indicative run time: about 1 min for $10^6$ histories per configuration.

Tools (from `code/`):
```
python outils/balayage_W0.py         # efficiency as a function of the Russian roulette threshold W_0
python outils/balayage_tranches.py   # efficiency of 1b as a function of the number of slices in the door
python outils/trajectoires.py        # paths of a few neutrons in the geometry
```

`trajectoires.py` sorts the analog histories of two configurations (no sphere, 14.5 cm sphere): capture in the
target, entry into detector D, absorption in the iron. It then replays a few histories of each category and writes
their paths to `outils/trajectoires.html` (about 1 min; the only file written, inside the project folder).
Open this file in a web browser, for example on Windows:
```
start outils\trajectoires.html
```

## Organisation

```
code/
  main.py         parameters and run of the configurations of the chosen task
  algorithmes/    algorithms 1 to 6 (source, transport, collision, thermal, elastic, inelastic)
                  and variance reduction
  modele/         nuclear data and media, cross sections, geometry
  simulation/     one history and N histories, means and uncertainties, display
  outils/         scans of the variance-reduction settings, neutron path visualisation (HTML page)
data/             ENDF/B-VIII.0 cross sections (JANIS, OECD/NEA), see data/README.txt
```
