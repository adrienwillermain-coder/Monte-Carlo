"""
Visualisation: paths of the neutrons, history by history -> trajectories.html

Terminal (from code/): python tools/trajectories.py   then open tools/trajectories.html in a web browser.

Principle: each history h has its own seed (SEED0 + h). A first fast pass (follow_neutron, like
the main, in analog mode) sorts the histories (capture in the target? entry into D? absorption in the iron?) ;
the chosen histories are then replayed with the same seed, recording each event
(trace = same loop as follow_neutron, plus the recording). The false boundaries (M' = M) are removed.
"""
if __name__ == "__main__":      # file run directly (Run button): make the code/ folder importable
    import os as _os, sys as _sys
    _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

import os, json, math, time
import numpy as np
from numba import njit

from model.nuclear_data import load_data, MEDIUM_NAMES, DET, KILLED
from algorithms.source import build_F_table, sample_source, init_rng
from algorithms.transport import transport
from algorithms.collision import collision, ABS, ELAS
from algorithms.thermal import thermal, E_C
from algorithms.elastic import elastic
from algorithms.inelastic import inelastic
from model.geometry import dist_to_boundary, medium, disks, circles, RECTANGLES, X_LINES, Y_LINES, R_EXT_SET4, EPS
from simulation.history import follow_neutron

# types of recorded events
SOURCE, ELAS_, THERM_, INEL_, ABS_, BOUNDARY, ENTRY_D, LOST = 0, 1, 2, 3, 4, 5, 6, 7
NMAX = 200_000            # maximum number of recorded points per history
SEED0 = 1000

CONFIGS = [("No sphere", None, 500_000), ("Sphere R4", R_EXT_SET4[-1], 1_000_000)]   # (name, R_ext, sorted histories)
N_RANDOM, N_PER_CAT = 200, 40


@njit(cache=True)
def trace(x, y, E, phi, data, config_disks, config_circles, rectangles, x_lines, y_lines, points):
    """Same loop as follow_neutron (simulation/history.py) ; points[k] = (x, y, E after the event, type, medium, nuclide)."""
    k = 0
    M = medium(x, y, config_disks, rectangles)
    points[k, 0], points[k, 1], points[k, 2], points[k, 3], points[k, 4], points[k, 5] = x, y, E, SOURCE, M, -1
    k += 1
    while k < points.shape[0]:
        s = transport(M, E, data)
        d = dist_to_boundary(x, y, phi, x_lines, y_lines, config_circles)
        if s < d:
            x += s * math.cos(phi)
            y += s * math.sin(phi)
            n, r = collision(M, E, data)
            if r == ABS:
                t = ABS_
            elif r == ELAS:
                if E < E_C:
                    E, phi = thermal()
                    t = THERM_
                else:
                    E, phi = elastic(n, E, phi, data)
                    t = ELAS_
            else:
                E, phi = inelastic(n, E, phi, data)
                t = INEL_
            points[k, 0], points[k, 1], points[k, 2], points[k, 3], points[k, 4], points[k, 5] = x, y, E, t, M, n
            k += 1
            if r == ABS:
                return k
        else:
            x += d * math.cos(phi)
            y += d * math.sin(phi)
            M = medium(x + EPS * math.cos(phi), y + EPS * math.sin(phi), config_disks, rectangles)
            t = LOST if M == KILLED else (ENTRY_D if M == DET else BOUNDARY)
            points[k, 0], points[k, 1], points[k, 2], points[k, 3], points[k, 4], points[k, 5] = x, y, E, t, M, -1
            k += 1
            if M == KILLED:
                return k
    return k


@njit(cache=True)
def sort_histories(N, seed0, table_E, table_F, data, config_disks, config_circles, rectangles, x_lines, y_lines):
    """flags[h] = (capture in the target, entry into D, absorption in the iron) for the history of seed seed0 + h."""
    flags = np.zeros((N, 3), dtype=np.int8)
    N_sl = 20
    slice_scores = np.zeros(N_sl)
    stack = np.zeros((10, 7))
    history_fates = np.zeros(4, dtype=np.int64)
    history_spectrum = np.zeros(1)
    for h in range(N):
        init_rng(seed0 + h)
        (x, y), E, phi = sample_source(table_E, table_F)
        slice_scores[:] = 0.0
        history_fates[:] = 0
        # analog mode: no implicit capture, no expected value in D, no track length, no splitting
        target_score, D_score, nb_events, nb_collisions, nc, ncop = follow_neutron(
            x, y, E, phi, data, config_disks, config_circles, rectangles, x_lines, y_lines,
            0.5, N_sl, 10_000_000, slice_scores, False, False, 0.2, False,
            False, 4, stack, history_fates, False, history_spectrum)
        flags[h, 0] = target_score > 0
        flags[h, 1] = D_score > 0
        flags[h, 2] = slice_scores.sum() > 0             # absorption in the iron
    return flags


@njit(cache=True)
def replay(h, seed0, table_E, table_F, data, config_disks, config_circles, rectangles, x_lines, y_lines, points):
    init_rng(seed0 + h)
    (x, y), E, phi = sample_source(table_E, table_F)
    return trace(x, y, E, phi, data, config_disks, config_circles, rectangles, x_lines, y_lines, points)


def history_json(h, points, k):
    """Compact list of the events ; removes the false boundaries (unchanged medium)."""
    L, M_prev = [], None
    for i in range(k):
        x, y, E, t, M, n = points[i]
        t, M, n = int(t), int(M), int(n)
        if t == BOUNDARY and M == M_prev:
            continue
        L.append([round(x, 5), round(y, 5), float(f"{E:.5g}"), t, M, n])
        M_prev = M
    return {"h": int(h), "p": L}


def main():
    data, names = load_data()
    table_E, table_F = build_F_table()
    points = np.zeros((NMAX, 6))
    page_data = {"media": MEDIUM_NAMES, "nuclides": names, "rects": RECTANGLES.tolist(), "configs": []}
    for name, R_ext, N in CONFIGS:
        config_disks, config_circles = disks(R_ext), circles(R_ext)
        t0 = time.perf_counter()
        flags = sort_histories(N, SEED0, table_E, table_F, data, config_disks, config_circles, RECTANGLES, X_LINES, Y_LINES)
        print(f"{name}: {N} histories sorted in {time.perf_counter() - t0:.0f} s ; "
              f"target {flags[:, 0].sum()}, D {flags[:, 1].sum()}, iron {flags[:, 2].sum()}")
        cats = {"Random": list(range(N_RANDOM)),
                "Capture in the target": list(np.nonzero(flags[:, 0])[0][:N_PER_CAT]),
                "Entry into detector D": list(np.nonzero(flags[:, 1])[0][:N_PER_CAT]),
                "Absorption in the iron": list(np.nonzero(flags[:, 2])[0][:N_PER_CAT])}
        cfg = {"name": name, "disks": config_disks.tolist(), "N_sorted": N,
               "counts": {"Capture in the target": int(flags[:, 0].sum()),
                          "Entry into detector D": int(flags[:, 1].sum()),
                          "Absorption in the iron": int(flags[:, 2].sum())},
               "cats": {}}
        for c, hs in cats.items():
            cfg["cats"][c] = [history_json(h, points, replay(h, SEED0, table_E, table_F, data, config_disks, config_circles, RECTANGLES,
                                                             X_LINES, Y_LINES, points)) for h in hs]
        page_data["configs"].append(cfg)
    folder = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(folder, "trajectories_template.html"), encoding="utf-8") as f:
        html = f.read().replace("/*DATA*/null", json.dumps(page_data, separators=(",", ":")))
    output = os.path.join(folder, "trajectories.html")
    with open(output, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"-> {output} ({os.path.getsize(output) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
