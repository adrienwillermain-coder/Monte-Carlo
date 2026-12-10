"""
Output: display of the results in the terminal and figures (windows, nothing is written to disk).
"""
import numpy as np
import matplotlib.pyplot as plt

from model.geometry import X_FE, TH_FE


def duration(seconds):
    """Readable duration (s, min or h)."""
    return f"{seconds:.0f} s" if seconds < 120 else (f"{seconds / 60:.0f} min" if seconds < 7200 else f"{seconds / 3600:.1f} h")


def uncertainty_texts(mean, sigma, N, elapsed):
    """
    Relative error r = sigma / mean ; N needed for 15 % (r ~ 1/sqrt(N)) ; efficiency E = 1/(r^2 T).
    output : (text of the uncertainty, text of the next line)
    """
    if mean <= 0:
        return "no score, uncertainty not computable", ""
    relative_error = sigma / mean
    N_15_percent = N * (relative_error / 0.15) ** 2
    efficiency = 1 / (relative_error ** 2 * elapsed)
    return (f"uncertainty {100 * relative_error:.1f} %",
            f"\n{'':28s}-> 15 % with N = {N_15_percent:.1e} (~{duration(N_15_percent * elapsed / N)}) ; "
            f"efficiency E = 1/(r² T) = {efficiency:.3g} s⁻¹")


def display(results, task="global"):
    """Displays the results of a configuration (uncertainty = 1 standard deviation of the mean) for the chosen task."""
    N, elapsed = results["N"], results["time"]
    print(f"=== {results['name']} ===")
    print(f"  Time : {elapsed:.1f} s ({elapsed / N * 1e6:.0f} µs per history) ; "
          f"per history: {results['collisions_per_history']:.1f} collisions and "
          f"{results['events_per_history'] - results['collisions_per_history']:.1f} boundary crossings")
    print(f"  Fate of the neutrons : {results['absorbed']} absorbed, {results['lost']} lost (red lines)"
          + (f", {results['killed']} killed by the Russian roulette" if results["killed"] else "")
          + (f", {results['cut']} cut by the safety limit" if results["cut"] else ""))
    if results.get("copies"):
        print(f"  Splitting : {results['copies']} copies created ({results['copies'] / N:.2f} per history) ; "
              "fates above include the copies")
    if task in ("target", "global"):
        uncertainty, next_line = uncertainty_texts(results["target_captures"], results["sigma_target"], N, elapsed)
        print(f"  Captures in the target  : {results['target_captures']:.2e} per source neutron, {uncertainty} "
              f"({results['nb_captures']} contributions){next_line}")
    if task in ("detector", "global"):
        uncertainty, next_line = uncertainty_texts(results["D_count"], results["sigma_D"], N, elapsed)
        print(f"  Count in detector D     : {results['D_count']:.2e} counts per source neutron, {uncertainty}{next_line}")
    if task in ("iron", "global"):
        counts = results["iron_counts"]                                         # contributions per slice
        slice_errors = [100 * e / p for e, p in zip(results["sigma_profile"], results["profile"]) if p > 0]
        slices_text = (f"per slice of {results['dx_fe']:g} cm: {min(slice_errors):.0f} to {max(slice_errors):.0f} %"
                       + (f", {int((counts == 0).sum())} empty slices" if (counts == 0).any() else "")
                       ) if slice_errors else "no absorption"
        uncertainty, next_line = uncertainty_texts(results["iron_absorptions"], results["sigma_iron"], N, elapsed)
        print(f"  Absorptions in the iron : {results['iron_absorptions']:.2e} per source neutron, {uncertainty} "
              f"({slices_text}){next_line}")
    print()


def plot_iron_profile(results):
    """
    Figure of the iron profile of a configuration: histogram (one bar per slice = what the code counts)
    and error bars at 1 sigma, linear axes. z = x - X_FE = depth (0 = front face, cavity side ;
    TH_FE = back face, D side). One figure per configuration, shown in a window by plt.show() (main).
    """
    N_slices, dx_fe = results["N_slices"], results["dx_fe"]
    z = (np.arange(N_slices) + 0.5) * dx_fe
    fig, ax = plt.subplots(figsize=(6, 4))
    fig.canvas.manager.set_window_title(f"Iron profile - {results['name']}")
    edge = 0.6 if N_slices <= 50 else 0.0                   # many slices: no edge (otherwise all black)
    ax.bar(z, results["profile"], width=dx_fe, color="0.85", edgecolor="k", lw=edge)
    ax.errorbar(z, results["profile"], yerr=results["sigma_profile"], fmt="none", ecolor="k",
                capsize=2 if N_slices <= 50 else 0, lw=0.8)
    ax.set_xlim(0, TH_FE)
    ax.set_ylim(bottom=0)
    ax.set_title(results["name"])
    ax.set_xlabel(r"Depth in the iron $z = x - %g$ (cm)" % X_FE)
    ax.set_ylabel(r"Absorptions per source neutron and per cm (cm$^{-1}$)")
    ax.grid(True, axis="y", lw=0.3, alpha=0.5)
    ax.set_axisbelow(True)
    fig.tight_layout()
    return fig


def plot_spectra(config_results):
    """
    Spectra phi(u) = E phi(E) (flux per unit lethargy, cm^-1 per source neutron, 2D) of all the
    configurations on one figure (logarithmic axes, error bars at 1 sigma).
    """
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    fig.canvas.manager.set_window_title("Spectrum at the target position")
    styles = ["k", "tab:blue", "tab:orange", "tab:green", "0.55"]
    for k, results in enumerate(config_results):
        edges_eV = results["E_edges"] * 1e6
        centres = np.sqrt(edges_eV[:-1] * edges_eV[1:])
        values = results["E_phi"]
        ax.stairs(values, edges_eV, color=styles[k % len(styles)], lw=1.0, label=results["name"])
        ax.errorbar(centres, values, yerr=results["sigma_E_phi"], fmt="none", ecolor=styles[k % len(styles)], lw=0.6)
    ax.set_xscale("log")
    ax.set_yscale("log")
    positives = np.concatenate([r["E_phi"][r["E_phi"] > 0] for r in config_results])
    if positives.size:
        ax.set_ylim(positives.min() * 0.5, positives.max() * 2)
    ax.set_xlabel("Energy $E$ (eV)")
    ax.set_ylabel(r"$\phi(u) = E\,\phi(E)$ (cm$^{-1}$ per source neutron)")
    ax.grid(True, which="major", lw=0.3, color="0.85")
    ax.legend(fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig
