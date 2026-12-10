"""
Sorties : affichage des résultats dans le terminal et figures (fenêtres, rien n'est écrit sur le disque).
"""
import numpy as np
import matplotlib.pyplot as plt

from modele.geometrie import X_FE, EP_FE


def duree(temps):
    """Durée lisible (s, min ou h)."""
    return f"{temps:.0f} s" if temps < 120 else (f"{temps / 60:.0f} min" if temps < 7200 else f"{temps / 3600:.1f} h")


def textes_incertitude(moyenne, sigma, N, temps):
    """
    Erreur relative r = sigma / moyenne ; N nécessaire pour 15 % (r ~ 1/sqrt(N)) ; efficacité E = 1/(r^2 T).
    output : (texte de l'incertitude, texte de la ligne suivante)
    """
    if moyenne <= 0:
        return "aucun score, incertitude non calculable", ""
    erreur_relative = sigma / moyenne
    N_15_pourcent = N * (erreur_relative / 0.15) ** 2
    efficacite = 1 / (erreur_relative ** 2 * temps)
    return (f"incertitude {100 * erreur_relative:.1f} %",
            f"\n{'':28s}-> 15 % avec N = {N_15_pourcent:.1e} (~{duree(N_15_pourcent * temps / N)}) ; "
            f"efficacité E = 1/(r² T) = {efficacite:.3g} s⁻¹")


def afficher(resultats, tache="global"):
    """Affiche les résultats d'une configuration (incertitude = 1 écart-type de la moyenne) pour la tâche choisie."""
    N, temps = resultats["N"], resultats["temps"]
    print(f"=== {resultats['nom']} ===")
    print(f"  Temps : {temps:.1f} s ({temps / N * 1e6:.0f} µs par histoire) ; "
          f"par histoire : {resultats['collisions_par_histoire']:.1f} collisions et "
          f"{resultats['evenements_par_histoire'] - resultats['collisions_par_histoire']:.1f} passages de frontière")
    print(f"  Finalité des neutrons : {resultats['absorbes']} absorbés, {resultats['perdus']} perdus (lignes rouges)"
          + (f", {resultats['tues']} tués par la roulette russe" if resultats["tues"] else "")
          + (f", {resultats['coupes']} coupés par la sécurité" if resultats["coupes"] else ""))
    if resultats.get("copies"):
        print(f"  Splitting : {resultats['copies']} copies créées ({resultats['copies'] / N:.2f} par histoire) ; "
              "finalités ci-dessus copies comprises")
    if tache in ("cible", "global"):
        incertitude, suite = textes_incertitude(resultats["captures_cible"], resultats["sigma_cible"], N, temps)
        print(f"  Captures dans la cible  : {resultats['captures_cible']:.2e} par neutron source, {incertitude} "
              f"({resultats['nb_captures']} contributions){suite}")
    if tache in ("detecteur", "global"):
        incertitude, suite = textes_incertitude(resultats["comptage_D"], resultats["sigma_D"], N, temps)
        print(f"  Comptage au détecteur D : {resultats['comptage_D']:.2e} coups par neutron source, {incertitude}{suite}")
    if tache in ("fer", "global"):
        comptes = resultats["comptes_fe"]                                       # contributions par tranche
        erreurs_tranches = [100 * e / p for e, p in zip(resultats["sigma_profil"], resultats["profil"]) if p > 0]
        texte_tranches = (f"par tranche de {resultats['dx_fe']:g} cm : {min(erreurs_tranches):.0f} à {max(erreurs_tranches):.0f} %"
                          + (f", {int((comptes == 0).sum())} tranches vides" if (comptes == 0).any() else "")
                          ) if erreurs_tranches else "aucune absorption"
        incertitude, suite = textes_incertitude(resultats["absorptions_fe"], resultats["sigma_fe"], N, temps)
        print(f"  Absorptions dans le fer : {resultats['absorptions_fe']:.2e} par neutron source, {incertitude} "
              f"({texte_tranches}){suite}")
    print()


def tracer_profil_fer(resultats):
    """
    Figure du profil du fer d'une configuration : histogramme (une barre par tranche = ce que compte le code)
    et barres d'erreur à 1 sigma, axes linéaires. z = x - X_FE = profondeur (0 = face avant, côté cavité ;
    EP_FE = face arrière, côté D). Une figure par configuration, affichée dans une fenêtre par plt.show() (main).
    """
    N_tranches, dx_fe = resultats["N_tranches"], resultats["dx_fe"]
    z = (np.arange(N_tranches) + 0.5) * dx_fe
    fig, ax = plt.subplots(figsize=(6, 4))
    fig.canvas.manager.set_window_title(f"Profil du fer - {resultats['nom']}")
    contour = 0.6 if N_tranches <= 50 else 0.0              # beaucoup de tranches : pas de contour (sinon tout noir)
    ax.bar(z, resultats["profil"], width=dx_fe, color="0.85", edgecolor="k", lw=contour)
    ax.errorbar(z, resultats["profil"], yerr=resultats["sigma_profil"], fmt="none", ecolor="k",
                capsize=2 if N_tranches <= 50 else 0, lw=0.8)
    ax.set_xlim(0, EP_FE)
    ax.set_ylim(bottom=0)
    ax.set_title(resultats["nom"])
    ax.set_xlabel(r"Profondeur dans le fer $z = x - %g$ (cm)" % X_FE)
    ax.set_ylabel(r"Absorptions par neutron source et par cm (cm$^{-1}$)")
    ax.grid(True, axis="y", lw=0.3, alpha=0.5)
    ax.set_axisbelow(True)
    fig.tight_layout()
    return fig


def tracer_spectres(resultats_configs):
    """
    Spectres phi(u) = E phi(E) (flux par unité de léthargie, cm^-1 par neutron source, 2D) de toutes les
    configurations sur une figure (axes logarithmiques, barres d'erreur à 1 sigma).
    """
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    fig.canvas.manager.set_window_title("Spectre à la position de la cible")
    styles = ["k", "tab:blue", "tab:orange", "tab:green", "0.55"]
    for k, resultats in enumerate(resultats_configs):
        bornes_eV = resultats["bornes_E"] * 1e6
        centres = np.sqrt(bornes_eV[:-1] * bornes_eV[1:])
        valeurs = resultats["E_phi"]
        ax.stairs(valeurs, bornes_eV, color=styles[k % len(styles)], lw=1.0, label=resultats["nom"])
        ax.errorbar(centres, valeurs, yerr=resultats["sigma_E_phi"], fmt="none", ecolor=styles[k % len(styles)], lw=0.6)
    ax.set_xscale("log")
    ax.set_yscale("log")
    positifs = np.concatenate([r["E_phi"][r["E_phi"] > 0] for r in resultats_configs])
    if positifs.size:
        ax.set_ylim(positifs.min() * 0.5, positifs.max() * 2)
    ax.set_xlabel("Énergie $E$ (eV)")
    ax.set_ylabel(r"$\phi(u) = E\,\phi(E)$ (cm$^{-1}$ par neutron source)")
    ax.grid(True, which="major", lw=0.3, color="0.85")
    ax.legend(fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig
