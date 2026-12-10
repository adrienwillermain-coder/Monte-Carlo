"""
Balayage du seuil W_0 de la roulette russe : efficacité E = 1/(r^2 T) de 1a, 1b et 1c pour chaque W_0, avec la
réduction de variance complète (capture implicite + roulette, espérance en D, longueur de trace dans la cible,
splitting dans la porte). Même graine pour chaque W_0, même machine.

Terminal (depuis code/) : python outils/balayage_W0.py
Résultats affichés dans le terminal, puis figure dans une fenêtre (rien n'est écrit sur le disque).
"""
# ============================ Paramètres =============================================
N_HISTOIRES = 2_000_000                 # histoires par point (~1 min par point)
VALEURS_W0 = [0.01, 0.02, 0.03, 0.05, 0.1, 0.2, 0.5]   # seuils testés
CONFIGS = [("Sans sphère", None), ("Sphère 12 cm", 12.0)]   # 1b (sans sphère) ; 1a et 1c (sphère 12 cm)
N_TRANCHES_PORTE = 8                    # tranches de la porte pour le splitting
SEED = 1
# ======================================================================================

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import matplotlib.pyplot as plt

from modele.donnees import charger_donnees
from algorithmes.source import construire_table_F
from simulation.execution import lancer

GRANDEURS = [("1a (cible)", "captures_cible", "sigma_cible"), ("1b (détecteur D)", "comptage_D", "sigma_D"),
             ("1c (fer)", "absorptions_fe", "sigma_fe")]
reglages = dict(capture_implicite=True, esperance_detecteur=True, longueur_trace_cible=True,
                splitting_porte=True, n_tranches_porte=N_TRANCHES_PORTE)
donnees, _ = charger_donnees()
tables_source = construire_table_F()
lancer(10, None, donnees=donnees, tables_source=tables_source, **reglages)      # compilation numba (non comptée)

print(f"Balayage de W_0 : N = {N_HISTOIRES:.0e} histoires par point, graine {SEED}, splitting {N_TRANCHES_PORTE} tranches")
print("configuration    W_0   temps (s) | 1a : valeur, erreur rel., E (s^-1) | 1b : idem | 1c : idem", flush=True)
efficacites = {(nom, grandeur): [] for nom, _ in CONFIGS for grandeur, _, _ in GRANDEURS}
for nom, R_ext in CONFIGS:
    for W_0 in VALEURS_W0:
        resultats = lancer(N_HISTOIRES, R_ext, seed=SEED, donnees=donnees, tables_source=tables_source,
                           nom=nom, barre=True, W_0=W_0, **reglages)
        temps = resultats["temps"]
        ligne = f"{nom:15s} {W_0:5.2f} {temps:9.1f}"
        for grandeur, cle_moyenne, cle_sigma in GRANDEURS:
            moyenne, sigma = resultats[cle_moyenne], resultats[cle_sigma]
            if moyenne > 0 and sigma > 0:
                erreur_relative = sigma / moyenne
                efficacite = 1 / (erreur_relative ** 2 * temps)
                ligne += f" | {moyenne:.3e} {100 * erreur_relative:5.1f} % {efficacite:8.3g}"
            else:
                efficacite = float("nan")
                ligne += " | aucun score"
            efficacites[(nom, grandeur)].append(efficacite)
        print(ligne, flush=True)

fig, axes = plt.subplots(1, len(GRANDEURS), figsize=(11, 3.5))
fig.canvas.manager.set_window_title("Balayage de W_0")
for ax, (grandeur, _, _) in zip(axes, GRANDEURS):
    for nom, _ in CONFIGS:
        ax.plot(VALEURS_W0, efficacites[(nom, grandeur)], "o-", label=nom)
    ax.set_xscale("log")
    ax.set_xlabel("$W_0$")
    ax.set_title(grandeur)
    ax.grid(True, lw=0.3, alpha=0.5)
axes[0].set_ylabel("Efficacité $E = 1/(r^2 T)$ (s$^{-1}$)")
axes[0].legend(fontsize=8)
fig.tight_layout()
plt.show()
