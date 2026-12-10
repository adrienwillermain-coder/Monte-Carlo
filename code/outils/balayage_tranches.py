"""
Balayage du nombre de tranches de la porte pour le splitting : efficacité E = 1/(r^2 T) du comptage en D (1b),
sans sphère, avec la réduction de variance complète (capture implicite + roulette, espérance en D, longueur de
trace dans la cible, splitting dans la porte). n = 0 : sans splitting (référence). Même graine, même machine.

Terminal (depuis code/) : python outils/balayage_tranches.py
Résultats affichés dans le terminal, puis figure dans une fenêtre (rien n'est écrit sur le disque).
"""
# ============================ Paramètres =============================================
N_HISTOIRES = 2_000_000                 # histoires par point (~1 min par point)
VALEURS_N = [0, 4, 6, 8, 10, 12]        # nombres de tranches testés (0 = sans splitting)
W_0 = 0.05                              # seuil de la roulette russe (valeur retenue au balayage de W_0)
SEED = 1
# ======================================================================================

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import matplotlib.pyplot as plt

from modele.donnees import charger_donnees
from algorithmes.source import construire_table_F
from simulation.execution import lancer

reglages = dict(capture_implicite=True, esperance_detecteur=True, longueur_trace_cible=True, W_0=W_0)
donnees, _ = charger_donnees()
tables_source = construire_table_F()
lancer(10, None, donnees=donnees, tables_source=tables_source, splitting_porte=True, **reglages)   # compilation

print(f"Balayage du nombre de tranches (sans sphère) : N = {N_HISTOIRES:.0e} histoires par point, W_0 = {W_0:g}, graine {SEED}")
print("n tranches  temps (s)  copies/histoire | 1b : valeur, erreur rel., E (s^-1)", flush=True)
efficacites = []
for n_tranches in VALEURS_N:
    resultats = lancer(N_HISTOIRES, None, seed=SEED, donnees=donnees, tables_source=tables_source, barre=True,
                       splitting_porte=n_tranches > 0, n_tranches_porte=max(n_tranches, 1), **reglages)
    temps = resultats["temps"]
    moyenne, sigma = resultats["comptage_D"], resultats["sigma_D"]
    erreur_relative = sigma / moyenne if moyenne > 0 else float("nan")
    efficacites.append(1 / (erreur_relative ** 2 * temps))
    print(f"{n_tranches:10d} {temps:10.1f} {resultats['copies'] / N_HISTOIRES:16.2f} | {moyenne:.3e} "
          f"{100 * erreur_relative:5.1f} % {efficacites[-1]:8.3g}", flush=True)

fig, ax = plt.subplots(figsize=(5.5, 3.5))
fig.canvas.manager.set_window_title("Balayage du nombre de tranches")
ax.plot(VALEURS_N, efficacites, "o-", color="k")
ax.set_xlabel("Nombre de tranches de la porte $n$ (0 : sans splitting)")
ax.set_ylabel("Efficacité de 1b $E = 1/(r^2 T)$ (s$^{-1}$)")
ax.grid(True, lw=0.3, alpha=0.5)
fig.tight_layout()
plt.show()
