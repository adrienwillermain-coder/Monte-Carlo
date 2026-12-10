"""
Main : chef d'orchestre de la simulation (flowchart Main_orchestre en annexe du rapport).

Aucune fonction n'est définie ici, et tous les paramètres réglables sont ci-dessous : le main lance les
configurations de la tâche choisie et affiche les résultats (terminal et fenêtres ; rien n'est écrit sur le disque).
Organisation du dossier code/ :
  algorithmes/ : Algos 1 à 6 (source, transport, collision, thermique, élastique, inélastique), réduction de variance
  modele/      : description du problème (données nucléaires et milieux, sections efficaces, géométrie)
  simulation/  : histoire.py (suivre_neutron : une histoire ; boucle_histoires : N histoires),
                 execution.py (lancer : une configuration, moyennes et incertitudes), sorties.py (terminal, figures)
  outils/      : balayages de W_0 et du nombre de tranches de la porte (réglages de la VR), visualisation des trajectoires
Les sections efficaces sont lues dans ../data/.

Terminal (depuis code/) : python main.py 1e6 cible     (N histoires par configuration, tâche ; sinon valeurs ci-dessous)
"""
# ============================ Paramètres =============================================
N_HISTOIRES = 1e7                       # nombre d'histoires par configuration
TACHE = "global"                        # "spectre" (spectre à la position de la cible, cible retirée : sans sphère et 12 cm),
                                        # "cible" (1a, 5 configurations), "detecteur" (1b, sans sphère et plus grande sphère),
                                        # "fer" (1c, sans sphère), "global" (5 configurations, tout)
SEED = 1                                # graine du générateur (mêmes résultats à chaque lancement)
R_D = 1.27                              # rayon du détecteur D (cm). Valeurs typiques (tubes He-3) : 0.65, 1.27 (1 pouce),
                                        # 2.54 (2 pouces) ; il faut R_D < 5 cm (face du fer en x = 55)
N_TRANCHES = 20                         # tranches du fer en profondeur (10 cm) : plus de tranches = profil plus fin,
                                        # mais moins de comptes par tranche (incertitude relative ~ 1/sqrt(comptes))
N_EVT_MAX = 10_000_000                  # sécurité : nombre maximal d'événements par histoire
# --- Réduction de variance (flowchart_VR) : tout à False = analogique (flowchart globale) ---
CAPTURE_IMPLICITE = True               # capture implicite + roulette russe
W_0 = 0.05                              # seuil (et probabilité de survie) de la roulette russe (choisi par balayage, outils/balayage_W0.py)
ESPERANCE_DETECTEUR = True             # D : + W eps(E) au lieu de + W avec la probabilité eps(E)
LONGUEUR_TRACE_CIBLE = True            # cible : + W Sigma_a l à chaque vol dans W-186 (au lieu des collisions)
SPLITTING_PORTE = True                 # splitting / roulette d'importance dans la porte (vers D)
N_TRANCHES_PORTE = 8                    # tranches de la porte, importances 1, 2, 4, ... 2^(n-1)
# ======================================================================================

import sys
import time
import matplotlib.pyplot as plt

from modele.donnees import charger_donnees
from modele.geometrie import R_EXT_SET4
from algorithmes.source import construire_table_F
from simulation.execution import lancer
from simulation.sorties import afficher, tracer_profil_fer, duree, tracer_spectres

CONFIGS = [("Sans sphère", None)] + [(f"Sphère R_ext = {R:g} cm", R) for R in R_EXT_SET4]
CONFIGS_TACHE = {"cible": CONFIGS, "global": CONFIGS,
                 "detecteur": [CONFIGS[0], CONFIGS[-1]],     # consigne 1b : sans sphère ou avec la plus grande
                 "fer": [CONFIGS[0]],                        # 1c : la sphère autour de T ne touche pas la porte
                 "spectre": [CONFIGS[0], CONFIGS[3]]}        # sans sphère et sphère de 12 cm, cible retirée

N = int(float(sys.argv[1])) if len(sys.argv) > 1 else int(N_HISTOIRES)
tache = sys.argv[2] if len(sys.argv) > 2 else TACHE
assert tache in CONFIGS_TACHE, f"tâche inconnue : {tache} (cible, detecteur, fer, global, spectre)"
reglages = dict(r_D=R_D, N_tranches=N_TRANCHES, N_evt_max=N_EVT_MAX, capture_implicite=CAPTURE_IMPLICITE,
                W_0=W_0, esperance_detecteur=ESPERANCE_DETECTEUR, longueur_trace_cible=LONGUEUR_TRACE_CIBLE,
                splitting_porte=SPLITTING_PORTE, n_tranches_porte=N_TRANCHES_PORTE)
techniques = (["capture implicite + roulette russe (W_0 = " + f"{W_0:g})"] if CAPTURE_IMPLICITE else []) + \
             (["espérance au détecteur"] if ESPERANCE_DETECTEUR else []) + \
             (["longueur de trace dans la cible"] if LONGUEUR_TRACE_CIBLE else []) + \
             ([f"splitting dans la porte ({N_TRANCHES_PORTE} tranches)"] if SPLITTING_PORTE else [])
mode = "avec réduction de variance : " + ", ".join(techniques) if techniques else "analogique"

t_debut = time.perf_counter()
donnees, _ = charger_donnees()
tables_source = construire_table_F()
lancer(10, None, donnees=donnees, tables_source=tables_source, **reglages)   # compilation numba (temps non compté)
print(f"\nSimulation {mode}, tâche « {tache} » : N = {N:.0e} histoires par configuration, r_D = {R_D} cm, "
      f"graine {SEED}\n")

resultats_configs = []
for nom, R_ext in CONFIGS_TACHE[tache]:
    print(f"=== {nom} : simulation en cours ===", end="\r", flush=True)
    resultats = lancer(N, R_ext, seed=SEED, donnees=donnees, tables_source=tables_source, nom=nom, barre=True,
                       spectre=(tache == "spectre"), **reglages)
    afficher(resultats, tache)
    resultats_configs.append(resultats)

# --- Profil du fer (1c) : une fenêtre par configuration ---------------------------------------------
if tache in ("fer", "global"):
    for resultats in resultats_configs:
        tracer_profil_fer(resultats)

# --- Spectre à la position de la cible : cible retirée, disque de vide de rayon 1.25 cm en T -----------
if tache == "spectre":
    tracer_spectres(resultats_configs)

temps_total = time.perf_counter() - t_debut
print(f"Temps total : {duree(temps_total)}, chargement des données et compilation numba compris")
plt.show()                                      # figures dans des fenêtres
