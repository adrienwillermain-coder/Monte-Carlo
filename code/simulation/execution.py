"""
Lancement d'une configuration : N histoires (boucle_histoires, simulation/histoire.py), puis moyennes et incertitudes.

Incertitude : pour chaque estimateur, x_h = score de l'histoire h ; somme = somme des x_h,
somme_carres = somme des x_h^2 ; moyenne = somme / N, écart-type de la moyenne
sqrt((somme_carres / N - moyenne^2) / (N - 1)).
Profil du fer : même formule tranche par tranche (score d'une histoire dans la tranche, mis au carré par histoire).
Résultats par neutron source (int chi dE = 1 n/s : aussi par seconde).
"""
import math
import time
import numpy as np

from modele.donnees import charger_donnees
from modele.geometrie import disques, cercles, RECTANGLES, X_LINES, Y_LINES, R_D_DEFAUT, EP_FE
from algorithmes.source import construire_table_F, init_rng
from simulation.histoire import boucle_histoires, N_CANAUX, E_MIN_SPECTRE, CANAUX_PAR_DECADE
from modele.geometrie import R_INT
from algorithmes.reduction_variance import plans_porte


def moyenne_et_erreur(somme, somme_carres, N):
    """Moyenne par histoire et écart-type de la moyenne."""
    moyenne = somme / N
    variance = max(somme_carres / N - moyenne * moyenne, 0.0)     # variance d'une histoire
    return moyenne, math.sqrt(variance / (N - 1))


def barre_progression(fait, N, temps):
    """Barre de progression sur une ligne (réécrite par \\r), avec temps restant estimé."""
    fraction = fait / N
    reste = temps * (1 - fraction) / fraction if fraction > 0 else 0.0
    texte = f"{reste:.0f} s" if reste < 120 else (f"{reste / 60:.0f} min" if reste < 7200 else f"{reste / 3600:.1f} h")
    print(f"\r  [{'#' * int(30 * fraction):<30s}] {100 * fraction:5.1f} %  - encore ~{texte}   ", end="", flush=True)
    if fait == N:
        print("\r" + " " * 60 + "\r", end="", flush=True)      # efface la barre une fois terminé


def lancer(N, R_ext=None, r_D=R_D_DEFAUT, N_tranches=20, N_evt_max=10_000_000, seed=1,
           donnees=None, tables_source=None, nom=None, barre=False,
           capture_implicite=False, esperance_detecteur=False, W_0=0.2, longueur_trace_cible=False,
           splitting_porte=False, n_tranches_porte=4, spectre=False):
    """
    Une configuration (R_ext = None : sans sphère) : N histoires, rayon du détecteur r_D, N_tranches tranches
    dans le fer, au plus N_evt_max événements par histoire, graine seed. Réduction de variance : capture_implicite
    (+ roulette russe de seuil W_0), esperance_detecteur, longueur_trace_cible, splitting_porte (n_tranches_porte
    tranches d'importance 1, 2, 4, ... dans la porte). spectre : cible retirée, spectre dans le disque de rayon R_INT
    en T. Renvoie un dict de résultats.
    """
    if donnees is None:
        donnees, _ = charger_donnees()
    if tables_source is None:
        tables_source = construire_table_F()
    table_E, table_F = tables_source
    init_rng(seed)
    dx_fe = EP_FE / N_tranches                              # largeur d'une tranche du fer (cm)
    disques_config, cercles_config = disques(R_ext, r_D, spectre), cercles(R_ext, r_D, spectre)
    x_lines = np.sort(np.concatenate((X_LINES, plans_porte(n_tranches_porte)))) if splitting_porte else X_LINES
    # simulation par paquets (100 au plus) pour afficher une barre de progression ; le générateur
    # continue d'un paquet à l'autre : mêmes résultats qu'en un seul appel
    sommes = np.zeros(6)                                    # cible, cible², D, D², fer, fer²
    somme_tranches, somme_carres_tranches = np.zeros(N_tranches), np.zeros(N_tranches)
    contributions_tranches, bilan = np.zeros(N_tranches), np.zeros(4, dtype=np.int64)
    nb_evenements = nb_collisions = nb_contributions_cible = nb_copies = 0
    somme_spectre, somme_carres_spectre = np.zeros(N_CANAUX), np.zeros(N_CANAUX)
    nb_paquets = min(100, N)
    t_debut = time.perf_counter()
    fait = 0
    for k in range(nb_paquets):
        taille_paquet = N * (k + 1) // nb_paquets - fait
        paquet = boucle_histoires(taille_paquet, table_E, table_F, donnees, disques_config, cercles_config,
                                  RECTANGLES, x_lines, Y_LINES, dx_fe, N_tranches, N_evt_max,
                                  capture_implicite, esperance_detecteur, W_0, longueur_trace_cible,
                                  splitting_porte, n_tranches_porte, spectre)
        sommes += np.array(paquet[0:6])
        somme_tranches += paquet[6]; somme_carres_tranches += paquet[7]
        contributions_tranches += paquet[8]; bilan += paquet[9]
        nb_evenements += paquet[10]; nb_collisions += paquet[11]; nb_contributions_cible += paquet[12]
        nb_copies += paquet[13]
        somme_spectre += paquet[14]; somme_carres_spectre += paquet[15]
        fait += taille_paquet
        if barre:
            barre_progression(fait, N, time.perf_counter() - t_debut)
    temps = time.perf_counter() - t_debut
    captures_cible, sigma_cible = moyenne_et_erreur(sommes[0], sommes[1], N)
    comptage_D, sigma_D = moyenne_et_erreur(sommes[2], sommes[3], N)
    absorptions_fe, sigma_fe = moyenne_et_erreur(sommes[4], sommes[5], N)     # fer, toutes tranches
    moyenne_tranches = somme_tranches / N                   # absorptions par neutron source, par tranche
    variance_tranches = np.maximum(somme_carres_tranches / N - moyenne_tranches ** 2, 0.0)
    sigma_tranches = np.sqrt(variance_tranches / (N - 1))
    # spectre : flux par canal phi_g = sum(W l) / (N A) (cm^-1 par neutron source, 2D), puis E phi(E) = phi_g / Delta(ln E)
    aire_disque = math.pi * R_INT ** 2
    flux_canaux = somme_spectre / N / aire_disque
    variance_spectre = np.maximum(somme_carres_spectre / N - (somme_spectre / N) ** 2, 0.0)
    sigma_flux_canaux = np.sqrt(variance_spectre / (N - 1)) / aire_disque
    largeur_ln = math.log(10.0) / CANAUX_PAR_DECADE
    bornes_E = E_MIN_SPECTRE * 10.0 ** (np.arange(N_CANAUX + 1) / CANAUX_PAR_DECADE)
    if nom is None:
        nom = "sans sphère" if R_ext is None else f"R_ext = {R_ext:g} cm"
    return dict(N=N, R_ext=R_ext, r_D=r_D, nom=nom, temps=temps, N_tranches=N_tranches, dx_fe=dx_fe,
                capture_implicite=capture_implicite, esperance_detecteur=esperance_detecteur, W_0=W_0,
                longueur_trace_cible=longueur_trace_cible, splitting_porte=splitting_porte,
                n_tranches_porte=n_tranches_porte, copies=nb_copies, spectre=spectre, bornes_E=bornes_E,
                E_phi=flux_canaux / largeur_ln, sigma_E_phi=sigma_flux_canaux / largeur_ln,
                captures_cible=captures_cible, sigma_cible=sigma_cible,
                comptage_D=comptage_D, sigma_D=sigma_D,
                absorptions_fe=absorptions_fe, sigma_fe=sigma_fe, comptes_fe=contributions_tranches,
                profil=moyenne_tranches / dx_fe, sigma_profil=sigma_tranches / dx_fe,    # par cm de profondeur
                nb_captures=nb_contributions_cible, absorbes=int(bilan[0]), perdus=int(bilan[1]),
                coupes=int(bilan[2]), tues=int(bilan[3]),
                evenements_par_histoire=nb_evenements / N, collisions_par_histoire=nb_collisions / N)
