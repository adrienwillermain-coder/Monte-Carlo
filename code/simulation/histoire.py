"""
Histoire d'un neutron (flowchart globale et pseudo-code du main en annexe du rapport) et boucle sur N histoires.

Une histoire : Sample source (Algo 1) -> boucle { Transport (Algo 2), d = dist_to_frontiere ;
  s < d : collision (Algo 3) -> absorption (fin) / thermique (Algo 4) / élastique (Algo 5) / inélastique (Algo 6) ;
  s >= d : avancer jusqu'à la frontière, M -> M' ; zone tuée : perdu (fin) ; M' = D : comptage }.

Poids W (= 1 en analogique). Avec capture_implicite_active (flowchart_VR) : capture implicite + roulette russe
(algorithmes/reduction_variance.py), absorptions comptées en espérance W p_a dans la cible et le fer ;
longueur_trace_cible : cible comptée par W Sigma_a l à chaque vol dans W-186 ; splitting_porte : splitting /
roulette d'importance dans la porte, copies en attente dans une pile (même histoire).
Estimateurs analogiques, multipliés par W :
  - cible (1a)  : +1 par capture (n, gamma) dans W-186 (absorption dans le milieu W186) ;
  - D (1b)      : +1 avec la probabilité eps(E) à chaque entrée dans D (efficacité : 0.9 / 0.1 / 0.001),
                  ou + eps(E) si esperance_detecteur ;
  - fer (1c)    : +1 dans la tranche de profondeur contenant x (N_tranches tranches de largeur dx_fe, de X_FE à
                  X_FE + EP_FE) par absorption dans le Fe.
Fonctions : suivre_neutron (une histoire) ; boucle_histoires (N histoires, sommes des scores).
Les paramètres réglables (N_tranches, N_evt_max) viennent du main, en arguments.
"""
import math
import numpy as np
from numba import njit

from modele.donnees import FE, W186, DET, TUE
from modele.geometrie import dist_to_frontiere, milieu, EPS, X_FE, R_INT
from algorithmes.source import sample_source, rng
from algorithmes.transport import transport
from algorithmes.collision import collision, choix_noyau, ABS, ELAS
from algorithmes.reduction_variance import capture_implicite, roulette_russe, longueur_trace, importance
from algorithmes.thermique import thermique, E_C
from algorithmes.elastique import elastique
from algorithmes.inelastique import inelastique


@njit(cache=True)
def eps(E):
    """Efficacité du détecteur D (consigne) ; E en MeV."""
    if E < 0.125e-6:
        return 0.9
    if E < 10e-6:
        return 0.1
    return 0.001


# Spectre à la position de la cible : longueur de trace W l dans le disque de vide de rayon R_INT en T
# (cible retirée), par canal d'énergie logarithmique, 10 canaux par décade de E_MIN_SPECTRE à 20 MeV.
E_MIN_SPECTRE = 1e-11                  # MeV (1e-5 eV)
CANAUX_PAR_DECADE = 10
N_CANAUX = int(math.ceil(CANAUX_PAR_DECADE * math.log10(20.0 / E_MIN_SPECTRE)))


@njit(cache=True)
def canal(E):
    """Canal d'énergie du spectre contenant E (0 ... N_CANAUX - 1)."""
    g = int(CANAUX_PAR_DECADE * math.log10(E / E_MIN_SPECTRE))
    return min(max(g, 0), N_CANAUX - 1)


@njit(cache=True)
def tranche(x, dx_fe, N_tranches):
    """Numéro de la tranche de profondeur du fer contenant x (0 ... N_tranches - 1), tranches de largeur dx_fe."""
    j = int((x - X_FE) / dx_fe)
    return min(max(j, 0), N_tranches - 1)


@njit(cache=True)
def suivre_neutron(x, y, E, phi, donnees, disques_config, cercles_config, rectangles, x_lines, y_lines,
                   dx_fe, N_tranches, N_evt_max, scores_tranches, capture_implicite_active, esperance_detecteur, W_0,
                   longueur_trace_cible, splitting_porte, n_tranches_porte, pile, bilan_histoire,
                   spectre_actif, spectre_histoire):
    """
    Suit un neutron et toutes ses copies (splitting) jusqu'à la fin de son histoire (flowchart globale ;
    flowchart_VR avec les options de réduction de variance).
    scores_tranches : tableau (N_tranches) remis à zéro par l'appelant, rempli avec les scores du fer de l'histoire.
    capture_implicite_active : capture implicite + roulette russe (seuil W_0) ; esperance_detecteur : + W eps(E)
    à l'entrée dans D au lieu de + W avec la probabilité eps(E) ; longueur_trace_cible : cible comptée par
    W Sigma_a l à chaque vol dans W-186 (et plus aux collisions) ; splitting_porte : splitting / roulette
    d'importance dans la porte (n_tranches_porte tranches) ; pile : tableau (capacité, 7) des copies en attente
    (x, y, E, phi, W, M, I) ; bilan_histoire (4) : fins des neutrons de l'histoire (absorbés, perdus, coupés, tués),
    remis à zéro par l'appelant ; spectre_actif : tally W l par canal d'énergie dans le disque de rayon R_INT en T
    (spectre_histoire, remis à zéro par l'appelant).
    output : (score_cible, score_D, nb_evenements, nb_collisions, nb_contributions_cible, nb_copies)
    """
    score_cible, score_D, nb_collisions, nb_contributions_cible = 0.0, 0.0, 0, 0
    nb_evenements, nb_pile, nb_copies = 0, 0, 0
    poids = 1.0                                                        # W = 1 à la source
    I = importance(x, y, n_tranches_porte) if splitting_porte else 1.0
    M = milieu(x, y, disques_config, rectangles)
    while True:
        fin = 2                                                        # coupé si N_evt_max est atteint
        while nb_evenements < N_evt_max:
            nb_evenements += 1
            s = transport(M, E, donnees)                               # Algo 2
            d = dist_to_frontiere(x, y, phi, x_lines, y_lines, cercles_config)
            if longueur_trace_cible and M == W186:            # vol dans la cible, milieu d'avant la frontière
                score_cible += longueur_trace(poids, M, E, min(s, d), donnees)
                nb_contributions_cible += 1
            if spectre_actif:                                 # vol dans le disque de mesure (milieu du vol)
                longueur = min(s, d)
                x_milieu = x + 0.5 * longueur * math.cos(phi)
                y_milieu = y + 0.5 * longueur * math.sin(phi)
                if x_milieu * x_milieu + y_milieu * y_milieu < R_INT * R_INT:
                    spectre_histoire[canal(E)] += poids * longueur
            if s < d:
                # --- Collision dans M ---
                x += s * math.cos(phi)
                y += s * math.sin(phi)
                nb_collisions += 1
                if capture_implicite_active:
                    n = choix_noyau(M, E, donnees)                     # 1re moitié de l'Algo 3
                    poids, r, part_absorbee = capture_implicite(n, E, poids, donnees)
                    if M == W186 and not longueur_trace_cible:
                        score_cible += part_absorbee              # capture (n, gamma) en espérance
                        nb_contributions_cible += 1
                    if M == FE:
                        scores_tranches[tranche(x, dx_fe, N_tranches)] += part_absorbee
                    poids = roulette_russe(poids, W_0)
                    if poids == 0.0:
                        fin = 3                                   # tué par la roulette russe
                        break
                else:
                    n, r = collision(M, E, donnees)                    # Algo 3
                    if r == ABS:
                        if M == W186 and not longueur_trace_cible:
                            score_cible += poids                  # capture (n, gamma) dans la cible
                            nb_contributions_cible += 1
                        if M == FE:
                            scores_tranches[tranche(x, dx_fe, N_tranches)] += poids
                        fin = 0                                   # absorbé
                        break
                if r == ELAS:
                    if E < E_C:
                        E, phi = thermique()                      # Algo 4
                    else:
                        E, phi = elastique(n, E, phi, donnees)         # Algo 5
                else:
                    E, phi = inelastique(n, E, phi, donnees)           # Algo 6
            else:
                # --- Frontière ---
                x += d * math.cos(phi)
                y += d * math.sin(phi)
                M = milieu(x + EPS * math.cos(phi), y + EPS * math.sin(phi), disques_config, rectangles)   # M -> M'
                if M == TUE:
                    fin = 1                                       # ligne rouge : perdu
                    break
                elif M == DET:                                    # entrée dans D
                    if esperance_detecteur:
                        score_D += poids * eps(E)                 # comptage en espérance
                    elif rng() < eps(E):
                        score_D += poids                          # compté avec la probabilité eps(E)
                elif splitting_porte:
                    I_apres = importance(x + EPS * math.cos(phi), y + EPS * math.sin(phi), n_tranches_porte)
                    if I_apres > I:                               # splitting : m copies de poids W/m
                        m = int(I_apres / I + 0.5)
                        poids_copie = poids / m
                        poids = poids_copie
                        for c in range(m - 1):
                            if nb_pile < pile.shape[0]:
                                pile[nb_pile, 0], pile[nb_pile, 1], pile[nb_pile, 2] = x, y, E
                                pile[nb_pile, 3], pile[nb_pile, 4], pile[nb_pile, 5], pile[nb_pile, 6] = phi, poids_copie, M, I_apres
                                nb_pile += 1
                                nb_copies += 1
                            else:
                                poids += poids_copie              # pile pleine : la copie reste dans le neutron suivi
                        I = I_apres
                    elif I_apres < I:                             # roulette d'importance
                        if rng() < I_apres / I:
                            poids *= I / I_apres
                            I = I_apres
                        else:
                            fin = 3                               # tué par la roulette d'importance
                            break
        bilan_histoire[fin] += 1
        if nb_pile == 0:                                          # pile vide : fin de l'histoire
            break
        nb_pile -= 1                                              # reprendre une copie de la pile
        x, y, E, phi, poids = pile[nb_pile, 0], pile[nb_pile, 1], pile[nb_pile, 2], pile[nb_pile, 3], pile[nb_pile, 4]
        M, I = int(pile[nb_pile, 5]), pile[nb_pile, 6]
    return score_cible, score_D, nb_evenements, nb_collisions, nb_contributions_cible, nb_copies


@njit(cache=True)
def boucle_histoires(N, table_E, table_F, donnees, disques_config, cercles_config, rectangles, x_lines, y_lines,
                     dx_fe, N_tranches, N_evt_max, capture_implicite_active, esperance_detecteur, W_0,
                     longueur_trace_cible, splitting_porte, n_tranches_porte, spectre_actif):
    """
    N histoires. output : sommes des scores et de leurs carrés (cible, D, fer total), sommes et sommes des carrés
    des scores par tranche du fer (score d'une histoire au carré), nombres de contributions par tranche,
    bilan des neutrons, copies comprises (absorbés, perdus, coupés, tués), nombres totaux d'événements, de collisions,
    de contributions dans la cible et de copies créées par splitting.
    """
    somme_cible = somme_carres_cible = somme_D = somme_carres_D = somme_fe = somme_carres_fe = 0.0
    somme_tranches = np.zeros(N_tranches)
    somme_carres_tranches = np.zeros(N_tranches)
    contributions_tranches = np.zeros(N_tranches)
    scores_tranches = np.zeros(N_tranches)                     # scores du fer de l'histoire en cours
    pile = np.zeros((1000, 7))                                 # copies en attente (splitting)
    bilan = np.zeros(4, dtype=np.int64)
    bilan_histoire = np.zeros(4, dtype=np.int64)
    spectre_histoire = np.zeros(N_CANAUX)                    # longueurs de trace W l de l'histoire, par canal
    somme_spectre = np.zeros(N_CANAUX)
    somme_carres_spectre = np.zeros(N_CANAUX)
    nb_evenements_total = nb_collisions_total = nb_contributions_cible_total = nb_copies_total = 0
    for h in range(N):
        (x, y), E, phi = sample_source(table_E, table_F)      # Algo 1
        scores_tranches[:] = 0.0
        bilan_histoire[:] = 0
        if spectre_actif:
            spectre_histoire[:] = 0.0
        score_cible, score_D, nb_evenements, nb_collisions, nb_contributions_cible, nb_copies = suivre_neutron(
            x, y, E, phi, donnees, disques_config, cercles_config, rectangles, x_lines, y_lines, dx_fe, N_tranches,
            N_evt_max, scores_tranches, capture_implicite_active, esperance_detecteur, W_0, longueur_trace_cible,
            splitting_porte, n_tranches_porte, pile, bilan_histoire, spectre_actif, spectre_histoire)
        somme_cible += score_cible
        somme_carres_cible += score_cible * score_cible
        somme_D += score_D
        somme_carres_D += score_D * score_D
        score_fe = 0.0
        for j in range(N_tranches):
            if scores_tranches[j] != 0.0:
                somme_tranches[j] += scores_tranches[j]
                somme_carres_tranches[j] += scores_tranches[j] * scores_tranches[j]
                contributions_tranches[j] += 1.0
                score_fe += scores_tranches[j]
        somme_fe += score_fe
        somme_carres_fe += score_fe * score_fe
        bilan += bilan_histoire
        if spectre_actif:
            for g in range(N_CANAUX):
                if spectre_histoire[g] != 0.0:
                    somme_spectre[g] += spectre_histoire[g]
                    somme_carres_spectre[g] += spectre_histoire[g] * spectre_histoire[g]
        nb_evenements_total += nb_evenements
        nb_collisions_total += nb_collisions
        nb_contributions_cible_total += nb_contributions_cible
        nb_copies_total += nb_copies
    return (somme_cible, somme_carres_cible, somme_D, somme_carres_D, somme_fe, somme_carres_fe,
            somme_tranches, somme_carres_tranches, contributions_tranches, bilan,
            nb_evenements_total, nb_collisions_total, nb_contributions_cible_total, nb_copies_total,
            somme_spectre, somme_carres_spectre)
