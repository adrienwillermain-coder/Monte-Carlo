"""
Données nucléaires et milieux.

- Sections efficaces sigma_i(E) (ENDF/B-VIII.0, JANIS) lues dans ../data/, converties en MeV
  (énergie) et gardées en barn : totale (MT=1), élastique (MT=2), absorption = MT=102
  (+ MT=107 pour B-10). Les MT d'un même nucléide ont la même grille (vérifié au chargement).
- Densités atomiques N_i en atomes/(barn.cm) : N_i = rho w_i N_A / M_i * 1e-24,
  si bien que Sigma = N_i sigma_i est directement en cm^-1.
- Tout est rangé dans des tableaux numpy "à plat" (lisibles par numba) :
    E_tab, sigma_t_tab          : grilles de tous les nucléides mises bout à bout (sigma_t_tab = sigma_t)
    sigma_s_tab, sigma_a_tab      : sigma_s (MT2) et sigma_a (MT102 + MT107) sur la même grille
    sigma_in_tab               : sigma_in = sigma_t - sigma_s - sigma_a aux points de grille,
                              mis à 0 si < TAU sigma_t (bruit d'arrondi des tables, ~1e-6 sigma_t)
    E_seuil_tab, E1_tab          : seuil inélastique E_s et énergie du 1er niveau E_1 = A/(A+1) E_s du
                              nucléide n (inf si pas d'inélastique, ex. H1). Sous le seuil
                              (E <= E_s), le "reste" n'est pas de l'inélastique : il est basculé
                              dans sigma_a (sigma_a += sigma_in, sigma_in = 0), voir plus bas.
    noyau_debut, noyau_fin      : indices [debut, fin[ du nucléide k dans E_tab / sigma_t_tab
    milieu_debut, milieu_fin      : indices [debut, fin[ des nucléides du milieu M dans milieu_noyaux / milieu_densites
    milieu_noyaux, milieu_densites          : numéro du nucléide et densité atomique N_i
    A_tab                   : nombre de masse A du nucléide n (lu dans son nom, "Fe56" -> 56)

Seuil inélastique. Par défaut, E_s = dernier point de grille où sigma_in = 0 avant la zone
sigma_in > 0 (tiré des données) : l'interpolation lin-lin donne alors sigma_in > 0 exactement pour
E > E_s. Exceptions : B-10 et Fe-54, dont le "reste" est non nul sous le 1er niveau à cause de
réactions sans neutron sortant ((n,p), (n,t)2alpha, (n,alpha) : jusqu'à 1e-2 et 7e-4 sigma_t).
Pour eux, E_s = (A+1)/A E_1 avec E_1 du schéma de niveaux (E1_NIVEAU), recalé sur le point de
grille du seuil ENDF (point doublé). Sous E_s, ce reste est une absorption (le neutron disparaît) :
on l'ajoute à sigma_a. La somme sigma_t = sigma_s + sigma_a + sigma_in est conservée, donc les
Algos 2 et 3 restent cohérents et l'Algo 3 ne tire jamais "in" sous le seuil (E_out = E_in - E_1 > 0).

Pour lire ces tableaux sans manipuler les indices debut/fin, utiliser les fonctions d'accès
en bas du fichier : get_noyaux_milieu(M, donnees), get_tables_noyau(n, donnees), get_A(n, donnees).
"""
import os
import re
from collections import namedtuple
import numpy as np
from numba import njit

DOSSIER_DATA = os.path.join(os.path.dirname(__file__), "..", "..", "data")
N_A = 6.02214076e23
TAU = 1e-5                        # tolérance sur sigma_in (relative à sigma_t), voir sigma_in_tab
E1_NIVEAU = {"B10": 0.71835, "Fe54": 1.4085}   # MeV, 1er niveau excité (seuil hors données)

# --- Numéros des milieux ------------------------------------------------------
VIDE, PE, PE_BORE, CD, FE, W186, DET = 0, 1, 2, 3, 4, 5, 6
NOMS_MILIEUX = ["vide", "PE", "PE boré", "Cd", "Fe", "W-186", "détecteur D"]
TUE = -1                          # zone tuée (au-delà des lignes rouges) : pas un milieu, fin d'histoire

# --- Masses molaires (g/mol) --------------------------------------------------
M_H, M_C, M_B, M_CD, M_FE, M_W186 = 1.008, 12.011, 10.811, 112.414, 55.845, 185.954
M_PE = 2 * M_C + 4 * M_H          # motif C2H4


def compositions():
    """Liste des milieux : pour chacun, liste de (nucléide, N_i en atomes/(barn.cm))."""
    def densite_atomique(rho, w, M):          # atomes/(barn.cm) d'un élément de fraction massique w
        return rho * w * N_A / M * 1e-24

    def noyaux_pe(rho_pe):               # rho_pe : masse de PE par cm^3
        N_motif = rho_pe * N_A / M_PE * 1e-24
        return [("H1", 4 * N_motif), ("C12", 2 * N_motif * 0.989), ("C13", 2 * N_motif * 0.011)]

    rho_pe_bore, w_bore = 1.00, 0.05
    N_bore = densite_atomique(rho_pe_bore, w_bore, M_B)
    abondances_cd = {"Cd106": 1.25, "Cd108": 0.89, "Cd110": 12.49, "Cd111": 12.80,
          "Cd112": 24.13, "Cd113": 12.22, "Cd114": 28.73, "Cd116": 7.49}
    abondances_fe = {"Fe54": 5.85, "Fe56": 91.75, "Fe57": 2.12, "Fe58": 0.28}
    N_cd, N_fe = densite_atomique(8.65, 1.0, M_CD), densite_atomique(7.874, 1.0, M_FE)
    return [
        [],                                                              # VIDE
        noyaux_pe(0.95),                                                        # PE
        noyaux_pe(rho_pe_bore * (1 - w_bore)) + [("B10", 0.199 * N_bore), ("B11", 0.801 * N_bore)],  # PE_BORE
        [(nucleide, abondance / 100 * N_cd) for nucleide, abondance in abondances_cd.items()],                    # CD
        [(nucleide, abondance / 100 * N_fe) for nucleide, abondance in abondances_fe.items()],                    # FE
        [("W186", densite_atomique(19.5, 1.0, M_W186))],                             # W186
        [],                                                              # DET : sans collision (comme le vide)
    ]


Donnees = namedtuple("Donnees", "E_tab sigma_t_tab noyau_debut noyau_fin milieu_debut milieu_fin milieu_noyaux milieu_densites "
                                 "sigma_s_tab sigma_a_tab sigma_in_tab A_tab E_seuil_tab E1_tab")


def lire_sigma(nucleide, MT=1):
    """(E en MeV, sigma en barn) depuis ../data/<nucleide>_MT<MT>.csv."""
    table = np.loadtxt(os.path.join(DOSSIER_DATA, f"{nucleide}_MT{MT}.csv"), delimiter=",", skiprows=1)
    return table[:, 0] * 1e-6, table[:, 1]


def charger_donnees():
    """Construit les tableaux à plat (une seule fois, au début du code)."""
    milieux = compositions()
    noms = []                                   # nucléides, dans l'ordre d'apparition
    for composition in milieux:
        for nucleide, _ in composition:
            if nucleide not in noms:
                noms.append(nucleide)
    liste_E, liste_sigma_t, liste_sigma_s, liste_sigma_a, liste_sigma_in, debut, fin, indice = [], [], [], [], [], [], [], 0
    liste_E_s, liste_E_1 = [], []
    for nucleide in noms:
        E, sigma_t = lire_sigma(nucleide, 1)
        E_2, sigma_s = lire_sigma(nucleide, 2)                       # élastique
        E_102, sigma_a = lire_sigma(nucleide, 102)                     # capture (n,gamma)
        assert np.array_equal(E, E_2) and np.array_equal(E, E_102), f"grilles MT différentes : {nucleide}"
        if os.path.exists(os.path.join(DOSSIER_DATA, f"{nucleide}_MT107.csv")):   # (n,alpha), B-10
            E_107, sigma_107 = lire_sigma(nucleide, 107)
            assert np.array_equal(E, E_107), f"grille MT107 différente : {nucleide}"
            sigma_a = sigma_a + sigma_107
        reste = sigma_t - sigma_s - sigma_a                                 # "reste" = inélastique
        sigma_in = np.where(reste >= TAU * sigma_t, reste, 0.0)             # bruit d'arrondi -> 0
        A = float(re.search(r"\d+", nucleide).group())
        E_s = seuil_inelastique(nucleide, A, E, sigma_in)
        sous = E <= E_s                                  # sous le seuil : reste = absorption
        sigma_a = sigma_a + np.where(sous, sigma_in, 0.0)
        sigma_in = np.where(sous, 0.0, sigma_in)
        liste_E_s.append(E_s); liste_E_1.append(A / (A + 1) * E_s)
        liste_E.append(E); liste_sigma_t.append(sigma_t); liste_sigma_s.append(sigma_s); liste_sigma_a.append(sigma_a); liste_sigma_in.append(sigma_in)
        debut.append(indice); indice += len(E); fin.append(indice)
    milieu_debut, milieu_fin, milieu_noyaux, milieu_densites, indice_milieu = [], [], [], [], 0
    for composition in milieux:
        milieu_debut.append(indice_milieu)
        for nucleide, densite in composition:
            milieu_noyaux.append(noms.index(nucleide)); milieu_densites.append(densite); indice_milieu += 1
        milieu_fin.append(indice_milieu)
    donnees = Donnees(np.concatenate(liste_E), np.concatenate(liste_sigma_t),
                 np.array(debut, np.int64), np.array(fin, np.int64),
                 np.array(milieu_debut, np.int64), np.array(milieu_fin, np.int64),
                 np.array(milieu_noyaux, np.int64), np.array(milieu_densites, np.float64),
                 np.concatenate(liste_sigma_s), np.concatenate(liste_sigma_a), np.concatenate(liste_sigma_in),
                 np.array([int(re.search(r"\d+", nucleide).group()) for nucleide in noms], np.float64),
                 np.array(liste_E_s, np.float64), np.array(liste_E_1, np.float64))
    return donnees, noms


def seuil_inelastique(nucleide, A, E, sigma_in):
    """
    Seuil inélastique E_s (MeV) du nucléide k, sur sa grille E.
    - k dans E1_NIVEAU : E_s = (A+1)/A E_1, recalé sur le premier point de grille >= E_s
      (tolérance 1e-4 : le seuil ENDF est un point doublé de la grille).
    - sinon : dernier point où sigma_in = 0 avant le premier point où sigma_in > 0.
    - pas d'inélastique (H1) : inf.
    """
    if nucleide in E1_NIVEAU:
        E_s = (A + 1) / A * E1_NIVEAU[nucleide]
        return E[np.searchsorted(E, E_s * (1 - 1e-4))]
    indice = np.nonzero(sigma_in > 0)[0]
    if len(indice) == 0:
        return np.inf
    return E[max(indice[0] - 1, 0)]


# --- Fonctions d'accès aux données (utilisables dans les fonctions @njit) -------
# Elles cachent les indices debut/fin. Les tranches [a:b] ne copient pas les tableaux.

@njit(cache=True)
def get_noyaux_milieu(M, donnees):
    """
    input  : M (numéro du milieu), donnees (tables)
    output : numeros_noyaux (numéros n des nucléides du milieu M),
             densites (N_i correspondantes, atomes/(barn.cm)), dans le même ordre
    ex. Fe : numeros_noyaux = [13, 14, 15, 16] (Fe54...Fe58)
    """
    debut, fin = donnees.milieu_debut[M], donnees.milieu_fin[M]
    numeros_noyaux = donnees.milieu_noyaux[debut:fin]
    densites = donnees.milieu_densites[debut:fin]
    return numeros_noyaux, densites


@njit(cache=True)
def get_tables_noyau(n, donnees):
    """
    input  : n (numéro du nucléide), donnees (tables)
    output : energies (MeV), sigma_t, sigma_s, sigma_a, sigma_in (barn) du nucléide n,
             tous sur la même grille d'énergie
    """
    debut, fin = donnees.noyau_debut[n], donnees.noyau_fin[n]
    energies = donnees.E_tab[debut:fin]
    sigma_t = donnees.sigma_t_tab[debut:fin]
    sigma_s = donnees.sigma_s_tab[debut:fin]
    sigma_a = donnees.sigma_a_tab[debut:fin]
    sigma_in = donnees.sigma_in_tab[debut:fin]
    return energies, sigma_t, sigma_s, sigma_a, sigma_in


@njit(cache=True)
def get_A(n, donnees):
    """Nombre de masse A du nucléide n."""
    return donnees.A_tab[n]


@njit(cache=True)
def get_seuil_inel(n, donnees):
    """
    input  : n (numéro du nucléide), donnees (tables)
    output : E_s (seuil inélastique, MeV), E_1 = A/(A+1) E_s (1er niveau, MeV) ; inf si aucun
    """
    return donnees.E_seuil_tab[n], donnees.E1_tab[n]
