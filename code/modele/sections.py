"""
Sections efficaces d'un milieu et d'un nucléide à l'énergie E (utilisées par l'Algo Collision).

- Sigma_t_noyaux(M, E, donnees) : tableau des Sigma_t,j(E) = N_j sigma_t,j(E) (cm^-1) pour les
  nucléides j du milieu M, dans l'ordre de donnees.py. Leur somme vaut Sigma_t^M(E)
  (= Sigma_t_milieu de transport.py). Sert au choix du noyau.
- sections_noyau(n, E, donnees) : (sigma_t, sigma_s, sigma_a, sigma_in) du nucléide n (barn). Sert au
  choix de la réaction. sigma_in vient de la table sigma_in_tab (donnees.py), nettoyée du bruit
  d'arrondi des données aux points de grille (TAU).

Interpolation lin-lin, identique à sigma_micro (transport.py) : linéaire, elle conserve
les sommes (sigma_t = sigma_s + sigma_a + sigma_in entre deux points de grille comme sur la
grille). Une seule recherche d'intervalle et un seul poids w pour les quatre sections, car les
MT d'un nucléide partagent la même grille.
"""
if __name__ == "__main__":      # lancement direct du fichier (bouton Run) : rendre le dossier code/ importable
    import os as _os, sys as _sys
    _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

import numpy as np
from numba import njit

from modele.donnees import get_noyaux_milieu, get_tables_noyau


@njit(cache=True)
def sections_noyau(n, E, donnees):
    """
    input  : n (numéro du nucléide), E (MeV), donnees (tables)
    output : sigma_t, sigma_s, sigma_a, sigma_in du nucléide n à l'énergie E (barn)
    """
    energies, sigma_t, sigma_s, sigma_a, sigma_in = get_tables_noyau(n, donnees)
    if E <= energies[0]:                              # hors grille : valeur au bord
        return sigma_t[0], sigma_s[0], sigma_a[0], sigma_in[0]
    if E >= energies[-1]:
        return sigma_t[-1], sigma_s[-1], sigma_a[-1], sigma_in[-1]
    i = np.searchsorted(energies, E, side="right") - 1                # E_i <= E < E_{i+1}
    poids = (E - energies[i]) / (energies[i + 1] - energies[i])     # poids lin-lin, 0 <= poids < 1
    sigma_t_E = sigma_t[i] + poids * (sigma_t[i + 1] - sigma_t[i])
    sigma_s_E = sigma_s[i] + poids * (sigma_s[i + 1] - sigma_s[i])
    sigma_a_E = sigma_a[i] + poids * (sigma_a[i + 1] - sigma_a[i])
    sigma_in_E = sigma_in[i] + poids * (sigma_in[i + 1] - sigma_in[i])
    return sigma_t_E, sigma_s_E, sigma_a_E, sigma_in_E


@njit(cache=True)
def Sigma_t_noyaux(M, E, donnees):
    """
    input  : M (numéro du milieu), E (MeV), donnees (tables)
    output : Sigma_t_par_noyau[j] = N_j sigma_t,j(E) (cm^-1), j = position du nucléide dans le
             milieu M (son numéro est get_noyaux_milieu(M, donnees)[0][j])
    """
    numeros_noyaux, densites = get_noyaux_milieu(M, donnees)
    Sigma_t_par_noyau = np.empty(len(numeros_noyaux))
    for j in range(len(numeros_noyaux)):
        sigma_t_E, _, _, _ = sections_noyau(numeros_noyaux[j], E, donnees)
        Sigma_t_par_noyau[j] = densites[j] * sigma_t_E
    return Sigma_t_par_noyau


# --- Exemple : lancement direct du fichier -------------------------------------
if __name__ == "__main__":
    from modele.donnees import charger_donnees, NOMS_MILIEUX
    donnees, noms = charger_donnees()
    for M in range(1, len(NOMS_MILIEUX)):
        for E in (2.0, 2.53e-8):
            Sigma_t_par_noyau = Sigma_t_noyaux(M, E, donnees)
            numeros_noyaux, _ = get_noyaux_milieu(M, donnees)
            Sigma_t_M = Sigma_t_par_noyau.sum()
            parts = ", ".join(f"{noms[n]} {S / Sigma_t_M:.3f}" for n, S in zip(numeros_noyaux, Sigma_t_par_noyau))
            print(f"{NOMS_MILIEUX[M]:8s} E = {E:.2e} MeV  Sigma_t = {Sigma_t_M:.4g} cm^-1  [{parts}]")
