"""
Algorithm 3 : Collision.

Choix du noyau heurté puis de la réaction, par inversion de deux lois discrètes.
- Noyau  : p_j = Sigma_t^j(E) / Sigma_t^M(E),  Sigma_t^j = N_j sigma_t,j(E) ;
           premier k tel que F_{k-1} <= xi1 < F_k,  F_k = sum_{j<=k} p_j,  F_0 = 0.
- Réaction sur le noyau k : r dans {a, s, in} (dans cet ordre),
           p_r = sigma_r,k / (sigma_a,k + sigma_s,k + sigma_in,k) ;  F_{r-1} <= xi2 < F_r.
  sigma_a = MT102 (+ MT107 pour B-10) ; sigma_in = sigma_t - sigma_s - sigma_a, calculé aux
  points de grille au chargement et mis à 0 s'il est < TAU sigma_t (bruit d'arrondi des tables
  ~1e-6 sigma_t, de signe aléatoire), puis interpolé comme les autres (table sigma_in_tab).
Jamais appelé dans le vide (Algorithm 2 : s = inf).
Suite dans le main : a -> fin de l'histoire (capture comptée si W-186) ; s -> thermique (Algo 4)
si E < E_c, sinon élastique (Algo 5) ; in -> inélastique (Algo 6).
"""
if __name__ == "__main__":      # lancement direct du fichier (bouton Run) : rendre le dossier code/ importable
    import os as _os, sys as _sys
    _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

from numba import njit

from algorithmes.source import rng
from modele.sections import Sigma_t_noyaux, sections_noyau
from modele.donnees import get_noyaux_milieu

ABS, ELAS, INEL = 0, 1, 2           # numéros des réactions a, s, in
NOMS_REACTIONS = ["absorption", "élastique", "inélastique"]


@njit(cache=True)
def choix_noyau(M, E, donnees):
    """
    Première moitié de l'Algorithm 3 (aussi utilisée seule avec la capture implicite).
    input  : M (numéro du milieu, pas VIDE), E (MeV), donnees (tables)
    output : n = numéro du nucléide heurté (indice dans `noms`), tiré avec p_j = Sigma_t^j / Sigma_t^M
    """
    Sigma_t_par_noyau = Sigma_t_noyaux(M, E, donnees)    # Sigma_t^j(E), j = position du noyau dans M
    nb_noyaux = len(Sigma_t_par_noyau)
    Sigma_t_M = 0.0
    for j in range(nb_noyaux):
        Sigma_t_M += Sigma_t_par_noyau[j]
    xi1 = rng()
    F = 0.0                                         # F_0 = 0
    j_choisi = nb_noyaux - 1                        # sécurité : dernier noyau si xi1 >= F_n (arrondi)
    for j in range(nb_noyaux):
        F += Sigma_t_par_noyau[j] / Sigma_t_M       # F_j = sum_{i<=j} p_i
        if xi1 < F:                                 # F_{j-1} <= xi1 < F_j
            j_choisi = j
            break
    numeros_noyaux, _ = get_noyaux_milieu(M, donnees)
    return numeros_noyaux[j_choisi]                 # position dans M -> numéro global du nucléide


@njit(cache=True)
def collision(M, E, donnees):
    """
    input  : M (numéro du milieu, pas VIDE), E (MeV), donnees (tables)
    output : (n, r)  n = numéro du nucléide heurté (indice dans `noms`), r = ABS / ELAS / INEL
    """
    n = choix_noyau(M, E, donnees)                  # --- Choix du noyau ---

    # --- Choix de la réaction ---
    sigma_t, sigma_s, sigma_a, sigma_in = sections_noyau(n, E, donnees)  # sigma_in nettoyé (TAU)
    somme = sigma_a + sigma_s + sigma_in            # normalisation : sum_r p_r = 1
    xi2 = rng()
    if xi2 < sigma_a / somme:
        r = ABS
    elif xi2 < (sigma_a + sigma_s) / somme:
        r = ELAS
    else:
        r = INEL
    return n, r


# --- Exemple : lancement direct du fichier -------------------------------------
if __name__ == "__main__":
    from modele.donnees import charger_donnees, NOMS_MILIEUX, PE_BORE, FE, W186
    from algorithmes.source import init_rng
    donnees, noms = charger_donnees()
    init_rng(1)
    for M, E in ((PE_BORE, 2.53e-8), (FE, 2.0), (W186, 18.84e-6)):
        tirages = [collision(M, E, donnees) for _ in range(5)]
        print(f"{NOMS_MILIEUX[M]:8s} E = {E:.3g} MeV : " +
              ", ".join(f"{noms[n]}/{NOMS_REACTIONS[r]}" for n, r in tirages))
