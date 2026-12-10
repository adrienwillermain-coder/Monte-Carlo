"""
Réduction de variance : capture implicite et roulette russe (flowchart_VR).

Capture implicite (remplace la 2e moitié de l'Algorithm 3, après choix_noyau) : sur le noyau k,
  p_a = sigma_a,k / (sigma_a,k + sigma_s,k + sigma_in,k)   (même normalisation que l'Algorithm 3) ;
  part absorbée (comptée en espérance)  = W p_a ;   nouveau poids  W <- W (1 - p_a) ;
  réaction tirée parmi {s, in} seulement : s si xi < sigma_s,k / (sigma_s,k + sigma_in,k), sinon in.
  Sans biais : P_analogique(k, s) W = (Sigma_t^k / Sigma_t) (1 - p_a) sigma_s,k / (sigma_s,k + sigma_in,k) W.
  Cible W-186 : sigma_a = sigma_(n,gamma) (MT102 seul), donc la part absorbée est la capture (n, gamma).
Longueur de trace dans la cible (cours, slides 31-33) : à chaque vol dans la cible (W-186), de longueur
  l = s (vol terminé par une collision) ou l = d (vol terminé sur une frontière, milieu d'avant la frontière),
  tally W Sigma_a(E) l, Sigma_a = sum_i N_i sigma_a,i (cm^-1) ; E[sum Sigma_a l] = int_V Sigma_a phi dV.
  Remplace le comptage de la cible aux collisions (sinon compté deux fois).
Splitting et roulette d'importance dans la porte (cours, slides 17-20) : la porte (40 < x < 55, |y| < 20) est
  découpée en n tranches verticales d'importance I_i = 2^i (i = 0 ... n - 1) ; le vide derrière la porte (x > 55,
  |y| < 20, avec D) a l'importance 2^(n - 1) ; ailleurs I = 1. Au passage d'une frontière I -> I' :
  I' > I : m = I'/I copies de poids W/m (m - 1 dans la pile) ; I' < I : survie avec la probabilité I'/I et
  W <- W I/I', sinon tué. E[poids] conservé dans les deux cas.
Roulette russe (cours, slide 18), juste après la capture implicite : si W < W_0, tirer xi ;
  xi < W_0 : survie avec W <- W / W_0 ; sinon le neutron est tué (W = 0). E[W après] = W_0 (W / W_0) = W.
"""
if __name__ == "__main__":      # lancement direct du fichier (bouton Run) : rendre le dossier code/ importable
    import os as _os, sys as _sys
    _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

from numba import njit

from algorithmes.source import rng
from algorithmes.collision import ELAS, INEL
from modele.sections import sections_noyau
from modele.donnees import get_noyaux_milieu


@njit(cache=True)
def capture_implicite(n, E, poids, donnees):
    """
    input  : n (nucléide heurté, tiré par choix_noyau), E (MeV), poids W avant le choc, donnees (tables)
    output : (poids_apres, r, part_absorbee)  poids_apres = W (1 - p_a) ; r = ELAS / INEL ; part_absorbee = W p_a
    """
    sigma_t, sigma_s, sigma_a, sigma_in = sections_noyau(n, E, donnees)
    somme = sigma_a + sigma_s + sigma_in
    proba_absorption = sigma_a / somme
    part_absorbee = poids * proba_absorption                 # absorption comptée en espérance
    poids_apres = poids * (1.0 - proba_absorption)
    xi = rng()                                               # réaction parmi {s, in}
    if sigma_s + sigma_in <= 0.0 or xi < sigma_s / (sigma_s + sigma_in):
        r = ELAS
    else:
        r = INEL
    return poids_apres, r, part_absorbee


@njit(cache=True)
def roulette_russe(poids, W_0):
    """
    input  : poids W, seuil W_0 (aussi probabilité de survie)
    output : nouveau poids (W si W >= W_0 ; W / W_0 si survie ; 0 si tué)
    """
    if poids >= W_0:
        return poids
    if rng() < W_0:
        return poids / W_0
    return 0.0


@njit(cache=True)
def Sigma_a_milieu(M, E, donnees):
    """Section macroscopique d'absorption du milieu M : Sigma_a^M(E) = sum_i N_i sigma_a,i(E), en cm^-1."""
    numeros_noyaux, densites = get_noyaux_milieu(M, donnees)
    Sigma_a_M = 0.0
    for j in range(len(numeros_noyaux)):
        sigma_t, sigma_s, sigma_a, sigma_in = sections_noyau(numeros_noyaux[j], E, donnees)
        Sigma_a_M += densites[j] * sigma_a
    return Sigma_a_M


@njit(cache=True)
def longueur_trace(poids, M, E, longueur, donnees):
    """
    input  : poids W pendant le vol, milieu M du vol, E (MeV), longueur l du vol dans M (cm), donnees
    output : contribution W Sigma_a^M(E) l au score de la cible
    """
    return poids * Sigma_a_milieu(M, E, donnees) * longueur


X_PORTE, X_FIN_PORTE, Y_PORTE = 40.0, 55.0, 20.0      # porte : 40 < x < 55, |y| < 20 (PE boré puis fer)


@njit(cache=True)
def importance(x, y, n_tranches_porte):
    """Importance I du point (x, y) : 2^i dans la tranche i de la porte, 2^(n-1) derrière la porte, 1 ailleurs."""
    if abs(y) < Y_PORTE and x > X_PORTE:
        if x >= X_FIN_PORTE:
            return 2.0 ** (n_tranches_porte - 1)
        i = int((x - X_PORTE) / ((X_FIN_PORTE - X_PORTE) / n_tranches_porte))
        return 2.0 ** min(i, n_tranches_porte - 1)
    return 1.0


def plans_porte(n_tranches_porte):
    """Abscisses des plans entre les tranches de la porte (fausses frontières), hors des bords x = 40 et x = 55."""
    largeur = (X_FIN_PORTE - X_PORTE) / n_tranches_porte
    return [X_PORTE + i * largeur for i in range(1, n_tranches_porte)]
