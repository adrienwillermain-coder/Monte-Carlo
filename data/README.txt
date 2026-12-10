Sections efficaces microscopiques - source : JANIS Web (OECD/NEA), bibliotheque ENDF/B-VIII.0, neutrons incidents, MF=3
Telechargees le 25/11/2026.

Format de chaque fichier <noyau>_MT<n>.csv : deux colonnes, E_eV (energie en eV), sigma_barn (section efficace en barn).
Grille d'energie propre a chaque noyau (identique pour les MT d'un meme noyau) : interpoler (lin-lin ou log-log) pour evaluer sigma(E).

MT=1   : totale
MT=2   : diffusion elastique
MT=102 : capture radiative (n,gamma)
MT=107 : (n,alpha) - fourni seulement pour B-10 (absorption dominante du polyethylene bore)

Noyaux :
- Polyethylene C2H4 : H1, C12, C13
- Bore (polyethylene bore 5 %) : B10, B11
- Cadmium naturel : Cd106, Cd108, Cd110, Cd111, Cd112, Cd113, Cd114, Cd116 (ponderer par les abondances isotopiques)
- Fer (trappe) : Fe54, Fe56, Fe57, Fe58 (ponderer par les abondances isotopiques)
- Cible : W186

Remarque : sections efficaces d'atomes libres a 0 K (pas de diffusion thermique S(alpha,beta) pour H dans le polyethylene).
