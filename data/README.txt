Microscopic cross sections - source: JANIS Web (OECD/NEA), ENDF/B-VIII.0 library, incident neutrons, MF=3
Downloaded on 25/11/2026.

Format of each file <nuclide>_MT<n>.csv: two columns, E_eV (energy in eV), sigma_barn (cross section in barn).
Energy grid specific to each nuclide (identical for the MTs of the same nuclide): interpolate (lin-lin or log-log) to evaluate sigma(E).

MT=1   : total
MT=2   : elastic scattering
MT=102 : radiative capture (n,gamma)
MT=107 : (n,alpha) - provided only for B-10 (dominant absorption of borated polyethylene)

Nuclides:
- Polyethylene C2H4: H1, C12, C13
- Boron (5 % borated polyethylene): B10, B11
- Natural cadmium: Cd106, Cd108, Cd110, Cd111, Cd112, Cd113, Cd114, Cd116 (weight by the isotopic abundances)
- Iron (door): Fe54, Fe56, Fe57, Fe58 (weight by the isotopic abundances)
- Target: W186

Note: free-atom cross sections at 0 K (no thermal scattering S(alpha,beta) for H in polyethylene).
