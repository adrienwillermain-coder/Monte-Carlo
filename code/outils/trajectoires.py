"""
Visualisation pédagogique : trajets des neutrons, histoire par histoire -> trajectoires.html

Lancer : python trajectoires.py   puis ouvrir trajectoires.html dans un navigateur.

Principe : chaque histoire h a sa propre graine (SEED0 + h). Un premier passage rapide (suivre_neutron, comme
le main) classe les histoires (capture dans la cible ? entrée dans D ? absorption dans le fer ?) ;
on rejoue ensuite les histoires choisies avec la même graine, en enregistrant chaque événement
(tracer = même boucle que suivre_neutron, plus l'enregistrement). Les fausses frontières (M' = M) sont retirées.
"""
if __name__ == "__main__":      # lancement direct du fichier (bouton Run) : rendre le dossier code/ importable
    import os as _os, sys as _sys
    _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

import os, json, math, time
import numpy as np
from numba import njit

from modele.donnees import charger_donnees, NOMS_MILIEUX, DET, TUE
from algorithmes.source import construire_table_F, sample_source, init_rng
from algorithmes.transport import transport
from algorithmes.collision import collision, ABS, ELAS
from algorithmes.thermique import thermique, E_C
from algorithmes.elastique import elastique
from algorithmes.inelastique import inelastique
from modele.geometrie import dist_to_frontiere, milieu, disques, cercles, RECTANGLES, X_LINES, Y_LINES, R_EXT_SET4, EPS
from simulation.histoire import suivre_neutron

# types d'événements enregistrés
SOURCE, ELAS_, THERM_, INEL_, ABS_, FRONT, ENTREE_D, PERDU = 0, 1, 2, 3, 4, 5, 6, 7
NMAX = 200_000            # points enregistrés au plus par histoire
SEED0 = 1000

CONFIGS = [("Sans sphère", None, 500_000), ("Sphère R4", R_EXT_SET4[-1], 1_000_000)]   # (nom, R_ext, histoires classées)
N_HASARD, N_PAR_CAT = 200, 40


@njit(cache=True)
def tracer(x, y, E, phi, donnees, disques_config, cercles_config, rectangles, x_lines, y_lines, points):
    """Même boucle que suivre_neutron (simulation/histoire.py) ; points[k] = (x, y, E après l'événement, type, milieu, nucléide)."""
    k = 0
    M = milieu(x, y, disques_config, rectangles)
    points[k, 0], points[k, 1], points[k, 2], points[k, 3], points[k, 4], points[k, 5] = x, y, E, SOURCE, M, -1
    k += 1
    while k < points.shape[0]:
        s = transport(M, E, donnees)
        d = dist_to_frontiere(x, y, phi, x_lines, y_lines, cercles_config)
        if s < d:
            x += s * math.cos(phi)
            y += s * math.sin(phi)
            n, r = collision(M, E, donnees)
            if r == ABS:
                t = ABS_
            elif r == ELAS:
                if E < E_C:
                    E, phi = thermique()
                    t = THERM_
                else:
                    E, phi = elastique(n, E, phi, donnees)
                    t = ELAS_
            else:
                E, phi = inelastique(n, E, phi, donnees)
                t = INEL_
            points[k, 0], points[k, 1], points[k, 2], points[k, 3], points[k, 4], points[k, 5] = x, y, E, t, M, n
            k += 1
            if r == ABS:
                return k
        else:
            x += d * math.cos(phi)
            y += d * math.sin(phi)
            M = milieu(x + EPS * math.cos(phi), y + EPS * math.sin(phi), disques_config, rectangles)
            t = PERDU if M == TUE else (ENTREE_D if M == DET else FRONT)
            points[k, 0], points[k, 1], points[k, 2], points[k, 3], points[k, 4], points[k, 5] = x, y, E, t, M, -1
            k += 1
            if M == TUE:
                return k
    return k


@njit(cache=True)
def classer(N, seed0, table_E, table_F, donnees, disques_config, cercles_config, rectangles, x_lines, y_lines):
    """flags[h] = (capture dans la cible, entrée dans D, absorption dans le fer) pour l'histoire de graine seed0 + h."""
    flags = np.zeros((N, 3), dtype=np.int8)
    N_tr = 20
    scores_tranches = np.zeros(N_tr)
    pile = np.zeros((10, 7))
    bilan_histoire = np.zeros(4, dtype=np.int64)
    spectre_histoire = np.zeros(1)
    for h in range(N):
        init_rng(seed0 + h)
        (x, y), E, phi = sample_source(table_E, table_F)
        scores_tranches[:] = 0.0
        bilan_histoire[:] = 0
        # mode analogique : pas de capture implicite, ni d'espérance dans D, ni de longueur de trace, ni de splitting
        score_cible, score_D, nb_evenements, nb_collisions, nc, ncop = suivre_neutron(
            x, y, E, phi, donnees, disques_config, cercles_config, rectangles, x_lines, y_lines,
            0.5, N_tr, 10_000_000, scores_tranches, False, False, 0.2, False,
            False, 4, pile, bilan_histoire, False, spectre_histoire)
        flags[h, 0] = score_cible > 0
        flags[h, 1] = score_D > 0
        flags[h, 2] = scores_tranches.sum() > 0          # absorption dans le fer
    return flags


@njit(cache=True)
def rejouer(h, seed0, table_E, table_F, donnees, disques_config, cercles_config, rectangles, x_lines, y_lines, points):
    init_rng(seed0 + h)
    (x, y), E, phi = sample_source(table_E, table_F)
    return tracer(x, y, E, phi, donnees, disques_config, cercles_config, rectangles, x_lines, y_lines, points)


def histoire_json(h, points, k):
    """Liste compacte des événements ; retire les fausses frontières (milieu inchangé)."""
    L, M_prec = [], None
    for i in range(k):
        x, y, E, t, M, n = points[i]
        t, M, n = int(t), int(M), int(n)
        if t == FRONT and M == M_prec:
            continue
        L.append([round(x, 5), round(y, 5), float(f"{E:.5g}"), t, M, n])
        M_prec = M
    return {"h": int(h), "p": L}


def main():
    donnees, noms = charger_donnees()
    table_E, table_F = construire_table_F()
    points = np.zeros((NMAX, 6))
    data = {"milieux": NOMS_MILIEUX, "noyaux": noms, "rects": RECTANGLES.tolist(), "configs": []}
    for nom, R_ext, N in CONFIGS:
        disques_config, cercles_config = disques(R_ext), cercles(R_ext)
        t0 = time.perf_counter()
        flags = classer(N, SEED0, table_E, table_F, donnees, disques_config, cercles_config, RECTANGLES, X_LINES, Y_LINES)
        print(f"{nom} : {N} histoires classées en {time.perf_counter() - t0:.0f} s ; "
              f"cible {flags[:, 0].sum()}, D {flags[:, 1].sum()}, fer {flags[:, 2].sum()}")
        cats = {"Au hasard": list(range(N_HASARD)),
                "Capture dans la cible": list(np.nonzero(flags[:, 0])[0][:N_PAR_CAT]),
                "Entrée dans le détecteur D": list(np.nonzero(flags[:, 1])[0][:N_PAR_CAT]),
                "Absorption dans le fer": list(np.nonzero(flags[:, 2])[0][:N_PAR_CAT])}
        cfg = {"nom": nom, "disques": disques_config.tolist(), "N_classees": N,
               "comptes": {"Capture dans la cible": int(flags[:, 0].sum()),
                           "Entrée dans le détecteur D": int(flags[:, 1].sum()),
                           "Absorption dans le fer": int(flags[:, 2].sum())},
               "cats": {}}
        for c, hs in cats.items():
            cfg["cats"][c] = [histoire_json(h, points, rejouer(h, SEED0, table_E, table_F, donnees, disques_config, cercles_config, RECTANGLES,
                                                               X_LINES, Y_LINES, points)) for h in hs]
        data["configs"].append(cfg)
    dossier = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(dossier, "trajectoires_modele.html"), encoding="utf-8") as f:
        html = f.read().replace("/*DONNEES*/null", json.dumps(data, separators=(",", ":")))
    sortie = os.path.join(dossier, "trajectoires.html")
    with open(sortie, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"-> {sortie} ({os.path.getsize(sortie) / 1e6:.1f} Mo)")


if __name__ == "__main__":
    main()
