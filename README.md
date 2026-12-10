# Simulation Monte Carlo du transport de neutrons dans une cavité (MATH-H410)

Voici mon projet pour le cours MATH-H410 *Monte Carlo Methods* (ULB, 2026-2027) — Adrien Willermain.

Les méthodes (flowcharts, pseudo-codes, formules) sont décrites dans le rapport.

## Installation

Python 3 avec `numpy`, `numba` et `matplotlib` :

```
pip install numpy numba matplotlib
```

## Utilisation

Depuis le dossier `code/` :

```
python main.py                  # paramètres en tête de main.py (N = 1e7 histoires, tâche « global »)
python main.py 1e6 cible        # N histoires par configuration, puis la tâche
```

Tâches : `cible` (1a), `detecteur` (1b), `fer` (1c), `global` (1a, 1b et 1c, 5 configurations), `spectre`.
Les résultats s'affichent dans le terminal et les figures dans des fenêtres : rien n'est écrit sur le disque.
La réduction de variance (capture implicite + roulette russe, espérance au détecteur, longueur de trace dans la
cible, splitting dans la porte) s'active ou se désactive en tête de `main.py` (tout à `False` : analogique).

Durée indicative : environ 1 min pour $10^6$ histoires par configuration.

Outils (depuis `code/`) :
```
python outils/balayage_W0.py         # efficacité en fonction du seuil W_0 de la roulette russe
python outils/balayage_tranches.py   # efficacité de 1b en fonction du nombre de tranches de la porte
python outils/trajectoires.py        # trajets de quelques neutrons sur la géométrie
```

`trajectoires.py` classe les histoires analogiques de deux configurations (sans sphère, sphère de 14.5 cm) :
capture dans la cible, entrée dans le détecteur D, absorption dans le fer. Il rejoue ensuite quelques histoires
de chaque catégorie et écrit leurs trajets dans `outils/trajectoires.html` (environ 1 min ; seul fichier écrit,
dans le dossier du projet). Ouvrir ce fichier dans un navigateur, par exemple sous Windows :
```
start outils\trajectoires.html
```

## Organisation

```
code/
  main.py         paramètres et lancement des configurations de la tâche choisie
  algorithmes/    algorithmes 1 à 6 (source, transport, collision, thermique, élastique, inélastique)
                  et réduction de variance
  modele/         données nucléaires et milieux, sections efficaces, géométrie
  simulation/     une histoire et N histoires, moyennes et incertitudes, affichage
  outils/         balayages des réglages de la réduction de variance, visualisation des trajectoires (page HTML)
data/             sections efficaces ENDF/B-VIII.0 (JANIS, OECD/NEA), voir data/README.txt
```
