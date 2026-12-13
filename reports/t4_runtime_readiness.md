# B2 — Préparation locale du runtime T4

**DONE pour la préparation locale. NOT TESTED pour le nouveau runtime T4.**

| Contrôle | Résultat |
|---|---|
| Dry-run Baseline A local sur une copie temporaire | PASS, sortie normale avant entraînement |
| Seed, budget du dry-run, batch | 42, 1 kimg, 16 |
| Optimisation G et D, R1 | Adam à 0,0015 pour les deux réseaux, gamma 10 |
| Données | 900 images, 256 × 256, conditionnement activé |
| Cadence des snapshots A/B | 125 ticks de 4 kimg, soit environ 500 kimg, avec sauvegardes NVlabs au premier tick et à la fin |
| Export R1 | PASS sur les statistiques archivées du pilote |
| CUDA, extensions et FP32/FP16 natif sur le nouveau runtime | NOT TESTED |

Le budget des configurations A et B reste à 1 000 kimg. Le dry-run déclare quatre résolutions FP16, sans exécuter de calcul GPU. [Journal du dry-run](baseline_a_local_dry_run.log).

L’export trace `Loss/r1_penalty` et `Loss/D/reg`, en ignorant les statistiques sans observation. Sur le pilote historique, la pénalité R1 brute vaut 0,000200 à 0,016 kimg et 0,000602 à 1,008 kimg. Ces valeurs proviennent du pilote historique, configuré avec gamma 1. [Données](b2_historical_pilot_curves/losses.csv) · [Graphique](b2_historical_pilot_curves/losses.png).

Le poste local utilise PyTorch CPU. La référence historique de 65,65 s/kimg donne environ 18 h 14 par seed et 54 h 43 pour trois seeds en série, hors surcoûts. Le prochain contrôle sur T4 devra mesurer CUDA, les extensions, le gradient R1 + ADA et la comparaison FP32/FP16 avant de recalibrer ce temps.
