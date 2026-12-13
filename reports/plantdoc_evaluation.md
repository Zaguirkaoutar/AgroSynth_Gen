# Évaluation externe PlantDoc

Les labels des six classes de la livraison ont été vérifiés contre `configs/classes.yaml`. PlantDoc n’a servi ni à l’entraînement, ni au choix du checkpoint ou des seuils. Aucun doublon exact ou pHash à distance ≤ 4 ne relie PlantDoc aux autres partitions selon le contrôle effectué. Cela ne prouve pas l’indépendance par plante ou par source photographique.

Le protocole conserve 595 images sur 597, après exclusion des deux entrées aux pixels identiques portant des labels différents. Les données et le CSV externe ont été conservés. Le même prétraitement RGB 64 × 64 et les mêmes checkpoints que pour Test sont appliqués. Le bootstrap utilise 590 groupes après regroupement des paires pHash proches restantes.

| Condition | Accuracy | Précision macro | Rappel macro | F1 macro | IC 95 % F1 |
|---|---:|---:|---:|---:|---:|
| E1 | 17,09 ± 0,93 | 13,68 ± 0,63 | 16,21 ± 0,62 | 11,05 ± 0,05 | [9,20 ; 13,00] |
| E2 | 17,82 ± 1,94 | 15,58 ± 3,45 | 17,83 ± 0,92 | 10,85 ± 1,01 | [9,02 ; 12,76] |
| E3, 5/classe | 16,86 ± 1,93 | 13,36 ± 3,09 | 16,14 ± 1,80 | 10,34 ± 1,96 | [8,57 ; 12,21] |
| E3, 10/classe | 18,43 ± 0,76 | 13,59 ± 1,37 | 17,26 ± 0,68 | 11,62 ± 2,54 | [9,74 ; 13,50] |

Pour E1, les rappels par classe dans l’ordre du YAML sont **0,31 %, 21,03 %, 4,23 %, 57,01 %, 2,20 % et 12,50 %**. Sur les trois seeds, les quatre erreurs les plus fréquentes sont quatre classes prédites comme Late Blight : Septoria (233), Bacterial Spot (172), Early Blight (160) et Leaf Mold (155). Ces nombres comptent des prédictions répétées du même jeu sur trois modèles. Le contraste avec Test PlantVillage indique une faible généralisation externe. Des écarts d’acquisition, de fond et de labellisation sont des pistes, dont la contribution n’a pas été isolée.

Les matrices de confusion par seed, les métriques par classe, les IC et les deux fichiers exclus figurent dans [metrics.json](../outputs/classification_cpu_paired_complete/metrics.json). Les erreurs individuelles sont dans [predictions.csv](../outputs/classification_cpu_paired_complete/predictions.csv). La commande d’évaluation est fournie dans le [rapport de classification](classification_experiments.md).
