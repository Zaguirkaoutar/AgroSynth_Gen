# Audit initial AgroSynth

## Périmètre et état du dépôt

Audit effectué sur `feature/stylegan-training` à `f4892c3`. La copie locale de `main` était en retard de onze commits sur la référence locale `origin/main`. Le README, les configurations GAN et un test avaient déjà des modifications. L’index contenait la Data Card, les figures et les échantillons de préparation. Les diagnostics Baseline A existants font partie des éléments à conserver.

Ont été consultés le README, les dépendances et la configuration pytest, les YAML, les lanceurs, les modules GAN, les points d’entrée des autres étapes, les tests, la documentation Colab, les rapports et les artefacts du pilote. Le répertoire `notebooks/` ne contenait que son marqueur et le clone NVlabs local était propre au commit `d72cc7d041b42ec8e806021a205ed9349f87c6a4`.

## Résultats avant correction

| Étape | État constaté |
|---|---|
| Données | `data/metadata.csv` contient 900 Train, 450 Val et 450 Test PlantVillage, et 597 PlantDoc externes. Aucun pHash exact ni groupe livré n’apparaît dans deux partitions PlantVillage. Les 900 lignes de `data/splits/train.csv` correspondent exactement au Train des métadonnées. Les 900 fichiers Train se décodent en RGB 128 × 128 et l’ordre des identifiants correspond à `configs/classes.yaml`. Ce contrôle ne refait pas la recherche de quasi-doublons sur les données brutes. |
| Prétraitement | La Data Card décrit le nettoyage, le pHash et la partition. `scripts/prepare_data.py` est un point d’entrée factice sur cette branche et dans la référence locale `origin/main`. Les partitions Val/Test existent dans les métadonnées, sans CSV dédiés au contrat commun. La reproduction de bout en bout dépend de Nawal. |
| Baseline A | Préparation Train, conditionnement 256 px, reprise native, génération EMA et export des courbes existent. Le répertoire local du bundle par défaut renvoie un refus d’accès. Le pilote archivé T4 a traité 1 008 images, seed 42, batch 16, sans FID. Le diagnostic a établi l’écrêtage dès l’initialisation et la persistance dans l’EMA. Les contributions b32/b256 et l’effet de seed ont été mesurés sur CPU. La précision mixte native T4 reste à vérifier. |
| Improved B | Le lanceur, la perte différentiable et le comparateur A/B existent. Le test initial valide le gradient avec un classificateur factice. Le vrai paquet auxiliaire, son poids et son contrat de prétraitement restent à livrer par Kaoutar. |
| Génération | Le script officiel de l’équipe dispose déjà de seeds, de la troncature, du choix de classe et de la création exclusive des PNG. Il exige CUDA, dépend du chemin absolu du Train enregistré dans le run et ne contrôle pas la correspondance entre la variante du snapshot et le YAML de sortie. |
| Filtrage et évaluation | Les scripts de classification, filtrage et évaluation sont des points d’entrée factices. Aucun résultat E1/E2/E3, filtrage C ou test externe mesuré n’a été trouvé sur cette branche. |

Le premier pytest local a donné deux succès et une erreur de permissions du répertoire temporaire Windows. Une relance avec un répertoire temporaire dédié a donné **3 tests réussis**. Aucun entraînement n’a été lancé pendant l’audit.
