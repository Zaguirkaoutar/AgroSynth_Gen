# Classification CPU appariée — E1, E2 et E3

Douze checkpoints ont été entraînés avec LeafCNN, AdamW, taux 0,002, batch 32, huit époques et les seeds 42, 123 et 2024. Le meilleur checkpoint par accuracy sur Val est conservé, avec le premier en cas d’égalité. E1 utilise le Train réel. E2 ajoute retournement horizontal et variation de luminosité. Les E3 introduisent respectivement 5 et 10 PNG du pilote par classe dans le réservoir Train de 150 vrais par classe. Les quatre conditions effectuent 900 tirages sans remise par époque dans leur réservoir, pour le même nombre de pas. Les effectifs synthétiques du réservoir sont 30 et 60, soit **3,33 % et 6,67 % de l’effectif réel**.

Un premier lancement s’est arrêté après E1/E2, les quotas E3 excédant les 10 fichiers disponibles par classe. Les quotas du lot complet ont été fixés d’après cet inventaire avant de produire les scores Test et PlantDoc. Le lanceur vérifie maintenant toutes les sélections avant de lancer les entraînements et inscrit les conditions attendues dans le dossier de run.

### Test PlantVillage (450 images)

Résultats en pourcentage, moyenne ± écart-type entre les trois seeds. L’IC 95 % du macro-F1 est calculé avec 1 000 tirages bootstrap par groupe, appariés entre conditions. Cet IC décrit l’incertitude d’échantillonnage conditionnelle aux trois modèles, distincte de l’écart-type entre seeds.

| Condition | Accuracy | Précision macro | Rappel macro | F1 macro | IC 95 % F1 |
|---|---:|---:|---:|---:|---:|
| E1 | 79,70 ± 2,69 | 81,46 ± 2,15 | 79,70 ± 2,69 | **79,49 ± 2,70** | [76,54 ; 82,37] |
| E2 | 77,19 ± 3,15 | 82,24 ± 2,55 | 77,19 ± 3,15 | 76,77 ± 4,08 | [73,76 ; 79,42] |
| E3, 5/classe | 79,56 ± 3,45 | 80,68 ± 2,51 | 79,56 ± 3,45 | 79,34 ± 3,43 | [76,04 ; 82,21] |
| E3, 10/classe | 75,04 ± 3,83 | 77,43 ± 2,28 | 75,04 ± 3,83 | 75,03 ± 3,79 | [71,79 ; 78,13] |

Le macro-F1 moyen à 5 images par classe reste proche d’E1. Les 10 images par classe donnent une baisse descriptive de **4,46 points**. Ces essais utilisent un GAN à 1,008 kimg, des PNG saturés et une fraction synthétique faible. Ils ne permettent pas de conclure sur des images GAN mûres, sur le filtrage C, ni sur un effet causal de la qualité des images. Les IC du tableau portent sur chaque condition, sans test d’une différence.

[Configurations, historiques et sélections](../outputs/classification_cpu_paired/) · [Métriques, IC et matrices](../outputs/classification_cpu_paired_complete/metrics.json) · [Prédictions par seed](../outputs/classification_cpu_paired_complete/predictions.csv)

```powershell
python -B scripts/train_classifier.py --output outputs/classification_cpu_paired --synthetic diagnostic_comparison/G_ema
python -B scripts/evaluate.py --run outputs/classification_cpu_paired --output outputs/classification_cpu_paired_complete
```
