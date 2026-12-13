# Filtrage C — pilote Baseline A

## Contrôle renforcé

Une variante ajoute le **P99 des pixels PNG avec au moins un canal à 0 ou 255** dans Val redimensionné en 256 × 256, soit **2,3704 %**. Les seuils existants de classe, confiance et distance ont été conservés. Ce signal vise les aplats, et peut aussi signaler des blancs ou noirs légitimes. Il ne remplace pas un contrôle visuel. Le seuil est une règle exploratoire, qui n’a pas été réglée sur Test ou PlantDoc.

| Images du pilote | Filtre historique | Filtre avec garde de qualité |
|---|---:|---:|
| G_ema, 60 | 11, trois classes | **0**, 60 signalées pour extrêmes |
| G, 60 | 5, trois classes | **3**, deux Late Blight et une Early Blight |

Les motifs se recouvrent. Pour G, le filtre renforcé relève 49 désaccords de classe, 34 confiances insuffisantes et 12 dépassements du seuil d’extrêmes. Le lot G est un diagnostic distinct et n’est pas utilisé pour se substituer à G_ema. Le quota de cinq images par classe n’est disponible sur aucun lot. E3-F s’arrête lors de la vérification de couverture et ne produit ni checkpoint ni score. [Filtre G](../outputs/autonomous_completion/filter_g/) · [Filtre G, garde qualité](../outputs/autonomous_completion/filter_g_quality/) · [Filtre G_ema, garde qualité](../outputs/autonomous_completion/filter_ema_quality/)

## Évaluation historique

Le filtre a examiné 60 PNG G_ema du pilote (10 par classe, ψ 0,7). Le seuil de confiance **0,59510** provient du 10e percentile des prédictions correctes sur Val. La distance minimale **0,21664** est le 5e percentile des distances Val vers le plus proche Train en représentation LeafCNN L2 normalisée. Le filtre vérifie le format, l’accord de classe, la confiance, la distance et les doublons pixels/pHash de Train et du lot accepté.

**11 images acceptées sur 60** : 7 Late Blight, 2 Leaf Mold, 2 Septoria Leaf Spot. Les trois autres classes n’ont aucune image acceptée. Les motifs, qui peuvent se recouvrir, comptent 48 désaccords de classe et 2 scores trop faibles. Aucun rejet pour image invalide, doublon ou proximité Train sous les seuils choisis. La distance au plus proche Train varie de **0,729 à 0,892**, médiane **0,808**. Cette mesure dépend de l’extracteur et ne démontre pas l’absence de mémorisation.

Le lot filtré ne permet pas une E3 équilibrée. Les E3 exploratoires portent donc sur le lot pilote **avant filtrage**. Les PNG retenus, les voisins et les motifs sont conservés dans [outputs/filter_c_pilot](../outputs/filter_c_pilot/).

```powershell
python -B scripts/filter_images.py --checkpoint outputs/classification_cpu_exploratory/E1_42.pt --input diagnostic_comparison/G_ema --output outputs/filter_c_pilot
```
