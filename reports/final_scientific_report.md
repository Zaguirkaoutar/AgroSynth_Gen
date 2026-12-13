# AgroSynth — résultats de la validation exploratoire

## Compléments de validation

Les mesures FID, KID et LPIPS sont désormais disponibles pour le pilote A, avec un contrôle réel–réel Train. Le FID du pilote de faible effectif classe G_ema devant G (419,92 contre 455,84), malgré **82,48 %** de pixels PNG aux extrêmes pour G_ema. Le résultat doit être lu avec l’inspection visuelle et ne valide pas la qualité des symptômes. Improved B a passé un pas CPU ciblé avec le vrai auxiliaire et des copies mémoire du snapshot A. Cela laisse ouverte la stabilité GPU. [Qualité](fid_kid_lpips_evaluation.md) · [Comparaison A/B](gan_ab_comparison.md)

Le lot filtré renforcé de G_ema ne retient aucune image. E3-F reste bloquée faute de couverture. L’évaluation des modèles E1/E2/E3 a été reproduite à l’octet avec les checkpoints archivés. [Filtrage](filtering_c_evaluation.md) · [Validation statistique](statistical_validation.md)

## Résultats des expériences exploratoires initiales

L’expérience CPU a comparé quatre conditions sur les mêmes partitions et trois seeds. Le macro-F1 Test PlantVillage atteint **79,49 %** pour le réel seul, **76,77 %** avec l’augmentation classique, **79,34 %** avec 5 images synthétiques par classe et **75,03 %** avec 10. Sur PlantDoc il est compris entre **10,34 % et 11,62 %**. Ces runs montrent une généralisation externe faible et aucun gain descriptif du synthétique sur Test dans les conditions essayées. Les mesures ne constituent pas un test confirmatoire d’amélioration et ne couvrent qu’un lot pilote A fortement saturé.

| Volet | Preuve disponible | Limite principale |
|---|---|---|
| Données | Décodage et reproduction des 2 397 PNG depuis les deux archives publiques, contrôles d’indépendance sur groupes et hashes, exports des quatre partitions | Le ZIP Train exact du pilote reste introuvable. Deux labels PlantDoc contradictoires pour les mêmes pixels, cas exclus de l’évaluation externe. |
| A | Régénération des PNG et contrôle reproductible CPU. Écrêtage de 88,50 % sur le sous-lot G_ema de six images | Qualité et diversité sémantique insuffisantes pour une validation confirmatoire. |
| B | Classificateur réel entraîné sur Train, gradient fini et non nul jusqu’aux images, dry-run | Entraînement et stabilité sur T4, FID/KID et comparaison A/B encore ouverts. |
| C | 11 PNG acceptés sur 60, issus de trois classes seulement. Seuils calibrés sur Val | Lot filtré sans couverture équilibrée, donc aucune E3 filtrée. La distance de voisinage dépend de LeafCNN. |
| Classification | 12 checkpoints, mesures Test et PlantDoc, courbes Val, IC bootstrap et matrices | Les E3 utilisent les sorties du pilote avant filtrage aux faibles quotas disponibles. |

Les scores négatifs sont conservés. Une conclusion sur B ou sur le bénéfice du filtrage exige des runs GAN appariés, des lots A/B/C équilibrés, des proportions synthétiques figées et une mesure de diversité associée à une inspection des voisins réels. Les valeurs FID/KID/LPIPS du nouveau contrôle concernent uniquement le pilote A. La prochaine comparaison doit conserver les métriques et prédictions de ce run sans réutiliser PlantDoc pour le réglage.

[Données](data_validation.md) · [A](baseline_a_evaluation.md) · [B](improved_b_evaluation.md) · [C](filtering_c_evaluation.md) · [Classification](classification_experiments.md) · [PlantDoc](plantdoc_evaluation.md) · [Protocole](validation_plan.md)
