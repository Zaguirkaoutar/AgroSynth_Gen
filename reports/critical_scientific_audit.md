# AgroSynth — audit critique avant validation scientifique finale

## Conclusion

Les résultats exploratoires sont cohérents avec leurs artefacts. Sur Test PlantVillage, **5 images synthétiques par classe ne donnent pas de gain moyen observable** et **10 images par classe réduisent le macro-F1 de 4,46 points**, avec une baisse pour chacune des trois seeds. L’effet de ce lot de PNG ne peut pas être séparé, dans l’expérience actuelle, de la réduction des présentations d’images réelles à budget de pas constant. Sur PlantDoc, le macro-F1 reste faible dans toutes les conditions. Le filtre actuel ne fournit aucun quota équilibré. Les résultats ne valident ni la qualité des images GAN, ni Improved B, ni un bénéfice de l’augmentation synthétique.

## 1. Intégrité des expériences et des statistiques

- **12 entraînements vérifiés.** Les quatre conditions ont un checkpoint et un historique pour les seeds 42, 123 et 2024. Les checkpoints déclarent LeafCNN v1, les six mêmes classes et une entrée 64 × 64. Les historiques contiennent chacun huit époques et concordent avec celui stocké dans le checkpoint. Le maximum d’accuracy Val, avec le premier maximum en cas d’égalité, concorde avec les douze sélections.
- **Configuration commune.** Le lanceur charge Train et Val de la même livraison, puis applique selon la condition l’augmentation classique ou le lot synthétique. Les réglages communs archivés sont AdamW, LR 0,002, batch 32 et 900 tirages sans remise par époque, soit 29 pas par époque. E1 et E2 présentent chacun les 900 images réelles par époque. E3 tire ses 900 observations d’un réservoir mixte de 930 ou 960 fichiers, ce qui réduit le nombre de présentations réelles. Les checkpoints sont choisis sur Val et peuvent correspondre à des époques différentes. Les listes d’images effectivement tirées à chaque époque et les empreintes des fichiers réels au moment du run ne sont pas archivées.
- **Chronologie des quotas.** Les fichiers de sélection contiennent exactement 5 ou 10 PNG distincts par classe pour chaque seed. À 10, le lot de 60 PNG est commun aux trois seeds. L’échec du premier lancement à 15 images par classe et la nouvelle configuration à 5/10 concordent avec la disponibilité de 10 PNG par classe. La configuration du lot complet est datée du 10 décembre 2026 à 14:08:28 UTC, son dernier checkpoint de 14:15:53 UTC et l’export complet de 14:18:43 UTC. Le code établit les sélections avant entraînement et l’étape de métriques vient après la présence des checkpoints. Les traces disponibles soutiennent la fixation préalable aux **scores produits par ce pipeline**. Elles ne constituent pas un historique inviolable de toute consultation possible de Test.
- **12 540 prédictions.** Les clés partition–condition–seed–chemin sont uniques. Chaque modèle a 450 observations Test et 595 PlantDoc. Les vérités du CSV correspondent aux métadonnées et les mêmes chemins sont évalués pour chaque condition. Une réinférence CPU indépendante des 12 checkpoints reproduit **12 540 prédictions sur 12 540**. L’export intermédiaire ne contenait que la dernière seed de chaque condition. L’analyse utilise l’export complet.
- **Recalcul indépendant.** À partir du CSV, les matrices de confusion, accuracy, précision macro, rappel macro, F1 macro, F1 par classe, moyennes et écarts-types échantillonnaux concordent avec le JSON. Les IC publiés ont été reproduits avec 1 000 tirages de groupes, graine 42, et les tableaux publiés concordent à l’arrondi. Test compte 450 groupes et PlantDoc nettoyé 590 groupes. Le bootstrap rééchantillonne les groupes observés avec les mêmes tirages pour tous les modèles. Il quantifie l’incertitude d’échantillonnage **conditionnelle aux checkpoints**, tandis que les trois seeds donnent une indication limitée de la variabilité entre entraînements.

Sources : [configuration et historiques](../outputs/classification_cpu_paired/) · [prédictions complètes](../outputs/classification_cpu_paired_complete/predictions.csv) · [métriques](../outputs/classification_cpu_paired_complete/metrics.json) · [code d’entraînement](../src/classifier/experiments.py).

## 2. E3 et augmentation classique

Les IC ci-dessous sont ceux des **différences appariées** de macro-F1 en points, recalculées en soustrayant E1 sur chacun des tirages communs. Ils ne constituent pas des tests confirmatoires et n’incluent pas de nouveaux entraînements.

| Condition vs E1 sur Test | Δ seed 42 | Δ seed 123 | Δ seed 2024 | Δ moyen | IC 95 % apparié |
|---|---:|---:|---:|---:|---:|
| E2 classique | −4,18 | −0,23 | −3,76 | −2,72 | [−5,19 ; −0,36] |
| E3, 5/classe | +6,22 | −0,91 | −5,75 | −0,15 | [−2,48 ; +2,34] |
| E3, 10/classe | −5,77 | −3,60 | −4,01 | −4,46 | [−6,95 ; −2,07] |

- **E3 à 5/classe.** La proximité des moyennes (79,34 % contre 79,49 %) masque des effets de sens opposés et ne démontre pas une équivalence. Le lot constitue seulement 30 fichiers sur 930. Dans les trois sous-lots, le filtre C aurait retenu 7, 6 et 4 images sur 30. Une exposition faible à des signaux utiles et nuisibles est plausible, sans attribution confirmée.
- **E3 à 10/classe.** Les six classes perdent du F1 sur Test. Les plus fortes baisses sont Early Blight (**−7,47** points), Septoria (**−7,02**) et Late Blight (**−5,96**). Le lot saturé, les 49 rejets de C et la diminution des présentations d’images réelles sont des facteurs candidats. Le classificateur qui sert au filtre n’est pas une vérité terrain. Ce protocole ne permet pas d’isoler un effet de dose indépendant de la qualité, du réservoir et de la sélection sur Val.
- **E2.** Sur Test, la précision macro monte de 81,46 à 82,24 %, alors que le macro-F1 baisse, principalement pour Early Blight (**−9,56** points de F1) et Septoria (**−9,65**). Sur PlantDoc, le Δ moyen de macro-F1 est **−0,20 point**, IC apparié **[−1,63 ; +1,26]**. Ces résultats n’établissent pas de bénéfice pour les retournements et variations de luminosité testés. L’ordre des mini-batches et l’augmentation partagent le même générateur aléatoire dans E2. Séparer leurs flux lors du prochain essai isolerait mieux la transformation.

Un prochain protocole doit comparer à la fois un **budget de pas constant** et une **exposition réelle constante**. Pour cette seconde analyse, prévoir un témoin qui reçoit un nombre égal de pas supplémentaires sur du réel. Croiser les quotas avec des lots synthétiques contrôlés, enregistrer les images réellement tirées, figer le critère primaire et les comparaisons avant l’évaluation finale.

## 3. PlantDoc

L’ordre numérique suit le YAML : Bacterial Spot, Early Blight, Healthy, Late Blight, Leaf Mold et Septoria Leaf Spot. Les vérités du CSV, les classes déclarées des poids et le mapping de la livraison concordent. Le dossier source PlantDoc « Tomato leaf » est interprété comme sain par le projet. Cette convention et la justesse des diagnostics des feuilles ne sont pas établies par le contrôle des chemins.

Les fichiers `Tomato_Bacterial_Spot_plantdoc_0007.png` et `Tomato_Septoria_Leaf_Spot_plantdoc_0136.png` ont les mêmes pixels RGB 128 × 128. La lecture visuelle montre des feuilles sur fond bleu avec plusieurs plages de couleur. Elle ne permet pas d’arbitrer les deux labels. Leur exclusion est défendable et les effectifs évalués sont **106, 84, 63, 107, 91, 144**. Les labels et fichiers originaux restent intacts.

Les matrices montrent un biais de prédiction vers **Late Blight**, de **54,90 %** de toutes les prédictions E1 à **67,06 %** dans E3 à 5/classe, pour **17,98 %** des vérités externes. Les rappels E1 les plus faibles sont Bacterial Spot **0,31 %**, Leaf Mold **2,20 %** et Healthy **4,23 %**. Les erreurs E1 vers Late Blight incluent 233 Septoria, 172 Bacterial Spot, 160 Early Blight et 155 Leaf Mold, comptées sur trois seeds. Les valeurs restent cohérentes avec une forte concentration des prédictions. Un tirage uniforme à six classes donne une accuracy attendue de **16,67 %** et un macro-F1 de population d’environ **16,41 %** sur les proportions observées. Prédire toujours la classe majoritaire Septoria donne **24,20 % d’accuracy** et **6,50 % de macro-F1**. Les résultats observés (accuracy 16,86–18,43 %, macro-F1 10,34–11,62 %) n’indiquent donc pas un décalage d’indices à eux seuls.

Le code applique le même décodage RGB, la même division par 255 et la même interpolation bilinéaire à 64 × 64. Les PNG livrés, examinés avant cette mise à l’échelle, présentent des moyennes RGB différentes (Train **114,85 / 118,74 / 107,74**, Test **113,15 / 117,19 / 106,08**, PlantDoc livré **114,14 / 135,03 / 91,27**, moyenne sur les 597 fichiers). Les écarts-types moyens intra-image sont aussi plus élevés dans PlantDoc. Ces indices confirment une différence de distribution des pixels. Le rôle du fond, de la scène, des symptômes et de l’annotation reste à examiner sans régler de paramètres sur cet ensemble externe.

## 4. Filtrage C et protocole filtré

Les 60 fichiers sont valides au regard du filtre. Le seuil de confiance est **0,59510** et la distance minimale à Train **0,21664**, tous deux calculés sur Val. **48** images sont rejetées pour désaccord de classe et **2** pour confiance insuffisante, avec **un** recouvrement. Aucun rejet n’est attribué à la proximité Train ou au doublonnage selon les seuils et les descripteurs évalués. Cette absence de signal ne suffit pas à exclure une mémorisation.

| Classe demandée | Confiance médiane de la classe prédite | Acceptées / 10 |
|---|---:|---:|
| Bacterial Spot | 0,98650 | 0 |
| Early Blight | 0,99999 | 0 |
| Healthy | 1,00000 | 0 |
| Late Blight | 0,99531 | 7 |
| Leaf Mold | 0,99975 | 2 |
| Septoria Leaf Spot | 1,00000 | 2 |

La confiance est celle de la classe **prédite**, et non la probabilité de la classe demandée. Par exemple, les dix Early Blight sont prédits Late Blight avec une confiance élevée. Un seuil global de confiance peut donc renforcer un biais de classe. Les trois classes à zéro rendent impossible un quota positif équilibré sur le stock actuel.

Pour une E3 filtrée, figer sur **Val** des seuils par classe, avec une calibration et un minimum d’effectifs corrects déclarés. Prévoir un statut « couverture insuffisante » si la calibration d’une classe manque. Utiliser un filtre de validité visuelle et d’écrêtage indépendant, une revue de cohérence en aveugle et un descripteur de mémorisation complémentaire. Sur-générer à seeds fixées dans les classes déficitaires puis sélectionner uniquement parmi les candidats qui passent. En cas de quota non atteint, réduire le quota **pour toutes les classes** avant l’évaluation ou reporter l’expérience. Comparer un lot filtré à un témoin non filtré tiré du **même réservoir**, de mêmes taille et répartition, ainsi qu’à E1/E2. Archiver le taux de refus et les dénominateurs par classe. Aucun entraînement filtré n’a été lancé.

## 5. Baseline A et Improved B

La réinférence CPU FP32 du snapshot `000001`, seed latente 42, six classes, ψ 0,7 et bruit constant, retrouve **348 015 pixels écrêtés sur 393 216 pour G_ema**, soit **88,50479 %**. Avec les mêmes entrées, G donne **1 962 sur 393 216**, soit **0,499 %**. Le test compte un pixel dès qu’au moins un canal de `127,5*x+128` dépasse [0,255] avant export. Le lot distinct de 60 images archive **82,36 %** pour G_ema et **1,21 %** pour G.

Les grilles inspectées montrent des aplats rouges et magenta chez G_ema et des teintes plus vertes et nuancées chez G. Les deux restent flous et les nervures ou symptômes ne sont pas identifiables de façon fiable. La MAE intra-classe de **54,21 sur 255** pour G_ema contre **24,61** pour G indique une variation de pixels, largement sensible aux couleurs. Elle ne démontre pas une diversité de formes ou de symptômes. Aucun FID, KID ni LPIPS n’a été produit. Les audits antérieurs situent le défaut final dans la synthèse de G_ema et documentent sa présence dès l’état initial. Une EMA lente est plausible pour la persistance du défaut, sans établir l’origine du biais initial.

Sur T4, commencer par la comparaison **en inférence uniquement** des mêmes checkpoints et latents, en FP32 forcé puis en précision mixte native, avec synchronisation CUDA et échauffement si les temps sont comparés. Ensuite, après autorisation de l’entraînement, comparer A et B avec le même ZIP Train vérifié, commit NVlabs, correctif et versions CUDA, mêmes seeds 42/123/2024, réglages ADA/R1/EMA, budget, snapshots, latents, labels et troncature. Geler le classificateur auxiliaire pour B, vérifier la stabilité et l’échelle de ses gradients sur T4, fixer le coefficient sur Val et évaluer la cohérence avec un évaluateur distinct de celui optimisé par B. Publier les métriques de qualité, diversité et mémorisation et les grilles appariées de chaque seed, y compris les résultats négatifs. La preuve actuelle pour B se limite au dry-run et au gradient CPU du vrai auxiliaire vers les images.

[Grilles G et G_ema](../diagnostic_comparison/comparaison.png) · [Mesures 60 latents](../diagnostic_comparison/mesures.json) · [Détail C](../outputs/filter_c_pilot/filter_report.csv) · [Contrôle Improved B](improved_b_evaluation.md).
