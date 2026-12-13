# Dataset AgroSynth Gen — Comparaison Avant / Après

Tous les chiffres de ce document proviennent exclusivement de [`reports/data_checks.md`](data_checks.md) et des archives vérifiées du dépôt.

## 1. Tableau comparatif Avant / Après / Pourquoi

| Dimension | Avant (état initial / pilote) | Après (état audité et corrigé) | Pourquoi ce changement était indispensable |
|---|---|---|---|
| **Corpus PlantVillage (6 classes)** | **9 350** images brutes, sans contrôle indépendant reproduit localement des quasi-doublons sur 8 orientations. | **9 316** images dédupliquées intra-classe (**34 doublons retirés** : 14 doublons exacts de pixels + 20 quasi-doublons pHash $\le 4$ sur 8 orientations $D_4$). | Empêcher qu'une même feuille (ou sa rotation/symétrie) apparaisse à la fois dans Train et dans Val/Test. |
| **Étanchéité des partitions** | Risque non vérifié sur 8 orientations et sur les sources natives complètes ; script de sélection original absent. | **0 doublon exact**, **0 chevauchement `group_id`** et **0 paire pHash $\le 4$** (1 et 8 orientations, 128 px et natif) entre Train, Val et Test, et entre PlantVillage (9 350 brutes) et PlantDoc (597). | Garantir une évaluation sans fuite de données conformément à `agent.md` §4.1. |
| **Résolution des images StyleGAN2-ADA** | `archives/train_rebuilt.zip` (et pilote Baseline A) construit par **agrandissement Lanczos $128 \to 256$** (MAE mesurée = **8,17 / 255** en moyenne sur 30 images par rapport aux pixels natifs, min `1,93`, max `23,53`). | **`data/train_256.zip`** (900 images, 150/classe) et **`data/val_256.zip`** (450 images, 75/classe) exportés directement depuis les sources natives **`256×256` RGB** (**0 agrandissement**). | L'agrandissement $128 \to 256$ détruit les textures foliaires haute fréquence et biaise le générateur et le détecteur Inception. |
| **Traçabilité et empreintes** | Archive Train exacte du pilote (`ff4e29ec...`) introuvable ; manifeste sans empreintes SHA-256 par fichier. | Manifeste reconstruit [`reports/dataset_manifest.csv`](dataset_manifest.csv) (2 397 lignes avec SHA-256) ; `data/train_256.zip` vérifié (`SHA-256: 82bb09fce86bcf8f178ad8c414e8166719e5fe50bfbdc40de4c38d8189d39013`, 177 427 034 octets) et `data/val_256.zip` vérifié (`SHA-256: 72aaec5fccbb09771d7f7bd833dedc6ae8992b16df86985c529bf933fffbe68f`, 88 713 584 octets). | Empêcher toute confusion d'archive sur Colab (vérification SHA-256 bloquante avant entraînement). |
| **Pool d'entraînement disponible** | Seul le sous-ensemble équilibré de 900 images (150/classe) était documenté sans liste des autres images admissibles. | Train actuel conservé intact (**900 images** = rareté simulée) + liste complète des **8 406 clusters globaux admissibles** hors Val/Test dans [`reports/train_full_admissible.csv`](train_full_admissible.csv) (0 fuite vérifiée). | Préserver la reproductibilité du régime de rareté simulée tout en gardant la possibilité d'entraîner sur le corpus complet admissible sans fuite. |
| **Test externe PlantDoc** | 597 images livrées incluant des doublons internes non identifiés à la source. | Mêmes 6 classes vérifiées (0 divergence sur la table des labels) ; **1 doublon exact inter-classes** (`tomato_V8.jpg`) exclu de l'évaluation (**595 images évaluées**) ; 5 autres paires inter-classes à `pHash = 0` documentées. | Éviter de fausser les scores externes avec des pixels identiques portant deux diagnostics contradictoires. |

## 2. Effectifs avant / après par classe

| ID | Classe (`configs/classes.yaml`) | PlantVillage brut | Après dédup. (8 orient.) | Doublons retirés | Train natif 256 | Val natif 256 | Test (128 intact) | Train complet admissible | PlantDoc livré (évalué) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | `Tomato_Bacterial_Spot` | 2 127 | 2 116 | −11 | 150 | 75 | 75 | 1 963 | 107 (106) |
| 1 | `Tomato_Early_Blight` | 1 000 | 1 000 | 0 | 150 | 75 | 75 | 848 | 84 (84) |
| 2 | `Tomato_Healthy` | 1 591 | 1 578 | −13 *(6 exacts)* | 150 | 75 | 75 | 1 428 | 63 (63) |
| 3 | `Tomato_Late_Blight` | 1 909 | 1 900 | −9 *(8 exacts)* | 150 | 75 | 75 | 1 750 | 107 (107) |
| 4 | `Tomato_Leaf_Mold` | 952 | 951 | −1 | 150 | 75 | 75 | 800 | 91 (91) |
| 5 | `Tomato_Septoria_Leaf_Spot` | 1 771 | 1 771 | 0 | 150 | 75 | 75 | 1 617 | 145 (144) |
| — | **Total** | **9 350** | **9 316** | **−34** | **900** | **450** | **450** | **8 406** | **597 (595)** |

## 3. Comparaison visuelle Avant (128 agrandie) / Après (256 native)

La figure [`reports/dataset_before_after.png`](dataset_before_after.png) présente à gauche la réduction par classe de `9 350` à `9 316` images, et à droite une même feuille de `Tomato_Early_Blight` (`00000/img00000194.png`) tirée de `archives/train_rebuilt.zip` (agrandie `128→256`) puis de `data/train_256.zip` (native `256×256`), accompagnée d'un zoom `112×112` et de la carte de différence absolue amplifiée `×5` (MAE sur cette image : **12,46 / 255** ; MAE moyenne sur 30 images : **8,17 / 255**). Les contours de nervures et de lésions nécrotiques perdus par l'agrandissement sont directement visibles dans la carte de différence.

![Comparaison avant / après du dataset AgroSynth Gen](dataset_before_after.png)
