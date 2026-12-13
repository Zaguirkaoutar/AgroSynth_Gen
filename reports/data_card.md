# Data Card - AgroSynth Gen

- Sources : PlantVillage (Kaggle, `emmarex/plantdisease`), PlantDoc (GitHub, `pratikkayal/PlantDoc-Dataset`)
- Résolution : `128×128` PNG RGB uint8 (livraison initiale conservée intacte) ; export `256×256` natif sans agrandissement pour StyleGAN2-ADA (`data/processed_256/` et `data/train_256.zip`, issu directement des images natives `256×256` de PlantVillage). Normalisation faite au chargement.
- Seed du split : 42
- Déduplication : pHash 64 bits (`imagehash.phash` sur 8 orientations $D_4$, seuil Hamming ≤ 4), 1 image gardée par groupe. Reproduite à l'image près sur les 9 350 images natives PlantVillage des 6 classes (**9 316** images uniques intra-classe).
- Split par classe : **Train 150 / Val 75 / Test 75** — **rareté simulée** : le plafond de 150 images/classe en Train est un sous-échantillonnage équilibré volontaire destiné à simuler un régime de rareté des données (le train complet admissible hors groupes Val/Test est recensé séparément dans `reports/train_full_admissible.csv` : **8 406** clusters globaux / **8 416** images uniques intra-classe).
- Provenance et manifeste : le **script de sélection original est absent** du dépôt ; en conséquence, un **manifeste reconstruit** (`reports/dataset_manifest.csv`, 2 397 lignes avec empreintes SHA-256, `group_id` et chemins sources natifs vérifiés pixel par pixel) fait foi pour la traçabilité sans modifier ni les PNG 128 ni le split.
- PlantDoc : test externe uniquement (jamais utilisé pour entraîner ni pour choisir les paramètres).
- **Licences à vérifier** : les licences exactes et conditions de redistribution de PlantVillage (`emmarex/plantdisease` sur Kaggle) et de PlantDoc (`pratikkayal/PlantDoc-Dataset` sur GitHub, images issues du web) n'ont pas encore fait l'objet d'une vérification juridique formelle et doivent être confirmées sur les pages officielles des deux jeux de données avant toute redistribution.

## Contrôle indépendant de la livraison locale

Les 2 397 fichiers référencés se décodent en PNG RGB 128 × 128 et les identifiants suivent `configs/classes.yaml`. Les 900 images PlantVillage Train, les 450 Val et les 450 Test restent dans leurs partitions livrées. Les 597 images PlantDoc sont externes. Une paire PlantDoc possède les mêmes pixels avec deux labels différents (`Tomato_Bacterial_Spot_plantdoc_0007.png` et `Tomato_Septoria_Leaf_Spot_plantdoc_0136.png`, issues du fichier amont `tomato_V8.jpg` dupliqué dans deux dossiers PlantDoc) et ses deux lignes sont signalées dans l’audit. L’évaluation externe les exclut explicitement sans modifier la livraison.

Les deux archives sources publiques ont été retrouvées (`outputs/autonomous_completion/raw_candidate_PlantVillage.zip` et `raw_candidate_PlantDoc.zip`). Les 2 397 images livrées ont été reproduites pixel par pixel par recadrage centré Lanczos `128×128` sans rotation EXIF, en suivant les affectations existantes. Le script/notebook de sélection historique reste absent : le manifeste a donc été reconstruit et audité dans [reports/dataset_manifest.csv](dataset_manifest.csv) et [reports/data_checks.md](data_checks.md). Les nombres avant et après déduplication ci-dessous concordent exactement avec la réexécution du pHash 64 bits sur 8 orientations (Hamming ≤ 4) sur les 9 350 images natives PlantVillage.

| Classe | PV brut | Corrompues | Après dédup | Train | Val | Test | PlantDoc (après dédup) |
|---|---|---|---|---|---|---|---|
| Tomato_Bacterial_Spot | 2127 | 0 | 2116 | 150 | 75 | 75 | 107 |
| Tomato_Early_Blight | 1000 | 0 | 1000 | 150 | 75 | 75 | 84 |
| Tomato_Healthy | 1591 | 0 | 1578 | 150 | 75 | 75 | 63 |
| Tomato_Late_Blight | 1909 | 0 | 1900 | 150 | 75 | 75 | 107 |
| Tomato_Leaf_Mold | 952 | 0 | 951 | 150 | 75 | 75 | 91 |
| Tomato_Septoria_Leaf_Spot | 1771 | 0 | 1771 | 150 | 75 | 75 | 145 |
