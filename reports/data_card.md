# Data Card — AgroSynth Gen (Nawal)

## 1. Sources et périmètre

| Jeu de données | Source | Usage | Classes retenues |
|---|---|---|---|
| **PlantVillage** | [Kaggle : emmarex/plantdisease](https://www.kaggle.com/datasets/emmarex/plantdisease) | Entraînement (`train`), validation (`val`), test interne (`test`) | 6 classes de tomate |
| **PlantDoc** | [GitHub : pratikkayal/PlantDoc-Dataset](https://github.com/pratikkayal/PlantDoc-Dataset) | **Test externe uniquement** (`external_plantdoc`) | 6 classes de tomate |

> **Règle d'indépendance externe :** PlantDoc (dossiers `train/` et `test/` du dépôt GitHub réunis pour le test externe) n'est jamais utilisé pour entraîner le générateur, le classifieur auxiliaire, ni pour choisir les hyperparamètres ou seuils de filtrage.

### Correspondance canonique des 6 labels

| Indice | Classe canonique | Dossier PlantVillage | Dossier PlantDoc |
|---:|---|---|---|
| `0` | `Tomato_Bacterial_Spot` | `Tomato_Bacterial_spot` | `Tomato leaf bacterial spot` |
| `1` | `Tomato_Early_Blight` | `Tomato_Early_blight` | `Tomato Early blight leaf` |
| `2` | `Tomato_Healthy` | `Tomato_healthy` | `Tomato leaf` |
| `3` | `Tomato_Late_Blight` | `Tomato_Late_blight` | `Tomato leaf late blight` |
| `4` | `Tomato_Leaf_Mold` | `Tomato_Leaf_Mold` | `Tomato mold leaf` |
| `5` | `Tomato_Septoria_Leaf_Spot` | `Tomato_Septoria_leaf_spot` | `Tomato Septoria leaf spot` |

La correspondance est vérifiée automatiquement entre `data/class_names.json`, `data/metadata.csv`, `data/train/dataset.json` et les manifestes `data/train.csv`, `data/val.csv`, `data/test.csv`, `data/external_plantdoc.csv` (`0` incohérence sur les 2 397 images).

---

## 2. Contrôles de déduplication et d'absence de fuite

- **Images corrompues :** vérification d'ouverture RGB et taille minimale (`>= 32 px`). `0` image corrompue détectée dans PlantVillage comme dans PlantDoc.
- **Déduplication perceptuelle (pHash) :** hachage 64 bits calculé sur les **8 orientations diédrales** (rotations 0°/90°/180°/270° + symétries), regroupement par composantes connexes au seuil de Hamming `<= 4`, **1 seule image conservée par groupe** (`group_id`).
- **Gel des partitions avant sous-échantillonnage (`seed = 42`) :**
  1. Sur les images PlantVillage dédupliquées de chaque classe, les partitions `test` (75/classe) et `val` (75/classe) sont figées en premier, et l'ensemble des images restantes forme le pool `Train complet admissible`.
  2. Le scénario actif `Train (150)` (`train.csv`) et l'extension éventuelle `Train (300)` sont des préfixes stricts de ce pool figé (`Train_150 ⊂ Train_300 ⊂ Train_complet`), sans jamais modifier `val` ni `test`.
- **Résultats de l'audit sur le jeu 128×128 vérifié (`scripts/audit_data.py` -> `reports/audit_resume.json`) :**
  - `0` groupe pHash partagé entre partitions PlantVillage.
  - `0` doublon exact SHA-256 ou pHash entre partitions, ni entre PlantVillage et PlantDoc.
  - Distance de Hamming minimale (8 orientations) entre partitions PlantVillage :
    - `train` vs `val` : **6** (`0` paire `<= 4`)
    - `train` vs `test` : **6** (`0` paire `<= 4`)
    - `val` vs `test` : **6** (`0` paire `<= 4`)
  - Distance de Hamming minimale (8 orientations) entre **PlantVillage (1 800 images)** et **PlantDoc (597 images)** : **8** (`0` paire `<= 4`), confirmant l'indépendance du test externe.

---

## 3. Effectifs par classe, justification de rareté simulée (150) et extension (300)

| Classe | PV brut | Corrompues | PV après dédup | Train actif | Extension 300 | Train complet admissible | Val (figé) | Test (figé) | PlantDoc (après dédup) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Tomato_Bacterial_Spot` | 2 127 | 0 | 2 116 | 150 | 300 | 1 966 | 75 | 75 | 107 |
| `Tomato_Early_Blight` | 1 000 | 0 | 1 000 | 150 | 300 | 850 | 75 | 75 | 84 |
| `Tomato_Healthy` | 1 591 | 0 | 1 578 | 150 | 300 | 1 428 | 75 | 75 | 63 |
| `Tomato_Late_Blight` | 1 909 | 0 | 1 900 | 150 | 300 | 1 750 | 75 | 75 | 107 |
| `Tomato_Leaf_Mold` | 952 | 0 | 951 | 150 | 300 | 801 | 75 | 75 | 91 |
| `Tomato_Septoria_Leaf_Spot` | 1 771 | 0 | 1 771 | 150 | 300 | 1 621 | 75 | 75 | 145 |
| **Total** | **9 350** | **0** | **9 316** | **900** | **1 800** | **8 416** | **450** | **450** | **597** |

### Justification des 150 images/classe (rareté simulée) et du scénario 300 images/classe
- **Pourquoi 150 images par classe en Train :**
  1. Sur PlantVillage complet (`801` à `1 966` images admissibles par classe après réserve `Val + Test`), un classifieur supervisé sature déjà avec les seules données réelles, masquant l'effet d'une augmentation synthétique.
  2. Le sous-échantillonnage équilibré à **150 images/classe** (900 au total) simule un régime réaliste de **maladie rare / collecte terrain coûteuse**, tout en restant dans la plage où StyleGAN2-ADA apprend sans surapprentissage grâce à l'augmentation adaptative du discriminateur (ADA).
  3. L'effectif identique par classe élimine le biais de déséquilibre entre maladies.
- **Train complet admissible et extension à 300 images/classe :**
  - Après retrait des 150 images réservées (`75 Val + 75 Test`), la plus petite classe (`Tomato_Leaf_Mold`) dispose encore de **801 images** admissibles (`8 416` au total).
  - Le scénario à **300 images/classe** (`1 800` images Train) est donc réalisable sur les 6 classes sans toucher à `Val` ni `Test`, et reste prévu comme extension contrôlée via `scripts/prepare_data.py` (`train_300.csv` / `train_full.csv`).

---

## 4. Résolutions (128 et 256 px), lésions, cadrage et arrière-plans

- **Format de sortie :** PNG RGB uint8 `[0, 255]`, sans normalisation préalable dans les fichiers (StyleGAN2-ADA convertit vers `[-1, 1]`, les classifieurs normalisent à la volée).
- **Résolutions préparées :**
  - L'archive actuelle du dépôt contient le jeu **128×128** (`data/train`, `data/val`, `data/test`, `data/external_plantdoc`).
  - `scripts/prepare_data.py` prépare désormais **128×128 et 256×256 directement depuis les images brutes d'origine** (sans suréchantillonnage `128 -> 256`) avec des partitions et noms de fichiers identiques pour la comparaison de résolution de Hajar. Il enregistre aussi les dimensions natives (`orig_width`, `orig_height`, `orig_aspect_ratio`) dans `reports/resolutions_origine.csv` lors de l'exécution sur les sources brutes.
  - Les images PlantVillage natives sont au format carré **256×256** (aucun recadrage de perte pour 256×256, sous-échantillonnage Lanczos pur pour 128×128) ; les images PlantDoc ont des résolutions et ratios variables issus du terrain.
- **Contrôle des lésions, du cadrage et des arrière-plans (`reports/controle_visuel_train.png`, `reports/controle_visuel_plantdoc.png`, `reports/controle_fonds_cadrage.png`, `reports/stats_fonds_cadrage.csv`) :**
  - **Arrière-plans :** PlantVillage présente des feuilles isolées sur fond de laboratoire relativement uniforme (pixels verts en bordure : **2,7 % à 8,0 %**, écart-type bordure `27,3–39,9`) avec des teintes/ombres propres à certaines classes (ombres portées marquées sur `Tomato_Healthy`, fond plus clair `148,2` sur `Tomato_Septoria_Leaf_Spot`, teinte bleutée sur `Tomato_Leaf_Mold`). À l'inverse, PlantDoc présente des scènes complexes en conditions réelles (**47,5 % à 69,6 %** de pixels verts aux bords, écart-type `52,3–55,4`), avec plusieurs feuilles, tiges, mains, terre, voire un fruit de tomate ou un filigrane texte sur quelques clichés.
  - **Cadrage :** `ImageOps.fit` réalise un recadrage centré carré. Sur PlantVillage (feuille centrée, `center_green_frac` `0,633–0,930`), les lésions restent dans le cadre ; sur les photos PlantDoc non carrées ou multi-feuilles, le recadrage centré peut rogner des lésions périphériques.
  - **Lésions à 128×128 vs 256×256 :** les grandes nécroses (`Tomato_Late_Blight`, `Tomato_Early_Blight`) restent bien visibles à 128×128, tandis que les petites ponctuations (`Tomato_Bacterial_Spot`, `Tomato_Septoria_Leaf_Spot`) perdent en finesse de texture, justifiant le test comparatif à 256×256.

---

## 5. Reproductibilité et manifestes disponibles

- **Manifestes figés dans `data/` et `data/metadata/` :**
  - `data/metadata.csv` : index complet actif (2 397 lignes, `image_name`, `classe`, `label`, `split`, `source`, `original_file`, `phash`, `group_id`).
  - `data/train.csv` (900), `data/val.csv` (450), `data/test.csv` (450), `data/external_plantdoc.csv` (597).
  - `data/class_names.json` et `data/train/dataset.json` (format StyleGAN2-ADA).
- **Reproduire la préparation complète (128×128 et 256×256 + `train_300.csv` / `train_full.csv` + `resolutions_origine.csv`) depuis les sources brutes (Kaggle) :**
```bash
pip install imagehash pyyaml
git clone https://github.com/pratikkayal/PlantDoc-Dataset.git
python scripts/prepare_data.py --config configs/base.yaml \
  --pv-root /kaggle/input/datasets/emmarex/plantdisease/PlantVillage \
  --pd-root PlantDoc-Dataset \
  --out-dir /kaggle/working/data \
  --reports-dir /kaggle/working/reports \
  --sizes 128 256 --make-zips
```
- **Auditer un dossier déjà préparé :**
```bash
python scripts/audit_data.py --data-dir data --reports-dir reports
```

---

## 6. Limites identifiées

1. **Biais de fond et d'éclairage dans PlantVillage :** les classifieurs risquent d'exploiter la couleur ou l'ombre du fond plutôt que les lésions, ce qui limite la généralisation sur PlantDoc.
2. **Faible taille de PlantDoc (63 à 145 images/classe) :** les métriques externes auront des intervalles de confiance larges ; la classe `Tomato leaf` regroupe parfois des plantes entières ou fonds blancs.
3. **Seuil pHash (`Hamming <= 4`) :** supprime les quasi-doublons stricts (rotations/symétries incluses), mais pas deux photographies prises sous un angle différent de la même feuille.
4. **Regroupement `train + test` de PlantDoc :** utilisé uniquement en évaluation externe globale (sans aucune fuite vers l'entraînement), documenté pour la traçabilité.
5. **Recadrage centré (`ImageOps.fit`) :** adapté à PlantVillage (carré et centré), mais peut couper des symptômes situés près des bords sur des images PlantDoc non carrées.
6. **Licences :** vérifier les conditions d'utilisation sur les pages sources (PlantVillage Kaggle et PlantDoc GitHub) avant toute redistribution publique.
