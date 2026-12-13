# Vérifications des données — AgroSynth Gen

Date d'exécution : 12 décembre 2026 (UTC).
Périmètre : traitement et audit des données sans aucune modification des PNG `128×128` livrés ni du split existant.

---

## 0. Statut des prérequis et éléments « non fait »

| Élément | Statut | Détail |
|---|---|---|
| Lecture de `agent.md` | **Fait** | Règles scientifiques, structure et contrats vérifiés. |
| Lecture de `reports/remarques_encadrante.pdf` | **Non fait** | Fichier absent de `reports/` et introuvable dans l'ensemble du dépôt. |
| Intégrité des PNG `128×128` et du split | **Fait** | Aucun PNG 128 ni fichier de split modifié (empreintes SHA-256 confirmées identiques avant/après). |
| Reproduction du script de sélection original (Nawal) | **Non fait** | Le script/notebook historique d'échantillonnage aléatoire (seed 42) est absent du dépôt ; le manifeste est donc reconstruit à partir des partitions livrées et vérifié pixel par pixel. |
| Vérification juridique des licences PlantVillage et PlantDoc | **Non fait** | Pages sources officielles Kaggle/GitHub non consultées juridiquement dans cette passe ; à vérifier avant toute redistribution. |
| Revue visuelle humaine exhaustive des quasi-doublons internes | **Non fait** | Les 6 paires `pHash=0` intra-PlantDoc, la paire `pHash=4` intra-PlantDoc (128px, 8 orientations) et les 10 paires inter-classes PlantVillage (`pHash=4` sur les 9 350 brutes) sont listées algorithmiquement ci-dessous sans inspection visuelle systématique. |

### Empreintes de non-modification du split et des métadonnées

| Fichier | SHA-256 (inchangé avant/après) |
|---|---|
| `data/metadata.csv` | `a35e2cc09bb8eeb5be9e2419a06f369b173d005047959473f03cdf6807a4a8b1` |
| `data/class_names.json` | `6f80ace57ad535211ccbae3cbbe7010d8ba627f1026df0dbb6fe4573f92698c8` |
| `data/splits/train.csv` | `15aaa4721608607805837f3d0856dcc4bb1a730bd754d696619a9ddde70285d6` |
| `data/splits/val.csv` | `3645c769b53e301bd6353c3b7ae55c675c5593ef912a98b15eeb798e9ee66eaa` |
| `data/splits/test.csv` | `53cbda292416c59cd6def8206ba002df6493ef62c47d09f02528893498ae1ecb` |

---

## 1. Sources natives, export 256×256 sans agrandissement et `data/train_256.zip`

### Sources natives retrouvées

Les archives brutes ne se trouvaient ni dans `archives/` ni dans `data/raw/` (dossier inexistant), mais sont **déjà présentes** localement dans `outputs/autonomous_completion/` (aucun téléchargement supplémentaire requis) :

| Dataset | Chemin local | Taille (octets) | SHA-256 |
|---|---|---:|---|
| **PlantVillage** (Kaggle `emmarex/plantdisease`) | `outputs/autonomous_completion/raw_candidate_PlantVillage.zip` | 689 512 690 | `31503970274c82dd26ddb1decb8cf3e7d49bc0420b4281b23abc0201bffce097` |
| **PlantDoc** (GitHub `pratikkayal/PlantDoc-Dataset`) | `outputs/autonomous_completion/raw_candidate_PlantDoc.zip` | 984 592 720 | `94e2b99a500a63efbd48923ed48588fbb01f9b1db66a2d3b5c24eed6466da20f` |

> Note sur l'archive Kaggle `raw_candidate_PlantVillage.zip` : elle contient deux arborescences miroirs (`PlantVillage/...` et `plantvillage/PlantVillage/...`). Seule l'arborescence canonique `PlantVillage/...` a été lue afin d'éviter tout double comptage.

### Vérification Train `128×128` et export natif `256×256`

Script reproductible exécuté : `python -B scripts/export_train_256.py`.

* **Dimensions natives des 900 images Train** : **900 / 900** sont nativement en **`256 × 256` RGB**, orientation EXIF **`1`** (aucune rotation EXIF).
* **Agrandissements (upscaling)** : **0 / 900** (aucun redimensionnement appliqué pour l'export `256×256`).
* **Vérification du prétraitement d'origine vers `128×128`** (`ImageOps.fit(native_rgb, (128, 128), Image.Resampling.LANCZOS)`) : **900 / 900** images Train reproduisent **exactement pixel par pixel** les PNG `128×128` de `data/train/`.
* **Export PNG `256×256`** : `data/processed_256/<classe>/<image_name>` (900 fichiers PNG RGB `256×256`, 150 par classe) + `data/processed_256/dataset.json`.
* **Archive StyleGAN2-ADA avec labels** : construite via l'outil officiel `third_party/stylegan2-ada-pytorch/dataset_tool.py` sans `--width`, `--height` ni `--transform` (copie identité des pixels `256×256`) :
  * Chemin : **`data/train_256.zip`** (métadonnées dans `data/train_256_manifest.json`)
  * Taille : **177 427 034 octets**
  * SHA-256 : **`82bb09fce86bcf8f178ad8c414e8166719e5fe50bfbdc40de4c38d8189d39013`**
  * Vérification interne : **900 / 900** images PNG RGB `256×256` aux pixels identiques aux sources natives ; `dataset.json` vérifié avec 150 images par label `0..5`.
  * Vérification chargeur officiel NVlabs (`training.dataset.ImageFolderDataset(use_labels=True)`) : **PASS** (`len = 900`, `image_shape = (3, 256, 256)`, `label_dim = 6`).
* **Écart mesuré par rapport à l'ancien `archives/train_rebuilt.zip`** : contrôle sur 30 images échantillonnées (même ordre des labels). `archives/train_rebuilt.zip` correspond à un agrandissement Lanczos `128→256` (`MAE = 0.0` sur `img00000000.png` vs `128→256`), qui s'écarte des pixels natifs de `data/train_256.zip` d'une **MAE moyenne de 8,17 / 255** (min `1,93`, max `23,53`). `data/train_256.zip` supprime cette dégradation liée à l'agrandissement.

---

## 2. Manifeste reconstruit avec SHA-256

Script reproductible exécuté : `python -B scripts/audit_data_full.py`.

* **Fichier généré** : [`reports/dataset_manifest.csv`](dataset_manifest.csv)
* **Nombre de lignes** : **2 397** (900 `train`, 450 `val`, 450 `test`, 597 `external`)
* **SHA-256 du CSV** : `7f8763ff852a20410c8441e96a17a390e1eeb9d45c23cf2436fad7b9ac50c5cf`
* **Colonnes** : `image, source, classe, split, group_id, sha256` (empreinte fichier du PNG `128×128`), complétées par `pixel_sha256`, `phash_recorded`, `phash_native`, `image_256`, `sha256_256` (pour les 900 Train exportés en `256×256`) et `native_source_path` (chemin exact dans l'archive source vérifié pixel par pixel pour les 2 397 images).
* **Concordance du pHash natif recalculé (`imagehash.phash`) avec la colonne `phash` de `data/metadata.csv`** :
  * PlantVillage : **1 800 / 1 800** correspondances exactes à 0 bit d'écart.
  * PlantDoc : **561 / 597** correspondances exactes à 0 bit d'écart (36 images PlantDoc diffèrent légèrement entre le calcul sur source native non recadrée et le hash enregistré lors de la préparation historique).

---

## 3. Contrôle des doublons (pixels et pHash ≤ 4) et vérification des 6 labels

### 3.1. Doublons et quasi-doublons sur les 2 397 images livrées

Algorithme pHash : DCT-II 2D non normalisée 8×8 sur niveaux de gris `32×32` (Lanczos), seuillée à la médiane (`imagehash.phash`), évaluée en **1 orientation** et sur les **8 orientations diédrales $D_4$** (4 rotations × miroir horizontal), au seuil Hamming ≤ 4.

| Contrôle | PlantVillage ↔ PlantDoc | Train ↔ Val | Train ↔ Test | Val ↔ Test | Intra-Train / Val / Test | Intra-PlantDoc (`external`) |
|---|---:|---:|---:|---:|---:|---:|
| **Hash des pixels (PNG 128)** | **0** | **0** | **0** | **0** | **0** | **1** |
| **Hash des pixels (sources natives)** | **0** | **0** | **0** | **0** | **0** | **1** |
| **Chevauchement `group_id`** | **0** | **0** | **0** | **0** | **0** | **0** |
| **pHash enregistré ≤ 4** | **0** | **0** | **0** | **0** | **0** | **6** |
| **pHash 128px, 1 orientation ≤ 4** | **0** | **0** | **0** | **0** | **0** | **6** |
| **pHash 128px, 8 orientations ≤ 4** | **0** | **0** | **0** | **0** | **0** | **7** |
| **pHash natif, 1 orientation ≤ 4** | **0** | **0** | **0** | **0** | **0** | **6** |
| **pHash natif, 8 orientations ≤ 4** | **0** | **0** | **0** | **0** | **0** | **6** |

> **Résultat clé anti-fuite** : **zéro doublon exact et zéro quasi-doublon (pHash ≤ 4, même sur 8 orientations)** entre **PlantVillage et PlantDoc**, ni entre **Train, Val et Test**. Ce contrôle a également été étendu à l'ensemble des **9 350 images natives PlantVillage vs les 597 images PlantDoc** : **0 doublon exact** et **0 paire pHash ≤ 4 (8 orientations)**.

#### Détail des paires internes détectées dans PlantDoc (`external_plantdoc`)

1. **Doublon exact de pixels (1 paire, labels contradictoires — déjà exclue de l'évaluation externe)** :
   * `Tomato_Bacterial_Spot_plantdoc_0007.png` ↔ `Tomato_Septoria_Leaf_Spot_plantdoc_0136.png` (`distance = 0`, provenant toutes deux du même fichier source amont `tomato_V8.jpg` présent dans deux dossiers différents de `PlantDoc-Dataset`).
2. **Autres quasi-doublons inter-classes à `pHash = 0` (5 paires supplémentaires, en 128px et natif)** :
   * `Tomato_Bacterial_Spot_plantdoc_0044.png` ↔ `Tomato_Septoria_Leaf_Spot_plantdoc_0056.png` (`dist = 0`)
   * `Tomato_Bacterial_Spot_plantdoc_0058.png` ↔ `Tomato_Septoria_Leaf_Spot_plantdoc_0073.png` (`dist = 0`)
   * `Tomato_Early_Blight_plantdoc_0033.png` ↔ `Tomato_Septoria_Leaf_Spot_plantdoc_0053.png` (`dist = 0`)
   * `Tomato_Early_Blight_plantdoc_0045.png` ↔ `Tomato_Septoria_Leaf_Spot_plantdoc_0078.png` (`dist = 0`)
   * `Tomato_Early_Blight_plantdoc_0073.png` ↔ `Tomato_Late_Blight_plantdoc_0105.png` (`dist = 0`)
3. **Quasi-doublon intra-classe supplémentaire détecté uniquement en `128×128` sur 8 orientations (1 paire)** :
   * `Tomato_Late_Blight_plantdoc_0035.png` ↔ `Tomato_Late_Blight_plantdoc_0046.png` (`dist = 4`).
4. **Anomalie de source amont PlantDoc** : `Tomato_Early_Blight_plantdoc_0065.png` correspond au fichier `train/Tomato Early blight leaf/earlyblightpotato.jpg`, qui apparaît aussi à l'identique dans le dossier `test/Potato leaf early blight/` du dépôt PlantDoc original.

### 3.2. Vérification de la table des 6 labels

Cohérence vérifiée à **100 % (0 divergence)** entre `configs/classes.yaml`, `data/class_names.json`, `data/metadata.csv` (2 397 lignes), `data/splits/{train,val,test}.csv`, `data/train/dataset.json`, `data/processed_256/dataset.json` et `data/train_256.zip::dataset.json` :

| ID | Classe (`configs/classes.yaml`) | Dossier PlantVillage | Dossier PlantDoc | Train | Val | Test | PlantDoc |
|---:|---|---|---|---:|---:|---:|---:|
| 0 | `Tomato_Bacterial_Spot` | `PlantVillage/Tomato_Bacterial_spot` | `Tomato leaf bacterial spot` | 150 | 75 | 75 | 107 |
| 1 | `Tomato_Early_Blight` | `PlantVillage/Tomato_Early_blight` | `Tomato Early blight leaf` | 150 | 75 | 75 | 84 |
| 2 | `Tomato_Healthy` | `PlantVillage/Tomato_healthy` | `Tomato leaf` *(interprété sain)* | 150 | 75 | 75 | 63 |
| 3 | `Tomato_Late_Blight` | `PlantVillage/Tomato_Late_blight` | `Tomato leaf late blight` | 150 | 75 | 75 | 107 |
| 4 | `Tomato_Leaf_Mold` | `PlantVillage/Tomato_Leaf_Mold` | `Tomato mold leaf` | 150 | 75 | 75 | 91 |
| 5 | `Tomato_Septoria_Leaf_Spot` | `PlantVillage/Tomato_Septoria_leaf_spot` | `Tomato Septoria leaf spot` | 150 | 75 | 75 | 145 |
| — | **Total** | — | — | **900** | **450** | **450** | **597** *(595 évaluées)* |

---

## 4. Corpus complet PlantVillage (9 350 → 9 316) et Train complet admissible

Les **9 350** images natives PlantVillage des 6 classes sont toutes disponibles, lisibles (0 corrompue) et nativement en **`256×256` RGB** dans `outputs/autonomous_completion/raw_candidate_PlantVillage.zip`.

### Reproduction exacte de la déduplication (9 316) et exclusion des groupes Val/Test

* **Déduplication intra-classe** (doublons exacts + pHash 8 orientations ≤ 4) : reproduit **exactement les 9 316 images** annoncées dans la Data Card, classe par classe.
* **Déduplication globale stricte (intra + inter-classes)** : identifie **10 paires inter-classes** supplémentaires à `pHash = 4` (8 orientations ; 0 paire à distance < 4 et 0 doublon exact inter-classes), ramenant le total à **9 306 clusters globaux**. Parmi ces 10 paires, 1 image inutilisée de `Tomato_Bacterial_Spot` (`...GCREC_Bact.Sp 3409.JPG`) est à distance `pHash = 4` d'une image de `Test` (`Tomato_Early_Blight_test_0067.png`) : le clustering global l'exclut automatiquement du train complet admissible.
* **Exclusion des groupes Val et Test** : les 450 clusters `Val` et les 450 clusters `Test` (0 chevauchement entre eux ni avec `Train`) regroupent **904 images brutes** (les 900 images de Val/Test + 4 quasi-doublons bruts rattachés à leurs groupes), toutes exclues.
* **Liste du Train complet admissible** : [`reports/train_full_admissible.csv`](train_full_admissible.csv) (SHA-256 `4c4dc16b8a66b1a869f52e7ac1a6320764c1c4f3893edfdf775cab1fc39ebc46`), contenant **8 406** représentants uniques (clustering global strict, couvrant 8 446 images brutes, dont **900 / 900** des images du Train actuel).

| Classe | PV brut | Dédup. intra-classe (Data Card) | Val + Test exclus (clusters) | **Train complet admissible (global strict)** | Dont Train actuel |
|---|---:|---:|---:|---:|---:|
| `Tomato_Bacterial_Spot` | 2 127 | 2 116 | 150 | **1 963** | 150 |
| `Tomato_Early_Blight` | 1 000 | 1 000 | 150 | **848** | 150 |
| `Tomato_Healthy` | 1 591 | 1 578 | 150 | **1 428** | 150 |
| `Tomato_Late_Blight` | 1 909 | 1 900 | 150 | **1 750** | 150 |
| `Tomato_Leaf_Mold` | 952 | 951 | 150 | **800** | 150 |
| `Tomato_Septoria_Leaf_Spot` | 1 771 | 1 771 | 150 | **1 617** | 150 |
| **Total** | **9 350** | **9 316** | **900** *(904 brutes)* | **8 406** *(8 416 intra-classe)* | **900** |

* **Contrôle indépendant zéro-fuite sur `reports/train_full_admissible.csv`** :
  * Doublons exacts de pixels contre Val + Test : **0**
  * Paires pHash ≤ 4 (8 orientations) contre Val + Test : **0**
  * Doublons exacts ou pHash ≤ 4 (8 orientations) contre PlantDoc : **0**

---

## 5. Mise à jour de la Data Card

[`reports/data_card.md`](data_card.md) a été mise à jour pour consigner explicitement :
1. **150 images/classe = rareté simulée** (sous-échantillonnage équilibré volontaire depuis les 9 316 images nettoyées, avec renvoi vers le train complet admissible de 8 406 clusters dans `reports/train_full_admissible.csv`).
2. **Script de sélection original absent → manifeste reconstruit** (`reports/dataset_manifest.csv` vérifié pixel par pixel sans altérer les PNG 128 ni le split).
3. **Licences à vérifier** avant toute redistribution (PlantVillage Kaggle et PlantDoc GitHub).

---

## 6. Reproductibilité et tests

* Export `256×256` et ZIP StyleGAN2-ADA : `python -B scripts/export_train_256.py`
* Manifeste, doublons, 6 labels et train complet admissible : `python -B scripts/audit_data_full.py`
* Sortie JSON brute complète : [`outputs/data_checks_summary.json`](../outputs/data_checks_summary.json)
* Suite de tests du dépôt (`pytest -q -p no:cacheprovider --basetemp ...`) : **12 passed**.
