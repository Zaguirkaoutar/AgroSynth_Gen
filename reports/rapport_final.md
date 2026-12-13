# Rapport final — Projet AgroSynth Gen

**Synthèse d'images de maladies foliaires de la tomate par StyleGAN2-ADA conditionnel et évaluation sur la classification**

*Équipe : Nawal (données & prétraitement), Hajar (StyleGAN2-ADA & génération), Kaoutar (classification, filtrage & évaluation).*
*Date de rédaction : 13 décembre 2026.*
*Portée : tous les chiffres présentés proviennent exclusivement des fichiers audités du dépôt et des résultats mesurés sur Colab T4 (`gamma1_20kimg`, `gamma1_60kimg` et `gamma1_100kimg` ≈ 100 kimg). Toute étape non exécutée est explicitement indiquée « non réalisée ».*

---

## 1. Contexte, problématique et cadre scientifique

Les modèles de classification de maladies végétales souffrent souvent d'un manque d'images annotées pour certaines pathologies et d'une faible généralisation hors laboratoire. Le projet **AgroSynth Gen** évalue expérimentalement si des images synthétiques de feuilles de tomate générées par **StyleGAN2-ADA conditionnel** (sur 6 classes de `configs/classes.yaml`) permettent d'améliorer la classification, avec ou sans perte de cohérence de classe (**B**) et filtrage (**C**).

Conformément à [`agent.md`](../agent.md) :
* **Partitionnement strict sans fuite** : split Train / Val / Test effectué après déduplication pHash ; les générateurs et classificateurs n'apprennent que sur **Train** ; **Val** sert au choix des hyperparamètres et seuils ; **PlantDoc** sert uniquement de test externe.
* **Reproductibilité** : 3 seeds (`42`, `123`, `2024`) pour les expériences de classification ; métriques rapportées en **moyenne ± écart-type** et **intervalle de confiance Bootstrap à 95 %** (1 000 tirages appariés par groupe).
* **Honnêteté scientifique** : les résultats négatifs, blocages matériels et limites méthodologiques sont rapportés explicitement.

---

## 2. Données, provenance et analyse visuelle des images Train

### 2.1. Effectifs, déduplication et provenance

Les deux archives publiques sources ont été retrouvées et vérifiées pixel par pixel ([`reports/data_checks.md`](data_checks.md)) :
* **PlantVillage** (Kaggle `emmarex/plantdisease`) : `outputs/autonomous_completion/raw_candidate_PlantVillage.zip` (`SHA-256: 31503970274c82dd...`, 9 350 images natives `256×256` RGB sur les 6 classes, 0 image corrompue).
* **PlantDoc** (GitHub `pratikkayal/PlantDoc-Dataset`) : `outputs/autonomous_completion/raw_candidate_PlantDoc.zip` (`SHA-256: 94e2b99a500a63ef...`, 597 images livrées, 595 évaluées).

| ID | Classe (`configs/classes.yaml`) | PV brut | PV après dédup. (8 orient. pHash ≤ 4) | Train (rareté simulée) | Val | Test | Train complet admissible (global strict) | PlantDoc livré (évalué) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | `Tomato_Bacterial_Spot` | 2 127 | 2 116 | 150 | 75 | 75 | 1 963 | 107 (106) |
| 1 | `Tomato_Early_Blight` | 1 000 | 1 000 | 150 | 75 | 75 | 848 | 84 (84) |
| 2 | `Tomato_Healthy` | 1 591 | 1 578 | 150 | 75 | 75 | 1 428 | 63 (63) |
| 3 | `Tomato_Late_Blight` | 1 909 | 1 900 | 150 | 75 | 75 | 1 750 | 107 (107) |
| 4 | `Tomato_Leaf_Mold` | 952 | 951 | 150 | 75 | 75 | 800 | 91 (91) |
| 5 | `Tomato_Septoria_Leaf_Spot` | 1 771 | 1 771 | 150 | 75 | 75 | 1 617 | 145 (144) |
| — | **Total** | **9 350** | **9 316** | **900** | **450** | **450** | **8 406** | **597 (595)** |

* **Explication de l'écart `9 350 → 9 316` (−34 images)** : reproduit à l'image près par la déduplication intra-classe (`imagehash.phash` 64 bits sur 8 orientations $D_4$, Hamming ≤ 4) : **14 doublons exacts de pixels** (6 `Healthy`, 8 `Late Blight`) + **20 quasi-doublons pHash ≤ 4** (`−11 Bacterial Spot`, `−7 Healthy`, `−1 Late Blight`, `−1 Leaf Mold`). En clustering global inter-classes (10 paires inter-classes à `pHash = 4`), le corpus compte 9 306 clusters ; l'exclusion des 900 clusters Val/Test (904 images brutes) donne **8 406** clusters Train admissibles ([`reports/train_full_admissible.csv`](train_full_admissible.csv)).
* **Rareté simulée et manifeste reconstruit** : le plafond de **150 images/classe** en Train simule volontairement un régime de données rares. Le script de sélection original étant absent, un manifeste complet de 2 397 lignes avec SHA-256 a été reconstruit ([`reports/dataset_manifest.csv`](dataset_manifest.csv)). Les licences des deux datasets restent **à vérifier** avant toute redistribution ([`reports/data_card.md`](data_card.md)).
* **Contrôle anti-fuite** : **0 doublon exact**, **0 chevauchement `group_id`** et **0 paire pHash ≤ 4** (en 1 et 8 orientations, 128px et natif) entre **PlantVillage et PlantDoc**, ni entre **Train, Val et Test**.
* **Export natif `256×256` sans agrandissement** : les 900 images Train et 450 images Val ont été exportées depuis leurs sources natives `256×256` dans `data/processed_256/`, `data/train_256.zip` (`SHA-256: 82bb09fc...`) et `data/val_256.zip` (`SHA-256: 72aaec5f...`), avec **0 agrandissement** et reproduction exacte des 1 350 PNG `128×128`. À l'inverse, l'archive `archives/train_rebuilt.zip` utilisée antérieurement provenait d'un agrandissement Lanczos `128→256` (MAE moyenne mesurée : **8,17 / 255** par rapport aux pixels natifs sur 30 images échantillonnées).

### 2.2. Grilles d'images Train par classe : analyse des symptômes et des arrière-plans

Des grilles déterministes (16 images uniformément réparties sur les 150 de chaque classe, issues des PNG natifs `256×256`) ont été générées et inspectées visuellement dans [`reports/figures_rapport/`](figures_rapport/) (`train_grid_<Classe>.png` et `train_grid_all_classes.png`), complétées par la mesure objective des statistiques RGB de la bordure externe (cadre de 16 pixels) sur les 150 images de chaque classe (`outputs/classification_recall_confusion.json`).

![Grille Train PlantVillage 256×256 par classe](figures_rapport/train_grid_all_classes.png)

| Classe | Symptômes foliaires observés (grilles Train 4×4) | Arrière-plans et éclairage observés | Bordure RGB moy. (écart-type inter-images) |
|---|---|---|---|
| **Tomato_Bacterial_Spot** ([grille](figures_rapport/train_grid_Tomato_Bacterial_Spot.png)) | Petites taches nécrotiques brun-noir punctiformes à irrégulières, souvent auréolées de jaune ; plusieurs feuilles présentent une chlorose marginale/généralisée ou un dessèchement apical brun clair. | Fond gris-beige / taupe mat **très uniforme et lisse**, éclairage diffus quasiment sans ombre portée noire (`0` bordure sombre < 90, `1` seule > 150). | `131,5 / 125,1 / 124,8` (`9,8 / 9,1 / 9,2`) — **variance la plus faible** |
| **Tomato_Early_Blight** ([grille](figures_rapport/train_grid_Tomato_Early_Blight.png)) | Lésions nécrotiques brunes à brun-noir plus larges (souvent zonées/concentriques), plages brunes en bordure ou à l'apex entourées de halos jaunes ; limbes fréquemment déformés ou recroquevillés. | Mélange de fonds gris-beige clairs avec **fortes ombres portées noires** (éclairage directionnel) et de fonds gris uni mat plus diffus (`34` bordures claires > 150). | `140,2 / 134,6 / 135,3` (`19,6 / 17,6 / 18,4`) |
| **Tomato_Healthy** ([grille](figures_rapport/train_grid_Tomato_Healthy.png)) | Limbes vert uniforme sans tache ni chlorose, nervures bien marquées, texture finement granuleuse. | Majorité posée sur un **fond gris granuleux avec ombres noires portées très marquées**, et minorité sur fond gris lisse diffus (face inférieure / session distincte). | `124,4 / 119,3 / 127,9` (`13,0 / 10,7 / 13,5`) |
| **Tomato_Late_Blight** ([grille](figures_rapport/train_grid_Tomato_Late_Blight.png)) | Larges plages nécrotiques brunes à gris-brun envahissant une grande part du limbe, aspect flétri/desséché et bords recroquevillés, zones de transition vert pâle/jaunâtre. | Arrière-plans **les plus hétérogènes du jeu** : mélange de fonds très sombres (`12` < 90), gris-violet mats, granuleux à ombres dures et gris-beige très clairs (`32` > 150). | `129,2 / 124,1 / 126,3` (`41,2 / 38,8 / 38,7`) — **variance la plus forte** |
| **Tomato_Leaf_Mold** ([grille](figures_rapport/train_grid_Tomato_Leaf_Mold.png)) | Folioles allongées et pointues présentant des **plages chlorotiques jaune pâle à jaune-vert diffuses** entre les nervures et des teintes olivâtres/brunâtres, sans nécrose sèche découpée. | Fond nettement **gris-bleuté / violacé** (canal bleu moyen `144,3`, plus élevé que rouge et vert), ombres portées fréquentes et orientation diagonale récurrente des folioles. | `133,0 / 129,1 / 144,3` (`20,8 / 13,9 / 11,5`) |
| **Tomato_Septoria_Leaf_Spot** ([grille](figures_rapport/train_grid_Tomato_Septoria_Leaf_Spot.png)) | Multiples **petites taches circulaires brun-gris foncé** (parfois à centre clair ou halo jaune fin) disséminées sur le limbe ou regroupées aux pointes, confluant parfois à l'apex. | Fond **le plus lumineux** du corpus (`85/150` images à bordure > 150), teinte **gris-lilas / lavande clair** avec ombres portées noires marquées. | `153,1 / 144,2 / 157,5` (`23,6 / 23,7 / 20,1`) |

**Enseignement clé** : les statistiques de bordure prouvent un **fort biais d'arrière-plan et d'éclairage par classe** dans PlantVillage. La quasi-constance du fond de `Tomato_Bacterial_Spot` (écart-type RGB `~9`) explique son rappel élevé sur Test PlantVillage (`95,11 %` en E1) suivi de son effondrement total sur PlantDoc (`0,31 %`), tandis que la forte hétérogénéité de fond de `Tomato_Late_Blight` (écart-type `~40`) en fait la classe « par défaut » prédite massivement sur PlantDoc. De même, la proximité des fonds bleutés/lilas entre `Septoria` et `Leaf Mold` se reflète directement dans leurs confusions mutuelles sur Test.

---

## 3. Modèles génératifs StyleGAN2-ADA

### 3.1. Pilote historique Baseline A (depuis zéro, 1,008 kimg)

Un seul entraînement GAN complet a été exécuté historiquement : le pilote Baseline A sur Colab T4 (`seed = 42`, `batch = 16`, `cfg = paper256`, `LR = 0,0025`, `r1_gamma = 1`, durée `1,008 kimg`, snapshots `000000` et `000001`). **Ce pilote a été entraîné sur des images `128×128` agrandies en `256×256`**.

* **Pertes enregistrées** (`reports/b2_historical_pilot_curves/losses.csv`) : à `0,016 kimg` `Loss/G = 0,1613`, `Loss/D = 3,2679`, `r1_penalty = 0,000200` ; à `1,008 kimg` `Loss/G = 8,3853`, `Loss/D = 0,6367`, `r1_penalty = 0,000602`.
* **Diagnostic sur 600 images `G_ema`** vs 900 Train (`reports/diagnostic_gan_hajar.md`) : **FID = 382,39**, **écrêtage brut = 80,13 %** (de `75,81 %` pour Bacterial Spot à `82,14 %` pour Septoria), distance euclidienne moyenne au plus proche Train (Inception L2) = **0,9828**, **0 doublon exact**.
* **Qualité exploratoire `60 vs 60`** ($\psi = 0{,}7$, `reports/fid_kid_lpips_evaluation.md`) :

| Lot comparé à Train (60 images) | FID (60 vs 60) | KID non biaisé | LPIPS intra-classe (Alex v0.1) | Pixels PNG aux extrêmes (0 ou 255) |
|---|---:|---:|---:|---:|
| Réel Train disjoint (témoin) | 78,03 | −0,0016 | 0,4979 *(lot réf.)* | — |
| Pilote A — `G` | 455,84 | 0,6065 | 0,2486 | 1,23 % |
| Pilote A — `G_ema` | 419,92 | 0,5249 | 0,4210 | **82,49 %** |

Les sorties `G_ema` du pilote présentent de larges aplats rouges/magenta (retard EMA important à 1 kimg avec `ema_kimg = 20`) et aucun symptôme n'est visuellement exploitable.

### 3.2. Amélioration B (Class Coherence Loss) — non entraînée

L'amélioration B est implémentée dans `src/gan/coherence.py` et `src/gan/improved_loss.py` ($\lambda = 0{,}1$, classificateur auxiliaire gelé `LeafCNN E1_42`, meilleure Val accuracy `78,44 %` à l'époque 5). Seuls des contrôles CPU ont été exécutés :
* Gradient auxiliaire fini vers 6 sorties du pilote A (`G` : NLL `5,0180`, RMS image `0,000432` ; `G_ema` : NLL `11,7195`, RMS image `0,000385`).
* 1 pas Adam CPU ciblé sur `synthesis.b256.torgb.weight` : RMS total `0,01889` (`G`) vs `1,65381` (`G_ema`, rapport ×87,56 dont la décomposition exacte adversarial/auxiliaire reste à faire).
* **Aucun entraînement GPU de B n'a été lancé** ; la comparaison A vs B reste donc **non réalisée**.

### 3.3. Patch documenté de `third_party/` pour Colab (PyTorch 2.x)

Conformément à `agent.md` §3, le dépôt officiel `third_party/stylegan2-ada-pytorch` (commit `d72cc7d041b42ec8e806021a205ed9349f87c6a4`) n'est **pas modifié directement** dans le dépôt Git. Toutefois, sur Google Colab (PyTorch 2.x), la compilation des extensions CUDA NVlabs (`bias_act_plugin`, `upfirdn2d_plugin`) échouait avec `ModuleNotFoundError` : dans `torch_utils/custom_ops.py` (lignes 107–111), NVlabs appelle `torch.utils.cpp_extension.load(name=module_name, ...)` puis `importlib.import_module(module_name)` en supposant que `load()` enregistre le module dans `sys.modules` (vrai sous PyTorch 1.8, faux sous PyTorch 2.x).

**Patch isolé appliqué uniquement dans la copie Colab** (cellule 2bis de [`notebooks/colab_stylegan2_transfer_t4.ipynb`](../notebooks/colab_stylegan2_transfer_t4.ipynb)), ajouté à la fin de `third_party/stylegan2-ada-pytorch/torch_utils/custom_ops.py` :

```python
import sys as _agrosynth_sys
_agrosynth_orig_cpp_load = torch.utils.cpp_extension.load

def _agrosynth_cpp_load_register(*args, **kwargs):
    _mod = _agrosynth_orig_cpp_load(*args, **kwargs)
    _name = kwargs.get('name') or (args[0] if args else None)
    if _mod is not None and _name:
        _agrosynth_sys.modules[_name] = _mod
    return _mod

torch.utils.cpp_extension.load = _agrosynth_cpp_load_register
```

* **Correctif complémentaire `torch_utils/misc.py` (ligne 115, `InfiniteSampler`)** : sous PyTorch 2.x, `super().__init__(dataset)` est remplacé par `super().__init__()` dans la copie Colab car `torch.utils.data.Sampler.__init__` n'accepte plus l'argument `dataset`.

### 3.4. Nouveau GAN par transfert `ffhq256` sur Colab T4 (`20 + 40 + 40 = 100 kimg`)

Pour corriger l'agrandissement `128→256` et la lenteur de convergence depuis zéro, le nouveau modèle a été entraîné sur Colab T4 (Tesla T4, Python `3.13.18`, PyTorch `2.14.1+cu130`, NVlabs `d72cc7d`, débit régime établi `74,8–76,9 s/kimg` soit moyenne `76,4 s/kimg`, durée cumulée **2 h 14 min 48 s** = `27m36 + 53m34 + 53m38`, VRAM GPU pic initial **9,14 Go** / régime établi **4,79–4,91 Go**, précision mixte `num_fp16_res=4` ; journaux dans `reports/transfer_t4/` et [`notebooks/colab_stylegan2_transfer_t4.ipynb`](../notebooks/colab_stylegan2_transfer_t4.ipynb)) :
* **Données** : `data/train_256.zip` natif sans agrandissement (`SHA-256: 82bb09fce86bcf8f178ad8c414e8166719e5fe50bfbdc40de4c38d8189d39013`).
* **Options** : `--cond=1 --cfg=paper256 --resume=ffhq256 --batch=16 --mirror=1 --snap=2 --metrics=none --seed=42 --gamma=1` (`lr = 0,0025`, ADA `bgc`). Les reprises `--resume` ne restaurent ni les optimiseurs Adam ni la probabilité ADA `p` (pics visibles dans `reports/transfer_t4/transfer_losses.png`).
* **Transfert strict sans broadcast (`src/gan/transfer.py`)** : `G` et `G_ema` reprennent **143/146 tenseurs (97,91 % des valeurs)** ; `D` reprend **62/82 tenseurs (91,02 %)** ; les couches de conditionnement (`G.mapping.fc0.weight`, `G.mapping.embed.*`, `D.b4.out.*`, `D.mapping.*`) sont non transférées et réinitialisées.
* **Choix de $\gamma$ et métriques** : l'essai `--gamma=10` est **non réalisé** (`--gamma=1` imposé par le temps). Le **KID non biaisé** est le critère principal sur `val_256.zip` ; le `fid_val` également sauvegardé dans `reports/transfer_t4/val_eval_20_60_100kimg/comparison_val.json` est rapporté ci-dessous à titre purement indicatif (biais positif à `N=450` ; aucun `fid50k_full` NVlabs calculé pendant l'entraînement).

| Modèle / Segment (Colab T4, Val 450 vs 450, $\psi=0{,}7$, seed 42) | Budget (durée) | KID Val (`val_256.zip`) | KID sub. (±σ) | FID Val* (`N=450`) | Écrêtage brut | Observation visuelle *(non mesurée)* |
|---|---:|---:|---:|---:|---:|---|
| `gamma1_20kimg` (transfert FFHQ, `--gamma=1`) | 20 kimg (`27 m 36 s`) | **0,2578** | 0,2591 ± 0,0093 | 254,62* | **0,01 % (0,0 %)** | Visages FFHQ teintés de vert (adaptation inachevée). |
| `gamma1_60kimg` (`20 + 40 kimg`) | 60 kimg (`+53 m 34 s`) | **0,0285** | 0,0286 ± 0,0032 | 61,11* | **0,11 % (0,1 %)** | Feuilles reconnaissables ; symptômes encore partiels. |
| **`gamma1_100kimg` (`20 + 40 + 40 kimg`, meilleur)** | **100 kimg (`+53 m 38 s`)** | **0,0232** | **0,0232 ± 0,0033** | **54,09*** | **0,17 % (0,2 %)** | `Healthy` plus net, `Early_Blight` / `Septoria` / début `Late_Blight` ; `Bacterial_Spot` et `Leaf_Mold` proches de feuilles saines ; bords noirs. |
| Essai `--gamma=10` | — | non réalisé | non réalisé | non réalisé | non réalisé | Non réalisé par manque de temps. |
| Ancien pilote Baseline A — éval. 1 *(indicatif, 600 vs 900 Train)* | 1,008 kimg | non calculé | — | 382,39 *(Train)* | 80,13 % *(indicatif)* | Images 128 agrandies, aplats saturés. |
| Ancien pilote Baseline A — éval. 2 *(indicatif, 60 vs 60 `G_ema`)* | 1,008 kimg | 0,5249 *(indicatif)* | — | 419,92 *(Train)* | 82,49 % *(extrêmes PNG)* | Ne pas mélanger avec l'évaluation 1. |

* **Gain (avec prudence)** : KID divisé par **11,1** entre 20 et 100 kimg (`0,2578 → 0,0232`) ; entre 60 et 100 kimg la baisse est légère (`0,0285 → 0,0232`), mesurée sur **1 seule seed**, donc **significativité non démontrée**.
* **Grilles visuelles et courbes archivées localement** : [`comparison_val_grid.png`](transfer_t4/val_eval_20_60_100kimg/comparison_val_grid.png), extraits 6×6 [`reals_6x6_labeled.png`](transfer_t4/100/reals_6x6_labeled.png) et [`fakes000040_6x6_labeled.png`](transfer_t4/100/fakes000040_6x6_labeled.png), courbes [`transfer_losses.png`](transfer_t4/transfer_losses.png) (intégrés dans `reports/latex/rapport.tex`, `reports/ieee/article_ieee.tex` et `reports/presentation/presentation.pptx`).

---

## 4. Filtrage C (testé sur le pilote uniquement)

Le filtrage C (calibré exclusivement sur **Val**, `reports/filtering_c_evaluation.md`) utilise un seuil de confiance `0,59510` (10e percentile des prédictions correctes Val), une distance minimale à Train en features LeafCNN L2 normalisées de `0,21664` (5e percentile Val → Train), un contrôle doublons pixels/pHash, et une variante renforcée plafonnant les extrêmes PNG au P99 de Val (`2,3704 %`).

| Lot évalué (pilote Baseline A, 60 images = 10/classe) | Filtre historique | Filtre renforcé (+ garde qualité ≤ 2,37 %) | Couverture des 6 classes |
|---|---:|---:|---|
| Pilote A — `G_ema` (60) | **11 / 60** *(7 Late Blight, 2 Leaf Mold, 2 Septoria)* | **0 / 60** *(60/60 signalées pour extrêmes)* | **Insuffisante** (`0` sur Bacterial Spot, Early Blight, Healthy) |
| Pilote A — `G` (60) | **5 / 60** *(3 classes)* | **3 / 60** *(2 Late Blight, 1 Early Blight)* | **Insuffisante** |

* **Conséquence** : la condition filtrée **E3-F** s'arrête avant entraînement faute d'un quota équilibré minimal (5 images/classe).
* **Filtrage C sur le nouveau GAN par transfert (≈ 100 kimg)** : non réalisé.

---

## 5. Résultats de classification (`LeafCNN`) : E1, E2 et E3 (pilote)

Les 12 checkpoints (`LeafCNN`, entrée RGB `64×64`, AdamW LR `0,002`, batch `32`, 8 époques, sélection du meilleur checkpoint sur Val, seeds `42`, `123`, `2024`) et leurs **12 540 prédictions** (`outputs/classification_cpu_paired_complete/predictions.csv`) ont été audités et recalculés avec **100 % de concordance** face à `metrics.json`. Les expériences E3 emploient le lot pilote A **avant filtrage** (`5` et `10` images synthétiques/classe, soit `3,33 %` et `6,67 %` de Train réel).

### 5.1. Métriques globales (Test PlantVillage et PlantDoc)

| Split | Condition | Accuracy (%) | Précision macro (%) | Rappel macro (%) | **Macro-F1 (%)** | IC 95 % Macro-F1 | $\Delta$ F1 vs E1 (IC 95 %) |
|---|---|---:|---:|---:|---:|---:|---:|
| **Test PV (450)** | **E1** (Réel seul) | 79,70 ± 2,69 | 81,46 ± 2,15 | 79,70 ± 2,69 | **79,49 ± 2,70** | [76,54 ; 82,37] | Référence |
| **Test PV (450)** | **E2** (Aug. classique) | 77,19 ± 3,15 | 82,24 ± 2,55 | 77,19 ± 3,15 | **76,77 ± 4,08** | [73,76 ; 79,42] | −2,72 [−5,19 ; −0,36] |
| **Test PV (450)** | **E3 — 5/cl.** (pilote) | 79,56 ± 3,45 | 80,68 ± 2,51 | 79,56 ± 3,45 | **79,34 ± 3,43** | [76,04 ; 82,21] | −0,15 [−2,48 ; +2,34] |
| **Test PV (450)** | **E3 — 10/cl.** (pilote) | 75,04 ± 3,83 | 77,43 ± 2,28 | 75,04 ± 3,83 | **75,03 ± 3,79** | [71,79 ; 78,13] | **−4,46** [−6,95 ; −2,07] |
| **PlantDoc (595)** | **E1** (Réel seul) | 17,09 ± 0,93 | 13,68 ± 0,63 | 16,21 ± 0,62 | **11,05 ± 0,05** | [9,20 ; 13,00] | Référence |
| **PlantDoc (595)** | **E2** (Aug. classique) | 17,82 ± 1,94 | 15,58 ± 3,45 | 17,83 ± 0,92 | **10,85 ± 1,01** | [9,02 ; 12,76] | −0,20 [−1,63 ; +1,26] |
| **PlantDoc (595)** | **E3 — 5/cl.** (pilote) | 16,86 ± 1,93 | 13,36 ± 3,09 | 16,14 ± 1,80 | **10,34 ± 1,96** | [8,57 ; 12,21] | −0,71 *(non significatif)* |
| **PlantDoc (595)** | **E3 — 10/cl.** (pilote) | 18,43 ± 0,76 | 13,59 ± 1,37 | 17,26 ± 0,68 | **11,62 ± 2,54** | [9,74 ; 13,50] | +0,57 *(non significatif)* |
| **Nouveau GAN (≈ 100 kimg)** | **E3 / E3-F** (transfert FFHQ) | non réalisé | non réalisé | non réalisé | non réalisé | non réalisé | non réalisé |

### 5.2. Rappel par maladie (calculé depuis `predictions.csv`)

Table complète exportée dans [`reports/rappel_par_maladie.csv`](rappel_par_maladie.csv).

![Rappel par maladie sur Test et PlantDoc](figures_rapport/recall_per_class_test_plantdoc.png)

#### Test PlantVillage (450 images, 75 par classe — moyenne ± écart-type sur 3 seeds, %)

| Maladie / Classe | E1 (Réel seul) | E2 (Aug. classique) | E3 — 5/cl. (pilote) | E3 — 10/cl. (pilote) |
|---|---:|---:|---:|---:|
| `Tomato_Bacterial_Spot` | **95,11 ± 6,16** | 88,00 ± 8,33 | 90,67 ± 4,81 | 86,67 ± 3,53 |
| `Tomato_Early_Blight` | **69,33 ± 8,11** | 58,22 ± 30,71 | 56,44 ± 5,55 | 51,11 ± 8,88 |
| `Tomato_Healthy` | 96,44 ± 4,07 | 96,00 ± 1,33 | **97,78 ± 1,54** | 88,00 ± 12,72 |
| `Tomato_Late_Blight` | 65,33 ± 8,74 | 77,33 ± 11,55 | **84,00 ± 8,00** | 67,11 ± 14,63 |
| `Tomato_Leaf_Mold` | **84,44 ± 12,32** | 67,11 ± 8,88 | 72,89 ± 9,83 | 78,67 ± 9,61 |
| `Tomato_Septoria_Leaf_Spot` | 67,56 ± 10,69 | 76,44 ± 30,99 | 75,56 ± 8,15 | **78,67 ± 9,61** |

#### Test externe PlantDoc (595 images — moyenne ± écart-type sur 3 seeds, %)

| Maladie / Classe (effectif) | E1 (Réel seul) | E2 (Aug. classique) | E3 — 5/cl. (pilote) | E3 — 10/cl. (pilote) |
|---|---:|---:|---:|---:|
| `Tomato_Bacterial_Spot` (106) | 0,31 ± 0,54 | 0,00 ± 0,00 | 1,26 ± 1,09 | 0,00 ± 0,00 |
| `Tomato_Early_Blight` (84) | 21,03 ± 14,10 | 26,98 ± 23,40 | 11,11 ± 10,40 | 9,92 ± 12,16 |
| `Tomato_Healthy` (63) | 4,23 ± 0,92 | 6,88 ± 5,10 | 5,29 ± 3,67 | 4,76 ± 2,75 |
| `Tomato_Late_Blight` (107) | 57,01 ± 4,07 | 67,29 ± 22,25 | 70,72 ± 8,88 | 70,72 ± 15,37 |
| `Tomato_Leaf_Mold` (91) | 2,20 ± 1,90 | 2,56 ± 2,54 | 2,93 ± 0,63 | 6,59 ± 3,96 |
| `Tomato_Septoria_Leaf_Spot` (144) | 12,50 ± 13,25 | 3,24 ± 3,13 | 5,56 ± 1,84 | 11,57 ± 4,24 |

### 5.3. Matrices de confusion (cumulées sur les 3 seeds `42, 123, 2024`)

Abréviations colonnes : **BS** = Bacterial Spot, **EB** = Early Blight, **H** = Healthy, **LB** = Late Blight, **LM** = Leaf Mold, **SL** = Septoria Leaf Spot.

![Matrices de confusion Test PlantVillage](figures_rapport/confusion_matrices_test.png)

#### Test PlantVillage (`225` prédictions par classe réelle = `3 seeds × 75`)

**E1 (Réel seul)** :

| Réel \ Prédit | BS | EB | H | LB | LM | SL |
|---|---:|---:|---:|---:|---:|---:|
| **BS** | **214** | 7 | 3 | 0 | 0 | 1 |
| **EB** | 13 | **156** | 19 | 13 | 19 | 5 |
| **H** | 3 | 3 | **217** | 0 | 1 | 1 |
| **LB** | 4 | 57 | 6 | **147** | 7 | 4 |
| **LM** | 2 | 16 | 0 | 6 | **190** | 11 |
| **SL** | 5 | 9 | 2 | 6 | 51 | **152** |

**E2 (Augmentation classique)** :

| Réel \ Prédit | BS | EB | H | LB | LM | SL |
|---|---:|---:|---:|---:|---:|---:|
| **BS** | **198** | 7 | 1 | 10 | 0 | 9 |
| **EB** | 2 | **131** | 8 | 41 | 10 | 33 |
| **H** | 1 | 3 | **216** | 2 | 0 | 3 |
| **LB** | 0 | 36 | 1 | **174** | 0 | 14 |
| **LM** | 0 | 16 | 0 | 7 | **151** | 51 |
| **SL** | 0 | 26 | 0 | 7 | 20 | **172** |

**E3 — 5 images synthétiques/classe (pilote)** :

| Réel \ Prédit | BS | EB | H | LB | LM | SL |
|---|---:|---:|---:|---:|---:|---:|
| **BS** | **204** | 9 | 2 | 7 | 0 | 3 |
| **EB** | 11 | **127** | 20 | 56 | 5 | 6 |
| **H** | 1 | 0 | **220** | 2 | 0 | 2 |
| **LB** | 4 | 22 | 7 | **189** | 1 | 2 |
| **LM** | 0 | 13 | 5 | 19 | **164** | 24 |
| **SL** | 1 | 12 | 1 | 23 | 18 | **170** |

**E3 — 10 images synthétiques/classe (pilote)** :

| Réel \ Prédit | BS | EB | H | LB | LM | SL |
|---|---:|---:|---:|---:|---:|---:|
| **BS** | **195** | 11 | 2 | 4 | 2 | 11 |
| **EB** | 9 | **115** | 6 | 46 | 24 | 25 |
| **H** | 2 | 2 | **198** | 2 | 6 | 15 |
| **LB** | 1 | 28 | 3 | **151** | 18 | 24 |
| **LM** | 0 | 6 | 0 | 3 | **177** | 39 |
| **SL** | 3 | 4 | 1 | 11 | 29 | **177** |

#### Test externe PlantDoc (`1 785` prédictions cumulées = `3 seeds × 595`)

![Matrices de confusion Test externe PlantDoc](figures_rapport/confusion_matrices_plantdoc.png)

| Condition | Réel \ Prédit | BS | EB | H | LB | LM | SL |
|---|---|---:|---:|---:|---:|---:|---:|
| **E1** | BS (318) / EB (252) / H (189) / LB (321) / LM (273) / SL (432) | 1 / 2 / 1 / 3 / 12 / 6 | 71 / **53** / 44 / 69 / 52 / 113 | 18 / 7 / **8** / 6 / 20 / 15 | 172 / 160 / 77 / **183** / 155 / 233 | 16 / 8 / 6 / 18 / **6** / 11 | 40 / 22 / 53 / 42 / 28 / **54** |
| **E2** | BS / EB / H / LB / LM / SL | **0** / 0 / 0 / 1 / 1 / 0 | 114 / **68** / 88 / 84 / 71 / 147 | 13 / 8 / **13** / 4 / 12 / 7 | 179 / 168 / 59 / **216** / 178 / 253 | 3 / 5 / 3 / 13 / **7** / 11 | 9 / 3 / 26 / 3 / 4 / **14** |
| **E3 (5/cl.)** | BS / EB / H / LB / LM / SL | **4** / 8 / 1 / 5 / 21 / 8 | 46 / **28** / 28 / 40 / 17 / 38 | 31 / 26 / **10** / 18 / 37 / 27 | 208 / 172 / 107 / **227** / 180 / 303 | 17 / 10 / 9 / 20 / **8** / 32 | 12 / 8 / 34 / 11 / 10 / **24** |
| **E3 (10/cl.)** | BS / EB / H / LB / LM / SL | **0** / 1 / 0 / 2 / 6 / 0 | 35 / **25** / 18 / 24 / 21 / 41 | 18 / 18 / **9** / 11 / 28 / 22 | 205 / 181 / 89 / **227** / 185 / 282 | 33 / 13 / 13 / 38 / **18** / 37 | 27 / 14 / 60 / 19 / 15 / **50** |

**Analyse des erreurs** :
1. Sur **Test PlantVillage**, les deux confusions dominantes sont **`Late Blight ↔ Early Blight`** (`57` LB → EB en E1 ; `56` EB → LB en E3 5/cl.) — deux maladies aux nécroses brunes proches — et **`Septoria ↔ Leaf Mold`** (`51` SL → LM en E1 ; `51` LM → SL en E2), deux classes partageant des fonds bleutés/lilas clairs.
2. En **E3 (10/classe)**, le rappel chute nettement sur `Early Blight` (`69,33 % → 51,11 %`), `Bacterial Spot` (`95,11 % → 86,67 %`) et `Healthy` (`96,44 % → 88,00 %`), cohérent avec l'injection d'images pilotes fortement saturées et mal reconnues par le classificateur auxiliaire (`0/10` acceptées par C sur ces 3 classes).
3. Sur **PlantDoc**, la généralisation s'effondre (`10,34–11,62 %` de Macro-F1) : de **54,90 %** (E1) à **67,06 %** (E3 5/cl.) de toutes les prédictions externes basculent vers `Tomato_Late_Blight` (contre `17,98 %` des vérités), traduisant un domain shift sévère (arrière-plans naturels complexes vs fonds de laboratoire PlantVillage).

---

## 6. Limites méthodologiques et avertissements obligatoires

1. **Pilote entraîné sur des images 128 agrandies** : le pilote historique Baseline A (`1,008 kimg`) et `archives/train_rebuilt.zip` utilisaient des PNG `128×128` agrandis par Lanczos en `256×256` (MAE `8,17/255` vs sources natives `256×256`). Ce biais est corrigé pour le nouveau GAN via `data/train_256.zip` natif.
2. **Test PlantVillage et PlantDoc déjà consultés** : les évaluations exploratoires E1/E2/E3 ont déjà produit et publié des scores sur les 450 images de Test et les 595 images de PlantDoc. Ces partitions ne sont donc plus strictement « vierges » ; toute future campagne confirmatoire devra figer strictement ses choix sur Val sans ajustement post-hoc.
3. **Amélioration B non entraînée** : la Class Coherence Loss n'a été testée que sur CPU (gradient et 1 pas Adam ciblé) ; aucun checkpoint B n'a été entraîné sur GPU, et l'écart de norme ×87,56 entre `G` et `G_ema` reste à décomposer.
4. **Filtrage C testé sur le pilote seulement** : les seuils calibrés sur Val n'ont pu être évalués que sur les 60 images saturées du pilote A (`11/60` historique, `0/60` avec garde qualité sur `G_ema`), empêchant toute exécution de **E3-F**.
5. **Doublons entre classes dans PlantDoc** : l'audit des 597 images PlantDoc révèle **1 doublon exact inter-classes** (`Tomato_Bacterial_Spot_plantdoc_0007.png` ↔ `Tomato_Septoria_Leaf_Spot_plantdoc_0136.png`, exclu de l'évaluation), **5 autres paires inter-classes à `pHash = 0`** encore présentes dans l'évaluation (toutes entre classes différentes), et **1 image** (`earlyblightpotato.jpg`) présente à la fois dans `Tomato Early blight leaf` et `Potato leaf early blight` dans le dépôt PlantDoc amont.
6. **Nouveau GAN avec transfert FFHQ, 1 seed et budget court (`100 kimg`)** : le modèle par transfert montre un conditionnement par classe encore faible (`Bacterial_Spot` et `Leaf_Mold` restent proches de feuilles saines ; `Early_Blight`, `Septoria`, `Healthy` et début de zones brunes sur `Late_Blight` ne sont que des observations visuelles), des artefacts (bords noirs, formes parfois trop symétriques), aucun classifieur indépendant n'a validé le conditionnement, aucun test anti-copie du Train (plus proche voisin) n'a été réalisé sur ce modèle, aucun `fid50k_full` NVlabs n'a été calculé pendant l'entraînement (`fid_val` à `N=450` dans `comparison_val.json` restant biaisé/indicatif), les reprises ne restaurent ni Adam ni ADA `p`, et l'essai `--gamma=10` n'a pas été exécuté.

---

## 7. Réponse aux remarques de l'encadrante (points a à h — `Fait` / `Partiel` / `Non fait`)

> **Avertissement transparent** : le fichier **`reports/remarques_encadrante.pdf` est absent du dépôt** (recherché dans `reports/`, `docs/` et l'ensemble du projet). La lecture directe de son texte exact est donc **non réalisée**. Le tableau ci-dessous répond point par point au résumé structuré (a)–(h) avec preuves vérifiées.

| Point | Remarque / Exigence | Statut | Preuve / Commentaire factuel |
|---|---|---|---|
| — | Lecture directe de `reports/remarques_encadrante.pdf` | **Non fait** | Fichier absent du dépôt (`non réalisé`). |
| **a)** | Doublons entre datasets, 6 labels, PlantDoc indépendant, split avant sous-échantillonnage | **Partiel** | 0 fuite PV↔PD et Train/Val/Test (hash pixels, `group_id`, pHash ≤ 4 sur 1 & 8 orient., `data_checks.md`) ; 6 labels vérifiés ; PlantDoc indépendant. *Limites* : 1 doublon exact + 5 paires `pHash=0` internes à PlantDoc ; script original de split absent. |
| **b)** | 150/classe justifiés, train complet conservé, test intact | **Partiel** | 150/cl. justifié comme rareté simulée (`data_card.md`) ; train complet listé (`train_full_admissible.csv`, 8 406 clusters). *Limite* : **Test PV et PlantDoc déjà consultés** lors des essais exploratoires (non vierges). |
| **c)** | Arrière-plans, symptômes vs décor, aucun réglage sur PlantDoc | **Fait** | 6 grilles Train `256×256` commentées + stats bordure 16 px (`classification_recall_confusion.json`) ; aucun réglage ni entraînement sur PlantDoc. |
| **d)** | Résolutions 128 puis 256, sans agrandissement | **Fait** | PNG 128 intacts ; défaut d'agrandissement de `train_rebuilt.zip` (MAE `8,17/255`) corrigé par `data/train_256.zip` (900) et `data/val_256.zip` (450) natifs. |
| **e)** | GAN conditionnel, au moins 2 configurations entraînées (20/60/100 kimg = 1 seule) | **Partiel** | StyleGAN2-ADA conditionnel entraîné en `20+40+40 kimg` (`--gamma=1`). **Une seule configuration** entraînée sur données natives (`--gamma=10` et amélioration B GPU non réalisés). |
| **f)** | Classifieur réel seul et augmenté, ratios synthétiques `0,5` et `1` | **Partiel** | E1/E2/E3 exécutés sur 3 seeds uniquement avec le pilote saturé aux quotas `5` et `10`/cl. (`3,3 %` et `6,7 %`). Ratios `0,5` et `1` et E3 avec le GAN 100 kimg **non réalisés**. |
| **g)** | Classifieur indépendant, diversité, quasi-copies, couverture, F1 macro, rappel par maladie | **Partiel** | F1 macro, IC 95 %, rappel par maladie et 24 matrices calculés pour E1–E3 (pilote) ; LPIPS/voisinage sur pilote uniquement. Sur le **GAN 100 kimg** : classifieur indépendant, diversité, anti-copie et couverture **non réalisés**. |
| **h)** | Batch, précision, mémoire GPU, temps, essais ratés, choix sur validation | **Partiel** | **Documentés depuis `stats.jsonl` / `log.txt`** : `batch=16`, mixte FP16 ≥ 32×32 / FP32 ≤ 16×16 (`num_fp16_res=4`), GPU pic **9,14 Go** / régime établi **4,79–4,91 Go**, durées **27 m 36 s / 53 m 34 s / 53 m 38 s** (total **2 h 14 m 48 s**, `76,4 s/kimg`), essais ratés documentés, évaluation sur Val (`val_256.zip`). *Limite* : `--gamma=1` imposé par le temps (pas choisi par comparaison). |

---

## 8. Références

* Karras, T., Aittala, M., Hellsten, J., Laine, S., Lehtinen, J., & Aila, T. (2020). *Training Generative Adversarial Networks with Limited Data* (StyleGAN2-ADA). NeurIPS 2020.
* Hughes, D., & Salathé, M. (2015). *An open access repository of images on plant health to enable the development of mobile disease diagnostics* (PlantVillage). arXiv:1511.08060.
* Singh, D., Jain, N., Jain, P., Kayal, P., Kumawat, S., & Batra, N. (2020). *PlantDoc: A Dataset for Visual Plant Disease Detection*. ACM IKDD CoDS-COMAD 2020.
