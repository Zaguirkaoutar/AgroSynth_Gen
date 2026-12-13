# AgroSynth Gen

**Synthèse d'images de maladies foliaires de la tomate par StyleGAN2-ADA conditionnel**

Projet d'intelligence artificielle générative visuelle appliqué à l'agriculture intelligente. AgroSynth Gen étudie la génération d'images synthétiques natives `256×256` sur **6 classes de feuilles de tomate** (PlantVillage, rareté simulée à 150 images/classe ; PlantDoc en test externe) par **transfert strict depuis FFHQ-256 vers StyleGAN2-ADA conditionnel**, avec un protocole anti-fuite audité et une évaluation transparente des résultats et limites.

> **Règle scientifique (`agent.md`) :** l'amélioration de la classification n'est pas supposée — elle doit être démontrée expérimentalement. Chaque étape non exécutée est explicitement indiquée « non réalisée ».

---

## Équipe et organisation

| Membre | Responsabilité | Branche Git |
|---|---|---|
| **Nawal** | Collecte, nettoyage pHash, splits, Data Card, audit anti-fuite et export natif `256×256` | `feature/data-preprocessing` |
| **Hajar** | Environnement GPU Colab T4, StyleGAN2-ADA, transfert strict `FFHQ-256`, entraînement et évaluation Val | `feature/stylegan-training` |
| **Kaoutar** | Classifieur auxiliaire, amélioration B (CPU), filtrage C, classification E1–E3 et test externe PlantDoc | `feature/evaluation-filtering` |

L'inventaire complet des 18 tâches (réalisées, partielles, échecs, correctifs et non réalisées) est disponible dans [`reports/inventaire_projet.md`](reports/inventaire_projet.md).

---

## Structure du dépôt

```text
AgroSynth_Gen/
├── agent.md, README.md, requirements.txt, pyproject.toml, .gitignore
├── configs/                    # classes.yaml, stylegan_baseline_a.yaml, improved_b, classification
├── src/
│   ├── data/                   # catalog.py (audit des splits, pHash)
│   ├── gan/                    # baseline.py, transfer.py (sans broadcast), coherence.py, improved_loss.py, curves.py
│   ├── classifier/             # experiments.py (LeafCNN)
│   ├── filtering/              # coverage.py (filtrage C)
│   └── evaluation/             # image_quality.py (FID, KID non biaisé)
├── scripts/                    # CLI reproductibles (export 256, audit, train_transfer, eval_gan_val, etc.)
├── notebooks/
│   └── colab_stylegan2_transfer_t4.ipynb   # Notebook Colab T4 propre (20 + 40 + 40 kimg)
├── tests/                      # 15 tests unitaires pytest
├── reports/
│   ├── inventaire_projet.md    # Inventaire exhaustif (18 tâches)
│   ├── data_checks.md          # Audit complet anti-fuite et déduplication (9 350 -> 9 316)
│   ├── dataset_before_after.md # Comparaison avant/après (agrandi -> 256 natif)
│   ├── data_card.md            # Data Card (rareté simulée, manifeste reconstruit, licences)
│   ├── rapport_final.md        # Synthèse Markdown complète
│   ├── latex/                  # Rapport final LaTeX FR (rapport.tex, rapport.pdf, refs.bib, figures/)
│   ├── ieee/                   # Article IEEE EN 6 pages (AgroSynth_Gen_IEEE_Final.pdf/.tex, article_ieee.tex, refs.bib, audits)
│   ├── presentation/           # Soutenance 10 diapositives (presentation.pptx + notes & 7 Q/R)
│   ├── transfer_t4/            # Résultats finaux T4 (comparison_val.*, stats.jsonl, training_options.json, extraits 6x6, courbes)
│   └── figures_rapport/        # Grilles Train 256x256, matrices de confusion, avant/après, courbes, diagramme pipeline
├── data/                       # HORS GIT (données brutes, PNG, train_256.zip, val_256.zip)
├── archives/                   # HORS GIT (snapshots, archives historiques)
└── third_party/                # HORS GIT (NVlabs/stylegan2-ada-pytorch épinglé à d72cc7d)
```

---

## Environnement d'exécution

### 1. Entraînement GAN (Google Colab T4)
- **GPU** : NVIDIA Tesla T4 (1 GPU, stockage persistant Google Drive).
- **Runtime constaté (12–13/12/2026)** : Python `3.13.18`, PyTorch `2.14.1+cu130`, dépôt NVlabs épinglé au commit `d72cc7d041b42ec8e806021a205ed9349f87c6a4` *(plugins CUDA `bias_act_plugin` et `upfirdn2d_plugin` compilés ; `conv2d_gradfix` et `grid_sample_gradfix` en repli PyTorch natif ; un essai préliminaire archivé le 11/12/2026 dans `reports/t4_dry_run_review.md` utilisait `PyTorch 2.11.0+cu130`)*.
- **Ressources et temps mesurés (`reports/transfer_t4/{20,60,100}/stats.jsonl`)** :
  - **Débit régime établi** : `74,8–76,9 s/kimg` (moyenne **`76,4 s/kimg`**, ≈ `77 s/kimg`).
  - **Durées exactes** : Seg. 1 (`20 kimg`) **`27 min 36 s`**, Seg. 2 (`+40 kimg`) **`53 min 34 s`**, Seg. 3 (`+40 kimg`) **`53 min 38 s`** → **Total `2 h 14 min 48 s`** (`8 087,8 s`).
  - **Mémoire GPU** : pic initial (tick 0) **`9,14 Go`**, régime établi **`4,79–4,91 Go`** (précision mixte `num_fp16_res=4` : FP16 dès `32×32`, FP32 `≤ 16×16` ; RAM CPU `3,89–4,51 Go`).
- **Correctifs PyTorch 2.x (appliqués uniquement dans la copie Colab via la cellule 3 du notebook, sans modifier `third_party/` local)** :
  1. `torch_utils/custom_ops.py` : enregistrement dans `sys.modules` du module retourné par `torch.utils.cpp_extension.load` (corrige `ModuleNotFoundError`).
  2. `torch_utils/misc.py` (ligne 115, `InfiniteSampler`) : `super().__init__(dataset)` → `super().__init__()`.

### 2. Audit des données, tests et classification exploratoire (machine locale CPU)
- **OS & Python** : Windows, Python `3.12.10`.
- **Dépendances principales** : PyTorch `2.15.0+cpu`, torchvision `0.29.2+cpu`, `lpips==0.1.4` et paquets listés dans [`requirements.txt`](requirements.txt).

---

## Installation et gestion des fichiers volumineux

Les fichiers volumineux ne sont **jamais versionnés dans Git** (exclus par [`.gitignore`](.gitignore), tandis que le code `src/data/` reste bien versionné) :
- `data/` (images brutes/traitées, `data/train_256.zip` ~177 Mo SHA-256 `82bb09fc...`, `data/val_256.zip` ~89 Mo SHA-256 `72aaec5f...`) ;
- snapshots `.pkl`, checkpoints `.pt`/`.pth`, archives `.zip`/`.tar.gz`, ainsi que les journaux bruts verbeux (`reports/transfer_t4/*/log.txt`, 47–93 Mo) et grilles complètes `30×16` (`reals.png`, `fakes000040.png`, 58–69 Mo), remplacés dans Git par `stats.jsonl`, `training_options.json`, `comparison_val.*`, les extraits `6×6` et les courbes PNG ;
- sources brutes PlantVillage ([Kaggle `emmarex/plantdisease`](https://www.kaggle.com/datasets/emmarex/plantdisease)) et PlantDoc ([GitHub `pratikkayal/PlantDoc-Dataset`](https://github.com/pratikkayal/PlantDoc-Dataset)).

Pour reproduire l'entraînement sur Colab, déposer `train_256.zip`, `val_256.zip` et l'archive du code dans Google Drive (`Mon Drive/AgroSynth_Gen/`) ou les récupérer via Git LFS si un stockage distant est activé.

```bash
# 1. Créer un environnement virtuel et installer PyTorch adapté (CPU ou CUDA) puis les dépendances
python -m pip install -r requirements.txt

# 2. Cloner NVlabs StyleGAN2-ADA au commit épinglé (sans le modifier localement)
git clone https://github.com/NVlabs/stylegan2-ada-pytorch.git third_party/stylegan2-ada-pytorch
git -C third_party/stylegan2-ada-pytorch checkout d72cc7d041b42ec8e806021a205ed9349f87c6a4

# 3. Lancer la suite de tests unitaires (15/15 attendus)
python -B -m pytest -q -p no:cacheprovider
```

---

## Commandes de reproduction

```bash
# A. Export natif 256x256 (0 agrandissement) et audit anti-fuite complet
python -B scripts/export_train_256.py
python -B scripts/export_val_256.py
python -B scripts/audit_data_full.py

# B. Vérification du transfert strict FFHQ-256 (sans broadcast) et dry-run
python -B scripts/train_transfer.py --verify-transfer-only --verify-resume ffhq256 --verify-c-dim 6
python -B scripts/train_transfer.py \
  --expected-data-sha256 82bb09fce86bcf8f178ad8c414e8166719e5fe50bfbdc40de4c38d8189d39013 \
  --outdir /tmp/dry_run_check --data data/train_256.zip \
  --cond=1 --cfg=paper256 --resume=ffhq256 --batch=16 --mirror=1 \
  --snap=2 --metrics=none --seed=42 --kimg=20 --gamma=1 --dry-run

# C. Entraînement Colab T4 : 20 kimg puis reprise +40 kimg puis reprise +40 kimg (~100 kimg)
# Voir notebooks/colab_stylegan2_transfer_t4.ipynb pour les patchs PyTorch 2.x et les 3 segments.
python -B scripts/train_transfer.py \
  --expected-data-sha256 82bb09fce86bcf8f178ad8c414e8166719e5fe50bfbdc40de4c38d8189d39013 \
  --outdir /content/drive/MyDrive/AgroSynth_Gen/runs_transfer_t4/trial_gamma1 \
  --data /content/data_local/train_256.zip \
  --cond=1 --cfg=paper256 --resume=ffhq256 --batch=16 --mirror=1 \
  --snap=2 --metrics=none --seed=42 --kimg=20 --gamma=1

# D. Évaluation sur Validation (val_256.zip, 450 vs 450, ψ=0.7, seed 42)
python -B scripts/eval_gan_val.py \
  --val-archive /content/data_local/val_256.zip \
  --candidate gamma1_20kimg=<SNAPSHOT_20K> \
  --candidate gamma1_60kimg=<SNAPSHOT_60K> \
  --candidate gamma1_100kimg=<SNAPSHOT_100K> \
  --per-class 75 --truncation 0.7 --seed-start 42 --device cuda --output <OUT_DIR>
```

---

## Données et résultats principaux

### Données (6 classes de tomate)
- **PlantVillage** : `9 350` images natives `256×256` RGB → **`9 316`** après déduplication intra-classe (`−34` : 14 doublons exacts + 20 pHash ≤ 4 sur 8 orientations).
- **Partitions (0 fuite vérifiée)** : **900 Train** (150/classe, rareté simulée), **450 Val** (75/classe), **450 Test** (75/classe), **8 406** clusters Train admissibles listés dans `reports/train_full_admissible.csv`.
- **PlantDoc (test externe)** : **597** livrées (**595** évaluées après exclusion d'un doublon exact inter-classes `tomato_V8.jpg`).
- **Correction résolution** : `archives/train_rebuilt.zip` (agrandi `128→256`, MAE `8,17/255`) remplacé par `data/train_256.zip` et `data/val_256.zip` natifs (voir [`reports/dataset_before_after.md`](reports/dataset_before_after.md)).

### Nouveau GAN par transfert FFHQ-256 (`src/gan/transfer.py` : 97,91 % G, 91,02 % D)
Évaluation sur `val_256.zip` (`450 vs 450`, `seed = 42`, troncature `0,7`, `75/classe`, `--gamma=1`, `lr = 0,0025`, `batch = 16`, lue dans [`reports/transfer_t4/val_eval_20_60_100kimg/comparison_val.json`](reports/transfer_t4/val_eval_20_60_100kimg/comparison_val.json)). Le **KID non biaisé** est le critère principal de sélection ; le FID sur Val enregistré dans le JSON est donné strictement à titre indicatif (biais positif à `N=450` ; aucun `fid50k_full` NVlabs calculé pendant l'entraînement avec `--metrics=none`).

| Modèle / Segment | Budget (durée) | KID (Val) | KID sub. (±σ) | FID Val* (`N=450`) | Écrêtage brut | Observation visuelle *(non mesurée)* |
|---|---:|---:|---:|---:|---:|---|
| `gamma1_20kimg` | 20 kimg (`27 min 36 s`) | 0,2578 | 0,2591 ± 0,0093 | 254,62* | 0,01 % (0,0 %) | Visages FFHQ teintés de vert |
| `gamma1_60kimg` (`20+40`) | 60 kimg (`+53 min 34 s`) | 0,0285 | 0,0286 ± 0,0032 | 61,11* | 0,11 % (0,1 %) | Feuilles reconnaissables |
| **`gamma1_100kimg` (`20+40+40`)** | **100 kimg (`+53 min 38 s`)** | **0,0232** | **0,0232 ± 0,0033** | **54,09*** | **0,17 % (0,2 %)** | **Meilleur modèle** (`Healthy` plus net, `Early_Blight` / `Septoria` / début `Late_Blight` ; `Bacterial_Spot` et `Leaf_Mold` proches de feuilles saines) |
| Essai `--gamma=10` | — | non réalisé | non réalisé | non réalisé | non réalisé | Non lancé par manque de temps |
| *Pilote A (indicatif, 600 vs 900 Train)* | *1,008 kimg* | *non calculé* | *—* | *382,39 (Train)* | *80,13 %* | *128 agrandies, sans transfert (protocole différent)* |
| *Pilote A (indicatif, 60 vs 60 `G_ema`)* | *1,008 kimg* | *0,5249* | *—* | *419,92 (Train)* | *82,49 % PNG* | *Ne pas mélanger avec l'évaluation 600 vs 900* |

- **Gain (avec prudence)** : KID divisé par **`11,1`** entre 20 et 100 kimg (`0,2578 → 0,0232`) ; baisse légère entre 60 et 100 kimg (`0,0285 → 0,0232`) sur **1 seule seed** (significativité non démontrée).
- **Exploratoire antérieur (`LeafCNN` 64×64, 3 seeds, ancien pilote saturé uniquement)** : Macro-F1 Test PV `79,49 %` (E1), `76,77 %` (E2), `79,34 %` (E3 5/cl.), `75,03 %` (E3 10/cl.) ; PlantDoc `10,34–11,62 %` ; filtrage C `0/60` avec garde qualité → E3-F bloquée.

---

## Limites honnêtes et travaux non réalisés

- **Conditionnement faible** : `Tomato_Bacterial_Spot` et `Tomato_Leaf_Mold` restent visuellement proches de feuilles saines à 100 kimg ; bords noirs et symétries excessives persistent.
- **Non réalisé sur le modèle 100 kimg** : validation par classifieur indépendant (aucune classe validée), test anti-copie au plus proche voisin Train, `fid50k_full` en cours d'entraînement, filtrage C et classification E3/E3-F (ratios `0,5` et `1`).
- **Non réalisé également** : essai comparatif `--gamma=10` (`--gamma=1` imposé par le temps), entraînement GPU de l'amélioration B (Class Coherence Loss, vérifiée CPU uniquement).
- **Reprises & protocole** : les reprises `--resume` ne restaurent ni Adam ni la probabilité ADA `p` ; **Test PlantVillage et PlantDoc ont déjà été consultés** lors des expériences exploratoires ; PlantDoc contient des doublons inter-classes internes (1 exact exclu + 5 paires `pHash = 0`).

---

## Livrables du projet

- **Rapport final LaTeX (FR)** : [`reports/latex/rapport.tex`](reports/latex/rapport.tex) et [`reports/latex/rapport.pdf`](reports/latex/rapport.pdf) (`pdflatex` + `bibtex`, bibliographie [`reports/latex/refs.bib`](reports/latex/refs.bib))
- **Article IEEE (EN, 6 pages US Letter)** : [`reports/ieee/AgroSynth_Gen_IEEE_Final.pdf`](reports/ieee/AgroSynth_Gen_IEEE_Final.pdf), [`reports/ieee/AgroSynth_Gen_IEEE_Final.tex`](reports/ieee/AgroSynth_Gen_IEEE_Final.tex) (`IEEEtran` + [`reports/ieee/refs.bib`](reports/ieee/refs.bib)), audits [`IEEE_FORMAT_AUDIT.md`](reports/ieee/IEEE_FORMAT_AUDIT.md) et [`IEEE_REMAINING_ISSUES.md`](reports/ieee/IEEE_REMAINING_ISSUES.md)
- **Présentation finale (10 diapos + notes orales + 7 Q/R)** : [`reports/presentation/presentation.pptx`](reports/presentation/presentation.pptx) (générateur natif [`scripts/build_presentation_pptx.py`](scripts/build_presentation_pptx.py))
- **Résultats bruts & courbes Colab T4** : [`reports/transfer_t4/`](reports/transfer_t4/) (`comparison_val.json`, `comparison_val_grid.png`, `stats.jsonl`, `training_options.json`, extraits `6×6`, `transfer_losses.png`)
- **Notebook Colab T4 finalisé** : [`notebooks/colab_stylegan2_transfer_t4.ipynb`](notebooks/colab_stylegan2_transfer_t4.ipynb)
- **Inventaire & audits** : [`reports/inventaire_projet.md`](reports/inventaire_projet.md), [`reports/dataset_before_after.md`](reports/dataset_before_after.md), [`reports/data_checks.md`](reports/data_checks.md), [`reports/rapport_final.md`](reports/rapport_final.md)

---

## Références principales

- Goodfellow et al., *Generative Adversarial Nets*, NeurIPS, 2014.
- Mirza & Osindero, *Conditional Generative Adversarial Nets*, arXiv:1411.1784, 2014.
- Karras et al., *Training Generative Adversarial Networks with Limited Data (StyleGAN2-ADA)*, NeurIPS, 2020.
- Wang et al., *Transferring GANs: Generating Images from Limited Data*, ECCV, 2018.
- Mo et al., *Freeze the Discriminator: a Simple Baseline for Fine-Tuning GANs*, arXiv:2002.10964, 2020.
- Bińkowski et al., *Demystifying MMD GANs (KID)*, ICLR, 2018.
- Heusel et al., *GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium (FID)*, NeurIPS, 2017.
- Hughes & Salathé, *An Open Access Repository of Images on Plant Health (PlantVillage)*, arXiv:1511.08060, 2015.
- Singh et al., *PlantDoc: A Dataset for Visual Plant Disease Detection*, ACM IKDD CoDS-COMAD, 2020.
