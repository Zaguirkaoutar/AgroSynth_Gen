# Reproduction et exécution externe

Exécuter depuis la racine avec Python, PyTorch et les dépendances du dépôt. Versions locales utilisées : Python 3.12.10, PyTorch 2.15.0+cpu, LPIPS 0.1.4 et NVIDIA StyleGAN2-ADA au commit enregistré dans le README. Choisir de nouvelles destinations pour chaque répétition. Les chemins ci-dessous sont ceux du contrôle actuel et sont modifiables par les arguments.

## Validation locale

```powershell
$t = Join-Path $env:TEMP ('agrosynth-test-' + [guid]::NewGuid())
python -B -m pytest -q -p no:cacheprovider --basetemp $t
python -B -m pip check
git diff --check
python -B scripts/check_stylegan_env.py --cpu
python -B scripts/prepare_data.py --output outputs/repro_data_audit
python -B scripts/validate_raw_provenance.py --plantvillage outputs/autonomous_completion/raw_candidate_PlantVillage.zip --plantdoc outputs/autonomous_completion/raw_candidate_PlantDoc.zip --ignore-exif --output outputs/repro_raw_pixels
python -B scripts/evaluate.py --run outputs/classification_cpu_paired --output outputs/repro_classification
```

La dernière commande reproduit les prédictions archivées pour vérifier les mesures avec les modèles déjà figés. Elle ne sert pas à choisir une configuration.

```powershell
$pilot = Join-Path $env:TEMP 'agrosynth-baseline-a-ti2v69_q'
$bundle = Join-Path $env:TEMP 'agrosynth-validation-krjrc3hm/train_bundle'
$model = "$pilot/pilote/network-snapshot-000001.pkl"
$env:OMP_NUM_THREADS = '3'
python -B scripts/generate.py --checkpoint $model --class-manifest "$pilot/manifest.json" --device cpu --seeds 42 --truncation 0.7 --output outputs/repro_baseline
python -B scripts/check_improved_b_step.py --snapshot $model --output outputs/repro_improved_b_step.json
python -B scripts/evaluate_image_quality.py --archive "$bundle/train.zip" --detector outputs/autonomous_completion/inception-2015-12-05.pt --samples G=diagnostic_comparison/G --samples G_ema=diagnostic_comparison/G_ema --output outputs/repro_image_quality
python -B scripts/filter_images.py --checkpoint outputs/classification_cpu_paired/E1_42.pt --input diagnostic_comparison/G_ema --quality-gate --output outputs/repro_filter_ema
python -B scripts/train_classifier.py --synthetic diagnostic_comparison/G_ema --filtered outputs/repro_filter_ema --output outputs/repro_e3f
```

Le dernier appel est attendu en **échec de prévalidation** sur le lot pilote, sans entraîner de modèle ni créer le dossier E3-F. Avec un nouveau lot et au moins cinq acceptations par classe, il entraîne E1/E2/E3 et E3-F appariés. Fournir le même lot avant filtrage dans `--synthetic`. Attendre un dossier avec poids, historiques Val et listes d’images par seed. Figer le protocole avant une évaluation finale. Le détecteur Inception a été téléchargé depuis l’URL officielle déclarée par NVlabs. Les deux poids LPIPS et les empreintes du détecteur sont documentés dans [le rapport de qualité](fid_kid_lpips_evaluation.md).

## Runtime T4 après autorisation

Préparer un répertoire de travail séparé avec le projet, le clone NVlabs, le bundle Train vérifié et le checkpoint auxiliaire `outputs/classification_cpu_paired/E1_42.pt`. Le bundle reconstruit sert à un **nouveau** run apparié. Pour reprendre le pilote historique, retrouver l’archive exacte enregistrée. Suivre la [procédure Colab](../docs/STYLEGAN_COLAB.md) et documenter les versions et le correctif effectivement appliqué dans le répertoire de travail.

```bash
python -B scripts/check_stylegan_env.py
python -B scripts/prepare_paired_gan.py --bundle /content/train_bundle --output outputs/paired_t4_v1
run=outputs/paired_t4_v1
python -B scripts/train_baseline_a.py --config "$run/baseline_a.json" --seed 42 --dry-run
python -B scripts/train_improved_b.py --config "$run/improved_b.json" --reference-config "$run/baseline_a.json" --seed 42 --dry-run
```

Attendre les contrôles CUDA, extensions, R1/ADA et mini-forward, puis deux dry-runs avec 900 images et 1 000 kimg. Le [protocole](validation_plan.md) inclut une comparaison d’inférence FP32/FP16 native à exécuter sur T4 avant les runs. Avec un runtime autorisé pour la durée nécessaire, lancer la comparaison appariée complète :

```bash
for seed in 42 123 2024; do
  python -B scripts/train_baseline_a.py --config "$run/baseline_a.json" --seed "$seed" || exit 1
  python -B scripts/train_improved_b.py --config "$run/improved_b.json" --reference-config "$run/baseline_a.json" --seed "$seed" || exit 1
done
```

Attendre six runs, chacun avec journal, courbes et snapshot final de 1 000 kimg. Utiliser les chemins de snapshots écrits dans ces journaux. Pour chaque paire, choisir deux destinations PNG nouvelles dédiées à la seed d’entraînement. Générer les mêmes latents et labels, puis calculer les mesures A/B avec la même référence Train :

```bash
python -B scripts/generate.py --config "$run/baseline_a.json" --checkpoint "$SNAPSHOT_A" --seeds 42 123 2024 7 19 31 53 79 101 137 --truncation 0.7 --output "$PNG_A"
python -B scripts/generate.py --config "$run/improved_b.json" --checkpoint "$SNAPSHOT_B" --seeds 42 123 2024 7 19 31 53 79 101 137 --truncation 0.7 --output "$PNG_B"
python -B scripts/evaluate_image_quality.py --archive /content/train_bundle/train.zip --detector /content/inception-2015-12-05.pt --samples "A=$PNG_A" --samples "B=$PNG_B" --device cuda --output "$METRICS_DIR"
```

Le nombre d’images et l’ensemble de référence prévus pour une comparaison confirmatoire doivent être figés à l’avance. Le bloc à 60 images ci-dessus produit une comparaison pilote reproductible. Pour FID à grande taille, conserver le `fid50k_full` du journal d’entraînement et publier son jeu de référence et ses limitations.
