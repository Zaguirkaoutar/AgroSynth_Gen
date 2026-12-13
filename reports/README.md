# Rapports d'audit, dataset avant/après et traces Colab T4 — AgroSynth Gen

Ce dossier versionne les audits scientifiques, la comparaison **dataset avant / après**, les courbes et les traces vérifiées de l'entraînement StyleGAN2-ADA sur Google Colab T4.

> *Note Git :* les dossiers de génération des livrables académiques (`reports/latex/`, `reports/ieee/`, `reports/presentation/`, `reports/figures_rapport/`, `ieee_final/`), ainsi que les données lourdes (`data/`, `archives/`, `.zip`, `.pkl`, `log.txt` > 45 Mo), sont volontairement exclus de Git via `.gitignore` et conservés localement / sur Google Drive.

## Documents et traces clés dans Git

| Document / Dossier | Description |
|---|---|
| [`dataset_before_after.md`](dataset_before_after.md) + [`dataset_before_after.png`](dataset_before_after.png) | Comparaison **Dataset Avant / Après** : déduplication `9 350 → 9 316` (−34 doublons, 0 fuite) et correction `128→256` agrandi vers `256×256` natif (MAE `8,17/255`). |
| [`distribution_avant_apres.png`](distribution_avant_apres.png) & [`distribution_splits.png`](distribution_splits.png) | Distributions par classe avant/après nettoyage et répartition Train / Val / Test / PlantDoc. |
| [`controle_visuel_train.png`](controle_visuel_train.png) | Grille de contrôle visuel des 6 classes d'entraînement. |
| [`data_checks.md`](data_checks.md) & [`data_card.md`](data_card.md) | Audit anti-fuite complet (pHash 8 orientations) et Data Card officielle. |
| [`stats_par_classe.csv`](stats_par_classe.csv) & [`dataset_manifest.csv`](dataset_manifest.csv) | Effectifs vérifiés par classe et manifeste SHA-256 des partitions. |
| [`transfer_t4/`](transfer_t4/) | Résultats finaux Colab T4 (`100 kimg`) : `comparison_val.json`, `comparison_val_grid.png`, `stats.jsonl`, `training_options.json`, extraits `6×6` et courbes PNG. |
| [`inventaire_projet.md`](inventaire_projet.md) & [`rapport_final.md`](rapport_final.md) | Inventaire complet des 18 tâches (faites / partielles / non réalisées) et synthèse Markdown. |
