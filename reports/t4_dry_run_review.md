# Revue Colab T4 — Baseline A, dry-run 1 kimg

**BLOCKED avant vérification du ZIP.** La copie Colab a été inspectée en lecture seule avant exécution. Les neuf cellules existantes ont été reproduites intégralement dans le chat. Les cellules 0, 1, 4, 7 et 8 utilisent le shell ou subprocess. La cellule 3 charge un binaire local, les cellules 4, 7 et 8 délèguent à des scripts. Aucun pip install, accès réseau explicite ou accès aux secrets n’est visible dans ces cellules. Aucune ancienne cellule n’a été exécutée à cette reprise.

## Sortie de la cellule exécutée dans la copie

```text
MOUNT_CONTENT_DRIVE False
MOUNTINFO_CONTENT_DRIVE False
DOSSIER /content/drive/MyDrive/AgroSynth_Gen/runs/baseline_a_dryrun_01 existe: False
ZIP /content/drive/MyDrive/AgroSynth_Gen/runs/baseline_a_dryrun_01/train_rebuilt.zip existe: False
AssertionError: ZIP reconstruit absent : /content/drive/MyDrive/AgroSynth_Gen/runs/baseline_a_dryrun_01/train_rebuilt.zip
```

Le montage standard n’était pas visible dans le processus qui a exécuté cette cellule. Un montage antérieur ou dans un autre contexte ne peut pas être confirmé par ce résultat. Aucun autre dossier de données Drive n’a été consulté.

## État des contrôles

| Contrôle | Statut et preuve |
|---|---|
| Préflight GPU dans la copie, avant la reprise | PASS antérieur. Sorties exactes : `Tesla T4, 580.82.07` et `PREFLIGHT_T4_OK Tesla T4 2.11.0+cu130 13.0`. |
| SHA-256 du ZIP depuis Colab | NOT TESTED, fichier inaccessible au chemin convenu. Attendu : `daed8b371595a638cf13e1f35ccfc91b3819d4b979481436b9b0c72760455cbb`. |
| Commit du clone NVlabs, versions à la reprise | NOT TESTED, vérifications situées après le contrôle bloquant du ZIP. |
| Compilation NVlabs, détection de l’implémentation de référence | NOT TESTED. |
| Dry-run Baseline A, 1 kimg, 900 images conditionnées, seed 42, batch 16 | NOT TESTED. Aucun pilote ni entraînement exécuté. |
