# Baseline A — inférence CPU et audit des images

Le pilote historique T4 (seed 42, batch 16, 1,008 kimg) a produit les snapshots `000000` et `000001` et six PNG. Les pertes G et D, respectivement **8,38535** et **0,63665** au dernier tick, proviennent des logs du pilote. Aucun FID n’a été calculé.

La présente mission a régénéré six PNG RGB 256 × 256 en CPU FP32 depuis `G_ema` de `000001`, avec la seed latente 42, ψ 0,7 et bruit constant. Les six images du calcul par lot ont les mêmes pixels que le lot correspondant du diagnostic précédent. L’écrêtage brut est **88,50 %**, les extrêmes des tenseurs sont **−6,497 / +6,890** et la moyenne RGB PNG est **218,26 / 20,20 / 99,63**. Les aplats rouges et magenta restent dominants. Le CLI, exécuté deux fois image par image, a produit six paires de PNG identiques octet par octet. Par rapport au calcul groupé, 204 composantes sur 1 179 648 diffèrent de 1 niveau sur 255.

L’audit antérieur à 60 entrées donnait 82,36 % d’écrêtage de G_ema et 1,21 % pour G sur le dernier checkpoint à ψ 0,7. L’écart absolu intra-classe des PNG était de 54,21/255 pour G_ema et 24,61/255 pour G. Cet écart mesure une variation de pixels qui inclut la palette. Les feuilles et symptômes restent trop flous pour conclure sur la diversité ou la fidélité aux classes. Aucun LPIPS, KID ou FID supplémentaire n’a été calculé.

Le verrouillage du checkpoint et du chemin de sortie est maintenu. L’option de manifeste sert à l’inférence archive en l’absence du ZIP au chemin historique. Elle utilise l’ordre des classes du manifeste du pilote, contrôlé contre le YAML. Le ZIP historique reste à retrouver pour une reprise vérifiable.

```powershell
$pilot = Join-Path $env:TEMP 'agrosynth-baseline-a-ti2v69_q'
python -B scripts/generate.py --checkpoint "$pilot/pilote/network-snapshot-000001.pkl" --class-manifest "$pilot/manifest.json" --device cpu --seeds 42 --truncation 0.7 --output outputs/baseline_a_cli_check
```

[Mesures de cette mission](../outputs/baseline_a_cpu_check/measures.json) · [Comparaison des 60 entrées](../diagnostic_comparison/mesures.json)
