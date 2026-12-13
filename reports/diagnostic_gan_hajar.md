# Baseline A — diagnostic du checkpoint et réglages A/B

## Résultats mesurés

Sur **600 images générées** et **900 images Train**, G_ema donne **80,1254 %** de pixels écrêtés, un **FID de 382,3898** et une **distance moyenne au plus proche Train de 0,982807**. Aucun doublon exact de pixels avec Train n’a été observé. Le taux de 88,50 % mesuré précédemment concernait six sorties avec un seul latent.

| Classe | Pixels écrêtés | Distance moyenne au plus proche Train |
|---|---:|---:|
| Bacterial Spot | 75,81 % | 0,987390 |
| Early Blight | 80,91 % | 0,970269 |
| Healthy | 81,98 % | 0,973759 |
| Late Blight | 81,94 % | 0,976484 |
| Leaf Mold | 77,98 % | 0,999568 |
| Septoria Leaf Spot | 82,14 % | 0,989372 |

Le CSV a été vérifié pour les 600 clés classe–seed uniques et les agrégats d’écrêtage et de distance. [Mesures JSON](diagnostic_baseline_a_100_par_classe/metrics.json) · [CSV par image](diagnostic_baseline_a_100_par_classe/per_image.csv) · [Écrêtage par classe](diagnostic_baseline_a_100_par_classe/ecretage_par_classe.png)

## Protocole

Le diagnostic porte sur G_ema du snapshot historique `network-snapshot-000001.pkl`. Il génère 100 images pour chacune des six classes, seeds latentes 42 à 141, ψ 0,7 et bruit constant. L’écrêtage compte les pixels pour lesquels au moins un canal de `127,5 × sortie + 128` sort de [0,255], avant conversion PNG.

La référence est le ZIP Train reconstruit vérifié, avec 900 images (150 par classe), conditionnement issu de `dataset.json` et même manifeste CSV que le pilote. L’archive historique a un SHA-256 distinct et reste indisponible. Le FID compare des features Inception NVlabs de dimension 2 048 et est descriptif à ces effectifs. La distance aux voisins est la distance euclidienne entre features Inception normalisées L2, avec recherche sur tout Train. Les doublons exacts sont contrôlés par empreinte des pixels RGB. Ces deux contrôles signalent des ressemblances sans démontrer à eux seuls l’absence de mémorisation.

## Réglages candidats

Les YAML A et B fixent désormais les LR déclarés de G et D à 0,0015 et R1 à 10. Le log archivé du pilote indique 0,0025 pour les deux LR déclarés et R1 à 1. Le lanceur applique les nouveaux réglages à la configuration NVlabs avant l’ajustement interne de la régularisation différée. A et B restent appariés. Ils diffèrent sur le terme auxiliaire, avec la NLL des probabilités de la classe cible, équivalente à l’entropie croisée. Le classificateur reste gelé et le poids du terme est 0,1.

Les deux dry-runs confirment les réglages, le conditionnement par classe, 900 images et le budget inchangé. Ils ne démontrent pas une réduction de l’écrêtage. L’export Improved B attend un snapshot B réel, utilise ψ 0,7 par défaut et écrit dans `data/synthetic/improved_b/<classe>/seedNNNN.png`. Aucun nouveau checkpoint B n’a été entraîné. Les douze tests locaux passent. [Dry-run A](diagnostic_gan_dry_runs/baseline_a.log) · [Dry-run B](diagnostic_gan_dry_runs/improved_b.log)

```powershell
$pilot = Join-Path $env:TEMP 'agrosynth-baseline-a-ti2v69_q'
$bundle = Join-Path $env:TEMP 'agrosynth-validation-krjrc3hm/train_bundle/train.zip'
python -B scripts/diagnose_gan.py --checkpoint "$pilot/pilote/network-snapshot-000001.pkl" --class-manifest "$pilot/manifest.json" --archive $bundle --detector outputs/autonomous_completion/inception-2015-12-05.pt --output reports/diagnostic_baseline_a_100_par_classe
python -B scripts/generate.py --config configs/stylegan_improved_b.yaml --checkpoint CHEMIN_SNAPSHOT_B --device cpu
```
