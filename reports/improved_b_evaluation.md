# Improved B — classificateur réel et gradient CPU

Le classificateur auxiliaire est le **LeafCNN E1 seed 42**. Il a été entraîné sur 900 images Train PlantVillage et son checkpoint a été choisi à l’époque 5 sur Val, accuracy **78,44 %**. Le modèle comporte trois blocs convolutionnels 16/32/48 canaux suivis d’un pooling spatial 4 × 4 et d’une tête linéaire à six classes. Il attend RGB 64 × 64 dans [0,1], obtenu par interpolation bilinéaire. Le chargeur vérifie les poids, expose l’ordre des classes, et le module reste en mode évaluation avec ses paramètres gelés.

Sur les sorties brutes du snapshot A `000001`, six classes avec la seed latente 42 et ψ 0,7, le gradient de la NLL vers les vraies images générées est fini et non nul. Aucun pas d’optimiseur.

| Réseau source | Perte auxiliaire moyenne | RMS du gradient vers l’image | Valeurs non nulles |
|---|---:|---:|---:|
| G | 5,0180 | 0,00043156 | 265 655 |
| G_ema | 11,7195 | 0,00038497 | 84 249 |

Le contrôle isole la connexion entre image et classificateur. La dynamique d’un entraînement B, le passage du gradient à travers les poids du GAN sur T4, la stabilité GPU et une comparaison appariée A/B restent à valider. Les logits et le gradient de ce lot ne renseignent pas sur l’efficacité scientifique de B.

Les deux entraînements E1 seed 42 ont donné le même checkpoint octet par octet (SHA-256 `a3d7ac9e47dce1105c1adfbf78b69f4a735a36ac7e5adf72d5099b8bdee4fd82`). La configuration B référence le fichier du lot apparié sous `outputs/classification_cpu_paired/E1_42.pt`.

```powershell
$snapshot = Join-Path $env:TEMP 'agrosynth-baseline-a-ti2v69_q/pilote/network-snapshot-000001.pkl'
python -B scripts/check_coherence.py --snapshot $snapshot --device cpu
```
