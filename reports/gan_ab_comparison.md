# GAN A/B — comparaison technique

Le nouveau [dossier des configurations appariées](../outputs/autonomous_completion/gan_pair/) a été construit à partir des YAML A/B et du bundle Train reconstruit (SHA-256 `daed8b371595a638cf13e1f35ccfc91b3819d4b979481436b9b0c72760455cbb`). Les deux dry-runs seed 42 confirment les 900 images et conservent **1 000 kimg**. Les trois seeds prévues restent 42, 123 et 2024. Le programme de préparation rejette notamment un écart de budget, de dataset, de réglages de génération ou d’implémentation NVlabs.

Le checkpoint A historique `000001` reste celui du pilote de 1,008 kimg. Les six PNG régénérés sur CPU ont été décodés et vérifiés octet pour octet contre le lot CPU de référence. Les résultats du contrôle de saturation précédent sont rappelés dans [l’audit critique](critical_scientific_audit.md).

### Improved B — test CPU d’un pas ciblé

Le vrai LeafCNN, entraîné sur Train et sélectionné sur Val, reste gelé. Sur deux copies mémoire des réseaux A, la phase `Gmain` de B a exécuté un backward puis un pas Adam limité au poids ToRGB du bloc 256. Le discriminateur et l’auxiliaire n’ont changé ni paramètres ni buffers. Les poids et l’état de l’optimiseur ont été vérifiés avant et après le pas.

| Copie initiale | RMS du gradient ToRGB | Pas | Seul tenseur modifié |
|---|---:|---:|---|
| G | 0,0188885 | 1 | `synthesis.b256.torgb.weight` |
| G_ema | 1,6538149 | 1 | `synthesis.b256.torgb.weight` |

Ces valeurs portent sur le gradient total Gmain avec l’auxiliaire activé, à une entrée et une seed. Elles ne quantifient pas séparément le terme auxiliaire et ne concluent pas à la stabilité d’un entraînement du GAN complet. Les copies modifiées en mémoire n’ont jamais été écrites dans les checkpoints.

**Comparaison scientifique A/B bloquée.** CUDA est indisponible localement. Le Colab/T4 historique constitue une piste, avec autorisation et disponibilité d’un runtime adapté nécessaires avant exécution. Aucun FID, KID ou LPIPS de B. [Preuve du pas CPU](../outputs/autonomous_completion/improved_b_cpu_smoke.json) · [Commandes T4](reproducibility_guide.md)
