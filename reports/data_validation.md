# Validation des données livrées

## Récupération des sources publiques

La source publique PlantVillage a été téléchargée dans un nouvel emplacement (689 512 690 octets, SHA-256 `31503970274c82dd26ddb1decb8cf3e7d49bc0420b4281b23abc0201bffce097`). Les **1 800 images** PlantVillage livrées sont reproduites exactement à partir de cette archive, après orientation EXIF, conversion RGB et recadrage centré Lanczos à 128 × 128, en suivant les manifestes historiques. Le code vérifie les pixels sans toucher au split. Cela ne reconstruit pas la sélection historique depuis tout le corpus brut ou le ZIP 256 × 256 exact du pilote.

La source publique PlantDoc a aussi été téléchargée dans un nouvel emplacement (984 592 720 octets, SHA-256 `94e2b99a500a63efbd48923ed48588fbb01f9b1db66a2d3b5c24eed6466da20f`). Appliquer la rotation EXIF reproduit 589 PNG sur 597. Les huit écarts correspondent à des rotations EXIF absentes de la préparation historique. Une passe complète **sans rotation EXIF** reproduit exactement les **2 397 images livrées**, soit 900 Train, 450 Val, 450 Test et 597 PlantDoc. Cette vérification d’orientation ne modifie aucun original et ne résout pas les deux labels PlantDoc contradictoires. [Source PlantVillage](https://www.kaggle.com/datasets/emmarex/plantdisease) · [Source PlantDoc](https://github.com/pratikkayal/PlantDoc-Dataset) · [Vérification complète par ligne](../outputs/autonomous_completion/raw_historical_crop/) · [Audit des huit orientations](../outputs/autonomous_completion/raw_plantdoc_orientation_audit.json)

## Audit de la livraison

Commande depuis la racine, avec une destination neuve :

```powershell
python -B scripts/prepare_data.py --output outputs/data_audit_full
```

Les 900 Train, 450 Val, 450 Test PlantVillage et 597 PlantDoc sont des PNG RGB 128 × 128 lisibles. Les labels sont validés contre les six classes du YAML. Les quatre CSV exportés et les paires signalées sont dans [outputs/data_audit_full](../outputs/data_audit_full/). Les fichiers et les partitions d’origine ont été conservés. Une image non conforme arrête l’export en identifiant le fichier pour une correction traçable.

| Contrôle | Paires internes | Paires entre partitions |
|---|---:|---:|
| SHA-256 des pixels avec dimensions | 1 | 0 |
| pHash enregistré, Hamming ≤ 4 | 6 | 0 |
| pHash DCT recalculé à l’orientation livrée, Hamming ≤ 4 | 6 | 0 |
| Groupe livré | 0 | 0 |

La paire exacte PlantDoc associe `Tomato_Bacterial_Spot_plantdoc_0007.png` et `Tomato_Septoria_Leaf_Spot_plantdoc_0136.png`. Les deux labels étant incompatibles, les deux entrées sont exclues de l’évaluation externe. Les autres quasi-doublons restent signalés, sans relabellisation. Le pHash n’établit pas l’indépendance par plante ou scène et le contrôle n’a pas couvert les huit orientations des sources originales.

Le manifeste Train local concorde avec les 900 lignes livrées. Les deux ZIP Train accessibles, reconstruits et imbriqués dans l’archive Colab, ont des empreintes distinctes. Leurs **901 entrées** (900 PNG et `dataset.json`) sont identiques octet par octet après décompression et dans le même ordre. Les horodatages ZIP diffèrent pour les 901 entrées. Le ZIP exact du pilote historique reste introuvable. Voir les empreintes de la [mission précédente](final_status.md#provenance-des-données) et la [comparaison des entrées](../outputs/autonomous_completion/train_zip_comparison.json). La sélection historique et la déduplication complète du corpus brut restent hors de la reproduction image par image.
