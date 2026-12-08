# AgroSynth Gen

**Synthèse de symptômes végétaux par StyleGAN2-ADA**
Projet d'intelligence artificielle générative visuelle, domaine : agriculture intelligente.

## Description

Les modèles de classification des maladies végétales ont besoin de beaucoup d'images, alors que certaines maladies en ont très peu dans les jeux de données publics. AgroSynth Gen génère des images artificielles de feuilles de tomate malades avec un modèle génératif **StyleGAN2-ADA conditionnel** (entraîné depuis zéro), puis mesure expérimentalement si ces images améliorent la classification.

**Problématique :** comment générer des images réalistes de feuilles de tomate présentant différentes maladies afin d'augmenter les données disponibles et d'améliorer les performances des classifieurs ?

> L'amélioration des performances n'est pas garantie : elle doit être démontrée expérimentalement.

## Objectifs

- Préparer un jeu de données propre, sans fuite entre partitions.
- Entraîner StyleGAN2-ADA et générer des images par classe de maladie.
- Comparer trois configurations :
  - **A** : StyleGAN2-ADA conditionnel standard (référence) ;
  - **B** : ajout d'une perte de cohérence de classe (classifieur auxiliaire gelé) ;
  - **C** : filtrage des images générées (confiance du classifieur + distance aux images réelles).
- Entraîner un même classifieur avec images réelles seules, réelles + augmentation classique, réelles + synthétiques, puis comparer (Macro F1, rappel par classe, précision), avec au moins 3 graines.
- Tester la généralisation sur PlantDoc (aucun réentraînement sur ce jeu).

## Équipe et organisation

| Membre | Responsabilité | Branche |
|---|---|---|
| Nawal | Collecte et préparation des données | `feature/data-preprocessing` |
| Hajar | StyleGAN2-ADA et génération d'images | `feature/stylegan-training` |
| Kaoutar | Classification, filtrage et évaluation | `feature/evaluation-filtering` |

La branche `main` contient la version intégrée du projet.

## Données

### Sources

| Jeu de données | Source | Usage |
|---|---|---|
| PlantVillage | [Kaggle : emmarex/plantdisease](https://www.kaggle.com/datasets/emmarex/plantdisease) | Entraînement du générateur et des classifieurs, validation, test |
| PlantDoc | [GitHub : pratikkayal/PlantDoc-Dataset](https://github.com/pratikkayal/PlantDoc-Dataset) | **Test externe uniquement** |

PlantDoc n'est jamais utilisé pour entraîner le générateur ni pour choisir des paramètres.

### Classes retenues

6 classes de tomate, présentes dans les deux jeux de données :

| Classe (nom court) | Dossier PlantVillage | Dossier PlantDoc |
|---|---|---|
| Tomato_Healthy | `Tomato_healthy` | `Tomato leaf` |
| Tomato_Early_Blight | `Tomato_Early_blight` | `Tomato Early blight leaf` |
| Tomato_Late_Blight | `Tomato_Late_blight` | `Tomato leaf late blight` |
| Tomato_Bacterial_Spot | `Tomato_Bacterial_spot` | `Tomato leaf bacterial spot` |
| Tomato_Leaf_Mold | `Tomato_Leaf_Mold` | `Tomato mold leaf` |
| Tomato_Septoria_Leaf_Spot | `Tomato_Septoria_leaf_spot` | `Tomato Septoria leaf spot` |

La classe PlantDoc `Tomato leaf` est interprétée comme une feuille saine.

### Préparation

Tout est réalisé par `scripts/prepare_data.py` (graine fixe : 42) :

1. Vérification des images corrompues.
2. Détection des quasi-doublons par hachage perceptuel (pHash 64 bits, calculé sur 8 orientations, seuil de Hamming ≤ 4) ; une image est conservée par groupe de quasi-doublons.
3. Gel des partitions `Train`, `Val` et `Test` **après** déduplication et **avant** le sous-échantillonnage, pour éviter les fuites et permettre l'extension éventuelle à 300 images/classe (`Train complet admissible` = 8 416 images). Un contrôle automatique vérifie l'absence de chevauchement pHash (8 orientations, Hamming ≤ 4) et SHA-256 entre partitions et entre PlantVillage et PlantDoc.
4. Même effectif actif par classe : **150 Train / 75 Val / 75 Test** (régime de rareté simulée).
5. Recadrage centré et redimensionnement en **128×128** (et préparation **256×256** disponible depuis les sources d'origine via `scripts/prepare_data.py --sizes 128 256`), sauvegarde en PNG RGB uint8. La normalisation n'est pas appliquée dans les fichiers : StyleGAN2-ADA convertit lui-même vers [-1, 1], et les classifieurs normalisent dans leur chargeur de données.

### Effectifs

| Classe | PlantVillage brut | Après dédup. | Train | Val | Test | PlantDoc (après dédup.) |
|---|---|---|---|---|---|---|
| Tomato_Bacterial_Spot | 2127 | 2116 | 150 | 75 | 75 | 107 |
| Tomato_Early_Blight | 1000 | 1000 | 150 | 75 | 75 | 84 |
| Tomato_Healthy | 1591 | 1578 | 150 | 75 | 75 | 63 |
| Tomato_Late_Blight | 1909 | 1900 | 150 | 75 | 75 | 107 |
| Tomato_Leaf_Mold | 952 | 951 | 150 | 75 | 75 | 91 |
| Tomato_Septoria_Leaf_Spot | 1771 | 1771 | 150 | 75 | 75 | 145 |

Aucune image corrompue n'a été détectée. Détails dans `reports/data_card.md` et `reports/stats_par_classe.csv`.

### Remarques et limites

- Le fond et l'éclairage varient selon la classe dans PlantVillage (biais connu) : un classifieur peut s'appuyer sur le fond plutôt que sur la maladie, ce qui peut limiter la généralisation sur PlantDoc.
- PlantDoc est petit (63 à 145 images par classe) : les résultats du test externe auront de larges intervalles de confiance.
- Le seuil du pHash est un choix empirique ; il retire les quasi-doublons stricts mais pas forcément deux photos différentes de la même feuille.
- Licences : à vérifier sur les pages des deux jeux de données avant toute redistribution.

## Structure du dépôt

```
AgroSynth_Gen/
├── data/
│   ├── train/                  # 150 images par classe + dataset.json (labels StyleGAN2-ADA)
│   ├── val/                    # 75 images par classe
│   ├── test/                   # 75 images par classe
│   ├── external_plantdoc/      # PlantDoc, test externe uniquement
│   ├── metadata.csv            # image, classe, partition, source, pHash, groupe
│   ├── train.csv / val.csv / test.csv / external_plantdoc.csv
│   └── class_names.json        # correspondance classe -> indice
├── samples/                    # échantillon d'images pour consultation rapide
├── reports/                    # Data Card, graphiques, contrôle visuel, statistiques
├── scripts/
│   ├── prepare_data.py         # préparation reproductible 128/256 (Nawal)
│   ├── audit_data.py           # contrôle anti-fuite, fonds/cadrage et manifestes (Nawal)
│   ├── generate_images.py      # génération d'images (Hajar)
│   ├── filter_images.py        # filtrage des images synthétiques (Kaoutar)
│   └── evaluate.py             # évaluation (Kaoutar)
├── configs/  docs/  notebooks/  outputs/  src/  tests/
├── requirements.txt
└── pyproject.toml
```

## Reproduire la préparation des données

Le script a été exécuté sur Kaggle (PlantVillage ajouté comme entrée du notebook, Internet activé) :

```bash
pip install imagehash pyyaml
git clone https://github.com/pratikkayal/PlantDoc-Dataset.git
python scripts/prepare_data.py --config configs/base.yaml \
  --pv-root /kaggle/input/datasets/emmarex/plantdisease/PlantVillage \
  --pd-root PlantDoc-Dataset \
  --out-dir /kaggle/working/data \
  --reports-dir /kaggle/working/reports \
  --sizes 128 256 --make-zips
```

Pour auditer le jeu déjà déposé dans `data/` et régénérer les manifestes CSV et graphiques de contrôle :

```bash
python scripts/audit_data.py --data-dir data --reports-dir reports
```

Avec la même graine (`42`), les partitions obtenues sont identiques.

## Utiliser les données

- **Génération (StyleGAN2-ADA)** : utiliser `data/train/` ; les étiquettes de classe sont dans `data/train/dataset.json`.
- **Classification et évaluation** : Train pour l'entraînement, Val pour les seuils et le choix des paramètres, Test pour l'évaluation finale (à ne pas utiliser pour régler quoi que ce soit), `data/external_plantdoc/` pour le test externe.

## Avancement

- [x] Collecte, nettoyage et partitionnement des données
- [x] Data Card et graphiques de distribution
- [ ] Entraînement StyleGAN2-ADA : baseline A et amélioration B
- [ ] Classifieur auxiliaire et filtrage C
- [ ] Expériences de classification (réel / réel + augmentation / réel + synthétique, 3 graines minimum)
- [ ] Test externe sur PlantDoc
- [ ] Rapport scientifique et démonstration

## Références

- Karras et al., *Training Generative Adversarial Networks with Limited Data* (StyleGAN2-ADA), 2020.
- Hughes et Salathé, *An open access repository of images on plant health to enable the development of mobile disease diagnostics* (PlantVillage), 2015.
- Singh et al., *PlantDoc: A Dataset for Visual Plant Disease Detection*, 2020.

*Références à vérifier (titres, années) avant le rapport final.*
