# agent.md — Projet AgroSynth Gen

Ce fichier donne à tout agent de code (Claude Code, Copilot, Cursor, etc.) le contexte et les règles du projet. **Lis-le en entier avant d'écrire du code.**

## 1. Contexte

- **Objectif** : générer des images synthétiques de feuilles de tomate malades avec **StyleGAN2-ADA** (conditionné par classe), les filtrer, puis mesurer si elles améliorent un classificateur de maladies.
- **Données** : PlantVillage (Kaggle) pour l'entraînement ; PlantDoc (GitHub) uniquement comme **test externe** sur images réelles.
- **Classes** : 4 à 6 maladies de tomate (choix fait par Nawal ; le fichier `configs/classes.yaml` fait foi).
- **Langue** : documentation, rapport et messages de commit en français ; noms de variables, fonctions et code en anglais.

## 2. Équipe et responsabilités

| Membre | Branche | Périmètre |
|---|---|---|
| Nawal | `feature/data-preprocessing` | Collecte, nettoyage (corrompues, doublons, pHash), prétraitement, split Train/Val/Test, analyse des classes, Data Card |
| Hajar | `feature/stylegan-training` | Environnement GPU/CUDA, StyleGAN2-ADA, Baseline A, amélioration B (Class Coherence Loss), génération des images |
| Kaoutar | `feature/evaluation-filtering` | Classificateur auxiliaire, amélioration C (filtrage), classification finale (3 expériences), métriques, évaluation des images générées, test externe PlantDoc |
| Tous | `main` | Intégration, README, rapport final, présentation et démo |

Quand une tâche touche le périmètre d'un autre membre, **ne modifie pas ses fichiers** : propose le changement via une issue ou une Pull Request.

## 3. Structure du dépôt

```
agrosynth-gen/
├── agent.md
├── README.md
├── requirements.txt
├── configs/                 # classes.yaml, paramètres d'entraînement, seeds
├── data/                    # NON versionné (.gitignore)
│   ├── raw/                 # PlantVillage, PlantDoc bruts
│   ├── processed/           # images nettoyées : <classe>/<image>.png
│   ├── splits/              # train.csv, val.csv, test.csv
│   ├── synthetic/           # <modele>/<classe>/*.png  (modele = baseline_a | improved_b)
│   └── synthetic_filtered/  # sortie du filtrage C
├── src/
│   ├── data/                # Nawal
│   ├── gan/                 # Hajar (wrappers autour de stylegan2-ada-pytorch)
│   ├── classifier/          # Kaoutar
│   ├── filtering/           # Kaoutar
│   └── evaluation/          # Kaoutar
├── scripts/                 # points d'entrée en ligne de commande
├── notebooks/               # exploration uniquement, jamais de logique critique
├── reports/                 # figures, tableaux, Data Card, rapport
├── checkpoints/             # NON versionné (.pkl, .pt)
└── tests/
```

Le dépôt officiel `NVlabs/stylegan2-ada-pytorch` est cloné dans `third_party/` (ou ajouté en sous-module) et **n'est pas modifié directement** : les changements (ex. Class Coherence Loss) vivent dans `src/gan/` ou dans un patch documenté.

## 4. Règles scientifiques (non négociables)

1. **Pas de fuite de données.**
   - Le split Train/Val/Test est fait **avant** toute augmentation ou génération.
   - Les images identiques ou quasi identiques (clusters pHash) doivent rester **dans le même split**.
   - StyleGAN2-ADA et le classificateur auxiliaire sont entraînés **uniquement sur Train**.
   - Les images synthétiques ne sont ajoutées **qu'à Train**, jamais à Val ni à Test.
   - Test n'est utilisé qu'une seule fois, pour l'évaluation finale. Val sert au choix des hyperparamètres et au early stopping.
   - PlantDoc n'est jamais utilisé pour l'entraînement ni pour la validation.
2. **Reproductibilité.** Toutes les expériences fixent les seeds (Python, NumPy, PyTorch, DataLoader). Minimum **3 seeds** (par défaut `42`, `123`, `2024`, définis dans `configs/`).
3. **Expériences de classification finale** :
   - E1 : Real Images Only.
   - E2 : Real Images + Classical Data Augmentation.
   - E3 : Real Images + Synthetic Images, avec **au moins deux proportions** de synthétique.
4. **Métriques** : Accuracy, Precision, Recall, Macro F1-score. Rapporter **moyenne ± écart-type** sur les seeds et un **intervalle de confiance Bootstrap à 95 %**.
5. **Mémorisation** : mesurer les distances au plus proche voisin réel et vérifier les doublons entre synthétique et Train réel. Ne jamais présenter des images mémorisées comme de la « génération ».
6. **Comparaison honnête** : A vs B vs C se comparent avec les mêmes données, les mêmes seeds et les mêmes hyperparamètres de classification. Rapporter aussi les résultats négatifs.

## 5. Contrats d'interface entre les modules

- **Splits** : `data/splits/{train,val,test}.csv` avec les colonnes `path,label,source,group_id` (`group_id` = cluster pHash).
- **Format images pour StyleGAN2-ADA** : résolution carrée en puissance de 2 (256×256 par défaut), converties avec `dataset_tool.py` ; les labels de classe sont dans `dataset.json`.
- **Classificateur auxiliaire** (Kaoutar → Hajar) : fonction `load_classifier(ckpt_path)` et `predict_proba(images) -> Tensor[N, num_classes]`, avec le même ordre de classes que `configs/classes.yaml`.
- **Images synthétiques** (Hajar → Kaoutar) : `data/synthetic/<modele>/<classe>/seed<NNNN>.png`, la classe demandée figure dans le chemin.
- **Sortie du filtrage** : `data/synthetic_filtered/` avec la même arborescence + un CSV `filter_report.csv` (confiance, similarité, raison d'exclusion).

## 6. Environnement et commandes

- Python 3.x avec PyTorch ; GPU/CUDA requis pour StyleGAN2-ADA. Le dépôt officiel cible des versions précises de PyTorch/CUDA : **vérifier la compatibilité avec le GPU disponible** avant l'entraînement et documenter la version retenue dans le README.
- Dépendances dans `requirements.txt` ; toute nouvelle dépendance est justifiée dans la PR.
- Chaque script s'exécute depuis la racine : `python scripts/<nom>.py --config configs/<fichier>.yaml`.
- Tests : `pytest tests/`. Lint/format : `ruff` et `black` si configurés.

## 7. Conventions de code et de Git

- Une branche par personne (voir §2) ; PR vers `main` relue par **au moins un autre membre**.
- Commits courts, au format `type: description` (`feat`, `fix`, `docs`, `refactor`, `test`, `chore`).
- Ne **jamais** versionner : données, checkpoints (`.pkl`, `.pt`, `.pth`), `data/`, environnements virtuels, secrets. Utiliser `.gitignore` ; pour les gros fichiers, un stockage externe ou Git LFS.
- Code typé quand c'est raisonnable, docstrings courtes, pas de chemins en dur (tout passe par `configs/`).
- Les notebooks ne servent qu'à explorer ; la logique réutilisable va dans `src/`.

## 8. Définition de « terminé » pour une tâche

- [ ] Le script s'exécute de bout en bout depuis la racine du dépôt.
- [ ] Les seeds et les paramètres sont dans `configs/`.
- [ ] Les sorties (tableaux, figures, logs) sont enregistrées dans `reports/`.
- [ ] Aucune fuite de données (voir §4.1) et un test ou une vérification le prouve.
- [ ] Le README ou la Data Card est mis à jour.
- [ ] La PR est ouverte et relue.

## 9. Comportement attendu de l'agent

- Commence par lire ce fichier, puis explore le dépôt existant avant de créer de nouveaux fichiers.
- Pose une question si une décision peut invalider un résultat scientifique (split, classes, proportions de synthétique) plutôt que de deviner.
- Travaille par petites étapes vérifiables et indique clairement ce qui a été testé et ce qui ne l'a pas été.
- N'invente jamais de résultats, de métriques ni de chemins de fichiers : exécute le code ou dis que tu ne l'as pas pu.
- Respecte le périmètre du membre pour qui tu travailles (§2).

## 10. Prompts de référence — partie de Hajar (StyleGAN2-ADA & génération)

Ces prompts couvrent le périmètre de Hajar (branche `feature/stylegan-training`). À utiliser dans l'ordre. L'amélioration B dépend du classificateur auxiliaire livré par Kaoutar (§5) ; tant qu'il n'est pas disponible, utiliser un classificateur factice qui respecte la même interface pour tester le code.

### Prompt H1 — Environnement, Baseline A et génération

```
Lis d'abord agent.md. Tu travailles pour Hajar sur la branche feature/stylegan-training.

1. Prépare l'environnement : clone NVlabs/stylegan2-ada-pytorch dans third_party/, vérifie la compatibilité Python/PyTorch/CUDA avec le GPU disponible, et écris un script de vérification (import, test CUDA, mini-forward du générateur). Documente la configuration retenue dans le README.
2. Configure l'entraînement Baseline A : StyleGAN2-ADA depuis zéro, conditionné par classe (--cond=1), sur Train uniquement (dataset zip créé à partir de data/splits/train.csv), résolution 256x256, paramètres dans configs/stylegan_baseline_a.yaml.
3. Écris scripts/train_baseline_a.py (wrapper autour de train.py) avec sauvegarde régulière des checkpoints, reprise d'entraînement et export des courbes (pertes, FID si disponible).
4. Écris scripts/generate.py : génération d'images par classe vers data/synthetic/baseline_a/<classe>/seedNNNN.png, avec seeds reproductibles et truncation configurable.
Ne modifie pas directement le code officiel de NVlabs. Dis clairement ce que tu as pu exécuter et ce qui reste à lancer sur le GPU.
```

### Prompt H2 — Amélioration B (Class Coherence Loss) et comparaison A / B

```
Lis d'abord agent.md. Tu travailles pour Hajar sur la branche feature/stylegan-training. Le classificateur auxiliaire est fourni par Kaoutar via load_classifier(ckpt_path) et predict_proba(images) (voir §5 de agent.md).

1. Dans src/gan/ : implémente l'amélioration B, la Class Coherence Loss. Le classificateur est gelé ; pendant l'entraînement, les images générées pour la classe c passent dans le classificateur, et une cross-entropy vers c (pondérée par un coefficient lambda configurable) est ajoutée à la perte du générateur. Fournis le patch de façon isolée et documentée, sans casser la Baseline A.
2. Écris scripts/train_improved_b.py et configs/stylegan_improved_b.yaml (mêmes données, même résolution, même budget d'entraînement et même seed que la Baseline A).
3. Génère les images du modèle B vers data/synthetic/improved_b/<classe>/seedNNNN.png avec scripts/generate.py.
4. Prépare la comparaison A vs B : taux où le classificateur reconnaît la classe demandée, courbes d'entraînement des deux modèles, et exemples d'images côte à côte, dans reports/.
Précise les hypothèses prises (taille d'image du classificateur, normalisation, différentiabilité du pipeline) et vérifie que la perte supplémentaire ne fait pas diverger l'entraînement.
```
