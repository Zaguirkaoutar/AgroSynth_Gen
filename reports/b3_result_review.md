# B3 — Revue du gradient archivé

**Verdict : interprétable comme test de connexion, à corriger pour attribuer l’écart de RMS ou juger l’utilité du gradient.** Aucun calcul sur les checkpoints n’a été relancé.

| Réseau, snapshot `000001` | RMS total sur `synthesis.b256.torgb.weight` | Pas Adam | Tenseurs modifiés |
|---|---:|---:|---|
| `G` | 0,01888848841190338 | 1 | Poids ToRGB 256 uniquement |
| `G_ema` | 1,6538149118423462 | 1 | Poids ToRGB 256 uniquement |

Le rapport des normes vaut **×87,56**. Le discriminateur et LeafCNN restent gelés et leurs états inchangés. Le test remesure une copie CPU en FP32, avec le même tirage PyTorch (seed 42 réinitialisée à chaque réseau), la classe 0 `Tomato_Bacterial_Spot` et le bruit constant. Le mélange de styles hérité de NVlabs reste activé avec une probabilité de 0,9 et le script réinitialise aussi l’état aléatoire qui pilote ce mélange. Sources : [JSON brut](classifier_b_readiness_gradient.json), [script B3](../scripts/check_improved_b_step.py), [`StyleGAN2Loss.run_G`, lignes 38–47](../third_party/stylegan2-ada-pytorch/training/loss.py#L38).

| Hypothèse | Preuve disponible | Conclusion |
|---|---|---|
| **a. Écart normal dû à la moyenne mobile** | `ClassCoherenceLoss.accumulate_gradients` rétropropage la somme du terme adversarial et de 0,1 fois la NLL auxiliaire. Le RMS du mélange dépend aussi de leur alignement et de la dérivée de la synthèse vers ToRGB. | La moyenne mobile ne fixe aucun rapport attendu entre les deux normes. L’attribution à un effet normal de l’EMA reste indéterminée. |
| **b. EMA mal initialisée ou en retard** | Le code NVlabs initialise `G_ema` par copie de `G`. Les options archivées indiquent `ema_kimg=20`, `ema_rampup=null` et batch 16. La formule conserve un coefficient d’environ 96,6 % sur les paramètres initiaux après 1,008 kimg. L’audit apparié à ψ=0,7 rapporte 83,21 % puis 82,36 % d’écrêtage pour `G_ema`, contre 85,17 % puis 1,21 % pour `G`. | Le mécanisme documenté soutient un fort retard et la persistance de la saturation. Le défaut existait déjà lors du premier snapshot sauvegardé. Ce constat ne quantifie pas l’effet de la saturation sur le RMS total. |
| **c. LeafCNN appliqué différemment** | La même boucle instancie le même adaptateur, avec les mêmes poids, la même classe cible et la même conversion RGB vers 64 × 64. Le même `clamp` agit sur des sorties différentes, ce qui peut masquer des composantes différentes du gradient. | Le script ne comporte pas de branche qui change le traitement selon le réseau. L’effet du masque de clipping sur ce lot précis reste non mesuré. |

Sources : [perte combinée, lignes 22–44](../src/gan/improved_loss.py#L22), [prétraitement, lignes 29–36](../src/gan/coherence.py#L29), [copie initiale et mise à jour EMA, lignes 152 et 298–306](../third_party/stylegan2-ada-pytorch/training/training_loop.py#L298), [audit Baseline A](critical_scientific_audit.md). La preuve actuelle ne tranche pas l’origine du ×87,56.

## Direction du gradient

**Indéterminée pour le pas total et pour l’utilité visuelle.** La NLL réduit à `-log(p_cible)` au-dessus du plancher numérique. La descente suivant son gradient isolé améliore donc localement cet objectif lorsque le gradient est non nul. Le test B3 contrôle la finitude du gradient auxiliaire vers l’image et le caractère non nul du gradient **total** vers ToRGB. Le JSON ne contient ni gradients signés, ni alignement entre les termes, ni évolution du score cible après le pas Adam. Une norme ne permet pas de retrouver ces mesures. Une hausse de confiance du même LeafCNN ne prouverait pas à elle seule que les symptômes deviennent reconnaissables.

Le contrôle auxiliaire archivé sur **six images**, ψ=0,7, donne pour `G` une NLL de **5,0180**, un RMS vers l’image de **0,00043156** et **265 655** composantes non nulles. Pour `G_ema`, les valeurs sont **11,7195**, **0,00038497** et **84 249**. Ces gradients sont mesurés à l’image et sur un autre lot. Ils ne permettent pas de décomposer le RMS vers les poids du test B3. [Contrôle auxiliaire existant](improved_b_evaluation.md).

## Inspection visuelle

![Grille archivée de Baseline A, G en haut et G_ema en bas](visualisations_resultats/gan.png)

La colonne *Bacterial Spot* montre des plages vertes et cyan floues pour `G`, et de larges aplats rouges et magenta pour `G_ema`. Sur les six colonnes, aucune nervure ni lésion n’est assez nette pour vérifier l’identité de la classe. L’audit de ce type de lot rapporte **1 962/393 216 pixels écrêtés (0,499 %)** pour `G` et **348 015/393 216 (88,50 %)** pour `G_ema`. Le **80,13 %** provient d’un autre diagnostic de 600 images.

Cette grille est une génération d’inférence appariée du même snapshot. Elle ne correspond pas au forward B3 à une entrée, qui inclut le mélange de styles. Le test n’exporte ni les deux images brutes, ni les tenseurs RGB 64 × 64 vus par LeafCNN. Sans artefact correspondant au forward exact, la saturation et la représentativité des entrées B3 restent **non vérifiables**. [Grille inspectée](visualisations_resultats/gan.png) · [Mesures archivées](critical_scientific_audit.md).

## Contrôle restant

Pour attribuer le rapport de normes, un futur diagnostic autorisé devra rejouer le forward apparié exact et conserver les deux images brutes, les deux entrées LeafCNN et la fraction de composantes hors plage. Il devra séparer sur les mêmes poids ToRGB les gradients adversarial et auxiliaire pondéré, relever leurs normes, leur produit scalaire et leur cosinus, puis comparer la NLL et la probabilité cible avant et après le même pas sur des copies en mémoire. La comparaison des deux snapshots à entrées fixes permettrait ensuite de vérifier le lien avec le retard EMA.

## Ruff préexistant

| Fichier | Ligne:colonne | Règle |
|---|---:|---|
| `scripts/compare_stylegan_ab.py` | 12:1 | I001, ordre/format des imports |
| `scripts/evaluate.py` | 43:17 | PLC0206, lecture de valeurs de dictionnaire sans `.items()` |
| `src/data/catalog.py` | 3:1 | I001, ordre/format des imports |
| `tests/test_project_structure.py` | 1:1 | I001, ordre/format des imports |
