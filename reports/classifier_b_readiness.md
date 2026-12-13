# B3 — Validation du classificateur auxiliaire

**DONE sur CPU.** Le checkpoint configuré, `outputs/classification_cpu_paired/E1_42.pt`, correspond à l’empreinte attendue `a3d7ac9e47dce1105c1adfbf78b69f4a735a36ac7e5adf72d5099b8bdee4fd82`. La copie exploratoire possède la même empreinte. Le checkpoint déclare `leaf_cnn_v1`, seed 42 et une entrée 64 × 64.

| ID | Classe |
|---:|---|
| 0 | Tomato_Bacterial_Spot |
| 1 | Tomato_Early_Blight |
| 2 | Tomato_Healthy |
| 3 | Tomato_Late_Blight |
| 4 | Tomato_Leaf_Mold |
| 5 | Tomato_Septoria_Leaf_Spot |

`src.classifier.load_classifier` charge les poids strictement et gèle le réseau en mode évaluation. `src.gan.coherence.AuxiliaryClassifier.probabilities` convertit les sorties GAN en float32, applique `clamp((x+1)/2, 0, 1)` et redimensionne en RGB 64 × 64 par interpolation bilinéaire. La configuration utilise une moyenne nulle et un écart-type unitaire par canal, conformément aux images réelles mises à l’échelle dans `src/classifier/experiments.py::image_tensor`. Six entrées de contrôle ont donné une matrice 6 × 6 finie et normalisée.

| Réseau du checkpoint 000001 | RMS du gradient vers `synthesis.b256.torgb.weight` | Classificateur et discriminateur |
|---|---:|---|
| G | 0,0188884884 | Inchangés |
| G_ema | 1,6538149118 | Inchangés |

Le test applique un seul pas d’optimiseur aux poids ToRGB ciblés sur une copie en mémoire. Les snapshots sur disque restent intacts. Pour reproduire le test, utiliser `scripts/check_improved_b_step.py --snapshot <checkpoint> --output <nouveau-json>`. [Mesures brutes](classifier_b_readiness_gradient.json).

**NOT TESTED sur CUDA.** Le gradient CPU confirme la connexion de la perte auxiliaire au générateur. La stabilité GPU et la qualité des générations Improved B restent à mesurer.
