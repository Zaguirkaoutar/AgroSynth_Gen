# Protocole de validation scientifique AgroSynth

## Données et conditions à figer

Utiliser PlantVillage Train pour les GAN, le classificateur auxiliaire et les classificateurs finaux. Réserver Val aux choix de seuils, au réglage et à l’arrêt anticipé. Geler les choix avant d’ouvrir Test PlantVillage et PlantDoc, réservé au test externe. Les images synthétiques rejoignent exclusivement Train. Archiver les CSV, l’ordre de `configs/classes.yaml`, les groupes pHash, le SHA-256 du ZIP, les versions et le commit NVlabs, les configurations, les snapshots et les prédictions individuelles. Vérifier la séparation des groupes et l’intégrité des fichiers avant les runs. Les deux ZIP Train locaux comparés ont des pixels et labels identiques. Le ZIP historique dont le SHA-256 figure dans le manifeste du pilote reste à retrouver.

## Expériences appariées

| Condition | Ensemble d’entraînement |
|---|---|
| E1 | Réel Train |
| E2 | Réel Train avec augmentation classique fixée sur Val |
| E3 | Réel Train avec images synthétiques. Proposition à figer sur Val : 25 % et 50 % du nombre d’images réelles par classe. Rapporter aussi les proportions réalisées. |

Utiliser au minimum les seeds `42, 123, 2024` pour Python, NumPy, PyTorch et le chargeur. Garder les mêmes splits, classificateur final, budget d’optimisation, hyperparamètres, prétraitement et règles de sélection de checkpoint. Comparer A à B avec le même Train, le même budget GAN, les mêmes seeds, le même paramètre de troncature et les mêmes latents. Pour C, appliquer le filtrage à un lot identifié de A ou de B. Comparer le lot filtré à un sous-échantillon non filtré de taille et de répartition identiques. Rapporter les exclusions et les quotas irréalisables. Les seuils de C sont fixés sur Val. Documenter tous les résultats négatifs.

Les essais CPU de cette mission utilisent **5 et 10 images synthétiques par
150 images réelles et par classe**, disponibles dans le pilote A. Ces quotas
exploratoires précèdent l’évaluation Test et PlantDoc. Les proportions plus
élevées proposées ci-dessus restent à tester avec un nouveau lot.

## Mesures et conditions

- **Classification.** Rapporter accuracy, précision et rappel par classe, précision et rappel macro, macro-F1 et matrice de confusion, séparément pour Test et PlantDoc. Donner la moyenne et l’écart-type sur les seeds. Calculer un IC bootstrap à 95 % par rééchantillonnage apparié des mêmes unités d’évaluation pour tous les modèles, par groupe lorsqu’il est connu. Documenter le nombre de tirages, la seed, les effectifs et la méthode de stratification. La variabilité entre seeds est rapportée séparément.
- **Qualité visuelle.** Grilles réelles Train et synthétiques appariées par classe, sans choisir les meilleures images. Annoter contours, nervures, symptômes, défauts et artefacts. Calculer l’écrêtage avant export avec au moins un canal de `127.5*x+128` hors de `[0,255]`. Rapporter les taux par classe et par seed.
- **FID ou KID.** Utiliser le même extracteur et prétraitement, un ensemble réel Train figé et des effectifs synthétiques appariés. Déclarer les tailles et la version de l’extracteur. Avec seulement 900 références réelles, documenter l’incertitude et les limites du FID. Pour KID, publier le nombre et la taille des sous-échantillons. Le pilote n’a produit aucun de ces scores.
- **Diversité et mémorisation.** Mesurer LPIPS intra-classe sur des paires de seeds distinctes, avec le même backbone et la même normalisation. Chercher les plus proches voisins dans Train réel avec un extracteur figé et la même distance pour A/B/C. Rapporter les distributions, les exemples proches, les doublons exacts (hash des pixels) et les quasi-doublons (pHash avec seuil explicite). Comparer aux distances réel–réel sans auto-correspondance. Une forte proximité doit être inspectée avant d’interpréter les gains.

## Contrôles avant GPU

```powershell
python -m pip check
$tmp = Join-Path $env:TEMP ("agrosynth-test-" + [guid]::NewGuid())
python -B -m pytest -q -p no:cacheprovider --basetemp $tmp
python -B scripts/check_stylegan_env.py --cpu
python -B scripts/train_baseline_a.py --config CONFIG_A --dry-run --seed 42
python -B scripts/train_improved_b.py --config CONFIG_B --reference-config CONFIG_A --dry-run --seed 42
```

Utiliser deux configurations qui référencent le même bundle vérifié. Pour la T4, lancer d’abord `python -B scripts/check_stylegan_env.py`. Avec le vrai classificateur, confirmer par sa fiche l’ordre des classes et le prétraitement, puis exécuter sur le runtime cible ce test court à la racine. Il ne crée aucun optimiseur.

```python
import torch
from pathlib import Path
from src.gan.baseline import load_config, project_path, read_classes
from src.gan.coherence import AuxiliaryClassifier

config = load_config(Path("configs/stylegan_improved_b.yaml"))
classes = read_classes(project_path(config["dataset"]["classes"]))
settings = dict(config["coherence"]["classifier"])
settings["checkpoint"] = str(project_path(settings["checkpoint"]))
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(42)
aux = AuxiliaryClassifier(device=device, **settings)
x = torch.empty(len(classes), 3, 256, 256, device=device).uniform_(-0.8, 0.8)
x.requires_grad_(True)
loss = aux.loss(x, torch.eye(len(classes), device=device)).mean()
grad, = torch.autograd.grad(loss, x)
assert torch.isfinite(loss) and torch.isfinite(grad).all() and grad.abs().max() > 0
assert not aux.model.training
assert all(not p.requires_grad and p.grad is None for p in aux.model.parameters())
print("loss", loss.item(), "gradient RMS", grad.square().mean().sqrt().item())
```

## Comparaison courte T4, sans entraînement

À la racine, exécuter le bloc Python suivant après avoir affecté `AGROSYNTH_SNAPSHOT` au chemin du snapshot local de confiance. Répéter avec `000000` et `000001`. Le bruit est constant, le groupe d’entrées est identique pour les deux chemins, et le mode natif utilise les blocs FP16 du modèle. Fixer le même mode non fusionné dans les deux passes pour isoler la précision. Les mesures de mémoire CUDA indiquent le pic total alloué.

```python
import os, sys, time
import numpy as np
import torch
sys.path.insert(0, "third_party/stylegan2-ada-pytorch")
import legacy

assert torch.cuda.is_available() and "T4" in torch.cuda.get_device_name()
with open(os.environ["AGROSYNTH_SNAPSHOT"], "rb") as stream:
    snapshot = legacy.load_network_pkl(stream)
for network in ("G", "G_ema"):
    g = snapshot[network].eval().cuda()
    z = torch.from_numpy(np.stack([
        np.random.RandomState(s).randn(g.z_dim) for s in (42, 123, 2024)
    ]).astype("float32")).repeat(g.c_dim, 1).cuda()
    c = torch.eye(g.c_dim, device="cuda").repeat_interleave(3, 0)
    outputs = []
    for force in (True, False):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        with torch.inference_mode():
            x = g(z, c, truncation_psi=1.0, noise_mode="const",
                  force_fp32=force, fused_modconv=False)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        peak = torch.cuda.max_memory_allocated()
        assert torch.isfinite(x).all()
        v = x * 127.5 + 128
        print(network, force, "clipping %", 100 * ((v < 0) | (v > 255)).any(1).float().mean().item(),
              "seconds", elapsed, "peak bytes", peak)
        outputs.append(x.cpu())
    print(network, "mean absolute FP32/native delta", (outputs[0] - outputs[1]).abs().mean().item())
    del g, x
```
