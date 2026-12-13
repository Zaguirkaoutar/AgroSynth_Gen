# Vérifier la Baseline A sur Google Colab

Dans Colab, sélectionner un environnement d'exécution GPU NVIDIA. Importer
une copie du code de travail de la branche Hajar, y compris les fichiers
locaux non commités, dans `/content/AgroSynth_Gen`. Copier le bundle local
(`train.zip` et `manifest.json`) dans `data/stylegan/baseline_a/` sous cette
racine. Le ZIP contient déjà les images et les labels au format NVlabs.

## Runtime et révision

Les blocs suivants sont des cellules Colab. La configuration historique
Python 3.9 / PyTorch 1.8.1 cu111 / toolkit CUDA 11.1 reste une candidate sur
un GPU compatible. Le premier passage relève et teste le runtime fourni
par Colab sans remplacer PyTorch. Noter également la version du runtime
sélectionnée dans l'interface pour pouvoir la reprendre. Le pilote annoncé
par `nvidia-smi`, le toolkit `nvcc` et le CUDA intégré à PyTorch sont trois
informations distinctes.

[Versions de runtime Colab](https://research.google.com/colaboratory/runtime-version-faq.html) ·
[Prérequis NVlabs](https://github.com/NVlabs/stylegan2-ada-pytorch/tree/d72cc7d041b42ec8e806021a205ed9349f87c6a4#requirements)

```bash
%%bash
set -euo pipefail
cd /content/AgroSynth_Gen
upstream=third_party/stylegan2-ada-pytorch
revision=d72cc7d041b42ec8e806021a205ed9349f87c6a4
if [ ! -d "$upstream/.git" ]; then
  git clone https://github.com/NVlabs/stylegan2-ada-pytorch.git "$upstream"
  git -C "$upstream" checkout --detach "$revision"
fi
test "$(git -C "$upstream" rev-parse HEAD)" = "$revision"
test -z "$(git -C "$upstream" status --porcelain --untracked-files=no)"
mkdir -p reports/baseline_a_smoke
{
  python --version
  nvidia-smi
  nvcc --version
  c++ --version
  ninja --version
  python -m pip freeze
} 2>&1 | tee reports/baseline_a_smoke/runtime.txt
```

Si un outil ou un module manque, conserver son nom et le message d'erreur.
Le diagnostic a besoin de PyTorch, NumPy, Pillow, PyYAML, Click, Requests,
SciPy, psutil et Ninja. Les étapes de test et de rapport utilisent aussi
pytest, tqdm et Matplotlib. Toute modification des versions se décide
après lecture du diagnostic.

## Chargeur officiel et simulation

Cette cellule vérifie l'empreinte du ZIP, puis demande au chargeur officiel
de lire les 900 images et leurs labels one-hot sur six classes. La simulation
NVlabs doit afficher 900 images, la résolution 256 et le conditionnement
actif. Elle s'arrête avant la première itération.

```bash
%%bash
set -euo pipefail
cd /content/AgroSynth_Gen
PYTHONPATH="third_party/stylegan2-ada-pytorch" python - <<'PY'
from collections import Counter
from contextlib import closing
from src.gan.baseline import project_path, read_bundle
from training.dataset import ImageFolderDataset

archive = project_path("data/stylegan/baseline_a/train.zip")
bundle = read_bundle(archive)
with closing(ImageFolderDataset(path=str(archive), use_labels=True, resolution=256)) as data:
    assert len(data) == 900 and data.label_dim == 6 and data.has_onehot_labels
    counts = Counter()
    for index in range(len(data)):
        image, label = data[index]
        assert image.shape == (3, 256, 256) and str(image.dtype) == "uint8"
        assert label.sum() == 1
        counts[bundle["classes"][int(label.argmax())]] += 1
    assert counts == bundle["counts"]
    print(dict(counts))
PY
python scripts/train_baseline_a.py --dry-run --seed 42
python -m pytest -q -rs
```

## Contrôle CUDA avant entraînement

```bash
%%bash
set -euo pipefail
cd /content/AgroSynth_Gen
python scripts/check_stylegan_env.py 2>&1 | tee reports/baseline_a_smoke/cuda.txt
```

Le diagnostic doit confirmer le calcul CUDA, la compilation des extensions,
le gradient du second ordre via l'échantillonnage géométrique et le
mini-forward conditionnel. Le commit NVlabs utilisé active le correctif de
gradient pour PyTorch 1.7 à 1.9. Avec PyTorch 2.x, ce chemin retombe sur
`grid_sample`. Un import et un forward réussis ne valident donc pas la
régularisation R1 avec ADA. En cas d'échec, arrêter ici et conserver le log
avant de choisir une autre combinaison.

## Essai à 1 kimg et génération

Exécuter cette cellule après réussite des contrôles précédents. Elle maintient
le batch de la Baseline A, utilise uniquement la seed 42 et désactive le FID.
Les chemins de sortie sont distincts des futurs entraînements complets.

```bash
%%bash
set -euo pipefail
cd /content/AgroSynth_Gen
python - <<'PY'
from pathlib import Path
import yaml

config = yaml.safe_load(Path("configs/stylegan_baseline_a.yaml").read_text())
config["training"].update(
    kimg=1, snapshot_ticks=1, metrics=[],
    outdir="checkpoints/baseline_a_smoke", reports="reports/baseline_a_smoke",
)
config["generation"]["outdir"] = "data/synthetic/baseline_a_smoke"
Path("/content/stylegan_baseline_a_smoke.yaml").write_text(yaml.safe_dump(config))
PY
config=/content/stylegan_baseline_a_smoke.yaml
python scripts/train_baseline_a.py --config "$config" --dry-run --seed 42
python scripts/train_baseline_a.py --config "$config" --seed 42
mapfile -t snapshots < <(find checkpoints/baseline_a_smoke -name 'network-snapshot-000001.pkl')
test "${#snapshots[@]}" -eq 1
python scripts/generate.py --config "$config" --checkpoint "${snapshots[0]}" --seeds 42 --truncation 0.7
python - <<'PY'
from pathlib import Path
from PIL import Image
from src.gan.baseline import project_path, read_bundle

bundle = read_bundle(project_path("data/stylegan/baseline_a/train.zip"))
for name in bundle["classes"]:
    path = Path("data/synthetic/baseline_a_smoke") / name / "seed0042.png"
    with Image.open(path) as image:
        image.load()
        assert image.size == (256, 256) and image.mode == "RGB", path
print("Six images conditionnelles de 256 × 256 vérifiées")
PY
```

Conserver `runtime.txt`, `cuda.txt`, le journal NVlabs, les courbes et les six PNG.
L'essai valide l'exécution, la sauvegarde et le chargement du snapshot.
Les trois runs complets restent soumis à validation.
