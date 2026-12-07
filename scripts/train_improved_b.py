"""Entraîne StyleGAN2-ADA avec la perte de cohérence de classe."""

import math
import subprocess
import sys
from pathlib import Path

from train_baseline_a import main
from src.gan.baseline import DEFAULT_CONFIG, ROOT, load_config, project_path, upstream_path


def launch_arguments(path):
    config = load_config(path)
    baseline = load_config(DEFAULT_CONFIG)
    if any(config[key] != baseline[key] for key in ("upstream", "dataset")):
        raise ValueError("B doit utiliser les mêmes données et le même NVlabs que A.")
    for key, value in baseline["training"].items():
        if key not in ("outdir", "reports") and config["training"][key] != value:
            raise ValueError(f"training.{key} doit correspondre à la Baseline A.")
    return [str(Path(__file__).resolve()), "--nvlabs", str(path.resolve())]


def launch_nvlabs(path):
    config = load_config(path)
    settings = config["coherence"]
    weight = float(settings["weight"])
    if not math.isfinite(weight) or weight < 0:
        raise ValueError("coherence.weight doit être fini et positif ou nul.")
    classifier = dict(settings["classifier"])
    checkpoint = project_path(classifier["checkpoint"])
    if weight and not checkpoint.is_file() and "--dry-run" not in sys.argv:
        raise ValueError(f"Checkpoint auxiliaire absent : {checkpoint}")
    classifier["checkpoint"] = str(checkpoint)
    if classifier["image_size"] <= 0 or len(classifier["mean"]) != 3 or (
        len(classifier["std"]) != 3
        or any(not math.isfinite(x) or x <= 0 for x in classifier["std"])
        or any(not math.isfinite(x) for x in classifier["mean"])
    ):
        raise ValueError("Prétraitement RGB invalide.")

    sys.path.insert(0, str(upstream_path(config)))
    import train

    original_setup = train.setup_training_loop_kwargs

    def setup(**kwargs):
        description, options = original_setup(**kwargs)
        options.loss_kwargs.update(
            class_name="src.gan.improved_loss.ClassCoherenceLoss",
            coherence_weight=weight,
            classifier=classifier,
        )
        return f"coherence-{description}", options

    train.setup_training_loop_kwargs = setup
    train.main()


if __name__ == "__main__":
    try:
        if sys.argv[1:2] == ["--nvlabs"]:
            config_path = Path(sys.argv[2])
            del sys.argv[1:3]
            launch_nvlabs(config_path)
        else:
            main(ROOT / "configs/stylegan_improved_b.yaml", launcher=launch_arguments)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        sys.exit(str(error))
