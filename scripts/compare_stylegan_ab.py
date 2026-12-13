"""Compare deux runs A/B appariés et leurs PNG générés avec les mêmes seeds."""

import argparse
import csv
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.gan.baseline import DEFAULT_CONFIG, ROOT, load_config, project_path, read_bundle
from src.gan.curves import export_curves, records


def compare(args):
    if args.output.exists():
        raise FileExistsError(f"Dossier de comparaison déjà présent : {args.output}")
    import numpy as np
    import torch
    from matplotlib.figure import Figure
    from PIL import Image

    from src.gan.coherence import AuxiliaryClassifier

    configs = [load_config(args.config_a), load_config(args.config)]
    runs = [args.run_a, args.run_b]
    options = [
        json.loads((run / "training_options.json").read_text(encoding="utf-8"))
        for run in runs
    ]
    for key in (
        "random_seed", "total_kimg", "training_set_kwargs", "batch_size",
        "G_kwargs", "D_kwargs", "G_opt_kwargs", "D_opt_kwargs", "augment_kwargs",
        "num_gpus", "batch_gpu", "data_loader_kwargs", "ema_kimg", "ema_rampup",
        "ada_target", "resume_pkl", "metrics",
    ):
        if options[0].get(key) != options[1].get(key):
            raise ValueError(f"Runs non appariés pour {key}.")
    if options[0]["loss_kwargs"]["class_name"] != "training.loss.StyleGAN2Loss" or (
        options[1]["loss_kwargs"]["class_name"] != "src.gan.improved_loss.ClassCoherenceLoss"
    ):
        raise ValueError("Indiquer les dossiers de run Baseline A et Improved B.")
    logs = [list(records(run / "stats.jsonl")) for run in runs]
    for run, log, settings in zip(runs, logs, options):
        if not log or log[-1]["Progress/kimg"]["mean"] < settings["total_kimg"]:
            raise ValueError(f"Budget d'entraînement incomplet : {run}")
    classes = read_bundle(Path(options[0]["training_set_kwargs"]["path"]))["classes"]
    seeds = configs[0]["generation"]["seeds"]
    if any(configs[0]["generation"][key] != configs[1]["generation"][key]
           for key in ("seeds", "truncation")):
        raise ValueError("Paramètres de génération A et B différents.")
    variants = ("baseline_a", "improved_b")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    classifier = AuxiliaryClassifier(device=device, **options[1]["loss_kwargs"]["classifier"])

    def score_image(config, label, seed):
        path = project_path(config["generation"]["outdir"]) / label / f"seed{seed:04d}.png"
        with Image.open(path) as source:
            image = np.array(source.convert("RGB"))
        tensor = torch.from_numpy(image).permute(2, 0, 1)[None].to(device)
        with torch.no_grad():
            p = classifier.probabilities(tensor.float() / 127.5 - 1, len(classes))[0]
        return image, classes[int(p.argmax())], float(p[classes.index(label)])

    rows = []
    montage = Figure(figsize=(7, 3 * len(classes)), layout="tight")
    axes = montage.subplots(len(classes), 2, squeeze=False)
    for i, label in enumerate(classes):
        for j, (variant, config) in enumerate(zip(variants, configs)):
            for seed in seeds:
                image, predicted, confidence = score_image(config, label, seed)
                rows.append((variant, label, seed, predicted, confidence, int(label == predicted)))
                if seed == seeds[0]:
                    axes[i, j].imshow(image)
                    axes[i, j].set_title(f"{variant} · {label} · {seed}")
                    axes[i, j].axis("off")

    args.output.mkdir(parents=True)
    montage.savefig(args.output / "exemples.png", dpi=150)
    with (args.output / "predictions.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["modele", "classe", "seed", "prediction", "p_cible", "correct"])
        writer.writerows(rows)
    with (args.output / "reconnaissance.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["modele", "classe", "correct", "effectif", "taux"])
        for variant in variants:
            for label in [None, *classes]:
                scores = [row[-1] for row in rows if row[0] == variant and
                          (label is None or row[1] == label)]
                writer.writerow([variant, label, sum(scores), len(scores), sum(scores)/len(scores)])

    metrics = ("Loss/G/loss", "Loss/D/loss", "Loss/G/coherence", "Loss/G/total")
    figure = Figure(figsize=(9, 7), layout="tight")
    axes = figure.subplots(2, 2).flat
    with (args.output / "stabilite.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["modele", "perte", "releves", "derniere_kimg", "releves_non_finis"])
        for axis, metric in zip(axes, metrics):
            for variant, log in zip(variants, logs):
                points = [(r["Progress/kimg"]["mean"], r[metric]["mean"]) for r in log
                          if metric in r and r[metric]["num"] > 0]
                finite = [(x, y) for x, y in points if math.isfinite(y) and math.isfinite(x)]
                writer.writerow([variant, metric, len(points), points[-1][0] if points else "",
                                 len(points) - len(finite)])
                if finite:
                    axis.plot(*zip(*finite), marker=".", label=variant)
            axis.set(title=metric, xlabel="kimg")
            if axis.lines:
                axis.legend()
    figure.savefig(args.output / "courbes_ab.png", dpi=150)
    for variant, run in zip(variants, runs):
        export_curves(run, args.output / variant)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-a", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/stylegan_improved_b.yaml")
    parser.add_argument("--run-a", type=Path, required=True)
    parser.add_argument("--run-b", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "reports/comparaison_ab")
    compare(parser.parse_args())


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, ImportError) as error:
        sys.exit(str(error))
