"""Train paired CPU classification conditions using only Train and Val."""
import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.classifier.experiments import partition, synthetic_partition, train_model
from src.data.catalog import catalog
from src.filtering.coverage import accepted_images
from src.gan.baseline import load_config, project_path, read_classes


def main(auxiliary=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/classification.yaml"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--synthetic", type=Path)
    parser.add_argument("--filtered", type=Path)
    args = parser.parse_args()
    config = load_config(args.config)
    if auxiliary and (args.synthetic or args.filtered):
        parser.error("Le classificateur auxiliaire utilise exclusivement le Train réel.")
    if args.filtered and not args.synthetic:
        parser.error("--filtered exige le lot non filtré apparié dans --synthetic.")
    torch.set_num_threads(config["threads"])
    torch.use_deterministic_algorithms(True)
    classes = read_classes(project_path(config["classes"]))
    splits = catalog(project_path(config["metadata"]), project_path(config["data_root"]), classes)
    train, val = (partition(splits[key], config["image_size"]) for key in ("train", "val"))
    modes = {"aux": (False, None, None)} if auxiliary else {
        "E1": (False, None, None), "E2": (True, None, None)
    }
    if args.synthetic:
        modes.update({
            f"E3_{ratio:g}": (False, ratio, args.synthetic)
            for ratio in config["synthetic_ratios"]
        })
    if args.filtered:
        for name, filename in accepted_images(args.filtered, classes):
            source = args.synthetic / name / filename
            filtered = args.filtered / name / filename
            if not source.is_file() or source.read_bytes() != filtered.read_bytes():
                raise ValueError(f"L'image filtrée est absente du lot apparié : {name}/{filename}")
        ratio = config["filtered_ratio"]
        if ratio not in config["synthetic_ratios"]:
            raise ValueError("Le quota filtré doit être celui d'une condition E3 appariée.")
        modes[f"E3F_{ratio:g}"] = (False, ratio, args.filtered)
    settings = {}
    for name, (augment, ratio, folder) in modes.items():
        for seed in config["seeds"][:1] if auxiliary else config["seeds"]:
            synthetic, selected = (None, []) if ratio is None else synthetic_partition(
                folder, classes, config["image_size"], train[1], ratio, seed)
            settings[name, seed] = (augment, synthetic, selected)
    args.output.mkdir(parents=True)
    recorded = {**config, "planned_conditions": list(modes)}
    (args.output / "config.json").write_text(json.dumps(recorded, indent=2), encoding="utf-8")
    for (name, seed), (augment, synthetic, selected) in settings.items():
        stem = args.output / f"{name}_{seed}"
        history = train_model(train, val, classes, config, seed,
                              stem.with_name(stem.name + ".pt"), augment, synthetic)
        val_best = max(history, key=lambda row: row["val_accuracy"])
        report = {"condition": name, "seed": seed, "best_val": val_best,
                  "history": history, "synthetic_files": selected}
        stem.with_name(stem.name + ".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(name, seed, val_best, flush=True)


if __name__ == "__main__":
    main()
