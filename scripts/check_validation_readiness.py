"""Check published splits and class coverage before a filtered E3 run."""

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.catalog import catalog
from src.filtering.coverage import accepted_images
from src.gan.baseline import load_config, project_path, read_classes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/classification.yaml"))
    parser.add_argument("--manifests", type=Path, default=Path("outputs/data_audit_full"))
    parser.add_argument("--filtered", type=Path, required=True)
    args = parser.parse_args()
    config = load_config(args.config)
    classes = read_classes(project_path(config["classes"]))
    splits = catalog(project_path(config["metadata"]), project_path(config["data_root"]), classes)
    for split, rows in splits.items():
        with (args.manifests / f"{split}.csv").open(encoding="utf-8", newline="") as stream:
            actual = [(Path(row["path"]).resolve(), row["label"], row["source"], row["group_id"])
                      for row in csv.DictReader(stream)]
        expected = [(row["path"], row["classe"], row["source"], row["group_id"]) for row in rows]
        if len(actual) != len(expected) or set(actual) != set(expected):
            raise ValueError(f"Manifeste {split} incompatible avec la partition publiée.")

    accepted = accepted_images(args.filtered, classes)

    train = Counter(row["classe"] for row in splits["train"])
    coverage = Counter(name for name, _ in accepted)
    requirements = {}
    for ratio in config["synthetic_ratios"]:
        requirements[f"{ratio:g}"] = {
            name: max(0, round(train[name] * ratio) - coverage[name]) for name in classes
        }
    ready = all(not any(missing.values()) for missing in requirements.values())
    print(json.dumps({
        "split_counts": {split: len(rows) for split, rows in splits.items()},
        "cuda_available": torch.cuda.is_available(),
        "accepted_per_class": {name: coverage[name] for name in classes},
        "missing_per_class_by_ratio": requirements,
        "filtered_e3_ready": ready,
    }, indent=2))
    return 0 if ready else 2


if __name__ == "__main__":
    sys.exit(main())
