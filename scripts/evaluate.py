"""Evaluate the complete paired run on the fixed Test and external PlantDoc."""
import argparse
import csv
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.classifier import load_classifier
from src.classifier.experiments import partition, predict, summarize_predictions
from src.data.catalog import catalog, inventory, overlaps
from src.gan.baseline import project_path, read_classes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads((args.run / "config.json").read_text())
    torch.set_num_threads(config["threads"])
    classes = read_classes(project_path(config["classes"]))
    splits = catalog(project_path(config["metadata"]), project_path(config["data_root"]), classes)
    rows = inventory(splits)
    for field, threshold in (("exact", None), ("recorded_phash", 4),
                             ("phash", 4), ("group_id", None)):
        if any(a["split"] != b["split"] for a, b in overlaps(rows, field, threshold)):
            raise ValueError(f"Chevauchement entre partitions : {field}.")
    conflicts = set()
    for a, b in overlaps(rows, "exact"):
        if a["label"] != b["label"]:
            if a["split"] != "external":
                raise ValueError("Labels conflictuels dans PlantVillage.")
            conflicts.update((a["path"], b["path"]))
    clusters = {row["path"]: row["group_id"] for row in rows}
    for a, b in overlaps(rows, "phash", 4):
        if a["path"] in conflicts or b["path"] in conflicts:
            continue
        left, right = clusters[a["path"]], clusters[b["path"]]
        if left != right:
            for path in clusters:
                if clusters[path] == right:
                    clusters[path] = left
    models = {}
    for path in sorted(args.run.glob("*.pt")):
        condition, seed = path.stem.rsplit("_", 1)
        models.setdefault(condition, {})[int(seed)] = load_classifier(path)
    expected = set(config["planned_conditions"])
    if not {"E1", "E2"}.issubset(expected) or set(models) != expected or any(
        set(v) != set(config["seeds"]) for v in models.values()
    ):
        raise ValueError("Les checkpoints attendus par condition et seed sont incomplets.")
    args.output.mkdir(parents=True)
    result = {"classes": classes, "seeds": config["seeds"],
              "metrics": ["accuracy", "macro_precision", "macro_recall", "macro_f1"],
              "external_exclusions": sorted(map(str, conflicts)), "splits": {}}
    with (args.output / "predictions.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["split", "condition", "seed", "path", "group", "truth", "prediction"])
        for split in ("test", "external"):
            entries = [row for row in splits[split] if row["path"] not in conflicts]
            images, labels = partition(entries, config["image_size"])
            groups = [clusters[row["path"]] for row in entries]
            summary = {}
            for condition, candidates in models.items():
                predictions = []
                for seed in config["seeds"]:
                    model = candidates[seed]
                    if model.classes != tuple(classes) or model.image_size != config["image_size"]:
                        raise ValueError("Ordre des classes ou taille de checkpoint incompatible.")
                    predicted = predict(model, images).tolist()
                    predictions.append(predicted)
                    writer.writerows(
                        (split, condition, seed, row["path"], clusters[row["path"]],
                         row["classe"], classes[k])
                        for row, k in zip(entries, predicted)
                    )
                summary[condition] = summarize_predictions(
                    labels.numpy(), predictions, groups, len(classes), config["bootstrap_draws"])
            result["splits"][split] = {"n": len(entries), "conditions": summary}
    (args.output / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(args.output / "metrics.json")


if __name__ == "__main__":
    main()
