"""Audit the delivered pixels and export verified manifests without repartitioning."""
import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.catalog import catalog, inventory, overlaps
from src.gan.baseline import load_config, project_path, read_classes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/classification.yaml"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    settings = load_config(args.config)
    classes = read_classes(project_path(settings["classes"]))
    splits = catalog(project_path(settings["metadata"]), project_path(settings["data_root"]), classes)
    rows = inventory(splits)
    args.output.mkdir(parents=True)
    checks = {}
    for field, threshold in (("exact", None), ("recorded_phash", 4), ("phash", 4), ("group_id", None)):
        pairs = overlaps(rows, field, threshold)
        checks[field] = {
            "within_split": sum(a["split"] == b["split"] for a, b in pairs),
            "cross_split": sum(a["split"] != b["split"] for a, b in pairs),
        }
        with (args.output / f"{field}_pairs.csv").open("x", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["left", "left_split", "right", "right_split"])
            writer.writerows((a["path"], a["split"], b["path"], b["split"]) for a, b in pairs)
    for split, entries in splits.items():
        with (args.output / f"{split}.csv").open("x", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["path", "label", "source", "group_id"])
            writer.writerows((r["path"], r["classe"], r["source"], r["group_id"]) for r in entries)
    report = {"counts": {s: dict(Counter(r["classe"] for r in v)) for s, v in splits.items()},
              "checks": checks}
    (args.output / "audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
