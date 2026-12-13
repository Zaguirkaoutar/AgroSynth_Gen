"""Exporte le manifeste Train à partir des partitions livrées par Nawal."""

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.gan.baseline import DEFAULT_CONFIG, load_config, project_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--metadata", type=Path, default=Path("data/metadata.csv"))
    parser.add_argument("--class-names", type=Path, default=Path("data/class_names.json"))
    args = parser.parse_args()
    settings = load_config(args.config)["dataset"]
    classes = load_config(project_path(settings["classes"]))["classes"]
    class_ids = {name: index for index, name in enumerate(classes)}
    if class_ids != json.loads(args.class_names.read_text(encoding="utf-8-sig")):
        raise ValueError("L’ordre de classes diffère de celui des données livrées.")

    keys = ("group_id", "phash")
    partitions = {}
    rows = []
    root = project_path(settings["processed_root"])
    project_root = project_path(".")
    with args.metadata.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["source"] != settings["source"]:
                continue
            split = row["split"]
            if split not in {"train", "val", "test"}:
                raise ValueError(f"Partition inconnue : {split}")
            for key in keys:
                value = row[key].strip()
                if not value or partitions.setdefault((key, value), split) != split:
                    raise ValueError(f"{key} absent ou partagé entre partitions : {value}")
            if split != "train":
                continue
            label = row["classe"]
            if class_ids[label] != int(row["label"]):
                raise ValueError(f"Identifiant de classe incorrect : {label}")
            path = (root / label / row["image_name"]).resolve(strict=True)
            if not path.is_file() or not path.is_relative_to(root):
                raise ValueError(f"Image en dehors de Train ou invalide : {path}")
            rows.append((
                path.relative_to(project_root).as_posix(),
                label,
                row["source"],
                row["group_id"],
            ))

    if {row[1] for row in rows} != set(classes):
        raise ValueError("Au moins une classe manque dans Train.")
    manifest = project_path(settings["manifest"])
    manifest.parent.mkdir(parents=True, exist_ok=True)
    with manifest.open("x", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(("path", "label", "source", "group_id"))
        writer.writerows(rows)
    print(f"{manifest} : {len(rows)} images Train, groupes pHash et pHash disjoints.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError) as error:
        sys.exit(str(error))
