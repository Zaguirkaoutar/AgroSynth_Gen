"""Compare the delivered RGB pixels with preprocessing from public source ZIPs."""

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import unquote
from zipfile import ZipFile

from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.catalog import catalog
from src.gan.baseline import file_hash, load_config, project_path, read_classes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=Path("configs/classification.yaml")
    )
    parser.add_argument("--plantvillage", type=Path)
    parser.add_argument("--plantdoc", type=Path)
    parser.add_argument(
        "--ignore-exif",
        action="store_true",
        help="Rejouer le recadrage historique sans rotation EXIF.",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.plantvillage is None and args.plantdoc is None:
        parser.error("Fournir au moins une archive source.")
    if args.output.exists():
        parser.error("Utiliser un dossier de sortie neuf.")
    config = load_config(args.config)
    classes = read_classes(project_path(config["classes"]))
    splits = catalog(
        project_path(config["metadata"]), project_path(config["data_root"]), classes
    )
    records = []
    digests = {}
    for source, path in (
        ("PlantVillage", args.plantvillage),
        ("PlantDoc", args.plantdoc),
    ):
        if path is None:
            continue
        digests[source] = {"path": str(path.resolve()), "sha256": file_hash(path)}
        with ZipFile(path) as archive:
            index = defaultdict(list)
            for member in archive.infolist():
                if not member.is_dir():
                    index[unquote(Path(member.filename).name)].append(member)
            for split, entries in splits.items():
                for row in entries:
                    if row["source"] != source:
                        continue
                    candidates = index[unquote(Path(row["original_file"]).name)]
                    with Image.open(row["path"]) as delivered:
                        desired = delivered.convert("RGB").tobytes()
                    matches = []
                    for member in candidates:
                        with (
                            archive.open(member) as stream,
                            Image.open(stream) as original,
                        ):
                            oriented = (
                                original
                                if args.ignore_exif
                                else ImageOps.exif_transpose(original)
                            )
                            rgb = oriented.convert("RGB")
                            pixels = ImageOps.fit(
                                rgb, (128, 128), Image.Resampling.LANCZOS
                            )
                            if pixels.tobytes() == desired:
                                matches.append(member.filename)
                    records.append(
                        {
                            "source": source,
                            "split": split,
                            "class": row["classe"],
                            "delivered": str(row["path"]),
                            "original": row["original_file"],
                            "name_candidates": len(candidates),
                            "matching_paths": matches,
                            "status": "exact_pixels"
                            if matches
                            else ("different_pixels" if candidates else "missing_name"),
                        }
                    )
    counts = defaultdict(Counter)
    for row in records:
        counts[row["split"]][row["status"]] += 1
    report = {
        "archives": digests,
        "ignore_exif": args.ignore_exif,
        "counts_by_split": counts,
    }
    args.output.mkdir(parents=True)
    with (args.output / "matches.csv").open(
        "x", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        for row in records:
            writer.writerow(
                {**row, "matching_paths": json.dumps(row["matching_paths"])}
            )
    with (args.output / "summary.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
