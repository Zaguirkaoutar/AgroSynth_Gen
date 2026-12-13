"""Export native 256x256 Val PlantVillage images (450 images, 75/class, zero upscaling)
into data/val_256.zip for unbiased KID evaluation on Val without touching data/val/."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import sys
from collections import Counter
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.gan.baseline import file_hash, load_config, project_path, read_classes  # noqa: E402

PV_FOLDER_BY_CLASS = {
    "Tomato_Bacterial_Spot": "PlantVillage/Tomato_Bacterial_spot",
    "Tomato_Early_Blight": "PlantVillage/Tomato_Early_blight",
    "Tomato_Healthy": "PlantVillage/Tomato_healthy",
    "Tomato_Late_Blight": "PlantVillage/Tomato_Late_blight",
    "Tomato_Leaf_Mold": "PlantVillage/Tomato_Leaf_Mold",
    "Tomato_Septoria_Leaf_Spot": "PlantVillage/Tomato_Septoria_leaf_spot",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/classification.yaml"))
    parser.add_argument(
        "--plantvillage-zip",
        type=Path,
        default=Path("outputs/autonomous_completion/raw_candidate_PlantVillage.zip"),
    )
    parser.add_argument("--dest-zip", type=Path, default=Path("data/val_256.zip"))
    parser.add_argument("--manifest-out", type=Path, default=Path("data/val_256_manifest.json"))
    args = parser.parse_args()

    config = load_config(project_path(str(args.config)))
    classes = read_classes(project_path(config["classes"]))
    class_to_id = {c: i for i, c in enumerate(classes)}
    metadata_path = project_path(config["metadata"])
    data_root = project_path(config["data_root"])
    val_csv_path = project_path("data/splits/val.csv")
    pv_zip_path = project_path(str(args.plantvillage_zip))
    dest_zip = project_path(str(args.dest_zip))
    manifest_out = project_path(str(args.manifest_out))

    if dest_zip.exists():
        raise ValueError(f"{dest_zip} existe déjà.")

    val_csv_rows = {}
    with val_csv_path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            val_csv_rows[Path(row["path"]).name] = row

    val_meta = []
    with metadata_path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row["split"] == "val":
                val_meta.append(row)

    if len(val_meta) != 450 or len(val_csv_rows) != 450:
        raise ValueError(f"Effectif Val inattendu: meta={len(val_meta)}, csv={len(val_csv_rows)}")

    val_meta.sort(key=lambda r: (class_to_id[r["classe"]], r["image_name"]))
    val_csv_sha = file_hash(val_csv_path)

    counts = Counter()
    labels = []
    verified_128 = 0

    with ZipFile(pv_zip_path, "r") as zin, ZipFile(dest_zip, "w", compression=ZIP_STORED) as zout:
        members = {
            m.filename: m
            for m in zin.infolist()
            if not m.is_dir() and m.filename.startswith("PlantVillage/")
        }
        for idx, row in enumerate(val_meta):
            cls = row["classe"]
            lid = int(row["label"])
            img_name = row["image_name"]
            assert class_to_id[cls] == lid
            assert img_name in val_csv_rows and val_csv_rows[img_name]["label"] == cls

            p128 = data_root / "val" / cls / img_name
            with Image.open(p128) as im128:
                im128.load()
                desired_128 = im128.convert("RGB").tobytes()

            member_path = f"{PV_FOLDER_BY_CLASS[cls]}/{row['original_file']}"
            with zin.open(members[member_path]) as s, Image.open(s) as raw:
                raw.load()
                if raw.size != (256, 256) or raw.mode != "RGB":
                    raise ValueError(f"Val native inattendue {member_path}: {raw.size} {raw.mode}")
                repro = ImageOps.fit(raw, (128, 128), Image.Resampling.LANCZOS)
                if repro.tobytes() != desired_128:
                    raise ValueError(f"Écart pixel Val 128px pour {img_name}")
                verified_128 += 1
                buf = io.BytesIO()
                raw.save(buf, format="PNG", compress_level=0, optimize=False)

            arc_name = f"00000/img{idx:08d}.png"
            zout.writestr(arc_name, buf.getvalue())
            labels.append([arc_name, lid])
            counts[cls] += 1

        zout.writestr("dataset.json", json.dumps({"labels": labels}))

    summary = {
        "split": "val",
        "classes": classes,
        "counts": {c: counts[c] for c in classes},
        "total_images": len(labels),
        "verified_128_exact": verified_128,
        "upscaled_count": 0,
        "val_csv_sha256": val_csv_sha,
        "archive_path": dest_zip.relative_to(ROOT).as_posix(),
        "archive_bytes": dest_zip.stat().st_size,
        "archive_sha256": file_hash(dest_zip),
    }
    manifest_out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
