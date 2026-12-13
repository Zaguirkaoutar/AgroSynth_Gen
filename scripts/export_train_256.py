"""Verify Train 128px provenance against native PlantVillage 256px sources,
export native 256x256 PNGs to data/processed_256/ without upscaling,
and build StyleGAN2-ADA archive data/train_256.zip with labels."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np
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


def pixel_sha256(image: Image.Image) -> str:
    rgb = image.convert("RGB")
    return hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/classification.yaml"))
    parser.add_argument(
        "--plantvillage-zip",
        type=Path,
        default=Path("outputs/autonomous_completion/raw_candidate_PlantVillage.zip"),
    )
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed_256"))
    parser.add_argument("--dest-zip", type=Path, default=Path("data/train_256.zip"))
    parser.add_argument(
        "--upstream",
        type=Path,
        default=Path("third_party/stylegan2-ada-pytorch"),
    )
    parser.add_argument(
        "--summary-out",
        type=Path,
        default=Path("data/train_256_manifest.json"),
    )
    args = parser.parse_args()

    config = load_config(project_path(str(args.config)))
    classes = read_classes(project_path(config["classes"]))
    class_to_id = {name: idx for idx, name in enumerate(classes)}
    metadata_path = project_path(config["metadata"])
    data_root = project_path(config["data_root"])
    train_csv_path = project_path("data/splits/train.csv")
    pv_zip_path = project_path(str(args.plantvillage_zip))
    processed_dir = project_path(str(args.processed_dir))
    dest_zip = project_path(str(args.dest_zip))
    upstream = project_path(str(args.upstream))
    summary_out = project_path(str(args.summary_out))

    if processed_dir.exists() and any(processed_dir.iterdir()):
        raise ValueError(f"{processed_dir} existe déjà et n'est pas vide.")
    if dest_zip.exists():
        raise ValueError(f"{dest_zip} existe déjà.")

    # Load train.csv to preserve exact canonical Train set and verify consistency with metadata.csv
    train_csv_rows = {}
    with train_csv_path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            train_csv_rows[Path(row["path"]).name] = row

    train_meta_rows = []
    with metadata_path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row["split"] == "train":
                train_meta_rows.append(row)

    if len(train_meta_rows) != 900 or len(train_csv_rows) != 900:
        raise ValueError(
            f"Effectif Train inattendu: metadata={len(train_meta_rows)}, train.csv={len(train_csv_rows)}"
        )

    # Sort deterministically by class index then image_name
    train_meta_rows.sort(key=lambda r: (class_to_id[r["classe"]], r["image_name"]))

    # Record pre-run hashes of train 128px files and split files
    train_csv_sha_before = file_hash(train_csv_path)
    metadata_sha_before = file_hash(metadata_path)
    pv_zip_sha = file_hash(pv_zip_path)

    processed_dir.mkdir(parents=True, exist_ok=True)
    for cls in classes:
        (processed_dir / cls).mkdir(parents=True, exist_ok=True)

    dataset_json_labels = []
    exported_records = []
    native_sizes = Counter()
    native_modes = Counter()
    exif_orientations = Counter()
    verified_128_exact = 0
    upscaled_count = 0
    counts_by_class = Counter()

    with ZipFile(pv_zip_path, "r") as zf:
        member_lookup = {
            m.filename: m
            for m in zf.infolist()
            if not m.is_dir() and m.filename.startswith("PlantVillage/")
        }

        for row in train_meta_rows:
            cls = row["classe"]
            label_id = int(row["label"])
            img_name = row["image_name"]
            if class_to_id[cls] != label_id:
                raise ValueError(f"Label incohérent pour {img_name}: {cls} -> {label_id}")
            if img_name not in train_csv_rows:
                raise ValueError(f"{img_name} absent de data/splits/train.csv")
            csv_row = train_csv_rows[img_name]
            if csv_row["label"] != cls or csv_row["group_id"] != row["group_id"]:
                raise ValueError(f"Incohérence metadata.csv vs train.csv pour {img_name}")

            delivered_128_path = data_root / "train" / cls / img_name
            with Image.open(delivered_128_path) as im128:
                im128.load()
                if (im128.format, im128.mode, im128.size) != ("PNG", "RGB", (128, 128)):
                    raise ValueError(f"Format 128px inattendu pour {delivered_128_path}")
                delivered_128_bytes = im128.tobytes()

            expected_member_path = f"{PV_FOLDER_BY_CLASS[cls]}/{row['original_file']}"
            if expected_member_path not in member_lookup:
                raise FileNotFoundError(
                    f"Source native introuvable dans le ZIP PlantVillage : {expected_member_path}"
                )

            with zf.open(member_lookup[expected_member_path]) as stream, Image.open(stream) as raw_img:
                raw_img.load()
                native_sizes[f"{raw_img.size[0]}x{raw_img.size[1]}"] += 1
                native_modes[raw_img.mode] += 1
                exif_orient = raw_img.getexif().get(274, 1)
                exif_orientations[int(exif_orient)] += 1

                if raw_img.size[0] < 256 or raw_img.size[1] < 256:
                    upscaled_count += 1
                    raise ValueError(
                        f"Agrandissement interdit : {expected_member_path} a taille native {raw_img.size}"
                    )

                native_rgb = raw_img.convert("RGB")
                repro_128 = ImageOps.fit(native_rgb, (128, 128), Image.Resampling.LANCZOS)
                if repro_128.tobytes() != delivered_128_bytes:
                    raise ValueError(
                        f"Écart pixel 128px pour {img_name} depuis {expected_member_path}"
                    )
                verified_128_exact += 1

                if native_rgb.size == (256, 256):
                    out_256 = native_rgb
                else:
                    # Downscale only (never upscale, already checked >= 256)
                    out_256 = ImageOps.fit(native_rgb, (256, 256), Image.Resampling.LANCZOS)

                out_path = processed_dir / cls / img_name
                out_256.save(out_path, format="PNG")
                pix_sha_256 = pixel_sha256(out_256)

            rel_in_processed = f"{cls}/{img_name}"
            dataset_json_labels.append([rel_in_processed, label_id])
            counts_by_class[cls] += 1
            exported_records.append(
                {
                    "image_name": img_name,
                    "classe": cls,
                    "label": label_id,
                    "group_id": row["group_id"],
                    "native_member": expected_member_path,
                    "processed_256_path": out_path.relative_to(ROOT).as_posix(),
                    "file_sha256_256": file_hash(out_path),
                    "pixel_sha256_256": pix_sha_256,
                }
            )

    # Write dataset.json inside data/processed_256/
    (processed_dir / "dataset.json").write_text(
        json.dumps({"labels": dataset_json_labels}), encoding="utf-8"
    )

    # Build train_256.zip via official NVlabs dataset_tool.py WITHOUT --width/--height/--transform
    subprocess.run(
        [
            sys.executable,
            str(upstream / "dataset_tool.py"),
            f"--source={processed_dir}",
            f"--dest={dest_zip}",
        ],
        check=True,
    )

    # Independent verification of train_256.zip (format, pixels, labels, NVlabs loader)
    with ZipFile(dest_zip, "r") as zout:
        zip_labels = json.loads(zout.read("dataset.json"))["labels"]
        if len(zip_labels) != 900:
            raise ValueError(f"Nombre de labels inattendu dans train_256.zip: {len(zip_labels)}")
        zip_label_counts = Counter(lbl for _, lbl in zip_labels)

        # Verify sorted order of processed_dir images matches dataset_tool.py order and exact pixels!
        sorted_processed = sorted(
            [p for p in processed_dir.rglob("*.png") if p.is_file()],
            key=lambda p: str(p),
        )
        expected_by_rel = {
            f"{rec['classe']}/{rec['image_name']}": rec for rec in exported_records
        }
        zip_pixel_matches = 0
        for (arc_fname, arc_label), src_path in zip(zip_labels, sorted_processed):
            rel = src_path.relative_to(processed_dir).as_posix()
            rec = expected_by_rel[rel]
            if arc_label != rec["label"]:
                raise ValueError(f"Label ZIP incohérent pour {arc_fname}: {arc_label} != {rec['label']}")
            with zout.open(arc_fname) as stream, Image.open(stream) as zim:
                zim.load()
                if (zim.format, zim.mode, zim.size) != ("PNG", "RGB", (256, 256)):
                    raise ValueError(f"Format inattendu dans ZIP pour {arc_fname}: {zim.format}/{zim.mode}/{zim.size}")
                if pixel_sha256(zim) != rec["pixel_sha256_256"]:
                    raise ValueError(f"Pixels modifiés dans ZIP pour {arc_fname}")
                zip_pixel_matches += 1

    # Verify loading with official NVlabs StyleGAN2-ADA ImageFolderDataset
    sys.path.insert(0, str(upstream))
    from training.dataset import ImageFolderDataset  # noqa: E402

    ds = ImageFolderDataset(path=str(dest_zip), use_labels=True)
    assert len(ds) == 900, f"ImageFolderDataset len={len(ds)}"
    assert tuple(ds.image_shape) == (3, 256, 256), f"image_shape={ds.image_shape}"
    assert ds.label_dim == len(classes), f"label_dim={ds.label_dim}"
    sample_img, sample_lbl = ds[0]
    assert isinstance(sample_img, np.ndarray) and sample_img.shape == (3, 256, 256)
    assert sample_lbl.shape == (len(classes),) and float(sample_lbl.sum()) == 1.0
    ds.close()

    # Check untouched split & metadata
    assert file_hash(train_csv_path) == train_csv_sha_before
    assert file_hash(metadata_path) == metadata_sha_before

    dest_zip_sha = file_hash(dest_zip)
    dest_zip_bytes = dest_zip.stat().st_size

    summary = {
        "classes": classes,
        "counts": {cls: counts_by_class[cls] for cls in classes},
        "total_images": len(exported_records),
        "verified_128_exact": verified_128_exact,
        "upscaled_count": upscaled_count,
        "native_sizes": dict(native_sizes),
        "native_modes": dict(native_modes),
        "exif_orientations": dict(exif_orientations),
        "source_plantvillage_zip": pv_zip_path.relative_to(ROOT).as_posix(),
        "source_plantvillage_sha256": pv_zip_sha,
        "processed_256_dir": processed_dir.relative_to(ROOT).as_posix(),
        "train_csv_sha256": train_csv_sha_before,
        "archive_path": dest_zip.relative_to(ROOT).as_posix(),
        "archive_bytes": dest_zip_bytes,
        "archive_sha256": dest_zip_sha,
        "zip_pixel_matches": zip_pixel_matches,
        "zip_label_counts_by_id": {str(k): v for k, v in sorted(zip_label_counts.items())},
        "nvlabs_loader_verified": {
            "len": 900,
            "image_shape": [3, 256, 256],
            "label_dim": len(classes),
        },
    }
    summary_out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
