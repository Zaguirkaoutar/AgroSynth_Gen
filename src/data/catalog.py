"""Load and validate the published AgroSynth partitions."""

import csv
import hashlib
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.fft import dctn


SOURCES = {"train": "PlantVillage", "val": "PlantVillage",
           "test": "PlantVillage", "external": "PlantDoc"}


def catalog(metadata, root, classes):
    splits = defaultdict(list)
    paths = set()
    with Path(metadata).open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            split, name, source = row["split"], row["classe"], row["source"]
            if SOURCES.get(split) != source or name not in classes:
                raise ValueError(f"Partition, source ou classe invalide : {row}")
            if classes.index(name) != int(row["label"]) or not row["group_id"]:
                raise ValueError(f"Identifiant invalide : {row}")
            folder = (Path(root) / ("external_plantdoc" if split == "external" else split)
                      / name).resolve()
            path = (folder / row["image_name"]).resolve(strict=True)
            if path.parent != folder or path in paths or not path.is_file():
                raise ValueError(f"Chemin dupliqué ou invalide : {path}")
            paths.add(path)
            splits[split].append({**row, "path": path})
    if set(splits) != set(SOURCES):
        raise ValueError("Les quatre partitions sont requises.")
    return dict(splits)


def fingerprints(image):
    rgb = image.convert("RGB")
    pixel_hash = hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()
    gray = rgb.convert("L").resize((32, 32), Image.Resampling.LANCZOS)
    coeff = dctn(np.asarray(gray, dtype=np.float32), norm="ortho")[:8, :8]
    bits = np.packbits((coeff > np.median(coeff)).ravel())
    return pixel_hash, int.from_bytes(bits, "big")


def inventory(splits):
    rows = []
    for split, entries in splits.items():
        for entry in entries:
            path = entry["path"]
            try:
                with Image.open(path) as image:
                    image.load()
                    if (image.format, image.mode, image.size) != ("PNG", "RGB", (128, 128)):
                        raise ValueError(f"Format inattendu : {image.format}, {image.mode}, {image.size}")
                    exact, perceptual = fingerprints(image)
            except (OSError, ValueError) as error:
                raise ValueError(f"Image à isoler dans une livraison corrigée : {path}") from error
            rows.append({
                "split": split, "path": path, "label": entry["classe"],
                "source": entry["source"], "group_id": entry["group_id"],
                "recorded_phash": int(entry["phash"], 16), "exact": exact, "phash": perceptual,
            })
    return rows


def overlaps(rows, field, threshold=None):
    pairs = []
    for i, left in enumerate(rows):
        for right in rows[i + 1:]:
            a, b = left[field], right[field]
            if (a == b if threshold is None else (a ^ b).bit_count() <= threshold):
                pairs.append((left, right))
    return pairs
