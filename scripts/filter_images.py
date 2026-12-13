"""Screen synthetic leaves using thresholds calibrated on real Validation."""
import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.classifier import load_classifier
from src.classifier.experiments import image_tensor, partition
from src.data.catalog import catalog, fingerprints
from src.gan.baseline import load_config, project_path, read_classes


def endpoint_fraction(image):
    """Return the fraction of PNG pixels with a channel at an endpoint."""
    pixels = np.asarray(image.convert("RGB"))
    return float(((pixels == 0) | (pixels == 255)).any(axis=-1).mean())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/classification.yaml"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--quality-gate", action="store_true",
        help="Ajouter le seuil d’extrêmes PNG P99 calculé sur Val à 256 px.",
    )
    args = parser.parse_args()
    config = load_config(args.config)
    torch.set_num_threads(config["threads"])
    classes = read_classes(project_path(config["classes"]))
    model = load_classifier(args.checkpoint)
    if model.classes != tuple(classes) or not args.input.is_dir():
        raise ValueError("Classes ou dossier synthétique incompatible.")
    splits = catalog(project_path(config["metadata"]), project_path(config["data_root"]), classes)
    train, _ = partition(splits["train"], model.image_size)
    val, truth = partition(splits["val"], model.image_size)

    def features(images):
        return torch.cat([F.normalize(model.features(batch).flatten(1), dim=1)
                          for batch in images.split(64)])

    with torch.inference_mode():
        reference = features(train)
        scores = torch.cat([model.predict_proba(batch) for batch in val.split(64)])
        confidence, prediction = scores.max(1)
        correct = confidence[prediction == truth]
        if not len(correct):
            raise ValueError("Validation sans prédiction correcte.")
        confidence_min = torch.quantile(correct, 0.10).item()
        distance_min = torch.quantile(torch.cdist(features(val), reference).min(1).values, 0.05).item()
    real_hashes = {}
    for row in splits["train"]:
        with Image.open(row["path"]) as image:
            exact, phash = fingerprints(image)
        real_hashes[exact] = phash
    endpoint_max = None
    if args.quality_gate:
        values = []
        for row in splits["val"]:
            with Image.open(row["path"]) as image:
                values.append(endpoint_fraction(image.resize((256, 256), Image.Resampling.LANCZOS)))
        endpoint_max = float(np.quantile(values, 0.99))
    paths = sorted(args.input.glob("*/*.png"))
    if not paths:
        raise ValueError("Aucun PNG synthétique.")
    output = args.output.resolve()
    output.mkdir(parents=True)
    rows, accepted_hashes = [], {}
    for path in paths:
        name = path.parent.name
        row = {"path": str(path), "requested": name, "accepted": False}
        reasons = []
        try:
            with Image.open(path) as image:
                if (image.mode, image.size, image.format) != ("RGB", (256, 256), "PNG"):
                    raise ValueError("Format inattendu")
                exact, phash = fingerprints(image)
                if endpoint_max is not None:
                    row["png_endpoint_fraction"] = endpoint_fraction(image)
                    if row["png_endpoint_fraction"] > endpoint_max:
                        reasons.append("png_endpoints")
            with torch.inference_mode():
                tensor = image_tensor(path, model.image_size)[None]
                score, pred = model.predict_proba(tensor)[0].max(0)
                dist, index = torch.cdist(features(tensor), reference)[0].min(0)
            row.update(predicted=classes[int(pred)], confidence=float(score),
                       nearest_distance=float(dist), nearest_real=str(splits["train"][int(index)]["path"]))
            if row["predicted"] != name:
                reasons.append("class")
            if row["confidence"] < confidence_min:
                reasons.append("confidence")
            if exact in real_hashes or any((phash ^ other).bit_count() <= 4 for other in real_hashes.values()):
                reasons.append("real_duplicate")
            if exact in accepted_hashes or any((phash ^ other).bit_count() <= 4 for other in accepted_hashes.values()):
                reasons.append("synthetic_duplicate")
            if row["nearest_distance"] < distance_min:
                reasons.append("near_train_embedding")
        except (OSError, ValueError):
            reasons.append("invalid_image")
        if not reasons:
            dest = output / name / path.name
            dest.parent.mkdir(exist_ok=True)
            with path.open("rb") as source, dest.open("xb") as target:
                shutil.copyfileobj(source, target)
            accepted_hashes[exact] = phash
            row["accepted"] = True
        row["reasons"] = ";".join(reasons)
        rows.append(row)
    with (output / "filter_report.csv").open("x", newline="", encoding="utf-8") as stream:
        fields = ["path", "requested", "predicted", "confidence", "nearest_distance",
                  "nearest_real", "accepted", "reasons"]
        if args.quality_gate:
            fields.append("png_endpoint_fraction")
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    summary = {"confidence_min": confidence_min, "nearest_distance_min": distance_min,
               "total": len(rows), "accepted": sum(row["accepted"] for row in rows)}
    if endpoint_max is not None:
        summary["val_p99_png_endpoint_fraction"] = endpoint_max
    (output / "thresholds.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
