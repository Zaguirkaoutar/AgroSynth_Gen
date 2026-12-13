"""Measure raw clipping, exploratory FID and Train neighbors for a snapshot."""

import argparse
import csv
import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.evaluate_image_quality import image_array
from src.evaluation.image_quality import fid
from src.gan.baseline import (
    DEFAULT_CONFIG,
    file_hash,
    load_config,
    project_path,
    read_bundle,
    read_classes,
    snapshot_dataset,
    upstream_path,
    validate_snapshot_variant,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--class-manifest", type=Path, required=True)
    parser.add_argument("--detector", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--network", choices=("G", "G_ema"), default="G_ema")
    parser.add_argument("--per-class", type=int, default=100)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.output.exists() or args.per_class < 2 or args.batch < 1:
        parser.error(
            "Choisir un dossier neuf, au moins deux images par classe et un batch positif."
        )
    if args.device == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    config = load_config(args.config)
    classes = read_classes(project_path(config["dataset"]["classes"]))
    _, options = snapshot_dataset(args.checkpoint)
    validate_snapshot_variant(options, config)
    training_manifest = json.loads(args.class_manifest.read_text(encoding="utf-8"))
    train_bundle = read_bundle(args.archive)
    if (
        classes != training_manifest["classes"]
        or classes != train_bundle["classes"]
        or training_manifest["train_csv_sha256"] != train_bundle["train_csv_sha256"]
    ):
        raise ValueError("Les métadonnées Train ou l’ordre des classes divergent.")
    seed = config["generation"]["seeds"][0]
    if not 0 <= seed <= 2**32 - args.per_class:
        raise ValueError("Plage de seeds hors limites.")
    seeds = list(range(seed, seed + args.per_class))
    sys.path.insert(0, str(upstream_path(config)))
    import legacy

    device = torch.device(args.device)
    with args.checkpoint.open("rb") as stream:
        generator = legacy.load_network_pkl(stream)[args.network]
    generator = generator.eval().requires_grad_(False).to(device)
    if (generator.c_dim, generator.img_channels, generator.img_resolution) != (
        len(classes),
        3,
        256,
    ):
        raise ValueError(
            "Générateur incompatible avec les classes ou les dimensions Train."
        )
    detector = torch.jit.load(str(args.detector), map_location=device).eval()

    def features(images):
        out = detector(images.to(device), return_features=True).cpu().numpy()
        if out.shape != (len(images), 2048) or not np.isfinite(out).all():
            raise ValueError("Features Inception non finies ou dimensions inattendues.")
        return out

    real_parts, real_hashes = [], set()
    with torch.inference_mode(), ZipFile(args.archive) as archive:
        labels = json.loads(archive.read("dataset.json"))["labels"]
        names = [name for name, _ in labels]
        if (
            len(names) != len(set(names))
            or set(names) != {n for n in archive.namelist() if n.endswith(".png")}
            or Counter(label for _, label in labels)
            != {i: train_bundle["counts"][c] for i, c in enumerate(classes)}
        ):
            raise ValueError("Labels ou effectifs incohérents dans dataset.json.")
        for start in range(0, len(names), args.batch):
            pixels = []
            for name in names[start : start + args.batch]:
                with archive.open(name) as stream:
                    a = image_array(stream)
                real_hashes.add(hashlib.sha256(a.tobytes()).digest())
                pixels.append(a)
            real_parts.append(
                features(torch.from_numpy(np.stack(pixels)).permute(0, 3, 1, 2))
            )
            if start % (args.batch * 25) == 0:
                print(
                    f"Train Inception : {min(start + args.batch, len(names))}/{len(names)}",
                    flush=True,
                )

    real = np.concatenate(real_parts)
    real_unit = torch.nn.functional.normalize(
        torch.from_numpy(real.astype(np.float64)), dim=1
    )
    z = torch.from_numpy(
        np.stack(
            [np.random.RandomState(s).randn(generator.z_dim) for s in seeds]
        ).astype(np.float32)
    ).to(device)
    rows, generated = [], []
    totals = {}
    args.output.mkdir(parents=True)
    with torch.inference_mode():
        for label, name in enumerate(classes):
            current = []
            for start in range(0, len(z), args.batch):
                batch = z[start : start + args.batch]
                c = torch.eye(len(classes), device=device)[label].expand(len(batch), -1)
                raw = generator(
                    batch, c, truncation_psi=0.7, noise_mode="const", force_fp32=True
                )
                if not torch.isfinite(raw).all():
                    raise FloatingPointError(
                        "Le générateur a produit un tenseur non fini."
                    )
                scaled = raw * 127.5 + 128
                clipped = (
                    ((scaled < 0) | (scaled > 255)).any(dim=1).sum((1, 2)).tolist()
                )
                pixels = scaled.clamp(0, 255).to(torch.uint8)
                values = features(pixels)
                generated.append(values)
                unit = torch.nn.functional.normalize(
                    torch.from_numpy(values.astype(np.float64)), dim=1
                )
                distance, closest = torch.cdist(unit, real_unit).min(dim=1)
                for i, image in enumerate(pixels.permute(0, 2, 3, 1).cpu().numpy()):
                    current.append(
                        {
                            "class": name,
                            "seed": seeds[start + i],
                            "clipped_pixels": clipped[i],
                            "nearest_distance": float(distance[i]),
                            "nearest_train": names[int(closest[i])],
                            "exact_train_pixels": hashlib.sha256(
                                image.tobytes()
                            ).digest()
                            in real_hashes,
                        }
                    )
            rows.extend(current)
            totals[name] = {
                "clipping_pct": 100
                * sum(r["clipped_pixels"] for r in current)
                / (len(current) * 256**2),
                "nearest_distance_mean": float(
                    np.mean([r["nearest_distance"] for r in current])
                ),
            }
            print(f"{name}: {len(current)} images · {totals[name]}", flush=True)
    with (args.output / "per_image.csv").open(
        "x", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    result = {
        "checkpoint_sha256": file_hash(args.checkpoint),
        "reference_archive_sha256": train_bundle["archive_sha256"],
        "historical_archive_sha256": training_manifest["archive_sha256"],
        "train_csv_sha256": train_bundle["train_csv_sha256"],
        "detector_sha256": file_hash(args.detector),
        "network": args.network,
        "device": str(device),
        "truncation_psi": 0.7,
        "noise_mode": "const",
        "seeds": seeds,
        "per_class": totals,
        "generated_count": len(rows),
        "train_count": len(real),
        "fid": fid(real, np.concatenate(generated)),
        "clipping_pct": 100
        * sum(r["clipped_pixels"] for r in rows)
        / (len(rows) * 256**2),
        "nearest_train_inception_l2_normalized_mean": float(
            np.mean([r["nearest_distance"] for r in rows])
        ),
        "exact_train_pixel_matches": sum(r["exact_train_pixels"] for r in rows),
    }
    with (args.output / "metrics.json").open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
    print(
        {
            key: result[key]
            for key in (
                "generated_count",
                "fid",
                "clipping_pct",
                "nearest_train_inception_l2_normalized_mean",
                "exact_train_pixel_matches",
            )
        }
    )


if __name__ == "__main__":
    main()
