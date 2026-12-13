"""Measure exploratory FID, KID and intra-class LPIPS on balanced PNG sets."""

import argparse
import json
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.evaluation.image_quality import fid, kid
from src.gan.baseline import file_hash, read_bundle, read_classes


def image_array(stream):
    with Image.open(stream) as image:
        if (image.format, image.mode, image.size) != ("PNG", "RGB", (256, 256)):
            raise ValueError(
                f"Image inattendue : {image.format}, {image.mode}, {image.size}"
            )
        return np.array(image, dtype=np.uint8)


def describe(values):
    return {"mean": float(np.mean(values)), "std": float(np.std(values, ddof=1))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--detector", type=Path, required=True)
    parser.add_argument("--classes", type=Path, default=Path("configs/classes.yaml"))
    parser.add_argument("--samples", action="append", required=True, metavar="NAME=DIR")
    parser.add_argument("--per-class", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Utiliser un nouveau dossier de sortie.")
    if args.per_class < 3:
        parser.error("Utiliser au moins trois images par classe.")
    groups = dict(item.split("=", 1) for item in args.samples)
    if len(groups) != len(args.samples) or "Train" in groups:
        parser.error("Les noms de lots doivent être uniques et distincts de Train.")

    import lpips
    from matplotlib.figure import Figure

    torch.set_num_threads(4)
    classes = read_classes(args.classes)
    bundle = read_bundle(args.archive)
    if bundle["classes"] != classes:
        raise ValueError("Ordre des classes incompatible avec le ZIP Train.")
    rng = np.random.default_rng(args.seed)
    paths, images = {}, {}
    reference = defaultdict(list)
    with ZipFile(args.archive) as archive:
        for name, label in json.loads(archive.read("dataset.json"))["labels"]:
            reference[label].append(name)
        names, pixels = [], []
        for index in range(len(classes)):
            selected = rng.choice(
                sorted(reference[index]), args.per_class, replace=False
            ).tolist()
            for name in selected:
                with archive.open(name) as stream:
                    pixels.append(image_array(stream))
            names.extend(selected)
    paths["Train"], images["Train"] = names, np.stack(pixels)
    for key, folder in groups.items():
        files = []
        for name in classes:
            group = sorted((Path(folder) / name).glob("*.png"))
            if len(group) != args.per_class:
                raise ValueError(
                    f"Lot {key}, classe {name} : {len(group)} PNG, attendu {args.per_class}."
                )
            files.extend(group)
        paths[key], images[key] = (
            list(map(str, files)),
            np.stack([image_array(p) for p in files]),
        )

    device = torch.device(args.device)
    detector = torch.jit.load(str(args.detector), map_location=device).eval()
    perceptual = lpips.LPIPS(net="alex", version="0.1").eval().to(device)
    features, diversity = {}, {}
    with torch.inference_mode():
        for name, array in images.items():
            tensor = torch.from_numpy(array).permute(0, 3, 1, 2)
            features[name] = torch.cat(
                [
                    detector(batch.to(device), return_features=True).cpu()
                    for batch in tensor.split(8)
                ]
            ).numpy()
            if features[name].shape != (len(array), 2048):
                raise ValueError(
                    "Le détecteur doit retourner 2 048 features par image."
                )
            diversity[name] = {}
            for ci, label in enumerate(classes):
                first = ci * args.per_class
                start, stop = zip(
                    *combinations(range(first, first + args.per_class), 2)
                )
                values = []
                for left, right in zip(
                    tensor[list(start)].split(8), tensor[list(stop)].split(8)
                ):
                    values.extend(
                        perceptual(
                            left.to(device).float() / 127.5 - 1,
                            right.to(device).float() / 127.5 - 1,
                        )
                        .flatten()
                        .tolist()
                    )
                diversity[name][label] = {**describe(values), "pairs": len(values)}
            print(f"{name}: {len(array)} images mesurées", flush=True)
    measures = {}
    for name in groups:
        real, fake = features["Train"], features[name]
        measures[name] = {
            "fid": fid(real, fake),
            "kid_full": kid(real, fake),
            "png_endpoint_fraction": float(
                ((images[name] == 0) | (images[name] == 255)).any(-1).mean()
            ),
        }
    detector_sha = file_hash(args.detector)
    output = {
        "seed": args.seed,
        "per_class": args.per_class,
        "device": str(device),
        "detector_sha256": detector_sha,
        "train_archive_sha256": bundle["archive_sha256"],
        "torch": torch.__version__,
        "classes": classes,
        "paths": paths,
        "lpips_alex_0_1": diversity,
        "measures": measures,
    }
    args.output.mkdir(parents=True)
    with (args.output / "metrics.json").open("x", encoding="utf-8") as handle:
        json.dump(output, handle, indent=2)
    fig = Figure(figsize=(11, 4), layout="tight")
    ax = fig.subplots()
    for name, by_class in diversity.items():
        ax.plot(
            classes,
            [entry["mean"] for entry in by_class.values()],
            marker="o",
            label=name,
        )
    ax.set_ylabel("LPIPS Alex v0.1 moyenne intra-classe")
    ax.tick_params(axis="x", labelrotation=23)
    ax.legend()
    with (args.output / "lpips.png").open("xb") as handle:
        fig.savefig(handle, format="png")


if __name__ == "__main__":
    main()
