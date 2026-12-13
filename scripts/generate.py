"""Génère des PNG par classe depuis le générateur EMA d'un snapshot StyleGAN2-ADA."""

import argparse
import io
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.gan.baseline import (
    DEFAULT_CONFIG,
    load_config,
    project_path,
    read_bundle,
    read_classes,
    snapshot_dataset,
    upstream_path,
    validate_snapshot_variant,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--checkpoint", type=Path, required=True, help="Snapshot local de confiance"
    )
    parser.add_argument(
        "--class", dest="classes", action="append", help="Répétable, défaut : toutes"
    )
    sampling = parser.add_mutually_exclusive_group()
    sampling.add_argument("--seeds", type=int, nargs="+")
    sampling.add_argument(
        "--count", type=int, help="Images par classe, en partant de la première seed du YAML"
    )
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--truncation", type=float)
    parser.add_argument("--output", type=Path, help="Dossier PNG dédié à cette génération")
    parser.add_argument(
        "--class-manifest", type=Path,
        help="Manifeste du run archivé si le ZIP Train est inaccessible. Inférence seule.",
    )
    args = parser.parse_args()
    config = load_config(args.config)
    settings = config["generation"]
    truncation = settings["truncation"] if args.truncation is None else args.truncation
    if not math.isfinite(truncation) or truncation < 0:
        parser.error("La truncation doit être finie et positive ou nulle.")
    seeds = args.seeds if args.seeds is not None else settings["seeds"]
    if args.count is not None:
        if not seeds or not 1 <= args.count <= 2**32 - seeds[0]:
            parser.error("Nombre d'images incompatible avec la première seed du YAML.")
        seeds = range(seeds[0], seeds[0] + args.count)
    if (
        not seeds
        or (args.count is None and (
            len(set(seeds)) != len(seeds)
            or any(not 0 <= seed < 2**32 for seed in seeds)
        ))
        or (args.count is not None and seeds.start < 0)
    ):
        parser.error("Indiquer des seeds distinctes comprises entre 0 et 2³² − 1.")
    snapshot = args.checkpoint.resolve()
    archive, options = snapshot_dataset(snapshot)
    validate_snapshot_variant(options, config)
    if args.class_manifest:
        manifest = json.loads(args.class_manifest.read_text(encoding="utf-8"))
        classes = manifest["classes"]
        print("Inférence sur snapshot archivé avec l’ordre du manifeste fourni.")
    else:
        classes = read_bundle(archive)["classes"]
    if classes != read_classes(project_path(config["dataset"]["classes"])):
        parser.error("L’ordre des classes du ZIP diffère de celui du YAML.")
    selected = args.classes or classes
    if len(set(selected)) != len(selected) or set(selected) - set(classes):
        parser.error(f"Classes disponibles : {', '.join(classes)}")

    outdir = args.output.resolve() if args.output is not None else project_path(settings["outdir"])
    for name in selected:
        for seed in seeds:
            path = outdir / name / f"seed{seed:04d}.png"
            if path.exists():
                parser.error(
                    f"Image existante : {path}. Choisir d'autres seeds ou un autre outdir."
                )

    sys.path.insert(0, str(upstream_path(config)))
    import legacy
    import numpy as np
    import torch
    from PIL import Image

    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("La génération requiert un GPU NVIDIA accessible à PyTorch.")
    device = torch.device(args.device)
    with snapshot.open("rb") as stream:
        generator = (
            legacy.load_network_pkl(stream)["G_ema"]
            .eval()
            .requires_grad_(False)
            .to(device)
        )
    if (generator.c_dim, generator.img_resolution, generator.img_channels) != (
        len(classes), 256, 3
    ):
        parser.error("Le générateur et les métadonnées Train sont incompatibles.")

    with torch.inference_mode():
        for name in selected:
            label = torch.zeros([1, generator.c_dim], device=device)
            label[0, classes.index(name)] = 1
            directory = outdir / name
            directory.mkdir(parents=True, exist_ok=True)
            for seed in seeds:
                latent = np.random.RandomState(seed).randn(1, generator.z_dim)
                z = torch.as_tensor(latent, device=device, dtype=torch.float32)
                image = generator(
                    z, label, truncation_psi=truncation, noise_mode="const",
                    force_fp32=args.device == "cpu",
                )
                if image.shape != (1, 3, 256, 256) or not torch.isfinite(image).all():
                    raise ValueError(f"Sortie invalide pour {name}, seed {seed}.")
                pixels = (
                    (image[0].permute(1, 2, 0) * 127.5 + 128)
                    .clamp(0, 255)
                    .to(torch.uint8)
                )
                encoded = io.BytesIO()
                Image.fromarray(pixels.cpu().numpy()).save(encoded, format="PNG")
                with (directory / f"seed{seed:04d}.png").open("xb") as output:
                    output.write(encoded.getbuffer())
    print(f"{len(selected) * len(seeds)} images écrites dans {outdir}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, ImportError) as error:
        sys.exit(str(error))
