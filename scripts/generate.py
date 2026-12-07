"""Génère des PNG par classe depuis le générateur EMA d'un snapshot StyleGAN2-ADA."""

import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.gan.baseline import (
    DEFAULT_CONFIG,
    load_config,
    project_path,
    read_bundle,
    snapshot_dataset,
    upstream_path,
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
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--truncation", type=float)
    args = parser.parse_args()
    config = load_config(args.config)
    settings = config["generation"]
    truncation = settings["truncation"] if args.truncation is None else args.truncation
    if not math.isfinite(truncation) or truncation < 0:
        parser.error("La truncation doit être finie et positive ou nulle.")
    seeds = args.seeds if args.seeds is not None else settings["seeds"]
    if (
        not seeds
        or len(set(seeds)) != len(seeds)
        or any(not 0 <= seed < 2**32 for seed in seeds)
    ):
        parser.error("Indiquer des seeds distinctes comprises entre 0 et 2³² − 1.")
    snapshot = args.checkpoint.resolve()
    archive, _ = snapshot_dataset(snapshot)
    classes = read_bundle(archive)["classes"]
    selected = args.classes or classes
    if len(set(selected)) != len(selected) or set(selected) - set(classes):
        parser.error(f"Classes disponibles : {', '.join(classes)}")

    outdir = project_path(settings["outdir"])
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

    if not torch.cuda.is_available():
        parser.error("La génération requiert un GPU NVIDIA accessible à PyTorch.")
    device = torch.device("cuda")
    with snapshot.open("rb") as stream:
        generator = (
            legacy.load_network_pkl(stream)["G_ema"]
            .eval()
            .requires_grad_(False)
            .to(device)
        )
    if generator.c_dim != len(classes) or generator.img_resolution != 256:
        parser.error("Le générateur et les métadonnées Train sont incompatibles.")

    with torch.no_grad():
        for name in selected:
            label = torch.zeros([1, generator.c_dim], device=device)
            label[0, classes.index(name)] = 1
            directory = outdir / name
            directory.mkdir(parents=True, exist_ok=True)
            for seed in seeds:
                latent = np.random.RandomState(seed).randn(1, generator.z_dim)
                z = torch.as_tensor(latent, device=device, dtype=torch.float32)
                image = generator(
                    z, label, truncation_psi=truncation, noise_mode="const"
                )
                pixels = (
                    (image[0].permute(1, 2, 0) * 127.5 + 128)
                    .clamp(0, 255)
                    .to(torch.uint8)
                )
                with (directory / f"seed{seed:04d}.png").open("xb") as output:
                    Image.fromarray(pixels.cpu().numpy()).save(output, format="PNG")
    print(f"{len(selected) * len(seeds)} images écrites dans {outdir}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, ImportError) as error:
        sys.exit(str(error))
