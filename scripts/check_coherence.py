"""Check the real classifier gradient on a trusted conditional GAN snapshot."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.gan.baseline import load_config, project_path, read_classes, upstream_path
from src.gan.coherence import AuxiliaryClassifier


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/stylegan_improved_b.yaml"))
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(2)
    config = load_config(args.config)
    classes = read_classes(project_path(config["dataset"]["classes"]))
    settings = dict(config["coherence"]["classifier"])
    settings["checkpoint"] = str(project_path(settings["checkpoint"]))
    auxiliary = AuxiliaryClassifier(device=args.device, class_names=classes, **settings)
    sys.path.insert(0, str(upstream_path(config)))
    import legacy

    with args.snapshot.open("rb") as stream:
        snapshot = legacy.load_network_pkl(stream)
    labels = torch.eye(len(classes), device=args.device)
    results = {}
    for name in ("G", "G_ema"):
        model = snapshot[name].to(args.device).eval().requires_grad_(False)
        if model.c_dim != len(classes):
            raise ValueError("Dimension conditionnelle incompatible.")
        latent = np.random.RandomState(42).randn(1, model.z_dim).astype(np.float32)
        z = torch.from_numpy(latent).repeat(len(classes), 1).to(args.device)
        with torch.no_grad():
            images = model(z, labels, truncation_psi=0.7, noise_mode="const", force_fp32=True)
        images.requires_grad_(True)
        loss = auxiliary.loss(images, labels).mean()
        grad, = torch.autograd.grad(loss, images)
        if not torch.isfinite(loss) or not torch.isfinite(grad).all() or not grad.count_nonzero():
            raise FloatingPointError(f"Gradient auxiliaire nul ou non fini pour {name}.")
        if any(p.requires_grad or p.grad is not None for p in auxiliary.model.parameters()):
            raise RuntimeError("Le classificateur auxiliaire doit rester gelé.")
        results[name] = {"loss": loss.item(), "gradient_rms": grad.square().mean().sqrt().item(),
                         "gradient_nonzero": grad.count_nonzero().item()}
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
