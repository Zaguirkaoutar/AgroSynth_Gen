"""Exercise one Improved B Gmain step on disposable in-memory snapshot weights."""

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.gan.baseline import load_config, project_path, read_classes, upstream_path


class ForceFP32(torch.nn.Module):
    def __init__(self, module, **options):
        super().__init__()
        self.module = module
        self.options = options

    def forward(self, *inputs):
        return self.module(*inputs, force_fp32=True, **self.options)


def state_copy(model):
    return {name: value.clone() for name, value in model.state_dict().items()}


def changes(model, before):
    return [
        name
        for name, value in model.state_dict().items()
        if not torch.equal(value, before[name])
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=Path("configs/stylegan_improved_b.yaml")
    )
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choisir un nouveau fichier de sortie.")

    torch.set_num_threads(3)
    config = load_config(args.config)
    classes = read_classes(project_path(config["dataset"]["classes"]))
    sys.path.insert(0, str(upstream_path(config)))
    import legacy

    from src.gan.improved_loss import ClassCoherenceLoss

    with args.snapshot.open("rb") as stream:
        snapshot = legacy.load_network_pkl(stream)
    settings = dict(config["coherence"]["classifier"], class_names=classes)
    settings["checkpoint"] = str(project_path(settings["checkpoint"]))
    discriminator = snapshot["D"].eval().requires_grad_(False)
    discriminator_before = state_copy(discriminator)
    report = {}
    for name in ("G", "G_ema"):
        torch.manual_seed(42)
        g = snapshot[name].eval().requires_grad_(False)
        z = torch.randn(1, g.z_dim)
        label = torch.eye(len(classes))[:1]
        weight = g.synthesis.b256.torgb.weight.requires_grad_(True)
        generator_before = state_copy(g)
        optimizer = torch.optim.Adam([weight], lr=0.002)
        loss = ClassCoherenceLoss(
            device=torch.device("cpu"),
            G_mapping=g.mapping,
            G_synthesis=ForceFP32(g.synthesis, noise_mode="const"),
            D=ForceFP32(discriminator),
            coherence_weight=config["coherence"]["weight"],
            classifier=settings,
        )
        auxiliary_before = state_copy(loss.classifier.model)
        loss.accumulate_gradients("Gmain", None, None, z, label, True, 1)
        grad = weight.grad
        if (
            not loss.checked_gradient
            or grad is None
            or not torch.isfinite(grad).all()
            or not torch.count_nonzero(grad)
            or changes(g, generator_before)
            or optimizer.state
        ):
            raise RuntimeError(f"État inattendu avant le pas de {name}.")
        optimizer.step()
        updated = changes(g, generator_before)
        if (
            updated != ["synthesis.b256.torgb.weight"]
            or len(optimizer.state) != 1
            or changes(discriminator, discriminator_before)
            or changes(loss.classifier.model, auxiliary_before)
            or any(
                p.grad is not None or p.requires_grad
                for p in loss.classifier.model.parameters()
            )
        ):
            raise RuntimeError(f"Changement inattendu après le pas de {name}.")
        report[name] = {
            "gradient_rms": grad.square().mean().sqrt().item(),
            "updated_only": updated,
            "optimizer_steps": int(optimizer.state[weight]["step"].item()),
            "auxiliary_unchanged": True,
            "discriminator_unchanged": True,
        }
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
