"""Vérifie les imports NVlabs, les extensions CUDA et un mini-forward conditionnel."""

import argparse
import platform
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.gan.baseline import DEFAULT_CONFIG, load_config, upstream_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--cpu",
        action="store_true",
        help="Tester uniquement les imports et le forward CPU",
    )
    args = parser.parse_args()
    print(f"Python {platform.python_version()} ({platform.platform()})", flush=True)
    sys.path.insert(0, str(upstream_path(load_config(args.config))))

    import torch
    from torch_utils.ops import bias_act, grid_sample_gradfix, upfirdn2d
    from train import setup_training_loop_kwargs
    from training.networks import Generator

    print(f"Imports NVlabs OK ({setup_training_loop_kwargs.__module__})", flush=True)
    print(
        f"PyTorch {torch.__version__}, CUDA PyTorch : {torch.version.cuda}", flush=True
    )
    if args.cpu:
        device = torch.device("cpu")
    else:
        if not torch.cuda.is_available():
            sys.exit(
                "CUDA indisponible : vérifier le GPU NVIDIA, le pilote et la version de PyTorch."
            )
        device = torch.device("cuda")
        print(
            f"GPU : {torch.cuda.get_device_name(device)}, SM {torch.cuda.get_device_capability(device)}"
        )
        result = (
            torch.ones((16, 16), device=device) @ torch.ones((16, 16), device=device)
        ).sum()
        if result.item() != 4096:
            sys.exit("Résultat inattendu pour le calcul CUDA.")
        # NVlabs peut utiliser les opérations de référence si la compilation échoue.
        if not all(operation._init() for operation in (bias_act, upfirdn2d)):
            sys.exit(
                "Compilation des extensions NVlabs échouée : vérifier nvcc, Ninja et le compilateur C++."
            )
        print("Calcul CUDA et extensions NVlabs OK")
        grid_sample_gradfix.enabled = True
        source = torch.ones((1, 1, 4, 4), device=device, requires_grad=True)
        grid = torch.zeros((1, 2, 2, 2), device=device)
        sampled = grid_sample_gradfix.grid_sample(source, grid)
        first_gradient = torch.autograd.grad(
            sampled.square().mean(), source, create_graph=True
        )[0]
        second_gradient = torch.autograd.grad(first_gradient.square().mean(), source)[0]
        if not torch.isfinite(second_gradient).all().item():
            sys.exit("Gradient du second ordre invalide pour l'augmentation ADA.")
        print("Gradient du second ordre pour l'augmentation ADA OK")

    torch.manual_seed(42)
    generator = (
        Generator(
            z_dim=16,
            c_dim=2,
            w_dim=32,
            img_resolution=256,
            img_channels=3,
            mapping_kwargs={"num_layers": 2},
            synthesis_kwargs={"channel_base": 256, "channel_max": 32},
        )
        .eval()
        .to(device)
    )
    with torch.no_grad():
        image = generator(
            torch.randn((1, 16), device=device),
            torch.tensor([[1.0, 0.0]], device=device),
            noise_mode="const",
        )
    if tuple(image.shape) != (1, 3, 256, 256) or not torch.isfinite(image).all().item():
        sys.exit("Mini-forward invalide.")
    print(f"Mini-forward conditionnel 256 × 256 OK sur {device}")


if __name__ == "__main__":
    try:
        main()
    except (ImportError, OSError, ValueError, RuntimeError) as error:
        sys.exit(str(error))
