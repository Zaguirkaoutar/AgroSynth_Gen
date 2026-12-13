"""CLI StyleGAN2-ADA avec transfert strict sans broadcast (src/gan/transfer.py).

Exemple (Colab T4) :
  python -B scripts/train_transfer.py \
    --expected-data-sha256 82bb09fce86bcf8f178ad8c414e8166719e5fe50bfbdc40de4c38d8189d39013 \
    --outdir /content/drive/MyDrive/AgroSynth_Gen/runs_transfer_t4/trial_gamma1 \
    --data /content/data_local/train_256.zip \
    --cond=1 --cfg=paper256 --resume=ffhq256 --batch=16 --mirror=1 \
    --snap=2 --metrics=none --seed=42 --kimg=20 --gamma=1
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.gan.transfer import (  # noqa: E402
    copy_matching_shape_params_and_buffers,
    run_transfer_training_cli,
)


def verify_transfer_only(upstream: Path, resume_spec: str, c_dim: int, report_out: Path | None) -> None:
    """Load source pickle (e.g. ffhq256), instantiate conditional paper256 G/D/G_ema,
    and run the strict shape-matching transfer without starting training."""
    import copy

    if str(upstream) not in sys.path:
        sys.path.insert(0, str(upstream))

    import dnnlib  # type: ignore
    import legacy  # type: ignore
    from training.networks import Discriminator, Generator  # type: ignore

    resume_urls = {
        "ffhq256": "https://nvlabs-fi-cdn.nvidia.com/stylegan2-ada-pytorch/pretrained/transfer-learning-source-nets/ffhq-res256-mirror-paper256-noaug.pkl",
        "ffhq512": "https://nvlabs-fi-cdn.nvidia.com/stylegan2-ada-pytorch/pretrained/transfer-learning-source-nets/ffhq-res512-mirror-stylegan2-noaug.pkl",
        "ffhq1024": "https://nvlabs-fi-cdn.nvidia.com/stylegan2-ada-pytorch/pretrained/transfer-learning-source-nets/ffhq-res1024-mirror-stylegan2-noaug.pkl",
        "celebahq256": "https://nvlabs-fi-cdn.nvidia.com/stylegan2-ada-pytorch/pretrained/transfer-learning-source-nets/celebahq-res256-mirror-paper256-kimg100000-ada-target0.5.pkl",
        "lsundog256": "https://nvlabs-fi-cdn.nvidia.com/stylegan2-ada-pytorch/pretrained/transfer-learning-source-nets/lsundog-res256-paper256-kimg100000-noaug.pkl",
    }
    url_or_path = resume_urls.get(resume_spec, resume_spec)
    print(f"Chargement du checkpoint source : {url_or_path}", flush=True)
    with dnnlib.util.open_url(url_or_path) as f:
        resume_data = legacy.load_network_pkl(f)

    # paper256 architecture (fmaps=0.5 -> channel_base=16384, channel_max=512, map=8, mbstd=8)
    G = Generator(
        z_dim=512,
        c_dim=c_dim,
        w_dim=512,
        img_resolution=256,
        img_channels=3,
        mapping_kwargs={"num_layers": 8},
        synthesis_kwargs={"channel_base": 16384, "channel_max": 512, "num_fp16_res": 4, "conv_clamp": 256},
    )
    D = Discriminator(
        c_dim=c_dim,
        img_resolution=256,
        img_channels=3,
        channel_base=16384,
        channel_max=512,
        num_fp16_res=4,
        conv_clamp=256,
        epilogue_kwargs={"mbstd_group_size": 8},
    )
    G_ema = copy.deepcopy(G).eval()

    reports = []
    for name, module in (("G", G), ("D", D), ("G_ema", G_ema)):
        rep = copy_matching_shape_params_and_buffers(
            resume_data[name], module, require_all=False, label=name, verbose=True
        )
        reports.append(rep)

    if report_out is not None:
        report_out.parent.mkdir(parents=True, exist_ok=True)
        report_out.write_text(
            json.dumps(
                {
                    "resume_pkl": url_or_path,
                    "target_c_dim": c_dim,
                    "strict_no_broadcast": True,
                    "modules": reports,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        print(f"Rapport de transfert écrit dans {report_out}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--upstream",
        type=Path,
        default=ROOT / "third_party/stylegan2-ada-pytorch",
        help="Chemin du dépôt officiel NVlabs stylegan2-ada-pytorch.",
    )
    parser.add_argument(
        "--expected-data-sha256",
        type=str,
        default=None,
        help="SHA-256 attendu pour le fichier --data (arrêt en cas d'écart).",
    )
    parser.add_argument(
        "--verify-transfer-only",
        action="store_true",
        help="Charge uniquement le checkpoint --resume et vérifie le transfert sans entraîner.",
    )
    parser.add_argument(
        "--verify-resume",
        type=str,
        default="ffhq256",
        help="Spécification source utilisée avec --verify-transfer-only.",
    )
    parser.add_argument(
        "--verify-c-dim",
        type=int,
        default=6,
        help="Nombre de classes cible utilisé avec --verify-transfer-only.",
    )
    parser.add_argument(
        "--verify-report",
        type=Path,
        default=None,
        help="Chemin JSON optionnel pour sauvegarder le rapport de --verify-transfer-only.",
    )
    args, nvlabs_args = parser.parse_known_args()

    if args.verify_transfer_only:
        verify_transfer_only(args.upstream, args.verify_resume, args.verify_c_dim, args.verify_report)
        return

    run_transfer_training_cli(
        upstream=args.upstream,
        nvlabs_args=nvlabs_args,
        expected_data_sha256=args.expected_data_sha256,
    )


if __name__ == "__main__":
    main()
