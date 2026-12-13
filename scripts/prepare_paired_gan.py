"""Write a matched A/B configuration pair using a verified Train bundle."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.gan.baseline import load_config, project_path, read_bundle, read_classes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config-a", type=Path, default=Path("configs/stylegan_baseline_a.yaml")
    )
    parser.add_argument(
        "--config-b", type=Path, default=Path("configs/stylegan_improved_b.yaml")
    )
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    a, b = load_config(args.config_a), load_config(args.config_b)
    bundle = args.bundle.resolve()
    metadata = read_bundle(bundle / "train.zip")
    classes = read_classes(project_path(a["dataset"]["classes"]))
    if metadata["classes"] != classes or a["dataset"] != b["dataset"]:
        raise ValueError("Les données A/B et l’ordre du bundle doivent concorder.")
    for key, value in a["training"].items():
        if key not in ("outdir", "reports") and b["training"].get(key) != value:
            raise ValueError(f"Paramètre A/B non apparié : {key}")
    if a["upstream"] != b["upstream"] or any(
        a["generation"][key] != b["generation"][key] for key in ("seeds", "truncation")
    ):
        raise ValueError("NVlabs et réglages de génération doivent être appariés.")
    root = args.output.resolve()
    root.mkdir(parents=True)
    for tag, config in (("baseline_a", a), ("improved_b", b)):
        config["dataset"]["bundle"] = str(bundle)
        config["training"]["outdir"] = str(root / "checkpoints" / tag)
        config["training"]["reports"] = str(root / "reports" / tag)
        config["generation"]["outdir"] = str(root / "synthetic" / tag)
        with (root / f"{tag}.json").open("x", encoding="utf-8") as stream:
            json.dump(config, stream, indent=2)
    print(f"{root} · Train SHA-256 {metadata['archive_sha256']}")


if __name__ == "__main__":
    main()
