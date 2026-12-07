"""Prépare Train, lance NVlabs et exporte les courbes de Baseline A."""

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.gan.baseline import (
    DEFAULT_CONFIG,
    load_config,
    prepare_dataset,
    project_path,
    read_bundle,
    snapshot_dataset,
    upstream_path,
)
from src.gan.curves import export_curves


def main(default_config=DEFAULT_CONFIG, launcher=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=default_config)
    parser.add_argument("--seed", type=int)
    parser.add_argument(
        "--resume",
        type=Path,
        metavar="SNAPSHOT",
        help="Recharger un snapshot local de confiance",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare-only", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--export-only", type=Path, metavar="RUN")
    args = parser.parse_args()
    if args.resume and (args.prepare_only or args.export_only):
        parser.error("--resume doit accompagner un lancement ou un --dry-run.")
    config = load_config(args.config)
    settings = config["training"]
    reports = project_path(settings["reports"])
    if args.export_only:
        run = args.export_only.resolve()
        if not (run / "training_options.json").is_file():
            parser.error("Le dossier doit contenir training_options.json.")
        export_curves(run, reports / run.parent.name / run.name)
        return

    upstream = upstream_path(config)
    if args.prepare_only:
        print(prepare_dataset(config, upstream))
        return
    archive = project_path(config["dataset"]["bundle"]) / "train.zip"
    seed = args.seed if args.seed is not None else settings["seeds"][0]
    if args.resume:
        snapshot = args.resume.resolve()
        previous_archive, previous = snapshot_dataset(snapshot)
        if previous_archive != archive:
            parser.error("dataset.bundle doit désigner le ZIP utilisé par le snapshot.")
        if args.seed is None:
            seed = previous["random_seed"]
        elif seed != previous["random_seed"]:
            parser.error("La reprise doit conserver la seed du snapshot.")
    if seed not in settings["seeds"]:
        parser.error(f"Seed hors configuration : {seed}")
    if not archive.is_file():
        parser.error("ZIP Train absent. Lancer --prepare-only.")
    read_bundle(archive)

    outdir = project_path(settings["outdir"])
    if not args.dry_run:
        outdir.mkdir(parents=True, exist_ok=True)
        outdir = Path(tempfile.mkdtemp(prefix=f"seed-{seed}-", dir=outdir))
    metrics = ",".join(settings["metrics"]) or "none"
    command = [
        sys.executable,
        *(launcher(args.config) if launcher else [str(upstream / "train.py")]),
        f"--outdir={outdir}",
        f"--data={archive}",
        "--cond=1",
        "--aug=ada",
        f"--cfg={settings['cfg']}",
        f"--gpus={settings['gpus']}",
        f"--batch={settings['batch']}",
        f"--workers={settings['workers']}",
        f"--kimg={settings['kimg']}",
        f"--snap={settings['snapshot_ticks']}",
        f"--metrics={metrics}",
        f"--seed={seed}",
    ]
    if args.dry_run:
        command.append("--dry-run")
    if args.resume:
        command.append(f"--resume={snapshot}")
    try:
        subprocess.run(command, check=True)
    finally:
        if not args.dry_run:
            for options in outdir.glob("*/training_options.json"):
                export_curves(
                    options.parent, reports / outdir.name / options.parent.name
                )


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        sys.exit(str(error))
