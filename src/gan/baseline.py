"""Dataset preparation and artifact metadata for Baseline A."""

import csv
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from zipfile import ZipFile

import yaml
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs/stylegan_baseline_a.yaml"


def project_path(value: str) -> Path:
    return (ROOT / value).resolve()


def load_config(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def upstream_path(config: dict) -> Path:
    path = project_path(config["upstream"])
    if not (path / "train.py").is_file():
        raise ValueError(f"NVlabs introuvable dans {path}. Voir le README.")
    return path


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_bundle(archive: Path) -> dict:
    metadata = json.loads(
        archive.with_name("manifest.json").read_text(encoding="utf-8")
    )
    if file_hash(archive) != metadata["archive_sha256"]:
        raise ValueError(f"Le ZIP a changé depuis sa préparation : {archive}")
    return metadata


def snapshot_dataset(snapshot: Path) -> tuple[Path, dict]:
    if not snapshot.is_file() or not re.fullmatch(
        r"network-snapshot-\d+\.pkl", snapshot.name
    ):
        raise ValueError(f"Snapshot NVlabs local introuvable : {snapshot}")
    options = json.loads(
        snapshot.with_name("training_options.json").read_text(encoding="utf-8")
    )
    dataset = options["training_set_kwargs"]
    if not dataset["use_labels"] or dataset["resolution"] != 256:
        raise ValueError(
            "Le snapshot doit provenir d'un entraînement conditionnel à 256 px."
        )
    return Path(dataset["path"]), options


def validate_snapshot_variant(options: dict, config: dict) -> None:
    """Check that a snapshot and its destination configuration use the same loss."""
    expected = (
        "src.gan.improved_loss.ClassCoherenceLoss"
        if "coherence" in config
        else "training.loss.StyleGAN2Loss"
    )
    actual = options.get("loss_kwargs", {}).get("class_name")
    if actual != expected:
        raise ValueError(f"Variante de snapshot incompatible : {actual!r}, attendu {expected}.")


def read_classes(path: Path) -> list[str]:
    class_config = load_config(path)
    classes = (
        class_config["classes"] if isinstance(class_config, dict) else class_config
    )
    if (
        not isinstance(classes, list)
        or len(classes) < 2
        or not all(
            isinstance(name, str) and re.fullmatch(r"[A-Za-z0-9_-]+", name)
            for name in classes
        )
        or len({name.casefold() for name in classes}) != len(classes)
    ):
        raise ValueError(
            "classes.yaml doit contenir une liste ordonnée de classes distinctes."
        )
    return classes


def prepare_dataset(config: dict, upstream: Path) -> Path:
    settings = config["dataset"]
    bundle = project_path(settings["bundle"])
    if bundle.exists():
        raise ValueError(
            f"{bundle} existe déjà. Choisir un nouveau chemin dataset.bundle."
        )
    if settings["resolution"] != 256:
        raise ValueError("Baseline A attend une résolution de 256 px.")

    manifest = project_path(settings["manifest"])
    if manifest.name != "train.csv":
        raise ValueError("dataset.manifest doit désigner un fichier train.csv.")
    manifest_hash = file_hash(manifest)
    classes = read_classes(project_path(settings["classes"]))
    class_ids = {name: index for index, name in enumerate(classes)}
    processed_root = project_path(settings["processed_root"])
    counts = dict.fromkeys(classes, 0)
    sources = set()
    bundle.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="prepare-", dir=bundle.parent) as temp:
        staging = Path(temp) / "images"
        staging.mkdir()
        output = Path(temp) / "bundle"
        output.mkdir()
        labels = []
        with manifest.open(encoding="utf-8-sig", newline="") as stream:
            rows = csv.DictReader(stream)
            required = {"path", "label", "source", "group_id"}
            if not required.issubset(rows.fieldnames or []):
                raise ValueError("Colonnes requises : path,label,source,group_id.")
            for row in rows:
                if any(not row[key] or not row[key].strip() for key in required):
                    raise ValueError(
                        f"Valeur manquante dans train.csv, ligne {rows.line_num}."
                    )
                path = project_path(row["path"])
                label = row["label"]
                if (
                    row["source"].strip().casefold() != settings["source"].casefold()
                    or label not in class_ids
                    or not path.is_relative_to(processed_root)
                    or path in sources
                ):
                    raise ValueError(
                        f"Entrée Train invalide ou répétée, ligne {rows.line_num}."
                    )
                sources.add(path)
                counts[label] += 1
                name = f"{len(labels):08d}.png"
                with Image.open(path) as image:
                    ImageOps.exif_transpose(image).convert("RGB").save(staging / name)
                labels.append([name, class_ids[label]])

        if not all(counts.values()):
            raise ValueError(f"Chaque classe doit figurer dans Train : {counts}")
        (staging / "dataset.json").write_text(
            json.dumps({"labels": labels}), encoding="utf-8"
        )
        archive = output / "train.zip"
        subprocess.run(
            [
                sys.executable,
                str(upstream / "dataset_tool.py"),
                f"--source={staging}",
                f"--dest={archive}",
                "--width=256",
                "--height=256",
                "--transform=center-crop",
            ],
            check=True,
        )
        with ZipFile(archive) as dataset:
            exported = json.loads(dataset.read("dataset.json"))["labels"]
            if [label for _, label in exported] != [label for _, label in labels]:
                raise ValueError(
                    "Les labels exportés diffèrent de ceux du manifeste Train."
                )
        if file_hash(manifest) != manifest_hash:
            raise ValueError("Le manifeste Train a changé pendant la préparation.")
        metadata = {
            "classes": classes,
            "counts": counts,
            "train_csv_sha256": manifest_hash,
            "archive_sha256": file_hash(archive),
        }
        (output / "manifest.json").write_text(
            json.dumps(metadata, indent=2), encoding="utf-8"
        )
        output.rename(bundle)
    return bundle / "train.zip"
