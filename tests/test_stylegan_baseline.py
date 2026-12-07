import json
from zipfile import ZipFile

import pytest
from PIL import Image

from src.gan.baseline import ROOT, prepare_dataset, read_bundle


def test_baseline_archive_uses_only_train_rows(tmp_path):
    upstream = ROOT / "third_party/stylegan2-ada-pytorch"
    if not (upstream / "dataset_tool.py").is_file():
        pytest.skip(
            "Cloner NVlabs selon le README pour tester le convertisseur officiel."
        )

    processed = tmp_path / "processed"
    processed.mkdir()
    for name, color in [
        ("train_a", "red"),
        ("train_b", "blue"),
        ("val", "green"),
        ("test", "white"),
    ]:
        Image.new("RGB", (300, 270), color).save(processed / f"{name}.png")
    classes = tmp_path / "classes.yaml"
    classes.write_text("classes: [b, a]\n", encoding="utf-8")
    for split, entries in {
        "train": [("train_a", "a"), ("train_b", "b")],
        "val": [("val", "a")],
        "test": [("test", "b")],
    }.items():
        rows = ["path,label,source,group_id"]
        rows.extend(
            f"{processed / (name + '.png')},{label},PlantVillage,{name}"
            for name, label in entries
        )
        (tmp_path / f"{split}.csv").write_text("\n".join(rows), encoding="utf-8")

    archive = prepare_dataset(
        {
            "dataset": {
                "manifest": str(tmp_path / "train.csv"),
                "processed_root": str(processed),
                "classes": str(classes),
                "source": "PlantVillage",
                "bundle": str(tmp_path / "bundle"),
                "resolution": 256,
            },
        },
        upstream,
    )

    assert read_bundle(archive)["classes"] == ["b", "a"]
    with ZipFile(archive) as dataset:
        labels = json.loads(dataset.read("dataset.json"))["labels"]
        assert len(labels) == 2
        assert {name for name in dataset.namelist() if name.endswith(".png")} == {
            name for name, _ in labels
        }
        for name, label in labels:
            with dataset.open(name) as stream, Image.open(stream) as image:
                assert image.size == (256, 256)
                assert (
                    image.getpixel((128, 128))
                    == {0: (0, 0, 255), 1: (255, 0, 0)}[label]
                )
