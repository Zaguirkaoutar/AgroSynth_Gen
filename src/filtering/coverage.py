"""Validate the accepted PNG inventory against a filtering report."""

import csv
from pathlib import Path


def accepted_images(folder, classes):
    folder = Path(folder)
    accepted = set()
    with (folder / "filter_report.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["accepted"] != "True":
                continue
            if (
                row["requested"] not in classes
                or row["requested"] != row["predicted"]
                or row["reasons"]
            ):
                raise ValueError(f"Acceptation incohérente : {row}")
            key = (row["requested"], Path(row["path"]).name)
            if key in accepted:
                raise ValueError(f"Image acceptée en double : {key}")
            accepted.add(key)
    files = {
        (name, path.name) for name in classes for path in (folder / name).glob("*.png")
    }
    if accepted != files:
        raise ValueError("Le dossier filtré et les acceptations du CSV diffèrent.")
    return accepted
