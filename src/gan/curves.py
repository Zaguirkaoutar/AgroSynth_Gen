"""Export NVlabs logs to CSV and PNG."""

import csv
import json
import math
import re
from pathlib import Path


def records(path: Path):
    if path.is_file():
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if line.endswith("\n"):
                    yield json.loads(line)


def export_curves(run: Path, destination: Path) -> None:
    losses = {
        "Loss/G/loss": [],
        "Loss/D/loss": [],
        "Loss/r1_penalty": [],
        "Loss/D/reg": [],
        "Loss/G/coherence": [],
        "Loss/G/total": [],
    }
    for record in records(run / "stats.jsonl"):
        kimg = record["Progress/kimg"]["mean"]
        for name, points in losses.items():
            stat = record.get(name, {})
            value = stat.get("mean")
            if stat.get("num", 1) > 0 and value is not None and math.isfinite(value):
                points.append((kimg, value))

    fid = {}
    for log in sorted(run.glob("metric-fid*.jsonl")):
        for record in records(log):
            snapshot = record.get("snapshot_pkl")
            match = (
                re.fullmatch(r"network-snapshot-(\d+)\.pkl", Path(snapshot).name)
                if snapshot
                else None
            )
            if match:
                for name, value in record["results"].items():
                    if math.isfinite(value):
                        fid.setdefault(name, []).append((int(match[1]), value))

    for filename, title, series in (
        ("losses", "Pertes", losses),
        ("fid", "FID sur Train", fid),
    ):
        if not any(series.values()):
            continue
        csv_path = destination / f"{filename}.csv"
        png_path = destination / f"{filename}.png"
        for path in (csv_path, png_path):
            if path.exists():
                raise FileExistsError(f"Rapport déjà présent : {path}")
        from matplotlib.figure import Figure

        destination.mkdir(parents=True, exist_ok=True)
        figure = Figure(figsize=(8, 4), layout="tight")
        axes = figure.subplots()
        with csv_path.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["kimg", "metric", "value"])
            for name, points in series.items():
                if points:
                    writer.writerows((x, name, y) for x, y in points)
                    x, y = zip(*points)
                    axes.plot(
                        x,
                        y,
                        marker="." if filename == "fid" or len(points) == 1 else None,
                        label=name,
                    )
        axes.set(xlabel="Milliers d’images vus pendant ce segment", ylabel=title)
        axes.legend()
        with png_path.open("xb") as stream:
            figure.savefig(stream, format="png", dpi=150)
