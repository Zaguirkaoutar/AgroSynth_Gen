"""Compute per-class recall and confusion matrices from saved predictions.csv
and export per-class native 256x256 Train image grids + border color stats.

Strictly read-only on predictions and data; no model training or GAN edits."""

from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.gan.baseline import read_classes  # noqa: E402


def _load_font(size: int):
    for candidate in (
        Path("C:/Windows/Fonts/arial.ttf"),
        Path("C:/Windows/Fonts/calibri.ttf"),
        Path("C:/Windows/Fonts/segoeui.ttf"),
    ):
        if candidate.is_file():
            return ImageFont.truetype(str(candidate), size)
    return ImageFont.load_default()

SHORT_LABELS = {
    "Tomato_Bacterial_Spot": "Bact. Spot",
    "Tomato_Early_Blight": "Early Blight",
    "Tomato_Healthy": "Healthy",
    "Tomato_Late_Blight": "Late Blight",
    "Tomato_Leaf_Mold": "Leaf Mold",
    "Tomato_Septoria_Leaf_Spot": "Septoria",
}

COND_ORDER = ["E1", "E2", "E3_0.0333333", "E3_0.0666667"]
COND_LABELS = {
    "E1": "E1 (Réel seul)",
    "E2": "E2 (Aug. classique)",
    "E3_0.0333333": "E3 (5 synth./classe, pilote)",
    "E3_0.0666667": "E3 (10 synth./classe, pilote)",
}
SEEDS = [42, 123, 2024]


def compute_metrics_from_predictions(pred_csv: Path, classes: list[str]) -> dict:
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    n_cls = len(classes)

    buckets = defaultdict(list)
    with pred_csv.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            buckets[(row["split"], row["condition"], int(row["seed"]))].append(
                (cls_to_idx[row["truth"]], cls_to_idx[row["prediction"]])
            )

    results = {}
    for split in ("test", "external"):
        results[split] = {}
        for cond in COND_ORDER:
            cms_per_seed = {}
            recalls_per_seed = []
            precisions_per_seed = []
            f1s_per_seed = []
            for seed in SEEDS:
                pairs = buckets[(split, cond, seed)]
                cm = np.zeros((n_cls, n_cls), dtype=int)
                for t, p in pairs:
                    cm[t, p] += 1
                cms_per_seed[str(seed)] = cm.tolist()

                tp = np.diag(cm).astype(float)
                support = cm.sum(axis=1).astype(float)
                pred_cnt = cm.sum(axis=0).astype(float)
                rec = np.divide(tp, support, out=np.zeros_like(tp), where=support > 0)
                prec = np.divide(tp, pred_cnt, out=np.zeros_like(tp), where=pred_cnt > 0)
                f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros_like(tp), where=(prec + rec) > 0)
                recalls_per_seed.append(rec)
                precisions_per_seed.append(prec)
                f1s_per_seed.append(f1)

            rec_arr = np.stack(recalls_per_seed, axis=0)  # (3, 6)
            prec_arr = np.stack(precisions_per_seed, axis=0)
            f1_arr = np.stack(f1s_per_seed, axis=0)
            cm_sum = sum(np.array(cms_per_seed[str(s)], dtype=int) for s in SEEDS)
            cm_row_pct = 100.0 * cm_sum / cm_sum.sum(axis=1, keepdims=True)

            per_class = {}
            for i, cls in enumerate(classes):
                per_class[cls] = {
                    "support_per_seed": int(cm_sum[i].sum() // len(SEEDS)),
                    "recall_mean_pct": float(100.0 * rec_arr[:, i].mean()),
                    "recall_std_pct": float(100.0 * rec_arr[:, i].std(ddof=1)),
                    "recall_per_seed_pct": {
                        str(SEEDS[k]): float(100.0 * rec_arr[k, i]) for k in range(len(SEEDS))
                    },
                    "precision_mean_pct": float(100.0 * prec_arr[:, i].mean()),
                    "precision_std_pct": float(100.0 * prec_arr[:, i].std(ddof=1)),
                    "f1_mean_pct": float(100.0 * f1_arr[:, i].mean()),
                    "f1_std_pct": float(100.0 * f1_arr[:, i].std(ddof=1)),
                }

            results[split][cond] = {
                "label": COND_LABELS[cond],
                "per_class": per_class,
                "confusion_sum_3seeds": cm_sum.tolist(),
                "confusion_row_pct": np.round(cm_row_pct, 2).tolist(),
                "confusion_per_seed": cms_per_seed,
            }
    return results


def cross_check_metrics_json(computed: dict, metrics_json_path: Path, classes: list[str]) -> None:
    ref = json.loads(metrics_json_path.read_text(encoding="utf-8"))
    for split in ("test", "external"):
        for cond in COND_ORDER:
            ref_cms = ref["splits"][split]["conditions"][cond]["confusion_per_seed"]
            for k, seed in enumerate(SEEDS):
                assert computed[split][cond]["confusion_per_seed"][str(seed)] == ref_cms[k], (
                    f"Mismatch confusion matrix for {split}/{cond}/{seed}"
                )
    print("Cross-check against metrics.json: 100% IDENTICAL (all 24 confusion matrices match).")


def plot_confusion_matrices(computed: dict, split: str, classes: list[str], out_path: Path, title_prefix: str) -> None:
    short = [SHORT_LABELS[c] for c in classes]
    fig, axes = plt.subplots(2, 2, figsize=(13, 11), constrained_layout=True)
    fig.suptitle(f"{title_prefix} — Matrices de confusion cumulées sur 3 seeds (42, 123, 2024)", fontsize=14, fontweight="bold")

    for ax, cond in zip(axes.flat, COND_ORDER):
        cm_sum = np.array(computed[split][cond]["confusion_sum_3seeds"])
        cm_pct = np.array(computed[split][cond]["confusion_row_pct"])
        im = ax.imshow(cm_pct, cmap="Blues", vmin=0, vmax=100)
        ax.set_title(COND_LABELS[cond], fontsize=11, fontweight="bold")
        ax.set_xticks(range(len(classes)))
        ax.set_yticks(range(len(classes)))
        ax.set_xticklabels(short, rotation=32, ha="right", fontsize=9)
        ax.set_yticklabels(short, fontsize=9)
        ax.set_xlabel("Classe prédite", fontsize=9)
        ax.set_ylabel("Classe réelle", fontsize=9)

        for r in range(len(classes)):
            for c in range(len(classes)):
                val = cm_sum[r, c]
                pct = cm_pct[r, c]
                color = "white" if pct >= 55 else "black"
                ax.text(c, r, f"{val}\n({pct:.1f}%)", ha="center", va="center", color=color, fontsize=8)

    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.75, pad=0.02)
    cbar.set_label("Taux par ligne (%)", fontsize=10)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_recall_bars(computed: dict, classes: list[str], out_path: Path) -> None:
    short = [SHORT_LABELS[c] for c in classes]
    x = np.arange(len(classes))
    width = 0.20
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), constrained_layout=True)
    for ax, (split, title) in zip(
        axes,
        [("test", "Test PlantVillage (450 images, 75/classe)"), ("external", "Test externe PlantDoc (595 images)")],
    ):
        for i, cond in enumerate(COND_ORDER):
            means = [computed[split][cond]["per_class"][c]["recall_mean_pct"] for c in classes]
            stds = [computed[split][cond]["per_class"][c]["recall_std_pct"] for c in classes]
            ax.bar(
                x + (i - 1.5) * width,
                means,
                width,
                yerr=stds,
                capsize=3,
                label=COND_LABELS[cond],
                color=colors[i],
                alpha=0.9,
            )
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(short, rotation=25, ha="right", fontsize=9)
        ax.set_ylabel("Rappel par maladie (%) — moy. ± écart-type (3 seeds)", fontsize=9)
        ax.set_ylim(0, 108)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.legend(fontsize=8, loc="upper right")

    fig.suptitle("Rappel par maladie — E1, E2 et E3 (pilote Baseline A)", fontsize=13, fontweight="bold")
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def build_train_grids_and_border_stats(train_256_root: Path, classes: list[str], out_dir: Path) -> dict:
    border_stats = {}
    overview_rows = []
    n_grid = 16  # 4x4 deterministic evenly-spaced samples per class

    for cls in classes:
        files = sorted((train_256_root / cls).glob("*.png"))
        assert len(files) == 150, f"Expected 150 Train 256px PNGs for {cls}, got {len(files)}"

        # Compute objective border (outer 16px frame) and center stats across all 150 images
        border_means = []
        border_stds = []
        img_means = []
        border_dark_frac = 0
        border_light_frac = 0
        for p in files:
            arr = np.asarray(Image.open(p).convert("RGB"), dtype=np.float32)
            mask = np.zeros((256, 256), dtype=bool)
            mask[:16, :] = True
            mask[-16:, :] = True
            mask[:, :16] = True
            mask[:, -16:] = True
            b_pix = arr[mask]
            bm = b_pix.mean(axis=0)
            border_means.append(bm)
            border_stds.append(b_pix.std(axis=0))
            img_means.append(arr.mean(axis=(0, 1)))
            lum = float(bm.mean())
            if lum < 90:
                border_dark_frac += 1
            elif lum > 150:
                border_light_frac += 1

        border_means_arr = np.stack(border_means)
        border_stds_arr = np.stack(border_stds)
        img_means_arr = np.stack(img_means)
        border_stats[cls] = {
            "n_images": len(files),
            "border_rgb_mean": [round(float(x), 1) for x in border_means_arr.mean(axis=0)],
            "border_rgb_std_across_images": [round(float(x), 1) for x in border_means_arr.std(axis=0)],
            "border_intra_rgb_std_mean": [round(float(x), 1) for x in border_stds_arr.mean(axis=0)],
            "image_rgb_mean": [round(float(x), 1) for x in img_means_arr.mean(axis=0)],
            "dark_border_count_lum_lt_90": border_dark_frac,
            "light_border_count_lum_gt_150": border_light_frac,
        }

        # Deterministic evenly spaced indices out of 150
        idxs = np.linspace(0, len(files) - 1, n_grid, dtype=int)
        chosen = [files[i] for i in idxs]
        overview_rows.append((cls, chosen[:6]))

        # Save 4x4 per-class grid (192x192 tiles)
        tile = 192
        pad = 6
        header = 38
        canvas = Image.new("RGB", (4 * tile + 5 * pad, header + 4 * tile + 5 * pad), (248, 248, 248))
        draw = ImageDraw.Draw(canvas)
        title_font = _load_font(16)
        draw.text((10, 10), f"Train natif 256×256 — {cls} (16 échantillons déterministes / 150)", fill=(20, 20, 20), font=title_font)
        for k, p in enumerate(chosen):
            r, c = divmod(k, 4)
            im = Image.open(p).convert("RGB").resize((tile, tile), Image.Resampling.LANCZOS)
            canvas.paste(im, (pad + c * (tile + pad), header + pad + r * (tile + pad)))
        canvas.save(out_dir / f"train_grid_{cls}.png")

    # Overview grid: 6 classes x 6 images
    tile = 144
    pad = 4
    label_w = 215
    header = 38
    w = label_w + 6 * (tile + pad) + pad
    h = header + 6 * (tile + pad) + pad
    overview = Image.new("RGB", (w, h), (250, 250, 250))
    draw = ImageDraw.Draw(overview)
    title_font = _load_font(16)
    label_font = _load_font(13)
    draw.text((10, 10), "Grille Train PlantVillage (256×256 natif) — 6 classes × 6 échantillons déterministes", fill=(20, 20, 20), font=title_font)
    for r, (cls, chosen6) in enumerate(overview_rows):
        y = header + pad + r * (tile + pad)
        draw.text((8, y + tile // 2 - 8), cls, fill=(20, 20, 20), font=label_font)
        for c, p in enumerate(chosen6):
            im = Image.open(p).convert("RGB").resize((tile, tile), Image.Resampling.LANCZOS)
            overview.paste(im, (label_w + pad + c * (tile + pad), y))
    overview.save(out_dir / "train_grid_all_classes.png")
    return border_stats


def main() -> None:
    classes = read_classes(ROOT / "configs/classes.yaml")
    pred_csv = ROOT / "outputs/classification_cpu_paired_complete/predictions.csv"
    metrics_json = ROOT / "outputs/classification_cpu_paired_complete/metrics.json"
    out_fig_dir = ROOT / "reports/figures_rapport"
    out_fig_dir.mkdir(parents=True, exist_ok=True)

    computed = compute_metrics_from_predictions(pred_csv, classes)
    cross_check_metrics_json(computed, metrics_json, classes)

    # Export recall CSV
    csv_out = ROOT / "reports/rappel_par_maladie.csv"
    with csv_out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "split", "condition", "classe", "support_par_seed",
            "rappel_moy_pct", "rappel_std_pct", "rappel_seed42_pct", "rappel_seed123_pct", "rappel_seed2024_pct",
            "precision_moy_pct", "f1_moy_pct",
        ])
        for split in ("test", "external"):
            for cond in COND_ORDER:
                for cls in classes:
                    m = computed[split][cond]["per_class"][cls]
                    writer.writerow([
                        split, cond, cls, m["support_per_seed"],
                        f"{m['recall_mean_pct']:.2f}", f"{m['recall_std_pct']:.2f}",
                        f"{m['recall_per_seed_pct']['42']:.2f}",
                        f"{m['recall_per_seed_pct']['123']:.2f}",
                        f"{m['recall_per_seed_pct']['2024']:.2f}",
                        f"{m['precision_mean_pct']:.2f}", f"{m['f1_mean_pct']:.2f}",
                    ])

    plot_confusion_matrices(computed, "test", classes, out_fig_dir / "confusion_matrices_test.png", "Test PlantVillage (450 images)")
    plot_confusion_matrices(computed, "external", classes, out_fig_dir / "confusion_matrices_plantdoc.png", "Test externe PlantDoc (595 images)")
    plot_recall_bars(computed, classes, out_fig_dir / "recall_per_class_test_plantdoc.png")

    border_stats = build_train_grids_and_border_stats(ROOT / "data/processed_256", classes, out_fig_dir)

    out_json = ROOT / "outputs/classification_recall_confusion.json"
    out_json.write_text(
        json.dumps({"classes": classes, "metrics": computed, "train_border_stats": border_stats}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"Saved {out_json}, {csv_out}, and figures in {out_fig_dir}")


if __name__ == "__main__":
    main()
