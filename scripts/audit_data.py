"""Audit complet du jeu de données préparé (sans fuite, labels, fonds, cadrage et export CSV)."""

import argparse
import json
import os
import random
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.data import (
    CLASS_NAMES,
    CLASS_TO_IDX,
    DEFAULT_HASH_THR,
    export_split_manifests,
    hash_variants,
    sha256_file,
    split_folder_name,
    verify_label_consistency,
    verify_split_isolation,
)


def compute_border_and_framing_stats(img_arr: np.ndarray) -> Dict[str, float]:
    """Mesure les propriétés d'arrière-plan (bordures 10%) et de centre (50% central)."""
    h, w, _ = img_arr.shape
    bh = max(1, int(0.1 * h))
    bw = max(1, int(0.1 * w))

    border_mask = np.zeros((h, w), dtype=bool)
    border_mask[:bh, :] = True
    border_mask[-bh:, :] = True
    border_mask[:, :bw] = True
    border_mask[:, -bw:] = True

    ch1, ch2 = h // 4, 3 * h // 4
    cw1, cw2 = w // 4, 3 * w // 4
    center = img_arr[ch1:ch2, cw1:cw2].reshape(-1, 3).astype(np.float32)
    border = img_arr[border_mask].astype(np.float32)

    # Indice simple de verdure (ExG = 2G - R - B) sur la bordure vs le centre
    border_exg = 2.0 * border[:, 1] - border[:, 0] - border[:, 2]
    center_exg = 2.0 * center[:, 1] - center[:, 0] - center[:, 2]

    return {
        "border_r": float(border[:, 0].mean()),
        "border_g": float(border[:, 1].mean()),
        "border_b": float(border[:, 2].mean()),
        "border_luma": float(border.mean()),
        "border_std": float(border.std()),
        "border_green_frac": float((border_exg > 20.0).mean()),
        "center_green_frac": float((center_exg > 20.0).mean()),
    }


def make_visual_grid(
    df: pd.DataFrame,
    data_dir: Path,
    split_name: str,
    title: str,
    out_path: Path,
    n_cols: int = 5,
    seed: int = 42,
) -> None:
    """Crée une grille visuelle (6 classes x n_cols) pour contrôler lésions, cadrage et fonds."""
    rng = random.Random(seed)
    sub = df[df["split"] == split_name]
    fig, axes = plt.subplots(len(CLASS_NAMES), n_cols, figsize=(n_cols * 2.4, len(CLASS_NAMES) * 2.5))
    fig.suptitle(title, fontsize=14, y=0.995)

    for row_idx, cls_name in enumerate(CLASS_NAMES):
        cls_rows = sub[sub["classe"] == cls_name]
        picked = cls_rows.sample(n=min(n_cols, len(cls_rows)), random_state=rng.randint(0, 10000))
        for col_idx in range(n_cols):
            ax = axes[row_idx, col_idx]
            ax.axis("off")
            if col_idx < len(picked):
                r = picked.iloc[col_idx]
                img_path = data_dir / split_folder_name(r["split"]) / r["classe"] / r["image_name"]
                with Image.open(img_path) as im:
                    ax.imshow(im)
                if col_idx == 0:
                    ax.set_title(cls_name, loc="left", fontsize=9, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def make_background_comparison_plot(stats_df: pd.DataFrame, out_path: Path) -> None:
    """Trace la comparaison des arrière-plans et du cadrage entre PlantVillage (train) et PlantDoc."""
    pv = stats_df[stats_df["split"] == "train"].groupby("classe").mean(numeric_only=True).reindex(CLASS_NAMES)
    pd_ext = stats_df[stats_df["split"] == "external"].groupby("classe").mean(numeric_only=True).reindex(CLASS_NAMES)

    x = np.arange(len(CLASS_NAMES))
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    w = 0.35
    axes[0].bar(x - w / 2, pv["border_luma"], w, label="PlantVillage (Train)")
    axes[0].bar(x + w / 2, pd_ext["border_luma"], w, label="PlantDoc (Externe)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(CLASS_NAMES, rotation=30, ha="right", fontsize=8)
    axes[0].set_ylabel("Luminosité moyenne des bords (0-255)")
    axes[0].set_title("Contraste / luminosité d'arrière-plan par classe")
    axes[0].legend()

    axes[1].bar(x - w / 2, pv["border_green_frac"] * 100.0, w, label="PlantVillage (Train)")
    axes[1].bar(x + w / 2, pd_ext["border_green_frac"] * 100.0, w, label="PlantDoc (Externe)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(CLASS_NAMES, rotation=30, ha="right", fontsize=8)
    axes[1].set_ylabel("Pixels verts sur les bords (%)")
    axes[1].set_title("Présence de feuillage/fond complexe aux bords")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def run_audit(data_dir: Path, reports_dir: Path, hash_thr: int = DEFAULT_HASH_THR) -> Dict[str, object]:
    """Audite un répertoire de données préparé et exporte les manifestes CSV."""
    metadata_path = data_dir / "metadata.csv"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Introuvable : {metadata_path}")

    df = pd.read_csv(metadata_path)
    reports_dir.mkdir(parents=True, exist_ok=True)

    # 1. Vérifier que tous les fichiers existent et correspondent exactement aux dossiers
    expected_rel = set()
    sha_list: List[str] = []
    hashes_8: List[np.ndarray] = []
    framing_rows: List[Dict[str, object]] = []
    sizes_seen = set()

    for r in df.itertuples():
        folder = split_folder_name(r.split)
        rel = f"{folder}/{r.classe}/{r.image_name}"
        expected_rel.add(rel)
        p = data_dir / rel
        if not p.is_file():
            raise FileNotFoundError(f"Image manquante sur disque : {p}")
        sha_list.append(sha256_file(str(p)))
        with Image.open(p) as im:
            sizes_seen.add((im.size, im.mode))
            rgb = im.convert("RGB")
            hashes_8.append(hash_variants(rgb))
            f_stats = compute_border_and_framing_stats(np.asarray(rgb))
            f_stats.update({"split": r.split, "source": r.source, "classe": r.classe})
            framing_rows.append(f_stats)

    disk_pngs = {
        p.relative_to(data_dir).as_posix()
        for sub in ("train", "val", "test", "external_plantdoc")
        if (data_dir / sub).is_dir()
        for p in (data_dir / sub).rglob("*.png")
    }
    extra_on_disk = sorted(disk_pngs - expected_rel)
    if extra_on_disk:
        raise AssertionError(f"Fichiers PNG non répertoriés dans metadata.csv : {extra_on_disk[:5]}")

    df["sha256"] = sha_list
    H8 = np.stack(hashes_8)

    # 2. Vérifier correspondance des labels et isolement des partitions
    label_report = verify_label_consistency(
        df,
        class_to_idx=CLASS_TO_IDX,
        class_names_path=str(data_dir / "class_names.json"),
        dataset_json_path=str(data_dir / "train" / "dataset.json"),
    )
    isolation_report = verify_split_isolation(df, hashes_8orient=H8, hash_thr=hash_thr)

    # 3. Exporter train.csv, val.csv, test.csv, external_plantdoc.csv
    written_csvs = export_split_manifests(df, str(data_dir))
    metadata_dir = data_dir / "metadata"
    written_meta_csvs = export_split_manifests(df, str(metadata_dir))

    # 4. Statistiques d'effectifs et potentiel Train complet / extension 300
    stats_csv_path = reports_dir / "stats_par_classe.csv"
    train_full_counts = {}
    if stats_csv_path.is_file():
        st = pd.read_csv(stats_csv_path)
        for r in st.itertuples():
            admissible = int(r.pv_apres_dedup) - int(r.val) - int(r.test)
            train_full_counts[r.classe] = admissible

    # 5. Contrôles visuels et statistiques de fond/cadrage
    framing_df = pd.DataFrame(framing_rows)
    framing_summary = (
        framing_df.groupby(["source", "classe"])[
            ["border_luma", "border_std", "border_green_frac", "center_green_frac"]
        ]
        .mean()
        .round(3)
        .reset_index()
    )
    framing_summary.to_csv(reports_dir / "stats_fonds_cadrage.csv", index=False)

    make_visual_grid(
        df,
        data_dir,
        split_name="external",
        title="Contrôle visuel : PlantDoc (test externe)",
        out_path=reports_dir / "controle_visuel_plantdoc.png",
    )
    make_background_comparison_plot(framing_df, reports_dir / "controle_fonds_cadrage.png")

    summary = {
        "total_images": int(len(df)),
        "disk_pngs_verified": int(len(disk_pngs)),
        "image_sizes_modes": [list(s) for s in sorted(sizes_seen)],
        "split_counts": df["split"].value_counts().to_dict(),
        "label_verification": label_report,
        "isolation_verification": isolation_report,
        "train_full_admissible_per_class": train_full_counts,
        "train_full_admissible_total": int(sum(train_full_counts.values())),
        "exported_manifests": written_csvs,
        "exported_metadata_manifests": written_meta_csvs,
    }
    with open(reports_dir / "audit_resume.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Audite data/ et exporte les manifestes CSV.")
    parser.add_argument("--data-dir", type=Path, default=ROOT_DIR / "data")
    parser.add_argument("--reports-dir", type=Path, default=ROOT_DIR / "reports")
    parser.add_argument("--hash-thr", type=int, default=DEFAULT_HASH_THR)
    args = parser.parse_args()

    summary = run_audit(args.data_dir, args.reports_dir, hash_thr=args.hash_thr)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
