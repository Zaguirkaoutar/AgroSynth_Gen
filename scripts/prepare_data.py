"""
prepare_data.py - AgroSynth Gen (partie Nawal)

Pipeline reproductible :
  1. Lecture des 6 classes de tomate PlantVillage (+ PlantDoc pour le test externe)
  2. Détection des images corrompues + relevé des résolutions d'origine
  3. pHash 64 bits (8 orientations diédrales, Hamming <= HASH_THR) -> groupes de quasi-doublons
     - Déduplication intra-classe PlantVillage & PlantDoc
     - Vérification inter-classes PlantVillage et inter-datasets PlantVillage <-> PlantDoc
  4. Gel des partitions Test, Val et Train_full AVANT le sous-échantillonnage (150/classe, ext. 300/classe)
  5. Préparation multi-résolution (128x128 et 256x256) depuis les images brutes d'origine (PNG RGB uint8)
  6. Export des manifestes (metadata.csv, train.csv, val.csv, test.csv, train_300.csv, train_full.csv,
     external_plantdoc.csv, dataset.json, class_names.json), Data Card, graphiques et contrôles visuels.

Prérequis (Kaggle, Internet activé) :
  pip install imagehash
  git clone https://github.com/pratikkayal/PlantDoc-Dataset.git
"""

import argparse
import json
import os
import random
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from PIL import Image, ImageOps

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    def tqdm(iterable, **_kwargs):
        return iterable

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.data import (
    CLASSES,
    CLASS_NAMES,
    CLASS_TO_IDX,
    DEFAULT_HASH_THR,
    DEFAULT_N_TEST,
    DEFAULT_N_TRAIN,
    DEFAULT_N_TRAIN_EXT,
    DEFAULT_N_VAL,
    DEFAULT_SEED,
    DEFAULT_SIZES,
    bits_to_hex,
    dedup_groups,
    export_split_manifests,
    hash_variants,
    min_hamming_matrix,
    sha256_file,
    verify_label_consistency,
    verify_split_isolation,
)
from src.data.constants import IMAGE_EXTENSIONS

DEFAULT_PV_ROOT = "/kaggle/input/datasets/emmarex/plantdisease/PlantVillage"
DEFAULT_PD_ROOT = "PlantDoc-Dataset"


def load_valid(folders: Sequence[str], desc: str) -> Tuple[List[str], np.ndarray, int, int, List[Dict[str, object]]]:
    """Charge les images valides, calcule leurs pHash (8 orientations) et relève les résolutions d'origine."""
    paths = sorted(
        os.path.join(d, f)
        for d in folders
        if os.path.isdir(d)
        for f in os.listdir(d)
        if f.lower().endswith(IMAGE_EXTENSIONS)
    )
    ok_paths: List[str] = []
    hashes: List[np.ndarray] = []
    meta_records: List[Dict[str, object]] = []
    bad = 0

    for p in tqdm(paths, desc=desc, leave=False):
        try:
            with Image.open(p) as im:
                orig_w, orig_h = im.size
                orig_fmt = im.format or os.path.splitext(p)[1].lstrip(".").upper()
                rgb = im.convert("RGB")
                rgb.load()
                if min(rgb.size) < 32:
                    raise ValueError("image trop petite (< 32 px)")
                hashes.append(hash_variants(rgb))
                ok_paths.append(p)
                meta_records.append(
                    {
                        "orig_width": int(orig_w),
                        "orig_height": int(orig_h),
                        "orig_aspect_ratio": round(float(orig_w) / float(orig_h), 4),
                        "orig_format": orig_fmt,
                        "sha256_raw": sha256_file(p),
                    }
                )
        except Exception:
            bad += 1

    H = np.stack(hashes) if hashes else np.zeros((0, 8, 64), dtype=np.float32)
    return ok_paths, H, len(paths), bad, meta_records


def save_resized(src: str, dst: str, size: int) -> None:
    """Recadre au centre (si non carré) puis redimensionne en PNG RGB uint8 (0-255)."""
    with Image.open(src) as im:
        ImageOps.fit(im.convert("RGB"), (size, size), Image.Resampling.LANCZOS).save(dst)


def generate_plots(st: pd.DataFrame, reports_dir: Path) -> None:
    """Génère les graphiques de distribution avant/après déduplication et par partition."""
    x = np.arange(len(st))
    plt.figure(figsize=(11, 5))
    plt.bar(x - 0.2, st["pv_brut"], 0.4, label="Avant nettoyage")
    plt.bar(x + 0.2, st["pv_apres_dedup"], 0.4, label="Après nettoyage + pHash")
    plt.xticks(x, st["classe"], rotation=30, ha="right")
    plt.ylabel("Nombre d'images")
    plt.title("PlantVillage : images par classe avant / après nettoyage")
    plt.legend()
    plt.tight_layout()
    plt.savefig(reports_dir / "distribution_avant_apres.png", dpi=150)
    plt.close()

    plt.figure(figsize=(11, 5))
    w = 0.2
    for k, (col, lab) in enumerate(
        [("train", "Train (150)"), ("val", "Val (75)"), ("test", "Test (75)"), ("plantdoc_apres_dedup", "PlantDoc")]
    ):
        plt.bar(x + (k - 1.5) * w, st[col], w, label=lab)
    plt.xticks(x, st["classe"], rotation=30, ha="right")
    plt.ylabel("Nombre d'images")
    plt.title("Répartition finale par partition")
    plt.legend()
    plt.tight_layout()
    plt.savefig(reports_dir / "distribution_splits.png", dpi=150)
    plt.close()


def write_resolution_report(res_rows: List[Dict[str, object]], reports_dir: Path) -> pd.DataFrame:
    """Agrège et exporte les résolutions d'origine par source et par classe."""
    res_df = pd.DataFrame(res_rows)
    summary = (
        res_df.groupby(["source", "classe"])
        .agg(
            n_images=("orig_width", "count"),
            min_w=("orig_width", "min"),
            median_w=("orig_width", "median"),
            max_w=("orig_width", "max"),
            min_h=("orig_height", "min"),
            median_h=("orig_height", "median"),
            max_h=("orig_height", "max"),
            pct_non_square=("orig_aspect_ratio", lambda s: round(100.0 * (s != 1.0).mean(), 2)),
        )
        .reset_index()
    )
    summary.to_csv(reports_dir / "resolutions_origine.csv", index=False)
    return summary


def prepare_pipeline(
    pv_root: Path,
    pd_root: Path,
    out_dir: Path,
    reports_dir: Path,
    sizes: Sequence[int] = DEFAULT_SIZES,
    seed: int = DEFAULT_SEED,
    n_train: int = DEFAULT_N_TRAIN,
    n_train_ext: int = DEFAULT_N_TRAIN_EXT,
    n_val: int = DEFAULT_N_VAL,
    n_test: int = DEFAULT_N_TEST,
    hash_thr: int = DEFAULT_HASH_THR,
    make_zips: bool = False,
) -> Dict[str, object]:
    """Exécute la préparation reproductible complète pour une ou plusieurs résolutions."""
    if not pv_root.is_dir():
        raise FileNotFoundError(f"Dossier PlantVillage introuvable : {pv_root}")
    if not pd_root.is_dir():
        raise FileNotFoundError(f"Dossier PlantDoc introuvable : {pd_root}")

    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    pv_items: List[Dict[str, object]] = []
    pd_items: List[Dict[str, object]] = []
    res_rows: List[Dict[str, object]] = []
    per_class_counts: Dict[str, Dict[str, int]] = {}

    # 1. Chargement, contrôle d'intégrité et déduplication intra-classe
    for label, name in enumerate(CLASS_NAMES):
        pv_dir, pd_dir = CLASSES[name]

        ok_pv, H_pv, n_raw_pv, n_bad_pv, meta_pv = load_valid([str(pv_root / pv_dir)], name)
        labels_pv, keep_pv = dedup_groups(H_pv, threshold=hash_thr)
        for m in meta_pv:
            res_rows.append({"source": "PlantVillage", "classe": name, **m})

        for i in keep_pv:
            pv_items.append(
                {
                    "classe": name,
                    "label": label,
                    "path": ok_pv[i],
                    "H": H_pv[i],
                    "phash": bits_to_hex(H_pv[i, 0]),
                    "group_id": f"{name}_{labels_pv[i]}",
                    **meta_pv[i],
                }
            )

        pd_folders = [str(pd_root / s / pd_dir) for s in ("train", "test")]
        ok_pd, H_pd, n_raw_pd, n_bad_pd, meta_pd = load_valid(pd_folders, f"{name} (PlantDoc)")
        labels_pd, keep_pd = dedup_groups(H_pd, threshold=hash_thr)
        for m in meta_pd:
            res_rows.append({"source": "PlantDoc", "classe": name, **m})

        for i in keep_pd:
            pd_items.append(
                {
                    "classe": name,
                    "label": label,
                    "path": ok_pd[i],
                    "H": H_pd[i],
                    "phash": bits_to_hex(H_pd[i, 0]),
                    "group_id": f"pd_{name}_{labels_pd[i]}",
                    **meta_pd[i],
                }
            )

        per_class_counts[name] = {
            "pv_brut": n_raw_pv,
            "pv_corrompues": n_bad_pv,
            "pv_apres_dedup_intra": len(keep_pv),
            "plantdoc_brut": n_raw_pd,
            "plantdoc_corrompues": n_bad_pd,
            "plantdoc_apres_dedup_intra": len(keep_pd),
        }

    # 2. Contrôle inter-classes PlantVillage et inter-datasets PlantVillage <-> PlantDoc
    H_pv_all = np.stack([it["H"] for it in pv_items])
    _, keep_pv_global = dedup_groups(H_pv_all, threshold=hash_thr)
    pv_cross_class_removed = len(pv_items) - len(keep_pv_global)
    pv_items = [pv_items[i] for i in keep_pv_global]

    H_pv_clean = np.stack([it["H"] for it in pv_items])
    H_pd_all = np.stack([it["H"] for it in pd_items])
    dist_cross = min_hamming_matrix(H_pv_clean, H_pd_all)
    pv_sha_set = {it["sha256_raw"] for it in pv_items}

    pd_kept_items: List[Dict[str, object]] = []
    pd_excluded_cross: List[Dict[str, object]] = []
    for j, it in enumerate(pd_items):
        min_d = int(dist_cross[:, j].min()) if len(pv_items) > 0 else 64
        is_dup = (min_d <= hash_thr) or (it["sha256_raw"] in pv_sha_set)
        if is_dup:
            pd_excluded_cross.append({"classe": it["classe"], "file": os.path.basename(it["path"]), "min_hamming": min_d})
        else:
            pd_kept_items.append(it)
    pd_items = pd_kept_items

    # 3. Gel des partitions Test, Val et Train_full AVANT tout sous-échantillonnage
    frozen_rows: List[Dict[str, object]] = []
    frozen_hashes: List[np.ndarray] = []
    stats_rows: List[Dict[str, object]] = []

    for name in CLASS_NAMES:
        cls_pv = [it for it in pv_items if it["classe"] == name]
        cls_pd = [it for it in pd_items if it["classe"] == name]

        need = n_test + n_val + n_train
        if len(cls_pv) < need:
            raise RuntimeError(f"{name}: {len(cls_pv)} images uniques < {need} nécessaires.")

        # On mélange les indices une seule fois avec la graine fixe
        idxs = list(range(len(cls_pv)))
        rng.shuffle(idxs)

        test_idxs = idxs[:n_test]
        val_idxs = idxs[n_test : n_test + n_val]
        train_full_idxs = idxs[n_test + n_val :]

        def add_pv_records(indices: Sequence[int], split_name: str, subset_tag: str) -> None:
            for k, i in enumerate(indices):
                it = cls_pv[i]
                fn = f"{name}_{split_name}_{k:04d}.png"
                frozen_rows.append(
                    {
                        "image_name": fn,
                        "classe": name,
                        "label": it["label"],
                        "split": split_name,
                        "train_subset": subset_tag,
                        "source": "PlantVillage",
                        "source_path": it["path"],
                        "original_file": os.path.basename(it["path"]),
                        "phash": it["phash"],
                        "group_id": it["group_id"],
                        "orig_width": it["orig_width"],
                        "orig_height": it["orig_height"],
                        "orig_aspect_ratio": it["orig_aspect_ratio"],
                        "sha256_raw": it["sha256_raw"],
                    }
                )
                frozen_hashes.append(it["H"])

        add_pv_records(test_idxs, "test", "test")
        add_pv_records(val_idxs, "val", "val")

        # Train_full est figé avant le sous-échantillonnage à 150 (et extension 300)
        for k, i in enumerate(train_full_idxs):
            it = cls_pv[i]
            if k < n_train:
                tag = f"train_{n_train}"
            elif k < n_train_ext:
                tag = f"train_{n_train_ext}_ext"
            else:
                tag = "train_full_rest"
            fn = f"{name}_train_{k:04d}.png"
            frozen_rows.append(
                {
                    "image_name": fn,
                    "classe": name,
                    "label": it["label"],
                    "split": "train" if k < n_train else "train_pool",
                    "train_subset": tag,
                    "source": "PlantVillage",
                    "source_path": it["path"],
                    "original_file": os.path.basename(it["path"]),
                    "phash": it["phash"],
                    "group_id": it["group_id"],
                    "orig_width": it["orig_width"],
                    "orig_height": it["orig_height"],
                    "orig_aspect_ratio": it["orig_aspect_ratio"],
                    "sha256_raw": it["sha256_raw"],
                }
            )
            frozen_hashes.append(it["H"])

        for k, it in enumerate(cls_pd):
            fn = f"{name}_plantdoc_{k:04d}.png"
            frozen_rows.append(
                {
                    "image_name": fn,
                    "classe": name,
                    "label": it["label"],
                    "split": "external",
                    "train_subset": "external",
                    "source": "PlantDoc",
                    "source_path": it["path"],
                    "original_file": os.path.basename(it["path"]),
                    "phash": it["phash"],
                    "group_id": it["group_id"],
                    "orig_width": it["orig_width"],
                    "orig_height": it["orig_height"],
                    "orig_aspect_ratio": it["orig_aspect_ratio"],
                    "sha256_raw": it["sha256_raw"],
                }
            )
            frozen_hashes.append(it["H"])

        c = per_class_counts[name]
        stats_rows.append(
            {
                "classe": name,
                "pv_brut": c["pv_brut"],
                "pv_corrompues": c["pv_corrompues"],
                "pv_apres_dedup": len(cls_pv),
                "train": n_train,
                "train_ext_300": min(n_train_ext, len(train_full_idxs)),
                "train_complet_admissible": len(train_full_idxs),
                "val": n_val,
                "test": n_test,
                "plantdoc_brut": c["plantdoc_brut"],
                "plantdoc_corrompues": c["plantdoc_corrompues"],
                "plantdoc_apres_dedup": len(cls_pd),
            }
        )

    full_df = pd.DataFrame(frozen_rows)
    H_frozen = np.stack(frozen_hashes)

    # Vérification anti-fuite sur l'ensemble COMPLET (y compris train_pool vs val/test et PV vs PD)
    isolation_report = verify_split_isolation(full_df, hashes_8orient=H_frozen, hash_thr=hash_thr)

    # Sous-ensemble actif (Train 150 + Val 75 + Test 75 + External)
    active_df = full_df[full_df["split"] != "train_pool"].copy().reset_index(drop=True)
    train_300_df = full_df[full_df["train_subset"].isin([f"train_{n_train}", f"train_{n_train_ext}_ext"])].copy()
    train_full_df = full_df[full_df["split"].isin(["train", "train_pool"])].copy()

    # 4. Export multi-résolution (128x128 et 256x256 depuis les sources brutes)
    multi_size = len(sizes) > 1
    size_outputs: Dict[str, str] = {}
    for size in sizes:
        target_out = (out_dir / f"{size}x{size}") if multi_size else out_dir
        target_out.mkdir(parents=True, exist_ok=True)
        size_outputs[str(size)] = str(target_out)

        for r in tqdm(active_df.itertuples(), total=len(active_df), desc=f"Export {size}x{size}"):
            sub_folder = "external_plantdoc" if r.split == "external" else r.split
            dst_dir = target_out / sub_folder / r.classe
            dst_dir.mkdir(parents=True, exist_ok=True)
            save_resized(r.source_path, str(dst_dir / r.image_name), size=size)

        cols_public = [c for c in active_df.columns if c != "source_path"]
        active_public = active_df[cols_public].copy()
        active_public.to_csv(target_out / "metadata.csv", index=False)
        export_split_manifests(active_public, str(target_out))
        export_split_manifests(active_public, str(target_out / "metadata"))

        # Export des manifestes figés d'extension (300/classe et Train complet admissible)
        train_300_df[cols_public].to_csv(target_out / "metadata" / "train_300.csv", index=False)
        train_full_df[cols_public].to_csv(target_out / "metadata" / "train_full.csv", index=False)

        tr = active_public[active_public["split"] == "train"]
        with open(target_out / "train" / "dataset.json", "w", encoding="utf-8") as f:
            json.dump({"labels": [[f"{r.classe}/{r.image_name}", int(r.label)] for r in tr.itertuples()]}, f)
        with open(target_out / "class_names.json", "w", encoding="utf-8") as f:
            json.dump(CLASS_TO_IDX, f, indent=2)

        verify_label_consistency(
            active_public,
            class_to_idx=CLASS_TO_IDX,
            class_names_path=str(target_out / "class_names.json"),
            dataset_json_path=str(target_out / "train" / "dataset.json"),
        )

        if make_zips:
            shutil.make_archive(str(out_dir.parent / f"train_for_hajar_{size}"), "zip", str(target_out / "train"))
            shutil.make_archive(str(out_dir.parent / f"data_all_{size}"), "zip", str(target_out))

    # 5. Rapports, statistiques et contrôles
    st = pd.DataFrame(stats_rows)
    st.to_csv(reports_dir / "stats_par_classe.csv", index=False)
    res_summary = write_resolution_report(res_rows, reports_dir)
    generate_plots(st, reports_dir)

    cross_report = {
        "seed": seed,
        "hash_threshold": hash_thr,
        "sizes": list(sizes),
        "pv_cross_class_removed": pv_cross_class_removed,
        "pv_vs_pd_excluded_count": len(pd_excluded_cross),
        "pv_vs_pd_excluded_examples": pd_excluded_cross[:20],
        "isolation_verification": isolation_report,
        "outputs": size_outputs,
    }
    with open(reports_dir / "independance_test_externe.json", "w", encoding="utf-8") as f:
        json.dump(cross_report, f, indent=2, ensure_ascii=False)

    print("\nTerminé.\n", st.to_string(index=False))
    print("\nRésolutions d'origine :\n", res_summary.to_string(index=False))
    return cross_report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prépare les données PlantVillage et PlantDoc pour AgroSynth Gen.")
    parser.add_argument("--config", type=Path, default=None, help="Fichier YAML optionnel (ex: configs/base.yaml)")
    parser.add_argument("--pv-root", type=Path, default=Path(DEFAULT_PV_ROOT))
    parser.add_argument("--pd-root", type=Path, default=Path(DEFAULT_PD_ROOT))
    parser.add_argument("--out-dir", type=Path, default=Path("/kaggle/working/data"))
    parser.add_argument("--reports-dir", type=Path, default=Path("/kaggle/working/reports"))
    parser.add_argument("--sizes", type=int, nargs="+", default=list(DEFAULT_SIZES))
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--n-train", type=int, default=DEFAULT_N_TRAIN)
    parser.add_argument("--n-train-ext", type=int, default=DEFAULT_N_TRAIN_EXT)
    parser.add_argument("--n-val", type=int, default=DEFAULT_N_VAL)
    parser.add_argument("--n-test", type=int, default=DEFAULT_N_TEST)
    parser.add_argument("--hash-thr", type=int, default=DEFAULT_HASH_THR)
    parser.add_argument("--make-zips", action="store_true")
    args = parser.parse_args()

    if args.config and args.config.is_file():
        with open(args.config, encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        data_cfg = cfg.get("data", {})
        if "--seed" not in sys.argv:
            args.seed = int(cfg.get("seed", args.seed))
        if "--sizes" not in sys.argv and "image_sizes" in cfg:
            args.sizes = [int(s) for s in cfg["image_sizes"]]
        if "--n-train" not in sys.argv and "n_train" in data_cfg:
            args.n_train = int(data_cfg["n_train"])
        if "--n-train-ext" not in sys.argv and "n_train_extension" in data_cfg:
            args.n_train_ext = int(data_cfg["n_train_extension"])
        if "--n-val" not in sys.argv and "n_val" in data_cfg:
            args.n_val = int(data_cfg["n_val"])
        if "--n-test" not in sys.argv and "n_test" in data_cfg:
            args.n_test = int(data_cfg["n_test"])
        if "--hash-thr" not in sys.argv and "hash_threshold" in data_cfg:
            args.hash_thr = int(data_cfg["hash_threshold"])
    return args


def main() -> None:
    args = parse_args()
    prepare_pipeline(
        pv_root=args.pv_root,
        pd_root=args.pd_root,
        out_dir=args.out_dir,
        reports_dir=args.reports_dir,
        sizes=args.sizes,
        seed=args.seed,
        n_train=args.n_train,
        n_train_ext=args.n_train_ext,
        n_val=args.n_val,
        n_test=args.n_test,
        hash_thr=args.hash_thr,
        make_zips=args.make_zips,
    )


if __name__ == "__main__":
    main()
