"""Vérification des partitions, correspondance des labels et export des manifestes CSV."""

import json
import os
from typing import Dict, Optional

import numpy as np
import pandas as pd

from .constants import CLASS_TO_IDX
from .hashing import min_hamming_matrix


def split_folder_name(split: str) -> str:
    """Retourne le nom du sous-dossier associé à une partition."""
    return "external_plantdoc" if split == "external" else split


def add_relative_paths(df: pd.DataFrame) -> pd.DataFrame:
    """Ajoute une colonne relative_path (split_folder/classe/image_name) si absente."""
    out = df.copy()
    if "relative_path" not in out.columns:
        out["relative_path"] = [
            f"{split_folder_name(r.split)}/{r.classe}/{r.image_name}"
            for r in out.itertuples()
        ]
    return out


def verify_label_consistency(
    df: pd.DataFrame,
    class_to_idx: Dict[str, int] = CLASS_TO_IDX,
    class_names_path: Optional[str] = None,
    dataset_json_path: Optional[str] = None,
) -> Dict[str, object]:
    """Vérifie la correspondance exacte des 6 classes et labels 0..5."""
    unknown_classes = set(df["classe"].unique()) - set(class_to_idx.keys())
    if unknown_classes:
        raise ValueError(f"Classes inconnues détectées : {sorted(unknown_classes)}")

    expected_labels = df["classe"].map(class_to_idx)
    mismatches = int((df["label"] != expected_labels).sum())
    if mismatches > 0:
        raise ValueError(f"{mismatches} incohérences entre 'classe' et 'label'.")

    if class_names_path and os.path.isfile(class_names_path):
        with open(class_names_path, encoding="utf-8") as f:
            loaded = json.load(f)
        if loaded != class_to_idx:
            raise ValueError(f"class_names.json ({loaded}) diffère du mapping canonique ({class_to_idx}).")

    dataset_json_count = None
    if dataset_json_path and os.path.isfile(dataset_json_path):
        with open(dataset_json_path, encoding="utf-8") as f:
            dj = json.load(f)
        labels_list = dj.get("labels", [])
        dataset_json_count = len(labels_list)
        tr = df[df["split"] == "train"]
        expected_pairs = sorted((f"{r.classe}/{r.image_name}", int(r.label)) for r in tr.itertuples())
        actual_pairs = sorted((item[0], int(item[1])) for item in labels_list)
        if expected_pairs != actual_pairs:
            raise ValueError("dataset.json ne correspond pas exactement aux lignes 'train' du manifeste.")

    return {
        "num_classes": len(class_to_idx),
        "class_to_idx": dict(class_to_idx),
        "label_mismatches": mismatches,
        "dataset_json_entries": dataset_json_count,
    }


def verify_split_isolation(
    df: pd.DataFrame,
    hashes_8orient: Optional[np.ndarray] = None,
    hash_thr: int = 4,
) -> Dict[str, object]:
    """Vérifie l'absence de fuite entre Train/Val/Test et l'indépendance de PlantDoc."""
    pv = df[df["source"] == "PlantVillage"]
    pd_df = df[df["source"] == "PlantDoc"]

    exact_phash_pv_cross_split = int((pv.groupby("phash")["split"].nunique() > 1).sum())
    exact_phash_pv_vs_pd = len(set(pv["phash"]) & set(pd_df["phash"]))
    group_pv_cross_split = int((pv.groupby("group_id")["split"].nunique() > 1).sum())

    sha_overlap_pv_splits = 0
    sha_overlap_pv_pd = 0
    if "sha256" in df.columns:
        sha_overlap_pv_splits = int((pv.groupby("sha256")["split"].nunique() > 1).sum())
        sha_overlap_pv_pd = len(set(pv["sha256"]) & set(pd_df["sha256"]))

    if exact_phash_pv_cross_split > 0 or group_pv_cross_split > 0 or sha_overlap_pv_splits > 0:
        raise AssertionError("Fuite détectée entre partitions PlantVillage !")
    if exact_phash_pv_vs_pd > 0 or sha_overlap_pv_pd > 0:
        raise AssertionError("Doublon exact détecté entre PlantVillage et PlantDoc !")

    report: Dict[str, object] = {
        "exact_phash_pv_cross_split": exact_phash_pv_cross_split,
        "group_pv_cross_split": group_pv_cross_split,
        "exact_phash_pv_vs_pd": exact_phash_pv_vs_pd,
        "sha256_pv_cross_split": sha_overlap_pv_splits,
        "sha256_pv_vs_pd": sha_overlap_pv_pd,
    }

    if hashes_8orient is not None:
        idx_pv = pv.index.to_numpy()
        idx_pd = pd_df.index.to_numpy()
        if len(idx_pv) > 0 and len(idx_pd) > 0:
            dist_pv_pd = min_hamming_matrix(hashes_8orient[idx_pv], hashes_8orient[idx_pd])
            min_pv_pd = int(dist_pv_pd.min())
            near_pv_pd = int((dist_pv_pd <= hash_thr).sum())
            report["min_hamming_8orient_pv_vs_pd"] = min_pv_pd
            report["near_dups_pv_vs_pd_le_thr"] = near_pv_pd
            if near_pv_pd > 0:
                raise AssertionError(
                    f"{near_pv_pd} quasi-doublons (Hamming <= {hash_thr}) entre PlantVillage et PlantDoc !"
                )

        pair_stats = {}
        for s1, s2 in [("train", "val"), ("train", "test"), ("val", "test")]:
            i1 = pv[pv["split"] == s1].index.to_numpy()
            i2 = pv[pv["split"] == s2].index.to_numpy()
            if len(i1) > 0 and len(i2) > 0:
                d = min_hamming_matrix(hashes_8orient[i1], hashes_8orient[i2])
                pair_stats[f"{s1}_vs_{s2}"] = {
                    "min_hamming_8orient": int(d.min()),
                    "near_dups_le_thr": int((d <= hash_thr).sum()),
                }
                if (d <= hash_thr).sum() > 0:
                    raise AssertionError(
                        f"Quasi-doublons (Hamming <= {hash_thr}) détectés entre {s1} et {s2} !"
                    )
        report["pv_split_pairs"] = pair_stats

    return report


def export_split_manifests(df: pd.DataFrame, out_dir: str) -> Dict[str, str]:
    """Exporte train.csv, val.csv, test.csv et external_plantdoc.csv dans out_dir."""
    os.makedirs(out_dir, exist_ok=True)
    df_out = add_relative_paths(df)

    mapping = {
        "train": "train.csv",
        "val": "val.csv",
        "test": "test.csv",
        "external": "external_plantdoc.csv",
    }
    written: Dict[str, str] = {}
    for split_name, filename in mapping.items():
        sub = df_out[df_out["split"] == split_name].copy()
        if len(sub) > 0:
            path = os.path.join(out_dir, filename)
            sub.to_csv(path, index=False)
            written[split_name] = path
    return written
