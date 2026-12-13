"""Full data provenance manifest, duplicate/pHash (1 & 8 orientations) audit,
6-label table verification, and full admissible PlantVillage Train listing."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import unquote
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageOps
from scipy.fft import dct

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.gan.baseline import file_hash, load_config, project_path, read_classes  # noqa: E402

PV_FOLDER_BY_CLASS = {
    "Tomato_Bacterial_Spot": "PlantVillage/Tomato_Bacterial_spot",
    "Tomato_Early_Blight": "PlantVillage/Tomato_Early_blight",
    "Tomato_Healthy": "PlantVillage/Tomato_healthy",
    "Tomato_Late_Blight": "PlantVillage/Tomato_Late_blight",
    "Tomato_Leaf_Mold": "PlantVillage/Tomato_Leaf_Mold",
    "Tomato_Septoria_Leaf_Spot": "PlantVillage/Tomato_Septoria_leaf_spot",
}
PV_CLASS_BY_FOLDER = {v: k for k, v in PV_FOLDER_BY_CLASS.items()}

PD_FOLDER_BY_CLASS = {
    "Tomato_Bacterial_Spot": "Tomato leaf bacterial spot",
    "Tomato_Early_Blight": "Tomato Early blight leaf",
    "Tomato_Healthy": "Tomato leaf",
    "Tomato_Late_Blight": "Tomato leaf late blight",
    "Tomato_Leaf_Mold": "Tomato mold leaf",
    "Tomato_Septoria_Leaf_Spot": "Tomato Septoria leaf spot",
}

POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def pixel_sha256(image: Image.Image) -> str:
    rgb = image.convert("RGB")
    return hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()


def phash_64_single(image: Image.Image) -> int:
    """Exact imagehash.phash (8x8 low-freq unnormalized DCT-II on 32x32 LANCZOS grayscale)."""
    gray = image.convert("L").resize((32, 32), Image.Resampling.LANCZOS)
    pixels = np.asarray(gray, dtype=np.float64)
    low = dct(dct(pixels, axis=0), axis=1)[:8, :8]
    med = np.median(low)
    bits = np.packbits((low > med).ravel())
    return int.from_bytes(bits.tobytes(), "big")


def phash_64_8orient(image: Image.Image) -> np.ndarray:
    """Return uint64 array of 8 dihedral (D4) orientations of imagehash.phash."""
    rgb = image.convert("RGB")
    hashes = np.empty(8, dtype=np.uint64)
    idx = 0
    for k in range(4):
        rot = rgb if k == 0 else rgb.rotate(90 * k, expand=True)
        hashes[idx] = phash_64_single(rot)
        idx += 1
        hashes[idx] = phash_64_single(rot.transpose(Image.Transpose.FLIP_LEFT_RIGHT))
        idx += 1
    return hashes


def hamming_matrix_min8(h0: np.ndarray, h8: np.ndarray, threshold: int) -> list[tuple[int, int, int]]:
    """Find all pairs (i < j) with min_{o in 0..7} hamming(h0[i], h8[j, o]) <= threshold
    OR min_{o in 0..7} hamming(h8[i, o], h0[j]) <= threshold."""
    n = len(h0)
    pairs: dict[tuple[int, int], int] = {}
    chunk = 128
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        # Compare h0[start:end] against h8[:, :]
        xor1 = h0[start:end, None, None] ^ h8[None, :, :]  # (B, N, 8) uint64
        b1 = xor1.view(np.uint8).reshape(end - start, n, 8, 8)
        d1 = POPCOUNT_LUT[b1].sum(axis=-1).min(axis=-1)  # (B, N)
        # Also symmetric check h8[start:end] against h0[:]
        xor2 = h8[start:end, None, :] ^ h0[None, :, None]  # (B, N, 8) uint64
        b2 = xor2.view(np.uint8).reshape(end - start, n, 8, 8)
        d2 = POPCOUNT_LUT[b2].sum(axis=-1).min(axis=-1)  # (B, N)
        d = np.minimum(d1, d2)
        rows_idx, cols_idx = np.where(d <= threshold)
        for ri, ci in zip(rows_idx.tolist(), cols_idx.tolist()):
            i = start + ri
            j = ci
            if i < j:
                dist = int(d[ri, ci])
                prev = pairs.get((i, j))
                if prev is None or dist < prev:
                    pairs[(i, j)] = dist
    return [(i, j, dist) for (i, j), dist in sorted(pairs.items())]


def hamming_pairs_1orient(h0: np.ndarray, threshold: int) -> list[tuple[int, int, int]]:
    """Find all pairs (i < j) with hamming(h0[i], h0[j]) <= threshold."""
    n = len(h0)
    out = []
    chunk = 256
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        xor = h0[start:end, None] ^ h0[None, :]  # (B, N) uint64
        b = xor.view(np.uint8).reshape(end - start, n, 8)
        d = POPCOUNT_LUT[b].sum(axis=-1)
        rows_idx, cols_idx = np.where(d <= threshold)
        for ri, ci in zip(rows_idx.tolist(), cols_idx.tolist()):
            i = start + ri
            j = ci
            if i < j:
                out.append((i, j, int(d[ri, ci])))
    return out


def hamming_cross_min8(
    h0_a: np.ndarray, h8_a: np.ndarray, h0_b: np.ndarray, h8_b: np.ndarray, threshold: int
) -> list[tuple[int, int, int]]:
    """Find all pairs (i in A, j in B) with min 8-orientation Hamming <= threshold."""
    na, nb = len(h0_a), len(h0_b)
    out = []
    chunk = 128
    for start in range(0, na, chunk):
        end = min(start + chunk, na)
        xor1 = h0_a[start:end, None, None] ^ h8_b[None, :, :]
        d1 = POPCOUNT_LUT[xor1.view(np.uint8).reshape(end - start, nb, 8, 8)].sum(axis=-1).min(axis=-1)
        xor2 = h8_a[start:end, None, :] ^ h0_b[None, :, None]
        d2 = POPCOUNT_LUT[xor2.view(np.uint8).reshape(end - start, nb, 8, 8)].sum(axis=-1).min(axis=-1)
        d = np.minimum(d1, d2)
        rows_idx, cols_idx = np.where(d <= threshold)
        for ri, ci in zip(rows_idx.tolist(), cols_idx.tolist()):
            out.append((start + ri, ci, int(d[ri, ci])))
    return out


class UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def classify_pair(split_a: str, split_b: str) -> str:
    pair = tuple(sorted((split_a, split_b)))
    if pair[0] == pair[1]:
        return f"intra_{pair[0]}"
    if "external" in pair:
        return "pv_vs_plantdoc"
    return f"{pair[0]}_vs_{pair[1]}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/classification.yaml"))
    parser.add_argument(
        "--plantvillage-zip",
        type=Path,
        default=Path("outputs/autonomous_completion/raw_candidate_PlantVillage.zip"),
    )
    parser.add_argument(
        "--plantdoc-zip",
        type=Path,
        default=Path("outputs/autonomous_completion/raw_candidate_PlantDoc.zip"),
    )
    parser.add_argument("--processed-256", type=Path, default=Path("data/processed_256"))
    parser.add_argument("--train-256-zip", type=Path, default=Path("data/train_256.zip"))
    parser.add_argument("--manifest-out", type=Path, default=Path("reports/dataset_manifest.csv"))
    parser.add_argument("--full-train-out", type=Path, default=Path("reports/train_full_admissible.csv"))
    parser.add_argument("--json-out", type=Path, default=Path("outputs/data_checks_summary.json"))
    args = parser.parse_args()

    config = load_config(project_path(str(args.config)))
    classes = read_classes(project_path(config["classes"]))
    class_to_id = {c: i for i, c in enumerate(classes)}
    metadata_path = project_path(config["metadata"])
    data_root = project_path(config["data_root"])
    pv_zip_path = project_path(str(args.plantvillage_zip))
    pd_zip_path = project_path(str(args.plantdoc_zip))
    processed_256 = project_path(str(args.processed_256))
    train_256_zip = project_path(str(args.train_256_zip))

    # --- 1. Load metadata.csv and all 2,397 delivered 128x128 PNGs ---
    delivered_rows = []
    with metadata_path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            split = row["split"]
            cls = row["classe"]
            folder = "external_plantdoc" if split == "external" else split
            rel_path = f"data/{folder}/{cls}/{row['image_name']}"
            abs_path = ROOT / rel_path
            delivered_rows.append({**row, "rel_path": rel_path, "abs_path": abs_path})

    print(f"Loaded {len(delivered_rows)} delivered rows from metadata.csv")

    # Pre-load PlantVillage and PlantDoc native member indexes
    pv_zf = ZipFile(pv_zip_path, "r")
    pd_zf = ZipFile(pd_zip_path, "r")

    pv_members_by_path = {
        m.filename: m
        for m in pv_zf.infolist()
        if not m.is_dir() and m.filename.startswith("PlantVillage/")
    }
    pd_members_by_name = defaultdict(list)
    for m in pd_zf.infolist():
        if not m.is_dir():
            pd_members_by_name[unquote(Path(m.filename).name)].append(m)

    # Compute hashes for all 2,397 delivered 128px images AND match native source
    n_del = len(delivered_rows)
    del_h0_128 = np.empty(n_del, dtype=np.uint64)
    del_h8_128 = np.empty((n_del, 8), dtype=np.uint64)
    del_h0_native = np.empty(n_del, dtype=np.uint64)
    del_h8_native = np.empty((n_del, 8), dtype=np.uint64)
    del_rec_phash = np.empty(n_del, dtype=np.uint64)

    native_phash_exact_matches = Counter()
    manifest_records = []
    native_member_to_delivered = defaultdict(list)
    native_pixel_hashes_delivered = []

    for idx, row in enumerate(delivered_rows):
        abs_path = row["abs_path"]
        f_sha = file_hash(abs_path)
        with Image.open(abs_path) as im128:
            im128.load()
            assert (im128.format, im128.mode, im128.size) == ("PNG", "RGB", (128, 128))
            p_sha_128 = pixel_sha256(im128)
            del_bytes_128 = im128.tobytes()
            h8_128 = phash_64_8orient(im128)
            del_h0_128[idx] = h8_128[0]
            del_h8_128[idx] = h8_128

        rec_ph = int(row["phash"], 16)
        del_rec_phash[idx] = rec_ph

        # Match native source
        matched_member = None
        native_pix_sha = ""
        if row["source"] == "PlantVillage":
            cand_path = f"{PV_FOLDER_BY_CLASS[row['classe']]}/{row['original_file']}"
            m = pv_members_by_path[cand_path]
            with pv_zf.open(m) as s, Image.open(s) as raw_im:
                raw_im.load()
                rgb_nat = raw_im.convert("RGB")
                repro = ImageOps.fit(rgb_nat, (128, 128), Image.Resampling.LANCZOS)
                assert repro.tobytes() == del_bytes_128, f"PV pixel mismatch {row['image_name']}"
                matched_member = m.filename
                native_pix_sha = pixel_sha256(rgb_nat)
                h8_nat = phash_64_8orient(rgb_nat)
                del_h0_native[idx] = h8_nat[0]
                del_h8_native[idx] = h8_nat
                if int(h8_nat[0]) == rec_ph:
                    native_phash_exact_matches["PlantVillage"] += 1
        else:
            expected_pd_folder = PD_FOLDER_BY_CLASS[row["classe"]]
            cands = sorted(
                pd_members_by_name[unquote(Path(row["original_file"]).name)],
                key=lambda m: (Path(m.filename).parent.name != expected_pd_folder, m.filename),
            )
            for m in cands:
                with pd_zf.open(m) as s, Image.open(s) as raw_im:
                    raw_im.load()
                    rgb_nat = raw_im.convert("RGB")
                    repro = ImageOps.fit(rgb_nat, (128, 128), Image.Resampling.LANCZOS)
                    if repro.tobytes() == del_bytes_128:
                        matched_member = m.filename
                        native_pix_sha = pixel_sha256(rgb_nat)
                        h8_nat = phash_64_8orient(rgb_nat)
                        del_h0_native[idx] = h8_nat[0]
                        del_h8_native[idx] = h8_nat
                        if int(h8_nat[0]) == rec_ph:
                            native_phash_exact_matches["PlantDoc"] += 1
                        break
            assert matched_member is not None, f"PD source not matched for {row['image_name']}"

        native_pixel_hashes_delivered.append(native_pix_sha)
        native_member_to_delivered[matched_member].append(row)

        img_256_rel = ""
        sha_256_file = ""
        if row["split"] == "train":
            p256 = processed_256 / row["classe"] / row["image_name"]
            if p256.is_file():
                img_256_rel = p256.relative_to(ROOT).as_posix()
                sha_256_file = file_hash(p256)

        row["file_sha256"] = f_sha
        row["pixel_sha256_128"] = p_sha_128
        row["pixel_sha256_native"] = native_pix_sha
        row["phash_128_hex"] = f"{int(del_h0_128[idx]):016x}"
        row["phash_native_hex"] = f"{int(del_h0_native[idx]):016x}"
        row["native_source_path"] = matched_member

        manifest_records.append(
            {
                "image": row["rel_path"],
                "source": row["source"],
                "classe": row["classe"],
                "split": row["split"],
                "group_id": row["group_id"],
                "sha256": f_sha,
                "pixel_sha256": p_sha_128,
                "phash_recorded": row["phash"],
                "phash_native": row["phash_native_hex"],
                "image_256": img_256_rel,
                "sha256_256": sha_256_file,
                "native_source_path": matched_member,
            }
        )

    # Sort manifest deterministically by split, class, image
    split_order = {"train": 0, "val": 1, "test": 2, "external": 3}
    manifest_records.sort(key=lambda r: (split_order[r["split"]], class_to_id[r["classe"]], r["image"]))

    manifest_out = project_path(str(args.manifest_out))
    manifest_out.parent.mkdir(parents=True, exist_ok=True)
    with manifest_out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(manifest_records[0].keys()))
        writer.writeheader()
        writer.writerows(manifest_records)
    print(f"Wrote manifest ({len(manifest_records)} rows) to {manifest_out}")

    # --- 2. Point 3: Duplicate & pHash checks across all 2,397 delivered images ---
    def summarize_pairs(pair_list, rows_ref):
        by_cat = defaultdict(list)
        for item in pair_list:
            i, j = item[0], item[1]
            extra = item[2] if len(item) > 2 else None
            a, b = rows_ref[i], rows_ref[j]
            cat = classify_pair(a["split"], b["split"])
            entry = {
                "left": a["rel_path"],
                "left_split": a["split"],
                "left_class": a["classe"],
                "right": b["rel_path"],
                "right_split": b["split"],
                "right_class": b["classe"],
            }
            if extra is not None:
                entry["distance"] = extra
            by_cat[cat].append(entry)
        return {k: v for k, v in sorted(by_cat.items())}

    # Exact pixel hash on delivered 128px
    exact_128_pairs = []
    by_pix128 = defaultdict(list)
    for idx, row in enumerate(delivered_rows):
        by_pix128[row["pixel_sha256_128"]].append(idx)
    for idxs in by_pix128.values():
        if len(idxs) > 1:
            for a_i in range(len(idxs)):
                for b_i in range(a_i + 1, len(idxs)):
                    exact_128_pairs.append((idxs[a_i], idxs[b_i]))

    # Exact pixel hash on native images
    exact_nat_pairs = []
    by_pixnat = defaultdict(list)
    for idx, h in enumerate(native_pixel_hashes_delivered):
        by_pixnat[h].append(idx)
    for idxs in by_pixnat.values():
        if len(idxs) > 1:
            for a_i in range(len(idxs)):
                for b_i in range(a_i + 1, len(idxs)):
                    exact_nat_pairs.append((idxs[a_i], idxs[b_i]))

    # group_id overlaps
    group_pairs = []
    by_gid = defaultdict(list)
    for idx, row in enumerate(delivered_rows):
        by_gid[row["group_id"]].append(idx)
    for idxs in by_gid.values():
        if len(idxs) > 1:
            for a_i in range(len(idxs)):
                for b_i in range(a_i + 1, len(idxs)):
                    group_pairs.append((idxs[a_i], idxs[b_i]))

    # pHash <= 4: recorded, 128px 1-orient, 128px 8-orient, native 1-orient, native 8-orient
    ph_rec_pairs = hamming_pairs_1orient(del_rec_phash, 4)
    ph_128_1o_pairs = hamming_pairs_1orient(del_h0_128, 4)
    ph_128_8o_pairs = hamming_matrix_min8(del_h0_128, del_h8_128, 4)
    ph_nat_1o_pairs = hamming_pairs_1orient(del_h0_native, 4)
    ph_nat_8o_pairs = hamming_matrix_min8(del_h0_native, del_h8_native, 4)

    duplicate_checks = {
        "exact_pixel_128": summarize_pairs(exact_128_pairs, delivered_rows),
        "exact_pixel_native": summarize_pairs(exact_nat_pairs, delivered_rows),
        "group_id_overlap": summarize_pairs(group_pairs, delivered_rows),
        "phash_recorded_le4": summarize_pairs(ph_rec_pairs, delivered_rows),
        "phash_128_1orient_le4": summarize_pairs(ph_128_1o_pairs, delivered_rows),
        "phash_128_8orient_le4": summarize_pairs(ph_128_8o_pairs, delivered_rows),
        "phash_native_1orient_le4": summarize_pairs(ph_nat_1o_pairs, delivered_rows),
        "phash_native_8orient_le4": summarize_pairs(ph_nat_8o_pairs, delivered_rows),
    }

    # --- 3. Point 3: Verify 6-label table across ALL project artifacts ---
    class_names_json = json.loads((data_root / "class_names.json").read_text(encoding="utf-8-sig"))
    meta_label_map = {}
    meta_label_mismatches = 0
    for row in delivered_rows:
        c, lid = row["classe"], int(row["label"])
        meta_label_map[c] = lid
        if class_to_id.get(c) != lid:
            meta_label_mismatches += 1

    split_csv_checks = {}
    for sp in ("train", "val", "test"):
        sp_path = data_root / "splits" / f"{sp}.csv"
        cnt = Counter()
        bad_lbl = 0
        with sp_path.open(encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                cnt[r["label"]] += 1
                if r["label"] not in class_to_id:
                    bad_lbl += 1
        split_csv_checks[sp] = {"total": sum(cnt.values()), "counts": dict(cnt), "invalid_labels": bad_lbl}

    train128_dj = json.loads((data_root / "train" / "dataset.json").read_text(encoding="utf-8"))["labels"]
    train128_dj_mismatches = sum(
        1 for rel, lid in train128_dj if class_to_id[rel.split("/")[0]] != lid
    )

    train256_dj_check = None
    if (processed_256 / "dataset.json").is_file():
        t256_dj = json.loads((processed_256 / "dataset.json").read_text(encoding="utf-8"))["labels"]
        train256_dj_check = {
            "count": len(t256_dj),
            "mismatches": sum(1 for rel, lid in t256_dj if class_to_id[rel.split("/")[0]] != lid),
        }

    train256_zip_check = None
    if train_256_zip.is_file():
        with ZipFile(train_256_zip, "r") as z256:
            z_lbls = json.loads(z256.read("dataset.json"))["labels"]
            train256_zip_check = {
                "count": len(z_lbls),
                "counts_by_id": dict(sorted(Counter(l for _, l in z_lbls).items())),
            }

    # Verify PlantDoc native folder mapping for all 597 delivered PlantDoc rows
    pd_folder_mapping_counts = Counter()
    for row in delivered_rows:
        if row["source"] == "PlantDoc":
            parent_folder = Path(row["native_source_path"]).parent.name
            pd_folder_mapping_counts[(row["classe"], parent_folder)] += 1

    label_table_checks = {
        "configs_classes_yaml": class_to_id,
        "data_class_names_json": class_names_json,
        "yaml_equals_class_names_json": class_to_id == class_names_json,
        "metadata_label_map": meta_label_map,
        "metadata_label_mismatches": meta_label_mismatches,
        "split_csvs": split_csv_checks,
        "train_128_dataset_json": {"count": len(train128_dj), "mismatches": train128_dj_mismatches},
        "processed_256_dataset_json": train256_dj_check,
        "train_256_zip_dataset_json": train256_zip_check,
        "plantvillage_folder_mapping": PV_FOLDER_BY_CLASS,
        "plantdoc_folder_mapping_observed": {
            f"{cls} <- {fld}": cnt for (cls, fld), cnt in sorted(pd_folder_mapping_counts.items())
        },
    }

    # --- 4. Point 4: Full 9,350 PlantVillage audit, 8-orient pHash <= 4 clustering,
    #        and full admissible Train list excluding Val & Test groups ---
    print("Scanning all 9,350 native PlantVillage tomato images...")
    pv_all = []
    for m in sorted(pv_members_by_path.values(), key=lambda x: x.filename):
        folder = "/".join(m.filename.split("/")[:-1])
        if folder not in PV_CLASS_BY_FOLDER:
            continue
        cls = PV_CLASS_BY_FOLDER[folder]
        with pv_zf.open(m) as s, Image.open(s) as im:
            im.load()
            assert im.size == (256, 256) and im.mode == "RGB"
            p_sha = pixel_sha256(im)
            h8 = phash_64_8orient(im)
        delivered_hits = native_member_to_delivered.get(m.filename, [])
        del_split = delivered_hits[0]["split"] if delivered_hits else ""
        del_img = delivered_hits[0]["rel_path"] if delivered_hits else ""
        del_gid = delivered_hits[0]["group_id"] if delivered_hits else ""
        pv_all.append(
            {
                "native_path": m.filename,
                "classe": cls,
                "label": class_to_id[cls],
                "pixel_sha256": p_sha,
                "phash_hex": f"{int(h8[0]):016x}",
                "h0": int(h8[0]),
                "h8": h8,
                "delivered_split": del_split,
                "delivered_image": del_img,
                "delivered_group_id": del_gid,
            }
        )

    n_pv = len(pv_all)
    print(f"Scanned {n_pv} native PlantVillage images.")
    pv_h0 = np.array([r["h0"] for r in pv_all], dtype=np.uint64)
    pv_h8 = np.stack([r["h8"] for r in pv_all], axis=0)

    # First: per-class deduplication (exact pixel + 8-orient pHash <= 4) to compare with Data Card's 9,316!
    per_class_dedup_counts = {}
    per_class_exact_dups = {}
    per_class_phash_pairs = {}
    for cls in classes:
        cls_indices = [i for i, r in enumerate(pv_all) if r["classe"] == cls]
        uf_c = UnionFind(len(cls_indices))
        # exact pixel
        by_pix = defaultdict(list)
        for local_i, glob_i in enumerate(cls_indices):
            by_pix[pv_all[glob_i]["pixel_sha256"]].append(local_i)
        ex_c = 0
        for grp in by_pix.values():
            if len(grp) > 1:
                ex_c += len(grp) - 1
                for k in grp[1:]:
                    uf_c.union(grp[0], k)
        # 8-orient pHash <= 4
        c_h0 = pv_h0[cls_indices]
        c_h8 = pv_h8[cls_indices]
        pairs_c = hamming_matrix_min8(c_h0, c_h8, 4)
        for a, b, _ in pairs_c:
            uf_c.union(a, b)
        roots = {uf_c.find(i) for i in range(len(cls_indices))}
        per_class_dedup_counts[cls] = len(roots)
        per_class_exact_dups[cls] = ex_c
        per_class_phash_pairs[cls] = len(pairs_c)

    print("Per-class 8-orient pHash<=4 deduplicated counts:", per_class_dedup_counts, "Total:", sum(per_class_dedup_counts.values()))

    # Second: GLOBAL clustering across all 9,350 PV images (exact pixel + 8-orient pHash <= 4)
    # so even cross-class near-duplicates are placed in the SAME group!
    uf_global = UnionFind(n_pv)
    by_pix_global = defaultdict(list)
    for i, r in enumerate(pv_all):
        by_pix_global[r["pixel_sha256"]].append(i)
    global_exact_pairs = 0
    for grp in by_pix_global.values():
        if len(grp) > 1:
            for k in grp[1:]:
                uf_global.union(grp[0], k)
                global_exact_pairs += 1

    global_phash_pairs = hamming_matrix_min8(pv_h0, pv_h8, 4)
    cross_class_pv_pairs = []
    for i, j, dist in global_phash_pairs:
        uf_global.union(i, j)
        if pv_all[i]["classe"] != pv_all[j]["classe"]:
            cross_class_pv_pairs.append(
                {
                    "left": pv_all[i]["native_path"],
                    "left_class": pv_all[i]["classe"],
                    "right": pv_all[j]["native_path"],
                    "right_class": pv_all[j]["classe"],
                    "distance": dist,
                }
            )

    clusters = defaultdict(list)
    for i in range(n_pv):
        clusters[uf_global.find(i)].append(i)

    # Also check ALL 9,350 PV native images against ALL 597 PlantDoc native images (8-orient pHash <= 4 & exact pixel)
    pd_indices = [i for i, r in enumerate(delivered_rows) if r["source"] == "PlantDoc"]
    pd_h0_nat = del_h0_native[pd_indices]
    pd_h8_nat = del_h8_native[pd_indices]
    pd_pix_set = {delivered_rows[i]["pixel_sha256_native"] for i in pd_indices}
    pv9350_vs_pd_exact = [r["native_path"] for r in pv_all if r["pixel_sha256"] in pd_pix_set]
    pv9350_vs_pd_phash_raw = hamming_cross_min8(pv_h0, pv_h8, pd_h0_nat, pd_h8_nat, 4)
    pv9350_vs_pd_phash = [
        {
            "pv_native": pv_all[pi]["native_path"],
            "pv_class": pv_all[pi]["classe"],
            "pd_image": delivered_rows[pd_indices[pdi]]["rel_path"],
            "pd_class": delivered_rows[pd_indices[pdi]]["classe"],
            "distance": dist,
        }
        for pi, pdi, dist in pv9350_vs_pd_phash_raw
    ]
    pv_matched_pd_roots = {uf_global.find(pi) for pi, _, _ in pv9350_vs_pd_phash_raw}

    # Classify each global cluster as Val, Test, Val+Test, Train+Val/Test (leakage!), PlantDoc-linked, or Admissible Train
    val_roots = set()
    test_roots = set()
    train_roots = set()
    for root_id, members in clusters.items():
        sp_set = {pv_all[i]["delivered_split"] for i in members if pv_all[i]["delivered_split"]}
        if "val" in sp_set:
            val_roots.add(root_id)
        if "test" in sp_set:
            test_roots.add(root_id)
        if "train" in sp_set:
            train_roots.add(root_id)

    excluded_roots = val_roots | test_roots | pv_matched_pd_roots
    train_val_test_overlap_roots = train_roots & (val_roots | test_roots)
    val_test_overlap_roots = val_roots & test_roots

    # Build full admissible Train list: 1 canonical representative per admissible cluster!
    # Priority: existing Train image first (if present), else first deterministic native_path.
    admissible_rows = []
    admissible_total_raw_images = 0
    excluded_total_raw_images = 0
    admissible_by_class = Counter()
    admissible_in_current_train = 0

    for cluster_seq, (root_id, members) in enumerate(sorted(clusters.items())):
        if root_id in excluded_roots:
            excluded_total_raw_images += len(members)
            continue
        admissible_total_raw_images += len(members)
        # Pick representative: existing train member first, else sorted native_path
        train_members = [i for i in members if pv_all[i]["delivered_split"] == "train"]
        if train_members:
            # Verify no two current train images share a cluster; if they do, keep all info
            rep_idx = train_members[0]
        else:
            rep_idx = min(members, key=lambda i: pv_all[i]["native_path"])
        rep = pv_all[rep_idx]
        cluster_classes = sorted({pv_all[i]["classe"] for i in members})
        in_curr = rep["delivered_split"] == "train"
        if in_curr:
            admissible_in_current_train += 1
        admissible_by_class[rep["classe"]] += 1
        admissible_rows.append(
            {
                "native_source_path": rep["native_path"],
                "classe": rep["classe"],
                "label": rep["label"],
                "cluster_id": f"pv_cluster_{cluster_seq:05d}",
                "cluster_size": len(members),
                "cluster_classes": "|".join(cluster_classes),
                "in_current_train": "yes" if in_curr else "no",
                "current_train_image": rep["delivered_image"],
                "current_group_id": rep["delivered_group_id"],
                "pixel_sha256": rep["pixel_sha256"],
                "phash_native": rep["phash_hex"],
            }
        )

    admissible_rows.sort(key=lambda r: (r["label"], r["in_current_train"] != "yes", r["native_source_path"]))

    full_train_out = project_path(str(args.full_train_out))
    full_train_out.parent.mkdir(parents=True, exist_ok=True)
    with full_train_out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(admissible_rows[0].keys()))
        writer.writeheader()
        writer.writerows(admissible_rows)
    print(f"Wrote full admissible train list ({len(admissible_rows)} clusters) to {full_train_out}")

    # Independent zero-leakage verification of full admissible train against Val & Test!
    adm_native_paths = {r["native_source_path"] for r in admissible_rows}
    adm_indices = [i for i, r in enumerate(pv_all) if r["native_path"] in adm_native_paths]
    valtest_indices = [i for i, r in enumerate(pv_all) if pv_all[i]["delivered_split"] in ("val", "test")]
    adm_vs_valtest_phash = hamming_cross_min8(
        pv_h0[adm_indices], pv_h8[adm_indices], pv_h0[valtest_indices], pv_h8[valtest_indices], 4
    )
    adm_pix_set = {pv_all[i]["pixel_sha256"] for i in adm_indices}
    valtest_pix_set = {pv_all[i]["pixel_sha256"] for i in valtest_indices}
    adm_vs_valtest_exact = len(adm_pix_set & valtest_pix_set)

    # Check if any current train image was dropped or merged into another cluster
    current_train_count_in_admissible_clusters = sum(
        1 for root_id, members in clusters.items()
        if root_id not in excluded_roots
        for i in members
        if pv_all[i]["delivered_split"] == "train"
    )
    train_multi_in_cluster = [
        [pv_all[i]["delivered_image"] for i in members if pv_all[i]["delivered_split"] == "train"]
        for root_id, members in clusters.items()
        if sum(1 for i in members if pv_all[i]["delivered_split"] == "train") > 1
    ]

    summary = {
        "sources": {
            "plantvillage_zip": pv_zip_path.relative_to(ROOT).as_posix(),
            "plantvillage_sha256": file_hash(pv_zip_path),
            "plantvillage_bytes": pv_zip_path.stat().st_size,
            "plantdoc_zip": pd_zip_path.relative_to(ROOT).as_posix(),
            "plantdoc_sha256": file_hash(pd_zip_path),
            "plantdoc_bytes": pd_zip_path.stat().st_size,
        },
        "delivered_counts": dict(Counter(r["split"] for r in delivered_rows)),
        "native_phash_exact_matches_with_metadata": dict(native_phash_exact_matches),
        "manifest": {
            "path": manifest_out.relative_to(ROOT).as_posix(),
            "rows": len(manifest_records),
            "sha256": file_hash(manifest_out),
        },
        "duplicate_checks_2397": {
            name: {cat: {"count": len(items), "examples": items[:15]} for cat, items in cats.items()}
            for name, cats in duplicate_checks.items()
        },
        "label_table_checks": label_table_checks,
        "plantvillage_full_corpus": {
            "raw_total_6_classes": n_pv,
            "raw_by_class": dict(Counter(r["classe"] for r in pv_all)),
            "per_class_dedup_8orient_le4": per_class_dedup_counts,
            "per_class_dedup_total": sum(per_class_dedup_counts.values()),
            "per_class_exact_dups_removed": per_class_exact_dups,
            "per_class_phash_pairs_8orient_le4": per_class_phash_pairs,
            "global_clusters_total": len(clusters),
            "global_exact_dup_edges": global_exact_pairs,
            "global_phash_pairs_8orient_le4": len(global_phash_pairs),
            "cross_class_pv_phash_pairs": cross_class_pv_pairs,
            "val_clusters": len(val_roots),
            "test_clusters": len(test_roots),
            "train_clusters": len(train_roots),
            "val_test_overlap_clusters": len(val_test_overlap_roots),
            "train_val_test_overlap_clusters": len(train_val_test_overlap_roots),
            "train_multi_in_same_cluster": train_multi_in_cluster,
            "pv9350_vs_plantdoc_exact": pv9350_vs_pd_exact,
            "pv9350_vs_plantdoc_phash_8orient_le4": pv9350_vs_pd_phash,
            "admissible_train_clusters": len(admissible_rows),
            "admissible_train_raw_images_in_clusters": admissible_total_raw_images,
            "excluded_raw_images_in_val_test_clusters": excluded_total_raw_images,
            "admissible_by_class": {c: admissible_by_class[c] for c in classes},
            "current_train_in_admissible_reps": admissible_in_current_train,
            "current_train_in_admissible_clusters": current_train_count_in_admissible_clusters,
            "verification_admissible_vs_valtest_exact": adm_vs_valtest_exact,
            "verification_admissible_vs_valtest_phash_8orient_le4": len(adm_vs_valtest_phash),
            "full_train_csv_path": full_train_out.relative_to(ROOT).as_posix(),
            "full_train_csv_sha256": file_hash(full_train_out),
        },
    }

    pv_zf.close()
    pd_zf.close()

    json_out = project_path(str(args.json_out))
    json_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Summary saved to {json_out}")


if __name__ == "__main__":
    main()
