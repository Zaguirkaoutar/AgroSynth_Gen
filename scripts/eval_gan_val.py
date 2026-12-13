"""Compare StyleGAN2-ADA checkpoints on PlantVillage Val (unbiased KID, FID,
raw clipping rate, and side-by-side class-conditioned visual grids).

Never accesses Test or PlantDoc. Selects the lowest-KID candidate on Val."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation.image_quality import fid, kid  # noqa: E402
from src.gan.baseline import file_hash, read_classes  # noqa: E402

INCEPTION_URL = (
    "https://nvlabs-fi-cdn.nvidia.com/stylegan2-ada-pytorch/pretrained/metrics/"
    "inception-2015-12-05.pt"
)


def load_val_images_from_zip(archive_path: Path, num_classes: int) -> tuple[np.ndarray, dict[int, list[np.ndarray]]]:
    images: list[np.ndarray] = []
    by_class: dict[int, list[np.ndarray]] = defaultdict(list)
    with ZipFile(archive_path, "r") as zf:
        labels = json.loads(zf.read("dataset.json"))["labels"]
        for fname, lbl in labels:
            with zf.open(fname) as s, Image.open(s) as im:
                arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
                images.append(arr)
                by_class[int(lbl)].append(arr)
    if len(by_class) != num_classes:
        raise ValueError(f"Val ZIP ne contient pas les {num_classes} classes.")
    return np.stack(images), by_class


def load_val_images_from_dir(val_dir: Path, classes: list[str]) -> tuple[np.ndarray, dict[int, list[np.ndarray]]]:
    images: list[np.ndarray] = []
    by_class: dict[int, list[np.ndarray]] = defaultdict(list)
    for cid, cls in enumerate(classes):
        cls_dir = val_dir / cls
        files = sorted(cls_dir.glob("*.png"))
        if not files:
            raise ValueError(f"Aucun PNG Val trouvé dans {cls_dir}")
        for p in files:
            with Image.open(p) as im:
                arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
                images.append(arr)
                by_class[cid].append(arr)
    return np.stack(images), by_class


def load_inception(detector_path: Path | None, upstream: Path, device: torch.device):
    if detector_path is not None and detector_path.is_file():
        return torch.jit.load(str(detector_path), map_location=device).eval(), file_hash(detector_path)
    if str(upstream) not in sys.path:
        sys.path.insert(0, str(upstream))
    import dnnlib  # type: ignore

    local_path = dnnlib.util.open_url(INCEPTION_URL, return_filename=True)
    return torch.jit.load(local_path, map_location=device).eval(), file_hash(Path(local_path))


def extract_features(detector, images_nhwc: np.ndarray, device: torch.device, batch_size: int = 32) -> np.ndarray:
    tensor = torch.from_numpy(images_nhwc).permute(0, 3, 1, 2)
    feats = []
    with torch.inference_mode():
        for batch in tensor.split(batch_size):
            f = detector(batch.to(device), return_features=True).cpu().numpy()
            feats.append(f)
    out = np.concatenate(feats, axis=0)
    if out.ndim != 2 or out.shape[1] != 2048:
        raise ValueError(f"Features Inception inattendues : {out.shape}")
    return out


def subsampled_kid(
    real_feats: np.ndarray,
    gen_feats: np.ndarray,
    num_subsets: int = 100,
    subset_size: int = 100,
    seed: int = 42,
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    m = min(subset_size, len(real_feats), len(gen_feats))
    vals = []
    for _ in range(num_subsets):
        ri = rng.choice(len(real_feats), size=m, replace=False)
        gi = rng.choice(len(gen_feats), size=m, replace=False)
        vals.append(kid(real_feats[ri], gen_feats[gi]))
    return {
        "mean": float(np.mean(vals)),
        "std": float(np.std(vals, ddof=1)),
        "subset_size": int(m),
        "num_subsets": int(num_subsets),
    }


def generate_balanced_samples(
    snapshot_path: Path,
    upstream: Path,
    num_classes: int,
    per_class: int,
    seed_start: int,
    truncation: float,
    device: torch.device,
    batch_size: int = 16,
    network_key: str = "G_ema",
) -> tuple[np.ndarray, dict[int, list[np.ndarray]], float, float]:
    if str(upstream) not in sys.path:
        sys.path.insert(0, str(upstream))
    import legacy  # type: ignore

    with snapshot_path.open("rb") as f:
        data = legacy.load_network_pkl(f)
    G = data[network_key].eval().to(device)
    if G.c_dim != num_classes:
        raise ValueError(f"Snapshot {snapshot_path} a c_dim={G.c_dim}, attendu {num_classes}.")

    z_list = []
    c_list = []
    class_ids = []
    for cid in range(num_classes):
        onehot = np.zeros(num_classes, dtype=np.float32)
        onehot[cid] = 1.0
        for s_idx in range(per_class):
            seed = seed_start + s_idx
            z = np.random.RandomState(seed).randn(G.z_dim).astype(np.float32)
            z_list.append(z)
            c_list.append(onehot)
            class_ids.append(cid)

    z_all = torch.from_numpy(np.stack(z_list))
    c_all = torch.from_numpy(np.stack(c_list))

    png_arrays = []
    raw_clip_pixels = 0
    total_pixels = 0
    endpoint_pixels = 0
    force_fp32 = device.type == "cpu"

    with torch.inference_mode():
        for start in range(0, len(z_all), batch_size):
            zb = z_all[start : start + batch_size].to(device)
            cb = c_all[start : start + batch_size].to(device)
            raw = G(zb, cb, truncation_psi=truncation, noise_mode="const", force_fp32=force_fp32)
            scaled = raw.float() * 127.5 + 128.0
            clipped_mask = ((scaled < 0.0) | (scaled > 255.0)).any(dim=1)
            raw_clip_pixels += int(clipped_mask.sum().item())
            total_pixels += int(clipped_mask.numel())

            img_u8 = scaled.clamp(0.0, 255.0).to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
            endpoint_pixels += int(((img_u8 == 0) | (img_u8 == 255)).any(axis=-1).sum())
            png_arrays.append(img_u8)

    del G, data
    if device.type == "cuda":
        torch.cuda.empty_cache()

    all_u8 = np.concatenate(png_arrays, axis=0)
    by_class: dict[int, list[np.ndarray]] = defaultdict(list)
    for arr, cid in zip(all_u8, class_ids):
        by_class[cid].append(arr)

    return all_u8, by_class, raw_clip_pixels / total_pixels, endpoint_pixels / total_pixels


def save_class_grid(
    by_class: dict[int, list[np.ndarray]],
    classes: list[str],
    out_path: Path,
    cols: int = 8,
    cell_size: int = 128,
    title: str = "",
) -> None:
    label_w = 210
    header_h = 34 if title else 8
    pad = 4
    rows = len(classes)
    w = label_w + cols * (cell_size + pad) + pad
    h = header_h + rows * (cell_size + pad) + pad
    canvas = Image.new("RGB", (w, h), (245, 245, 245))
    draw = ImageDraw.Draw(canvas)
    if title:
        draw.text((10, 10), title, fill=(15, 15, 15))
    for r, cls in enumerate(classes):
        y = header_h + r * (cell_size + pad) + pad
        draw.text((8, y + cell_size // 2 - 6), cls, fill=(20, 20, 20))
        imgs = by_class[r][:cols]
        for c, arr in enumerate(imgs):
            x = label_w + c * (cell_size + pad) + pad
            tile = Image.fromarray(arr).resize((cell_size, cell_size), Image.Resampling.LANCZOS)
            canvas.paste(tile, (x, y))
    canvas.save(out_path)


def save_side_by_side_grid(
    panels: list[tuple[str, dict[int, list[np.ndarray]]]],
    classes: list[str],
    out_path: Path,
    cols_per_panel: int = 4,
    cell_size: int = 128,
) -> None:
    label_w = 200
    header_h = 36
    pad = 4
    panel_gap = 18
    panel_w = cols_per_panel * (cell_size + pad) + pad
    total_w = label_w + len(panels) * panel_w + (len(panels) - 1) * panel_gap + pad
    total_h = header_h + len(classes) * (cell_size + pad) + pad
    canvas = Image.new("RGB", (total_w, total_h), (250, 250, 250))
    draw = ImageDraw.Draw(canvas)

    for p_idx, (title, by_class) in enumerate(panels):
        x0 = label_w + p_idx * (panel_w + panel_gap)
        draw.text((x0 + 4, 10), title, fill=(15, 15, 15))
        for r, cls in enumerate(classes):
            y = header_h + r * (cell_size + pad) + pad
            if p_idx == 0:
                draw.text((8, y + cell_size // 2 - 6), cls, fill=(20, 20, 20))
            for c, arr in enumerate(by_class[r][:cols_per_panel]):
                x = x0 + c * (cell_size + pad) + pad
                tile = Image.fromarray(arr).resize((cell_size, cell_size), Image.Resampling.LANCZOS)
                canvas.paste(tile, (x, y))
    canvas.save(out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--val-archive", type=Path, default=None, help="Chemin vers val_256.zip (préféré).")
    parser.add_argument("--val-dir", type=Path, default=None, help="Alternative : dossier data/val/.")
    parser.add_argument("--classes", type=Path, default=ROOT / "configs/classes.yaml")
    parser.add_argument("--upstream", type=Path, default=ROOT / "third_party/stylegan2-ada-pytorch")
    parser.add_argument("--detector", type=Path, default=None, help="Chemin local inception-2015-12-05.pt (optionnel).")
    parser.add_argument(
        "--candidate",
        action="append",
        required=True,
        metavar="NAME=SNAPSHOT_PKL",
        help="Candidat à comparer (répétable, ex. --candidate gamma1=... --candidate gamma10=...).",
    )
    parser.add_argument("--per-class", type=int, default=75, help="Images générées par classe (75 -> 450 = taille de Val).")
    parser.add_argument("--seed-start", type=int, default=42)
    parser.add_argument("--truncation", type=float, default=0.7)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grid-cols", type=int, default=6)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if args.val_archive is None and args.val_dir is None:
        parser.error("Fournir --val-archive (val_256.zip) ou --val-dir (data/val).")

    classes = read_classes(args.classes)
    candidates = {}
    for item in args.candidate:
        name, snap = item.split("=", 1)
        snap_path = Path(snap)
        if not snap_path.is_file():
            raise FileNotFoundError(f"Snapshot introuvable pour {name} : {snap_path}")
        candidates[name] = snap_path

    args.output.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    if args.val_archive is not None:
        val_images, val_by_class = load_val_images_from_zip(args.val_archive, len(classes))
        val_source = {"type": "zip", "path": str(args.val_archive), "sha256": file_hash(args.val_archive)}
    else:
        val_images, val_by_class = load_val_images_from_dir(args.val_dir, classes)
        val_source = {"type": "dir", "path": str(args.val_dir)}

    print(f"Val chargé : {len(val_images)} images ({val_images.shape[1]}x{val_images.shape[2]})", flush=True)
    detector, detector_sha = load_inception(args.detector, args.upstream, device)
    val_feats = extract_features(detector, val_images, device, batch_size=32)

    save_class_grid(
        val_by_class,
        classes,
        args.output / "grid_val_real.png",
        cols=args.grid_cols,
        title="PlantVillage Val (réel, 256x256)",
    )

    results = {}
    panels = [("Val réel", val_by_class)]

    for name, snap_path in candidates.items():
        print(f"Évaluation sur Val de {name} ({snap_path.name})...", flush=True)
        gen_imgs, gen_by_class, raw_clip, png_ext = generate_balanced_samples(
            snapshot_path=snap_path,
            upstream=args.upstream,
            num_classes=len(classes),
            per_class=args.per_class,
            seed_start=args.seed_start,
            truncation=args.truncation,
            device=device,
            batch_size=args.batch_size,
        )
        gen_feats = extract_features(detector, gen_imgs, device, batch_size=32)
        kid_full = kid(val_feats, gen_feats)
        kid_sub = subsampled_kid(val_feats, gen_feats, num_subsets=100, subset_size=100, seed=42)
        fid_val = fid(val_feats, gen_feats)

        results[name] = {
            "snapshot": str(snap_path),
            "snapshot_sha256": file_hash(snap_path),
            "n_generated": int(len(gen_imgs)),
            "kid_val_full": kid_full,
            "kid_val_subsampled": kid_sub,
            "fid_val": fid_val,
            "raw_clipping_fraction": raw_clip,
            "png_endpoint_fraction": png_ext,
        }
        title = f"{name} | KID={kid_full:.4f} | clip={100*raw_clip:.1f}%"
        save_class_grid(
            gen_by_class,
            classes,
            args.output / f"grid_{name}.png",
            cols=args.grid_cols,
            title=title,
        )
        panels.append((title, gen_by_class))
        print(
            f"  {name}: KID(Val)={kid_full:.5f} "
            f"(sub={kid_sub['mean']:.5f}±{kid_sub['std']:.5f}), "
            f"FID(Val)={fid_val:.2f}, écrêtage brut={100*raw_clip:.2f}%",
            flush=True,
        )

    save_side_by_side_grid(
        panels,
        classes,
        args.output / "comparison_val_grid.png",
        cols_per_panel=min(4, args.grid_cols),
    )

    best_name = min(results, key=lambda k: results[k]["kid_val_full"])
    summary = {
        "val_source": val_source,
        "val_count": int(len(val_images)),
        "per_class_generated": args.per_class,
        "seed_start": args.seed_start,
        "truncation": args.truncation,
        "detector_sha256": detector_sha,
        "classes": classes,
        "candidates": results,
        "best_candidate": best_name,
        "best_snapshot": results[best_name]["snapshot"],
        "selection_criterion": "lowest kid_val_full on PlantVillage Val (no Test/PlantDoc access)",
    }
    out_json = args.output / "comparison_val.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nMeilleur candidat sur Val (KID minimal) : {best_name} -> {results[best_name]['snapshot']}", flush=True)
    print(f"Rapport sauvegardé : {out_json}", flush=True)


if __name__ == "__main__":
    main()
