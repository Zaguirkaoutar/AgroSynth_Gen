"""Safe StyleGAN2-ADA transfer-learning wrapper (exact shape match, no broadcast).

Copies only parameters and buffers whose names and exact tensor shapes match
between the source and destination modules, preventing PyTorch implicit
broadcasting (e.g., unconditional D.b4.out (1, 512) -> conditional (512, 512))
and reporting every skipped tensor without modifying third_party NVlabs code.
"""

from __future__ import annotations

import contextlib
import json
import sys
from pathlib import Path
from typing import Any

import torch

from src.gan.baseline import file_hash


def _named_params_and_buffers(module: torch.nn.Module) -> list[tuple[str, torch.Tensor]]:
    if not isinstance(module, torch.nn.Module):
        raise TypeError(f"Expected torch.nn.Module, got {type(module)!r}")
    return list(module.named_parameters()) + list(module.named_buffers())


def copy_matching_shape_params_and_buffers(
    src_module: torch.nn.Module,
    dst_module: torch.nn.Module,
    require_all: bool = False,
    label: str | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Copy only tensors with identical names and identical shapes (strictly no broadcast).

    Returns a structured report listing copied tensors and every skipped tensor
    (shape_mismatch, missing_in_src, extra_in_src).
    """
    src_tensors = dict(_named_params_and_buffers(src_module))
    dst_items = _named_params_and_buffers(dst_module)
    dst_names = {name for name, _ in dst_items}

    copied: list[dict[str, Any]] = []
    shape_mismatch: list[dict[str, Any]] = []
    missing_in_src: list[dict[str, Any]] = []
    extra_in_src: list[dict[str, Any]] = []

    copied_numel = 0
    total_dst_numel = 0

    for name, dst_tensor in dst_items:
        total_dst_numel += int(dst_tensor.numel())
        if name not in src_tensors:
            if require_all:
                raise AssertionError(f"Tensor absent du module source : {name}")
            missing_in_src.append({"name": name, "dst_shape": list(dst_tensor.shape)})
            continue

        src_tensor = src_tensors[name]
        if tuple(src_tensor.shape) != tuple(dst_tensor.shape):
            if require_all:
                raise ValueError(
                    f"Forme incompatible pour {name} : source={tuple(src_tensor.shape)} "
                    f"!= cible={tuple(dst_tensor.shape)} (broadcast interdit)."
                )
            shape_mismatch.append(
                {
                    "name": name,
                    "src_shape": list(src_tensor.shape),
                    "dst_shape": list(dst_tensor.shape),
                }
            )
            continue

        orig_requires_grad = dst_tensor.requires_grad
        with torch.no_grad():
            dst_tensor.copy_(
                src_tensor.detach().to(device=dst_tensor.device, dtype=dst_tensor.dtype)
            )
        dst_tensor.requires_grad_(orig_requires_grad)
        copied.append({"name": name, "shape": list(dst_tensor.shape)})
        copied_numel += int(dst_tensor.numel())

    for name, src_tensor in src_tensors.items():
        if name not in dst_names:
            extra_in_src.append({"name": name, "src_shape": list(src_tensor.shape)})

    report = {
        "module": label or type(dst_module).__name__,
        "src_type": type(src_module).__name__,
        "dst_type": type(dst_module).__name__,
        "copied_count": len(copied),
        "copied_numel": copied_numel,
        "total_dst_count": len(dst_items),
        "total_dst_numel": total_dst_numel,
        "shape_mismatch_count": len(shape_mismatch),
        "missing_in_src_count": len(missing_in_src),
        "extra_in_src_count": len(extra_in_src),
        "shape_mismatch": shape_mismatch,
        "missing_in_src": missing_in_src,
        "extra_in_src": extra_in_src,
        "copied": copied,
    }

    if verbose:
        tag = report["module"]
        pct = 100.0 * copied_numel / total_dst_numel if total_dst_numel else 0.0
        print(
            f"[Transfert strict] {tag}: {len(copied)}/{len(dst_items)} tenseurs copiés "
            f"({copied_numel:,}/{total_dst_numel:,} valeurs, {pct:.2f}%), "
            f"{len(shape_mismatch)} formes incompatibles (sans broadcast), "
            f"{len(missing_in_src)} absents de la source, "
            f"{len(extra_in_src)} présents uniquement dans la source.",
            flush=True,
        )
        for item in shape_mismatch:
            print(
                f"  [IGNORÉ - FORME] {tag}.{item['name']}: "
                f"src={tuple(item['src_shape'])} != dst={tuple(item['dst_shape'])}",
                flush=True,
            )
        for item in missing_in_src:
            print(
                f"  [IGNORÉ - ABSENT SOURCE] {tag}.{item['name']}: "
                f"dst={tuple(item['dst_shape'])}",
                flush=True,
            )
        for item in extra_in_src:
            print(
                f"  [IGNORÉ - SEULEMENT SOURCE] {tag}.{item['name']}: "
                f"src={tuple(item['src_shape'])}",
                flush=True,
            )

    return report


@contextlib.contextmanager
def patch_nvlabs_transfer(misc_module: Any, training_loop_module: Any):
    """Temporarily replace NVlabs copy_params_and_buffers with strict shape-matching copy
    and persist <run_dir>/transfer_report.json when training_loop resumes from a pickle."""
    orig_copy = misc_module.copy_params_and_buffers
    orig_loop = training_loop_module.training_loop
    reports: list[dict[str, Any]] = []
    module_names = iter(("G", "D", "G_ema"))

    def safe_copy(src_module, dst_module, require_all=False):
        label = next(module_names, None) if not require_all else None
        report = copy_matching_shape_params_and_buffers(
            src_module,
            dst_module,
            require_all=require_all,
            label=label,
            verbose=not require_all,
        )
        if not require_all:
            reports.append(report)
        return report

    def wrapped_training_loop(*args, **kwargs):
        nonlocal module_names
        reports.clear()
        module_names = iter(("G", "D", "G_ema"))
        run_dir = kwargs.get("run_dir")
        resume_pkl = kwargs.get("resume_pkl")

        def save_report():
            if run_dir and reports:
                out_path = Path(run_dir) / "transfer_report.json"
                payload = {
                    "resume_pkl": str(resume_pkl) if resume_pkl is not None else None,
                    "strict_no_broadcast": True,
                    "modules": reports,
                }
                out_path.write_text(
                    json.dumps(payload, indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )

        # Save report right after resume AND in finally in case training aborts later
        orig_print_summary = misc_module.print_module_summary
        saved_once = {"done": False}

        def hooked_print_summary(module, inputs, *p_args, **p_kwargs):
            if not saved_once["done"] and reports:
                save_report()
                saved_once["done"] = True
            return orig_print_summary(module, inputs, *p_args, **p_kwargs)

        misc_module.print_module_summary = hooked_print_summary
        try:
            return orig_loop(*args, **kwargs)
        finally:
            misc_module.print_module_summary = orig_print_summary
            if not saved_once["done"] and reports:
                save_report()

    misc_module.copy_params_and_buffers = safe_copy
    training_loop_module.training_loop = wrapped_training_loop
    try:
        yield reports
    finally:
        misc_module.copy_params_and_buffers = orig_copy
        training_loop_module.training_loop = orig_loop


def verify_data_sha256(data_path: Path, expected_sha256: str) -> str:
    """Verify exact SHA-256 of the training archive before running StyleGAN2-ADA."""
    if not data_path.is_file():
        raise FileNotFoundError(f"Archive d'entraînement introuvable : {data_path}")
    actual = file_hash(data_path)
    if actual.casefold() != expected_sha256.strip().casefold():
        raise ValueError(
            f"SHA-256 inattendu pour {data_path} :\n"
            f"  attendu : {expected_sha256}\n"
            f"  mesuré  : {actual}\n"
            "Arrêt pour éviter d'utiliser une mauvaise archive (ex. train_rebuilt.zip)."
        )
    print(f"[SHA-256 OK] {data_path} -> {actual}", flush=True)
    return actual


def run_transfer_training_cli(
    upstream: Path,
    nvlabs_args: list[str],
    expected_data_sha256: str | None = None,
) -> None:
    """Invoke NVlabs train.py with the strict no-broadcast transfer wrapper."""
    upstream = upstream.resolve()
    if not (upstream / "train.py").is_file():
        raise FileNotFoundError(f"NVlabs stylegan2-ada-pytorch introuvable dans {upstream}")

    if str(upstream) not in sys.path:
        sys.path.insert(0, str(upstream))

    import train  # type: ignore
    from torch_utils import misc  # type: ignore
    from training import training_loop  # type: ignore

    original_setup = train.setup_training_loop_kwargs

    def checked_setup(**kwargs):
        if expected_data_sha256 is not None:
            data_val = kwargs.get("data")
            if not data_val:
                raise ValueError("--data est requis lorsque --expected-data-sha256 est défini.")
            verify_data_sha256(Path(data_val), expected_data_sha256)
        desc, opts = original_setup(**kwargs)
        if opts.num_gpus != 1:
            raise ValueError(
                "Le wrapper de transfert in-process requiert --gpus=1 "
                "(multi-GPU spawn ne propagerait pas le patch sans modifier third_party/)."
            )
        return desc, opts

    old_argv = sys.argv
    train.setup_training_loop_kwargs = checked_setup
    try:
        with patch_nvlabs_transfer(misc, training_loop):
            sys.argv = [str(upstream / "train.py"), *nvlabs_args]
            train.main(standalone_mode=False)
    finally:
        sys.argv = old_argv
        train.setup_training_loop_kwargs = original_setup
