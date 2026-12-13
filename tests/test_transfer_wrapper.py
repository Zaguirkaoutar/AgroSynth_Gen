"""Unit tests for the strict no-broadcast StyleGAN2-ADA transfer wrapper."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

from src.gan.baseline import ROOT
from src.gan.transfer import (
    copy_matching_shape_params_and_buffers,
    verify_data_sha256,
)


class _UncondToy(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.shared = torch.nn.Parameter(torch.full((4, 4), 7.0))
        # Broadcast-compatible with (8, 4) and (8,) if copy_ were called naively!
        self.out_weight = torch.nn.Parameter(torch.full((1, 4), 9.0))
        self.out_bias = torch.nn.Parameter(torch.full((1,), 3.0))
        self.fc0_weight = torch.nn.Parameter(torch.full((4, 4), 5.0))
        self.register_buffer("only_in_src", torch.ones(2))


class _CondToy(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.shared = torch.nn.Parameter(torch.zeros((4, 4)))
        self.out_weight = torch.nn.Parameter(torch.full((8, 4), -1.0))
        self.out_bias = torch.nn.Parameter(torch.full((8,), -2.0))
        self.fc0_weight = torch.nn.Parameter(torch.full((4, 8), -3.0))
        self.embed = torch.nn.Parameter(torch.full((6, 4), -4.0))


def test_copy_strict_prevents_broadcast_and_lists_all_skipped():
    src = _UncondToy()
    dst = _CondToy()

    report = copy_matching_shape_params_and_buffers(
        src, dst, require_all=False, label="Toy", verbose=False
    )

    # Identical shape tensor copied exactly
    assert torch.equal(dst.shared.detach(), torch.full((4, 4), 7.0))
    assert report["copied_count"] == 1
    assert [x["name"] for x in report["copied"]] == ["shared"]

    # Broadcast-compatible tensors MUST NOT be copied
    assert torch.equal(dst.out_weight.detach(), torch.full((8, 4), -1.0))
    assert torch.equal(dst.out_bias.detach(), torch.full((8,), -2.0))
    assert torch.equal(dst.fc0_weight.detach(), torch.full((4, 8), -3.0))
    assert torch.equal(dst.embed.detach(), torch.full((6, 4), -4.0))

    mismatched = {x["name"]: (x["src_shape"], x["dst_shape"]) for x in report["shape_mismatch"]}
    assert mismatched == {
        "out_weight": ([1, 4], [8, 4]),
        "out_bias": ([1], [8]),
        "fc0_weight": ([4, 4], [4, 8]),
    }
    assert [x["name"] for x in report["missing_in_src"]] == ["embed"]
    assert [x["name"] for x in report["extra_in_src"]] == ["only_in_src"]


def test_copy_strict_nvlabs_paper256_uncond_to_cond():
    upstream = ROOT / "third_party/stylegan2-ada-pytorch"
    if not (upstream / "training/networks.py").is_file():
        pytest.skip("third_party/stylegan2-ada-pytorch non présent.")

    if str(upstream) not in sys.path:
        sys.path.insert(0, str(upstream))
    from training.networks import Discriminator, Generator  # type: ignore

    g_src = Generator(
        z_dim=512,
        c_dim=0,
        w_dim=512,
        img_resolution=256,
        img_channels=3,
        mapping_kwargs={"num_layers": 8},
        synthesis_kwargs={"channel_base": 16384, "channel_max": 512},
    )
    g_dst = Generator(
        z_dim=512,
        c_dim=6,
        w_dim=512,
        img_resolution=256,
        img_channels=3,
        mapping_kwargs={"num_layers": 8},
        synthesis_kwargs={"channel_base": 16384, "channel_max": 512},
    )
    g_rep = copy_matching_shape_params_and_buffers(
        g_src, g_dst, require_all=False, label="G", verbose=False
    )
    g_mismatched = {x["name"] for x in g_rep["shape_mismatch"]}
    g_missing = {x["name"] for x in g_rep["missing_in_src"]}
    assert "mapping.fc0.weight" in g_mismatched
    assert {"mapping.embed.weight", "mapping.embed.bias"}.issubset(g_missing)
    assert g_rep["copied_count"] > 100
    assert torch.equal(
        g_src.synthesis.b256.torgb.weight.detach(),
        g_dst.synthesis.b256.torgb.weight.detach(),
    )

    d_src = Discriminator(
        c_dim=0,
        img_resolution=256,
        img_channels=3,
        channel_base=16384,
        channel_max=512,
        epilogue_kwargs={"mbstd_group_size": 8},
    )
    d_dst = Discriminator(
        c_dim=6,
        img_resolution=256,
        img_channels=3,
        channel_base=16384,
        channel_max=512,
        epilogue_kwargs={"mbstd_group_size": 8},
    )
    orig_out_w = d_dst.b4.out.weight.detach().clone()
    orig_out_b = d_dst.b4.out.bias.detach().clone()

    d_rep = copy_matching_shape_params_and_buffers(
        d_src, d_dst, require_all=False, label="D", verbose=False
    )
    d_mismatched = {x["name"] for x in d_rep["shape_mismatch"]}
    assert {"b4.out.weight", "b4.out.bias"}.issubset(d_mismatched)
    # Confirm zero silent broadcast happened on D.b4.out!
    assert torch.equal(d_dst.b4.out.weight.detach(), orig_out_w)
    assert torch.equal(d_dst.b4.out.bias.detach(), orig_out_b)
    assert any(x["name"].startswith("mapping.") for x in d_rep["missing_in_src"])


def test_verify_data_sha256_rejects_mismatch(tmp_path: Path):
    f = tmp_path / "dummy.zip"
    f.write_bytes(b"hello")
    with pytest.raises(ValueError, match="SHA-256 inattendu"):
        verify_data_sha256(f, "0" * 64)
