import hashlib
import json
import sys
from types import SimpleNamespace

import pytest
from PIL import Image

from scripts import compare_stylegan_ab, generate
from src.gan.baseline import ROOT
from src.gan.curves import export_curves

torch = pytest.importorskip("torch")


def test_reports_refuse_existing_outputs(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    record = {
        "Progress/kimg": {"mean": 1},
        "Loss/G/loss": {"mean": 2},
        "Loss/r1_penalty": {"mean": 0.5, "num": 16},
        "Loss/D/reg": {"mean": 0.7, "num": 0},
    }
    (run / "stats.jsonl").write_text(json.dumps(record) + "\n", encoding="utf-8")
    output = tmp_path / "output"
    export_curves(run, output)
    originals = {f: f.read_bytes() for f in output.iterdir()}
    assert {f.name for f in originals} == {"losses.csv", "losses.png"}
    assert (output / "losses.csv").read_text(encoding="utf-8").splitlines() == [
        "kimg,metric,value",
        "1,Loss/G/loss,2",
        "1,Loss/r1_penalty,0.5",
    ]
    with pytest.raises(FileExistsError):
        export_curves(run, output)
    with pytest.raises(FileExistsError):
        compare_stylegan_ab.compare(SimpleNamespace(output=output))
    assert originals == {f: f.read_bytes() for f in output.iterdir()}


def test_generate_cpu_uses_distinct_seeds_and_preserves_existing_png(tmp_path, monkeypatch):
    checkpoint = tmp_path / "network-snapshot-000001.pkl"
    checkpoint.touch()
    archive = tmp_path / "train.zip"
    archive.write_bytes(b"test fixture")
    classes = ["First", "Second"]
    class_file = tmp_path / "classes.yaml"
    class_file.write_text("classes: [First, Second]", encoding="utf-8")
    archive.with_name("manifest.json").write_text(
        json.dumps({"classes": classes, "archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest()}),
        encoding="utf-8",
    )
    options = {
        "training_set_kwargs": {"path": str(archive), "resolution": 256, "use_labels": True},
        "loss_kwargs": {"class_name": "training.loss.StyleGAN2Loss"},
    }
    options_file = checkpoint.with_name("training_options.json")
    options_file.write_text(json.dumps(options), encoding="utf-8")

    class Generator(torch.nn.Module):
        c_dim, img_resolution, img_channels, z_dim = 2, 256, 3, 2

        def forward(self, z, label, *, truncation_psi, noise_mode, force_fp32):
            assert (truncation_psi, noise_mode, force_fp32) == (0.7, "const", True)
            return (z[:, :1] * 0.25 + label[:, :1] * 0.5).view(1, 1, 1, 1).expand(1, 3, 256, 256)

    monkeypatch.setitem(sys.modules, "legacy", SimpleNamespace(load_network_pkl=lambda _: {"G_ema": Generator()}))
    monkeypatch.setattr(generate, "upstream_path", lambda _: ROOT)
    cfg = tmp_path / "config.yaml"
    output = tmp_path / "synthetic"
    config = {
        "dataset": {"classes": str(class_file)},
        "generation": {"outdir": str(output), "seeds": [42], "truncation": 0.7},
    }
    cfg.write_text(json.dumps(config), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["generate", "--config", str(cfg), "--checkpoint",
                       str(checkpoint), "--device", "cpu", "--count", "2"])
    generate.main()
    files = sorted(output.rglob("*.png"))
    assert [f.relative_to(output).as_posix() for f in files] == [
        "First/seed0042.png", "First/seed0043.png", "Second/seed0042.png", "Second/seed0043.png",
    ]
    for path in files:
        with Image.open(path) as im:
            assert (im.mode, im.size) == ("RGB", (256, 256))
    contents = [p.read_bytes() for p in files]
    assert len(set(contents)) == 4
    with pytest.raises(SystemExit):
        generate.main()
    assert contents == [p.read_bytes() for p in files]
    config["generation"]["outdir"] = str(tmp_path / "second_run")
    cfg.write_text(json.dumps(config), encoding="utf-8")
    generate.main()
    assert contents == [p.read_bytes() for p in sorted((tmp_path / "second_run").rglob("*.png"))]
    cfg.write_text(json.dumps({**config, "coherence": {"weight": 0.1}}), encoding="utf-8")
    with pytest.raises(ValueError, match="Variante"):
        generate.main()


def test_improved_gmain_backpropagates_without_updating_auxiliary(monkeypatch):
    upstream = ROOT / "third_party/stylegan2-ada-pytorch"
    if not (upstream / "training/loss.py").is_file():
        pytest.skip("Le clone NVlabs est requis.")
    monkeypatch.syspath_prepend(str(upstream))
    from src.gan.improved_loss import ClassCoherenceLoss

    classifier = torch.nn.Sequential(
        torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(),
        torch.nn.Linear(3, 2, bias=False), torch.nn.Softmax(dim=1),
    )
    with torch.no_grad():
        classifier[2].weight.copy_(torch.tensor([[1., 0., 0.], [-1., 0., 0.]]))
    monkeypatch.setitem(sys.modules, "mock_auxiliary",
                        SimpleNamespace(load_classifier=lambda _: classifier, predict_proba=classifier))
    loss = ClassCoherenceLoss(
        device=torch.device("cpu"), G_mapping=None, G_synthesis=None, D=None,
        coherence_weight=0.1,
        classifier={"module": "mock_auxiliary", "checkpoint": "unused", "image_size": 4,
                        "mean": [0.5] * 3, "std": [1.] * 3},
    )
    image = torch.nn.Parameter(torch.zeros(2, 3, 4, 4))
    labels = torch.eye(2)
    monkeypatch.setattr(loss, "run_G", lambda *_args, **_kwargs: (image, None))
    monkeypatch.setattr(loss, "run_D", lambda outputs, *_args, **_kwargs: outputs.mean((1, 2, 3)) * 0)
    loss.accumulate_gradients("Gmain", None, None, None, labels, sync=True, gain=1)
    assert loss.checked_gradient
    assert torch.isfinite(image.grad).all()
    assert (image.grad[0, 0] < 0).all() and (image.grad[1, 0] > 0).all()
    assert all(p.grad is None and not p.requires_grad for p in classifier.parameters())
