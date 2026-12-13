import numpy as np
import pytest
import torch
from PIL import Image

from src.classifier import LeafClassifier, load_classifier
from src.classifier.experiments import summarize_predictions
from src.data.catalog import fingerprints, overlaps
from src.gan.coherence import AuxiliaryClassifier


def test_reload_auxiliary_gradient_and_class_order(tmp_path):
    classes = ["healthy", "spot"]
    path = tmp_path / "weights.pt"
    model = LeafClassifier(classes, 64)
    torch.save({"architecture": "leaf_cnn_v1", "classes": classes, "image_size": 64,
                "state_dict": model.state_dict()}, path)
    auxiliary = AuxiliaryClassifier("src.classifier", path, 64, [0.] * 3,
                                    [1.] * 3, "cpu", classes)
    x = torch.zeros(2, 3, 64, 64, requires_grad=True)
    grad, = torch.autograd.grad(auxiliary.loss(x, torch.eye(2)).sum(), x)
    assert torch.isfinite(grad).all() and torch.count_nonzero(grad)
    assert all(not p.requires_grad for p in load_classifier(path).parameters())
    with pytest.raises(ValueError, match="ordre"):
        AuxiliaryClassifier("src.classifier", path, 64, [0.] * 3, [1.] * 3,
                            "cpu", classes[::-1])


def test_duplicate_fingerprints_ignore_png_compression(tmp_path):
    one, two = tmp_path / "one.png", tmp_path / "two.png"
    image = Image.new("RGB", (128, 128), (5, 80, 2))
    image.save(one, compress_level=0)
    image.save(two, compress_level=9)
    with Image.open(one) as a, Image.open(two) as b:
        assert one.read_bytes() != two.read_bytes()
        assert fingerprints(a) == fingerprints(b)
    rows = [{"phash": 0}, {"phash": 7}, {"phash": 65535}]
    assert overlaps(rows, "phash", 4) == [(rows[0], rows[1])]


def test_bootstrap_is_reproducible_and_grouped():
    args = (np.array([0, 0, 1, 1]), [[0, 0, 1, 1], [0, 1, 1, 1]],
            ["a", "a", "b", "c"], 2, 20)
    result = summarize_predictions(*args)
    assert result == summarize_predictions(*args)
    assert result["mean"][0] == 0.875
    assert result["confusion_per_seed"][1] == [[1, 1], [0, 2]]
