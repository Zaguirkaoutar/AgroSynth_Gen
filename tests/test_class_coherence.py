import sys
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from src.gan.coherence import AuxiliaryClassifier


def test_frozen_classifier_backpropagates_requested_class(monkeypatch):
    classifier = torch.nn.Sequential(
        torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(),
        torch.nn.Linear(3, 2, bias=False), torch.nn.Softmax(dim=1),
    )
    with torch.no_grad():
        classifier[2].weight.copy_(torch.tensor([[1., 0., 0.], [-1., 0., 0.]]))
    monkeypatch.setitem(
        sys.modules, "fake_aux",
        SimpleNamespace(load_classifier=lambda _: classifier, predict_proba=classifier),
    )
    # Center the classifier inputs so zero GAN output gives equal logits.
    auxiliary = AuxiliaryClassifier("fake_aux", "unused", 4, [0.5]*3, [1]*3, "cpu")
    images = torch.nn.Parameter(torch.zeros(2, 3, 8, 8))
    targets = torch.eye(2)
    loss = auxiliary.loss(images, targets)
    torch.testing.assert_close(loss, torch.full((2,), 0.6931472))
    loss.mean().backward()
    assert not classifier.training
    assert all(not p.requires_grad and p.grad is None for p in classifier.parameters())
    assert torch.isfinite(images.grad).all()
    assert (images.grad[0, 0] < 0).all()
    assert (images.grad[1, 0] > 0).all()

    auxiliary.predict = lambda inputs: classifier(inputs).detach()
    with pytest.raises(RuntimeError, match="gradient"):
        auxiliary.loss(images, targets)
