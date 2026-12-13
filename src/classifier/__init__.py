"""Small differentiable RGB classifier for the AgroSynth experiments."""

import torch
from torch import nn


class LeafClassifier(nn.Module):
    """Three convolution blocks followed by a spatial classification head."""

    def __init__(self, classes, image_size):
        super().__init__()
        self.classes = tuple(classes)
        self.image_size = image_size
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2, padding=1), nn.BatchNorm2d(16),
            nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32),
            nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 48, 3, padding=1), nn.BatchNorm2d(48),
            nn.ReLU(), nn.AdaptiveAvgPool2d(4),
        )
        self.head = nn.Linear(48 * 4 * 4, len(classes))

    def forward(self, images):
        return self.head(self.features(images).flatten(1))

    def predict_proba(self, images):
        return self(images).softmax(dim=1)


def load_classifier(ckpt_path):
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if payload["architecture"] != "leaf_cnn_v1":
        raise ValueError("Architecture auxiliaire inconnue.")
    model = LeafClassifier(payload["classes"], payload["image_size"])
    model.load_state_dict(payload["state_dict"], strict=True)
    return model.eval().requires_grad_(False)
