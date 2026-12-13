"""Adaptateur differentiable du classificateur auxiliaire."""

from importlib import import_module

import torch
from torch.nn import functional as F


class AuxiliaryClassifier:
    def __init__(self, module, checkpoint, image_size, mean, std, device,
                 class_names=None):
        self.api = import_module(module)
        self.model = self.api.load_classifier(checkpoint)
        if not isinstance(self.model, torch.nn.Module):
            raise TypeError("load_classifier doit retourner le module PyTorch a geler.")
        declared = getattr(self.model, "classes", None)
        if class_names is not None and tuple(declared or ()) != tuple(class_names):
            raise ValueError("L'ordre des classes du classificateur auxiliaire diffère.")
        if getattr(self.model, "image_size", image_size) != image_size:
            raise ValueError("La taille d'entrée du classificateur auxiliaire diffère.")
        self.model.to(device).eval().requires_grad_(False)
        self.predict = getattr(self.model, "predict_proba", None)
        if self.predict is None:
            self.predict = self.api.predict_proba
        self.image_size = image_size
        self.mean = torch.tensor(mean, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(std, device=device).view(1, 3, 1, 1)

    def probabilities(self, images, num_classes):
        images = images.float().add(1).mul(0.5).clamp(0, 1)
        if images.shape[-2:] != (self.image_size, self.image_size):
            images = F.interpolate(
                images, size=(self.image_size, self.image_size), mode="bilinear",
                align_corners=False,
            )
        probabilities = self.predict((images - self.mean) / self.std)
        if not isinstance(probabilities, torch.Tensor) or probabilities.shape != (
            images.shape[0], num_classes
        ):
            raise ValueError("predict_proba doit retourner un Tensor [N, classes].")
        probabilities = probabilities.float()
        if (
            not torch.isfinite(probabilities).all()
            or (probabilities < 0).any()
            or not torch.allclose(
                probabilities.sum(1), torch.ones_like(probabilities[:, 0]),
                atol=1e-3, rtol=0,
            )
        ):
            raise FloatingPointError("Probabilites auxiliaires invalides.")
        return probabilities

    def loss(self, images, labels):
        probabilities = self.probabilities(images, labels.shape[1])
        if not probabilities.requires_grad:
            raise RuntimeError("predict_proba a coupe le gradient vers le generateur.")
        return F.nll_loss(
            probabilities.clamp_min(1e-8).log(), labels.argmax(1), reduction="none"
        )
