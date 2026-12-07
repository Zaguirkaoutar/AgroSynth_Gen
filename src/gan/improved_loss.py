"""Extension isolee de la phase Gmain de StyleGAN2-ADA."""

import torch
from torch.nn import functional as F
from torch_utils import training_stats
from training.loss import StyleGAN2Loss

from src.gan.coherence import AuxiliaryClassifier


class ClassCoherenceLoss(StyleGAN2Loss):
    def __init__(self, device, coherence_weight, classifier, **kwargs):
        super().__init__(device=device, **kwargs)
        self.coherence_weight = coherence_weight
        self.classifier = None
        if coherence_weight:
            devices = [device] if torch.device(device).type == "cuda" else []
            with torch.random.fork_rng(devices=devices):
                self.classifier = AuxiliaryClassifier(device=device, **classifier)
        self.checked_gradient = False

    def accumulate_gradients(self, phase, real_img, real_c, gen_z, gen_c, sync, gain):
        if self.classifier is not None and phase in ("Gmain", "Gboth"):
            regularize = phase == "Gboth" and self.pl_weight != 0
            images, _ = self.run_G(gen_z, gen_c, sync=sync and not regularize)
            logits = self.run_D(images, gen_c, sync=False)
            adversarial = F.softplus(-logits)
            coherence = self.classifier.loss(images, gen_c)
            if not self.checked_gradient:
                gradient, = torch.autograd.grad(
                    coherence.mean(), images, retain_graph=True, allow_unused=True
                )
                if gradient is None or not torch.isfinite(gradient).all():
                    raise RuntimeError("Gradient auxiliaire absent ou non fini.")
                self.checked_gradient = True
            total = adversarial.mean() + self.coherence_weight * coherence.mean()
            if not torch.isfinite(total):
                raise FloatingPointError("Perte totale du generateur non finie.")
            training_stats.report("Loss/scores/fake", logits)
            training_stats.report("Loss/signs/fake", logits.sign())
            training_stats.report("Loss/G/loss", adversarial)
            training_stats.report("Loss/G/coherence", coherence)
            training_stats.report("Loss/G/total", total)
            total.mul(gain).backward()
            if not regularize:
                return
            phase = "Greg"
        super().accumulate_gradients(phase, real_img, real_c, gen_z, gen_c, sync, gain)
