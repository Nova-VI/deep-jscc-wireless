"""Training objective for systems B and C.

L = w_mse * MSE + w_l1 * L1 + w_lpips * LPIPS_VGG(x, x_hat)
  + w_sem * (1 - cos(phi(x), phi(x_hat)))          phi = frozen ResNet-50 penultimate features
  + w_task * KL(p(x) || p(x_hat))                  p   = frozen ResNet-50 ImageNet classifier
  + w_adv * L_adv(x_hat)                           PatchGAN, non-saturating BCE

System B uses only w_mse. Every frozen network is loaded only when its weight is non-zero.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from p07.metrics import IMAGENET_MEAN, IMAGENET_STD, _normalize

LOSS_KEYS = ("mse", "l1", "lpips", "sem", "task", "adv")


class _ResNetFeatures(nn.Module):
    def __init__(self):
        super().__init__()
        from torchvision.models import ResNet50_Weights, resnet50

        net = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2).eval()
        for p in net.parameters():
            p.requires_grad_(False)
        self.body = nn.Sequential(*list(net.children())[:-1])  # up to global average pooling
        self.fc = net.fc

    def forward(self, x):
        feat = self.body(_normalize(x, IMAGENET_MEAN, IMAGENET_STD)).flatten(1)
        return feat, self.fc(feat)


class Objective(nn.Module):
    def __init__(self, weights: dict):
        super().__init__()
        unknown = set(weights) - set(LOSS_KEYS)
        if unknown:
            raise ValueError(f"unknown loss terms {unknown}")
        self.w = {k: float(weights.get(k, 0.0)) for k in LOSS_KEYS}
        self.lpips = None
        self.resnet = None
        if self.w["lpips"] > 0:
            import lpips

            self.lpips = lpips.LPIPS(net="vgg", verbose=False).eval()
            for p in self.lpips.parameters():
                p.requires_grad_(False)
        if self.w["sem"] > 0 or self.w["task"] > 0:
            self.resnet = _ResNetFeatures()

    def train(self, mode: bool = True):
        super().train(mode)
        for m in (self.lpips, self.resnet):  # frozen networks stay in eval mode
            if m is not None:
                m.eval()
        return self

    def forward(self, x, x_hat, disc: nn.Module | None = None, use_adv: bool = False):
        terms = {}
        if self.w["mse"]:
            terms["mse"] = F.mse_loss(x_hat, x)
        if self.w["l1"]:
            terms["l1"] = F.l1_loss(x_hat, x)
        if self.lpips is not None:
            terms["lpips"] = self.lpips(x_hat * 2 - 1, x * 2 - 1).mean()
        if self.resnet is not None:
            with torch.no_grad():
                f_ref, logit_ref = self.resnet(x)
            f_hat, logit_hat = self.resnet(x_hat)
            if self.w["sem"]:
                terms["sem"] = (1 - F.cosine_similarity(f_hat, f_ref, dim=1)).mean()
            if self.w["task"]:
                terms["task"] = F.kl_div(F.log_softmax(logit_hat, 1), F.log_softmax(logit_ref, 1),
                                         log_target=True, reduction="batchmean")
        if self.w["adv"] and use_adv and disc is not None:
            logits = disc(x_hat)
            terms["adv"] = F.binary_cross_entropy_with_logits(logits, torch.ones_like(logits))
        total = sum(self.w[k] * v for k, v in terms.items())
        return total, {k: float(v.detach()) for k, v in terms.items()}


def discriminator_loss(disc: nn.Module, x, x_hat):
    real, fake = disc(x), disc(x_hat.detach())
    return 0.5 * (F.binary_cross_entropy_with_logits(real, torch.ones_like(real))
                  + F.binary_cross_entropy_with_logits(fake, torch.zeros_like(fake)))
