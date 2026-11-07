"""Evaluation metrics.

Pixel fidelity : PSNR, SSIM, MS-SSIM (images in [0, 1], 8-bit quantised before scoring).
Perceptual     : LPIPS with the AlexNet backbone (the training loss uses LPIPS-VGG).
Semantic       : agreement of a frozen ImageNet classifier (ConvNeXt-Tiny) between the
                 original and the reconstruction (top-1 agreement, top-5 agreement, KL),
                 and the cosine similarity of CLIP ViT-B/32 image embeddings.
The semantic networks are deliberately *different* from the ones used in the training loss
(VGG-16 for LPIPS, ResNet-50 for the semantic/task terms), to avoid circular evaluation.

level="basic" computes only PSNR/SSIM/MS-SSIM (no network downloads, fast on CPU).
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from pytorch_msssim import ms_ssim, ssim

PSNR_CAP = 99.0  # dB, reported when the reconstruction is bit-exact
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)

BASIC_KEYS = ("psnr", "ssim", "msssim")
FULL_KEYS = BASIC_KEYS + ("lpips", "cls_top1_agree", "cls_top5_agree", "cls_kl", "clip_cos")


def quantize(x: torch.Tensor) -> torch.Tensor:
    return (x.clamp(0, 1) * 255).round() / 255


def psnr(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    mse = (x - y).pow(2).flatten(1).mean(1)
    out = 10 * torch.log10(1.0 / mse.clamp_min(1e-20))
    return out.clamp(max=PSNR_CAP)


def _normalize(x, mean, std):
    m = torch.tensor(mean, device=x.device).view(1, 3, 1, 1)
    s = torch.tensor(std, device=x.device).view(1, 3, 1, 1)
    return (x - m) / s


def _resize_short(x: torch.Tensor, size: int) -> torch.Tensor:
    h, w = x.shape[-2:]
    scale = size / min(h, w)
    return F.interpolate(x, size=(round(h * scale), round(w * scale)), mode="bicubic",
                         align_corners=False, antialias=True).clamp(0, 1)


def _center_crop(x: torch.Tensor, size: int) -> torch.Tensor:
    h, w = x.shape[-2:]
    top, left = (h - size) // 2, (w - size) // 2
    return x[..., top:top + size, left:left + size]


class MetricSuite:
    def __init__(self, level: str = "full", device: str | torch.device = "cpu"):
        if level not in ("basic", "full"):
            raise ValueError(level)
        self.level, self.device = level, torch.device(device)
        self.keys = FULL_KEYS if level == "full" else BASIC_KEYS
        if level == "full":
            import lpips
            import open_clip
            from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny

            self.lpips = lpips.LPIPS(net="alex", verbose=False).to(self.device).eval()
            self.classifier = convnext_tiny(weights=ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
            self.classifier = self.classifier.to(self.device).eval()
            # OpenAI weights were trained with QuickGELU activations
            clip, _, _ = open_clip.create_model_and_transforms("ViT-B-32-quickgelu", pretrained="openai")
            self.clip = clip.to(self.device).eval()

    # -- semantic features ---------------------------------------------------------------
    def _logits(self, x):
        return self.classifier(_normalize(_resize_short(x, 224), IMAGENET_MEAN, IMAGENET_STD))

    def _clip(self, x):
        x = _center_crop(_resize_short(x, 224), 224)
        return F.normalize(self.clip.encode_image(_normalize(x, CLIP_MEAN, CLIP_STD)), dim=-1)

    @torch.no_grad()
    def reference(self, x: torch.Tensor) -> dict:
        """Features of the original images; compute once and reuse for every SNR/realisation."""
        x = x.to(self.device)
        if self.level == "basic":
            return {}
        return {"logits": self._logits(x), "clip": self._clip(x)}

    @torch.no_grad()
    def compare(self, x: torch.Tensor, x_hat: torch.Tensor, ref: dict | None = None) -> list[dict]:
        """Per-image metrics between originals x and reconstructions x_hat, both (B,3,H,W)."""
        x = quantize(x.to(self.device).float())
        x_hat = quantize(x_hat.to(self.device).float())
        out = {"psnr": psnr(x, x_hat),
               "ssim": ssim(x, x_hat, data_range=1.0, size_average=False)}
        if min(x.shape[-2:]) > 160:  # MS-SSIM needs 5 scales of an 11x11 window
            out["msssim"] = ms_ssim(x, x_hat, data_range=1.0, size_average=False)
        else:
            out["msssim"] = torch.full_like(out["psnr"], math.nan)
        if self.level == "full":
            ref = ref if ref is not None else self.reference(x)
            out["lpips"] = self.lpips(x * 2 - 1, x_hat * 2 - 1).flatten()
            logits_hat = self._logits(x_hat)
            top1_ref = ref["logits"].argmax(1)
            out["cls_top1_agree"] = (logits_hat.argmax(1) == top1_ref).float()
            top5_hat = logits_hat.topk(5, dim=1).indices
            out["cls_top5_agree"] = (top5_hat == top1_ref[:, None]).any(1).float()
            out["cls_kl"] = F.kl_div(F.log_softmax(logits_hat, 1), F.log_softmax(ref["logits"], 1),
                                     log_target=True, reduction="none").sum(1)
            out["clip_cos"] = (self._clip(x_hat) * ref["clip"]).sum(1)
        rows = []
        for i in range(x.shape[0]):
            rows.append({k: float(out[k][i]) for k in self.keys})
        return rows
