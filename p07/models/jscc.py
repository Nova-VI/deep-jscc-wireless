"""Deep JSCC encoder/decoder used by system B (syntactic, MSE) and system C (semantic loss).

C starts from B with the same architecture and receives additional fine-tuning.

Encoder: `stages` x [Conv5x5 stride 2 -> GDN -> ResBlock] -> Conv3x3 to c channels.
Decoder: Conv3x3 -> `stages` x [ResBlock -> ConvT5x5 stride 2 -> IGDN] -> sigmoid.
With s = 2**stages, the bandwidth ratio is rho = c / (6 s^2) (see p07.comm.rate).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from p07.comm.channel import Channel
from p07.comm.rate import latent_channels


class GDN(nn.Module):
    """Generalised divisive normalisation (Ballé et al. 2017); inverse=True gives IGDN."""

    def __init__(self, channels: int, inverse: bool = False, beta_min: float = 1e-6,
                 gamma_init: float = 0.1):
        super().__init__()
        self.inverse, self.beta_min = inverse, beta_min
        self.beta = nn.Parameter(torch.ones(channels))
        self.gamma = nn.Parameter(gamma_init * torch.eye(channels))

    def forward(self, x):
        beta = self.beta.abs() + self.beta_min
        gamma = self.gamma.abs()[:, :, None, None]
        norm = torch.sqrt(F.conv2d(x * x, gamma, beta))
        return x * norm if self.inverse else x / norm


def _act(kind: str, channels: int, inverse: bool) -> nn.Module:
    if kind == "gdn":
        return GDN(channels, inverse=inverse)
    if kind == "prelu":
        return nn.PReLU(channels)
    raise ValueError(f"unknown activation {kind}")


class ResBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(channels, channels, 3, 1, 1), nn.PReLU(channels),
            nn.Conv2d(channels, channels, 3, 1, 1))

    def forward(self, x):
        return x + self.body(x)


class Encoder(nn.Module):
    def __init__(self, stages: int, width: int, latent: int, act: str = "gdn"):
        super().__init__()
        layers, in_ch = [], 3
        for _ in range(stages):
            layers += [nn.Conv2d(in_ch, width, 5, 2, 2), _act(act, width, False), ResBlock(width)]
            in_ch = width
        layers.append(nn.Conv2d(width, latent, 3, 1, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class Decoder(nn.Module):
    def __init__(self, stages: int, width: int, latent: int, act: str = "gdn"):
        super().__init__()
        layers = [nn.Conv2d(latent, width, 3, 1, 1), nn.PReLU(width)]
        for i in range(stages):
            last = i == stages - 1
            layers += [ResBlock(width), nn.ConvTranspose2d(width, 3 if last else width, 5, 2, 2, 1)]
            if not last:
                layers.append(_act(act, width, True))
        self.net = nn.Sequential(*layers)

    def forward(self, z):
        return torch.sigmoid(self.net(z))


class JSCC(nn.Module):
    """Encoder -> power-normalised complex symbols -> channel -> decoder."""

    def __init__(self, stages: int, width: int, rho, act: str = "gdn", channel: str = "awgn"):
        super().__init__()
        self.stages = stages
        self.latent = latent_channels(rho, stages)
        self.encoder = Encoder(stages, width, self.latent, act)
        self.decoder = Decoder(stages, width, self.latent, act)
        self.channel = Channel(channel)

    def check_size(self, x):
        s = 2**self.stages
        if x.shape[-1] % s or x.shape[-2] % s:
            raise ValueError(f"image size {tuple(x.shape[-2:])} must be a multiple of {s}")

    def forward(self, x, snr_db, generator: torch.Generator | None = None):
        self.check_size(x)
        z = self.encoder(x)
        return self.decoder(self.channel(z, snr_db, generator))


def build_model(cfg: dict) -> JSCC:
    m = cfg["model"]
    return JSCC(stages=m["stages"], width=m["width"], rho=cfg["rho"], act=m.get("act", "gdn"),
                channel=cfg["channel"]["kind"])
