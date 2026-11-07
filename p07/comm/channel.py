"""Shared channel model.

Every system (separate chain, deep JSCC, semantic JSCC) goes through these functions so that
the SNR definition is identical everywhere:

    SNR_dB = 10 log10(P / sigma^2),  P = average power per *complex* symbol (P = 1 here),
    n ~ CN(0, sigma^2)  ->  real and imaginary parts each have variance sigma^2 / 2.
"""

from __future__ import annotations

import torch
from torch import nn


def to_complex(z: torch.Tensor) -> torch.Tensor:
    """(B, ...) real tensor -> (B, k) complex tensor; consecutive real pairs form one symbol."""
    flat = z.reshape(z.shape[0], -1)
    if flat.shape[1] % 2:
        raise ValueError(f"need an even number of real values per sample, got {flat.shape[1]}")
    flat = flat.reshape(z.shape[0], -1, 2)
    return torch.complex(flat[..., 0].float(), flat[..., 1].float())


def to_real(x: torch.Tensor, shape: torch.Size) -> torch.Tensor:
    """Inverse of :func:`to_complex`."""
    return torch.stack([x.real, x.imag], dim=-1).reshape(shape)


def power_normalize(x: torch.Tensor, power: float = 1.0) -> torch.Tensor:
    """Scale every sample so that (1/k) sum_i |x_i|^2 = power (average power constraint)."""
    k = x.shape[1]
    energy = x.abs().pow(2).sum(dim=1, keepdim=True).clamp_min(1e-12)
    return x * torch.sqrt(k * power / energy)


def noise_variance(snr_db: torch.Tensor | float, power: float = 1.0) -> torch.Tensor:
    snr_db = torch.as_tensor(snr_db, dtype=torch.float32)
    return power * 10.0 ** (-snr_db / 10.0)


def _snr_column(snr_db, batch: int, device) -> torch.Tensor:
    snr = torch.as_tensor(snr_db, dtype=torch.float32, device=device).reshape(-1, 1)
    if snr.shape[0] not in (1, batch):
        raise ValueError(f"snr_db must be a scalar or have one value per sample ({batch})")
    return snr


def complex_gaussian(shape, device, generator: torch.Generator | None = None) -> torch.Tensor:
    """CN(0, 1) samples: real and imaginary parts are N(0, 1/2)."""
    re = torch.randn(shape, device=device, generator=generator)
    im = torch.randn(shape, device=device, generator=generator)
    return torch.complex(re, im) / 2**0.5


def awgn(x: torch.Tensor, snr_db, power: float = 1.0,
         generator: torch.Generator | None = None) -> torch.Tensor:
    """y = x + n with n ~ CN(0, sigma^2), sigma^2 = power * 10^(-SNR/10). x: (B, k) complex."""
    sigma2 = noise_variance(_snr_column(snr_db, x.shape[0], x.device), power)
    return x + torch.sqrt(sigma2) * complex_gaussian(x.shape, x.device, generator)


def rayleigh(x: torch.Tensor, snr_db, power: float = 1.0, fading: str = "block",
             equalizer: str = "mmse", generator: torch.Generator | None = None) -> torch.Tensor:
    """y = h * x + n with h ~ CN(0, 1), perfect CSI at the receiver, then equalisation.

    fading="block": one coefficient per sample (slow fading, causes outages);
    fading="fast": one coefficient per symbol.
    """
    batch, k = x.shape
    h_shape = (batch, 1) if fading == "block" else (batch, k)
    h = complex_gaussian(h_shape, x.device, generator)
    sigma2 = noise_variance(_snr_column(snr_db, batch, x.device), power)
    y = h * x + torch.sqrt(sigma2) * complex_gaussian(x.shape, x.device, generator)
    if equalizer == "zf":
        return y / h
    return h.conj() * y / (h.abs().pow(2) + sigma2)


class Channel(nn.Module):
    """Differentiable channel layer: power normalisation + AWGN or Rayleigh.

    Input and output are real tensors of the same shape (any shape with an even number of
    values per sample). ``last_power`` stores the measured average symbol power of the
    last batch (sanity check logged during training).
    """

    def __init__(self, kind: str = "awgn", power: float = 1.0, fading: str = "block",
                 equalizer: str = "mmse"):
        super().__init__()
        if kind not in ("awgn", "rayleigh", "none"):
            raise ValueError(f"unknown channel {kind}")
        self.kind, self.power, self.fading, self.equalizer = kind, power, fading, equalizer
        self.last_power = float("nan")

    def forward(self, z: torch.Tensor, snr_db, generator: torch.Generator | None = None):
        x = power_normalize(to_complex(z), self.power)
        self.last_power = x.detach().abs().pow(2).mean().item()
        if self.kind == "awgn":
            y = awgn(x, snr_db, self.power, generator)
        elif self.kind == "rayleigh":
            y = rayleigh(x, snr_db, self.power, self.fading, self.equalizer, generator)
        else:
            y = x
        return to_real(y, z.shape).to(z.dtype)


def sample_snr(spec, batch: int, device) -> torch.Tensor:
    """Training SNR: a number (fixed SNR) or [low, high] (uniform per sample)."""
    if isinstance(spec, (list, tuple)):
        low, high = float(spec[0]), float(spec[1])
        return torch.empty(batch, device=device).uniform_(low, high)
    return torch.full((batch,), float(spec), device=device)
