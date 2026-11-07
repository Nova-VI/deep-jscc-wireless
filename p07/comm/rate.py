"""Rate bookkeeping.

rho = k / n, with n = 3 H W source values and k complex channel uses.
A fully convolutional encoder with `stages` stride-2 layers (s = 2**stages) and c real output
channels gives k = (H/s)(W/s)(c/2), hence rho = c / (6 s^2).
For the separate chain, an MCS (code rate R_c, M-QAM) gives B = k R_c log2(M) information bits.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction

#: Coded bits per LDPC codeword (5G NR LDPC with rate matching, as in the DVST default).
CODEWORD_BITS = 6144


@dataclass(frozen=True)
class MCS:
    name: str
    bits_per_symbol: int
    code_rate: Fraction

    @property
    def info_bits_per_codeword(self) -> int:
        return int(CODEWORD_BITS * self.code_rate)

    @property
    def spectral_efficiency(self) -> float:
        return self.bits_per_symbol * float(self.code_rate)


MCS_TABLE = {m.name: m for m in [
    MCS("bpsk-1/2", 1, Fraction(1, 2)),
    MCS("qpsk-1/2", 2, Fraction(1, 2)),
    MCS("qpsk-3/4", 2, Fraction(3, 4)),
    MCS("16qam-1/2", 4, Fraction(1, 2)),
    MCS("16qam-3/4", 4, Fraction(3, 4)),
    MCS("64qam-3/4", 6, Fraction(3, 4)),
]}


def parse_rho(rho) -> Fraction:
    """'1/12', 0.0833.., Fraction -> Fraction (limited denominator)."""
    if isinstance(rho, Fraction):
        return rho
    if isinstance(rho, str):
        return Fraction(rho)
    return Fraction(rho).limit_denominator(10_000)


def rho_tag(rho) -> str:
    """Fraction(1, 12) -> '1-12' (file-name friendly)."""
    r = parse_rho(rho)
    return f"{r.numerator}-{r.denominator}"


def latent_channels(rho, stages: int) -> int:
    """Number of real output channels c of the encoder for a target rho."""
    c = 6 * 4**stages * parse_rho(rho)
    if c.denominator != 1 or c.numerator % 2:
        raise ValueError(f"rho={rho} with {stages} stages gives c={c}; need an even integer")
    return int(c)


def channel_uses(height: int, width: int, rho) -> int:
    """k = rho * 3 H W complex channel uses for one image/frame."""
    k = parse_rho(rho) * 3 * height * width
    if k.denominator != 1:
        raise ValueError(f"rho={rho} does not give an integer k for {height}x{width}")
    return int(k)


def model_rho(height: int, width: int, latent_shape) -> Fraction:
    """Actual rho of a JSCC model from its latent shape (C, H', W')."""
    real_values = math.prod(latent_shape)
    return Fraction(real_values, 2 * 3 * height * width)


def mcs_budget(k: int, mcs: MCS) -> tuple[int, int]:
    """(number of LDPC codewords, information bits) that fit in k channel uses."""
    n_codewords = (k * mcs.bits_per_symbol) // CODEWORD_BITS
    return n_codewords, n_codewords * mcs.info_bits_per_codeword


def capacity_bits(k: int, snr_db: float) -> int:
    """Ideal separate chain: k log2(1 + SNR) bits, error-free (upper bound)."""
    return int(k * math.log2(1 + 10 ** (snr_db / 10)))
