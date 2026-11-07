"""System A: separate source coding + 5G-NR LDPC + QAM.

Source codecs
    JpegCodec        Pillow JPEG, quality 1..95
    CompressAICodec  pretrained learned codec bmshj2018-hyperprior, quality 1..8
    H264Codec        libx264 via ffmpeg, one closed GOP per call (video only)
Each codec picks the best quality whose bitstream fits a bit budget B.

Channel coding: link-level abstraction
    1. ``bler_table`` simulates, with Sionna (5G LDPC encoder/BP decoder, QAM mapper and APP
       demapper) and the shared AWGN function of p07.comm.channel, the block error rate
       BLER(MCS, SNR) of one 6144-bit codeword.
    2. A transmission of n codewords succeeds iff no codeword fails. Codeword errors are
       independent on a memoryless channel, so P(success) = (1 - BLER)^n, and each channel
       realisation draws success ~ Bernoulli(P(success)).
    A lost bitstream is concealed (mean image for still images, last delivered frame for
    video). Decoding a corrupted JPEG/H.264 stream is not attempted.
"""

from __future__ import annotations

import csv
import io
import math
import subprocess
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from p07.comm.channel import awgn, noise_variance
from p07.comm.rate import CODEWORD_BITS, MCS_TABLE
from p07.metrics import IMAGENET_MEAN


def to_pil(x: torch.Tensor) -> Image.Image:
    arr = (x.clamp(0, 1) * 255 + 0.5).byte().permute(1, 2, 0).cpu().numpy()
    return Image.fromarray(arr)


def to_tensor(img: Image.Image) -> torch.Tensor:
    return torch.from_numpy(np.asarray(img.convert("RGB")).copy()).permute(2, 0, 1).float() / 255


def mean_image(like: torch.Tensor) -> torch.Tensor:
    """Concealment for a lost still image: constant ImageNet mean colour."""
    return torch.tensor(IMAGENET_MEAN).view(3, 1, 1).expand_as(like).clone()


# ----------------------------------------------------------------------------- source codecs
class JpegCodec:
    name = "jpeg"
    qualities = list(range(1, 96))

    def __init__(self):
        self._sizes: dict[str, list[int]] = {}

    @staticmethod
    def _encode(x: torch.Tensor, q: int) -> bytes:
        buf = io.BytesIO()
        to_pil(x).save(buf, "JPEG", quality=q, optimize=True)
        return buf.getvalue()

    def fit(self, key: str, x: torch.Tensor, budget_bits: int):
        """Highest quality whose file fits the budget -> (quality, bits) or None."""
        if key not in self._sizes:
            self._sizes[key] = [8 * len(self._encode(x, q)) for q in self.qualities]
        fitting = [(q, b) for q, b in zip(self.qualities, self._sizes[key]) if b <= budget_bits]
        return max(fitting) if fitting else None

    def decode(self, key: str, x: torch.Tensor, q: int) -> torch.Tensor:
        return to_tensor(Image.open(io.BytesIO(self._encode(x, q))))


class CompressAICodec:
    name = "bmshj2018-hyperprior"
    qualities = list(range(1, 9))

    def __init__(self, device="cpu"):
        self.device = torch.device(device)
        self._models = {}
        self._bits: dict[tuple[str, int], int] = {}

    def _model(self, q):
        if q not in self._models:
            from compressai.zoo import bmshj2018_hyperprior

            self._models[q] = bmshj2018_hyperprior(quality=q, pretrained=True).eval().to(self.device)
        return self._models[q]

    @torch.no_grad()
    def _compress(self, x, q):
        return self._model(q).compress(x[None].to(self.device))

    def fit(self, key: str, x: torch.Tensor, budget_bits: int):
        best = None
        for q in self.qualities:
            if (key, q) not in self._bits:
                out = self._compress(x, q)
                self._bits[(key, q)] = 8 * sum(len(s[0]) for s in out["strings"])
            if self._bits[(key, q)] <= budget_bits:
                best = (q, self._bits[(key, q)])
        return best

    @torch.no_grad()
    def decode(self, key: str, x: torch.Tensor, q: int) -> torch.Tensor:
        out = self._compress(x, q)
        rec = self._model(q).decompress(out["strings"], out["shape"])["x_hat"]
        return rec[0].clamp(0, 1).cpu()


class H264Codec:
    """libx264, low delay (no B-frames), one closed GOP per call, constant QP search."""

    name = "h264"

    def __init__(self, fps: int = 30, preset: str = "medium"):
        import imageio_ffmpeg

        self.ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        self.fps, self.preset = fps, preset
        self._sizes: dict[tuple[str, int], int] = {}

    def _encode(self, frames: torch.Tensor, qp: int) -> bytes:
        n, _, h, w = frames.shape
        raw = (frames.clamp(0, 1) * 255 + 0.5).byte().permute(0, 2, 3, 1).contiguous().numpy()
        cmd = [self.ffmpeg, "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{w}x{h}", "-r", str(self.fps), "-i", "-", "-c:v", "libx264",
               "-preset", self.preset, "-qp", str(qp), "-pix_fmt", "yuv420p",
               "-x264-params", f"keyint={n}:min-keyint={n}:scenecut=0:bframes=0",
               "-f", "h264", "-"]
        return subprocess.run(cmd, input=raw.tobytes(), capture_output=True, check=True).stdout

    def _decode(self, stream: bytes, shape) -> torch.Tensor:
        n, _, h, w = shape
        cmd = [self.ffmpeg, "-loglevel", "error", "-f", "h264", "-i", "-",
               "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
        out = subprocess.run(cmd, input=stream, capture_output=True, check=True).stdout
        arr = np.frombuffer(out, np.uint8).reshape(n, h, w, 3)
        return torch.from_numpy(arr.copy()).permute(0, 3, 1, 2).float() / 255

    def _size(self, key, frames, qp):
        if (key, qp) not in self._sizes:
            self._sizes[(key, qp)] = 8 * len(self._encode(frames, qp))
        return self._sizes[(key, qp)]

    def fit(self, key: str, frames: torch.Tensor, budget_bits: int):
        """Lowest QP (best quality) whose GOP bitstream fits -> (qp, bits) or None."""
        lo, hi = 0, 51
        if self._size(key, frames, hi) > budget_bits:
            return None
        while lo < hi:  # size decreases with QP
            mid = (lo + hi) // 2
            if self._size(key, frames, mid) <= budget_bits:
                hi = mid
            else:
                lo = mid + 1
        return lo, self._size(key, frames, lo)

    def decode(self, key: str, frames: torch.Tensor, qp: int) -> torch.Tensor:
        return self._decode(self._encode(frames, qp), frames.shape)


# ----------------------------------------------------------------------------- channel coding
def simulate_bler(mcs_name: str, snr_db: float, num_iter: int = 20, batch: int = 100,
                  max_codewords: int = 10_000, min_errors: int = 100, device="cpu",
                  seed: int = 0) -> tuple[float, int, int]:
    """Monte-Carlo block error rate of one LDPC codeword -> (bler, errors, codewords)."""
    from sionna.phy.fec.ldpc import LDPC5GDecoder, LDPC5GEncoder
    from sionna.phy.mapping import Demapper, Mapper

    mcs = MCS_TABLE[mcs_name]
    k = mcs.info_bits_per_codeword
    enc = LDPC5GEncoder(k, CODEWORD_BITS, device=str(device))
    dec = LDPC5GDecoder(enc, num_iter=num_iter, hard_out=True, return_infobits=True,
                        device=str(device))
    kind = "pam" if mcs.bits_per_symbol == 1 else "qam"
    mapper = Mapper(kind, mcs.bits_per_symbol, device=str(device))
    demapper = Demapper("app", kind, mcs.bits_per_symbol, device=str(device))
    gen = torch.Generator(device=device).manual_seed(seed)
    no = noise_variance(snr_db).to(device)
    errors = total = 0
    with torch.no_grad():
        while total < max_codewords and errors < min_errors:
            u = torch.randint(0, 2, (batch, k), generator=gen, device=device).float()
            x = mapper(enc(u))
            y = awgn(x.reshape(batch, -1), snr_db, generator=gen).reshape(x.shape)
            u_hat = dec(demapper(y, no))
            errors += int((u_hat != u).any(dim=1).sum())
            total += batch
    return errors / total, errors, total


def bler_table(mcs_names, snr_grid, cache: Path, device="cpu", num_iter: int = 20,
               max_codewords: int = 10_000) -> dict[tuple[str, float], float]:
    """BLER for every (MCS, SNR), cached in a CSV. Once an SNR shows no error over
    max_codewords, higher SNRs are set to 0 without simulation (BLER is monotone in SNR)."""
    table: dict[tuple[str, float], float] = {}
    if cache.exists():
        with open(cache) as f:
            for row in csv.DictReader(f):
                if int(row["num_iter"]) == num_iter:
                    table[(row["mcs"], float(row["snr_db"]))] = float(row["bler"])
    fields = ["mcs", "snr_db", "bler", "errors", "codewords", "num_iter", "codeword_bits"]
    cache.parent.mkdir(parents=True, exist_ok=True)
    for name in mcs_names:
        floor_reached = False
        for snr in sorted(snr_grid):
            if (name, snr) in table:
                floor_reached = floor_reached or table[(name, snr)] == 0
                continue
            if floor_reached:
                bler, err, tot = 0.0, 0, 0
            else:
                bler, err, tot = simulate_bler(name, snr, num_iter, max_codewords=max_codewords,
                                               device=device)
                floor_reached = err == 0
                print(f"  BLER {name:10s} SNR={snr:6.2f} dB: {bler:.4g} ({err}/{tot})", flush=True)
            table[(name, snr)] = bler
            new_file = not cache.exists()
            with open(cache, "a", newline="") as f:  # appended at once: interrupted runs resume
                w = csv.DictWriter(f, fieldnames=fields)
                if new_file:
                    w.writeheader()
                w.writerow({"mcs": name, "snr_db": snr, "bler": bler, "errors": err,
                            "codewords": tot, "num_iter": num_iter, "codeword_bits": CODEWORD_BITS})
    return table


def success_probability(bler: float, n_codewords: int) -> float:
    if n_codewords == 0:
        return 0.0
    return math.exp(n_codewords * math.log1p(-bler)) if bler < 1 else 0.0
