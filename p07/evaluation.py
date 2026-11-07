"""Shared result schema and helpers for every evaluation script.

One CSV row = one (system, rate, item [, frame], test SNR, channel realisation).
All systems (A separate chain, B deep JSCC, C semantic JSCC) write the same columns, so the
plotting script can compare them directly.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np

from p07.comm.rate import parse_rho
from p07.metrics import FULL_KEYS

META_KEYS = ("system", "method", "run", "rho", "rho_value", "snr_train", "mcs", "channel",
             "dataset", "item", "frame", "snr_test", "realization", "success", "bpp")
COLUMNS = META_KEYS + FULL_KEYS


def parse_grid(spec: str) -> list[float]:
    """'-5:25:1' -> [-5, -4, ..., 25]; '1,7,13' -> [1, 7, 13]."""
    if ":" in spec:
        lo, hi, step = (float(v) for v in spec.split(":"))
        return [round(v, 3) for v in np.arange(lo, hi + step / 2, step)]
    return [float(v) for v in spec.split(",")]


def meta(system: str, method: str, run: str, rho, snr_train: str = "", mcs: str = "",
         channel: str = "awgn", dataset: str = "kodak") -> dict:
    r = parse_rho(rho)
    return {"system": system, "method": method, "run": run, "rho": f"{r.numerator}/{r.denominator}",
            "rho_value": float(r), "snr_train": snr_train, "mcs": mcs, "channel": channel,
            "dataset": dataset}


def noise_seed(*parts) -> int:
    """Deterministic seed from (item index, frame, SNR, ...): every system sees the same
    noise realisation index for the same test point."""
    seed = 0
    for p in parts:
        seed = (seed * 1_000_003 + int(round(float(p) * 100))) % (2**31 - 1)
    return seed


class RowWriter:
    """Write rows with the shared schema (missing metrics -> NaN) to `<path>.part`; the file
    is renamed to `<path>` by close(), so an existing CSV always means a finished evaluation."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.tmp = self.path.with_name(self.path.name + ".part")
        self._fh = open(self.tmp, "w", newline="")
        self._w = csv.DictWriter(self._fh, fieldnames=COLUMNS, extrasaction="ignore")
        self._w.writeheader()

    def write(self, base: dict, metrics: dict, **extra):
        row = {k: math.nan for k in FULL_KEYS}
        row.update(base)
        row.update(metrics)
        row.update(extra)
        self._w.writerow(row)

    def close(self):
        self._fh.close()
        self.tmp.replace(self.path)
