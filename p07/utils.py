"""Config, seeding, device and checkpoint helpers shared by the scripts."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
import yaml

from p07.models.jscc import JSCC, build_model


def load_config(path: str | Path, overrides: list[str] | None = None) -> dict:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    for item in overrides or []:
        key, value = item.split("=", 1)
        node = cfg
        *parents, leaf = key.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = yaml.safe_load(value)
    return cfg


def save_config(cfg: dict, path: str | Path) -> None:
    with open(path, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def pick_device(name: str | None = None) -> torch.device:
    if name:
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def snr_label(spec) -> str:
    """7 -> '7', [0, 20] -> 'rand0-20' (used in run names and CSV columns)."""
    if isinstance(spec, (list, tuple)):
        return f"rand{spec[0]:g}-{spec[1]:g}"
    return f"{float(spec):g}"


def load_run(run_dir: str | Path, device, which: str = "best") -> tuple[dict, JSCC]:
    """Load a trained run (config + model weights). which = 'best' or 'last'."""
    run_dir = Path(run_dir)
    cfg = load_config(run_dir / "config.yaml")
    ckpt_path = run_dir / f"ckpt_{which}.pt"
    if not ckpt_path.exists():
        ckpt_path = run_dir / "ckpt_last.pt"
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model = build_model(cfg)
    model.load_state_dict(state["model"])
    return cfg, model.to(device).eval()
