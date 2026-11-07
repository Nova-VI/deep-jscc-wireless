"""Datasets. Folder layout produced by scripts/prepare_data.py:

data/kodak/kodim01.png ... kodim24.png            image test set (never used for training)
data/div2k/train_tiles/*.png, valid_tiles/*.png    384x384 tiles of DIV2K (training/validation)
data/cifar10/                                      torchvision CIFAR-10 (prototyping only)
data/uvg/<Clip>/<fps>fps/frame_0000.png ...        960x512 RGB frames of UVG clips
"""

from __future__ import annotations

import random
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import functional as TF

IMAGE_EXT = {".png", ".jpg", ".jpeg", ".bmp"}


def list_images(root: str | Path) -> list[Path]:
    files = sorted(p for p in Path(root).rglob("*") if p.suffix.lower() in IMAGE_EXT)
    if not files:
        raise FileNotFoundError(f"no images under {root} (run scripts/prepare_data.py)")
    return files


def load_image(path: str | Path) -> torch.Tensor:
    """(3, H, W) float tensor in [0, 1]."""
    with Image.open(path) as im:
        return TF.to_tensor(im.convert("RGB"))


class CropDataset(Dataset):
    """Random (train) or centre (validation) crops of a folder of images."""

    def __init__(self, root, crop: int, train: bool = True, limit: int | None = None):
        self.files = list_images(root)[:limit]
        self.crop, self.train = crop, train

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        x = load_image(self.files[i])
        h, w = x.shape[-2:]
        if h < self.crop or w < self.crop:
            x = TF.resize(x, [max(self.crop, h), max(self.crop, w)], antialias=True)
            h, w = x.shape[-2:]
        if self.train:
            top, left = random.randint(0, h - self.crop), random.randint(0, w - self.crop)
            x = x[:, top:top + self.crop, left:left + self.crop]
            if random.random() < 0.5:
                x = x.flip(-1)
            return x
        return TF.center_crop(x, [self.crop, self.crop])


class CIFAR10Images(Dataset):
    """CIFAR-10 images only (labels unused), with random horizontal flips for training."""

    def __init__(self, root, train: bool = True, limit: int | None = None):
        from torchvision.datasets import CIFAR10

        self.ds = CIFAR10(root, train=train, download=True)
        self.n = len(self.ds) if limit is None else min(limit, len(self.ds))
        self.train = train

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        x = TF.to_tensor(self.ds[i][0])
        if self.train and random.random() < 0.5:
            x = x.flip(-1)
        return x


class NamedImages(Dataset):
    """Full-size test images with their names (Kodak, or the frames of a video clip)."""

    def __init__(self, root, limit: int | None = None):
        self.files = list_images(root)[:limit]

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        return self.files[i].stem, load_image(self.files[i])


def build_datasets(cfg: dict):
    d = cfg["data"]
    root = Path(d.get("root", "data"))
    if d["train"] == "cifar10":
        return (CIFAR10Images(root / "cifar10", True, d.get("train_limit")),
                CIFAR10Images(root / "cifar10", False, d.get("val_limit", 512)))
    train_dir = root / d.get("train_dir", "div2k/train_tiles")
    val_dir = root / d.get("val_dir", "div2k/valid_tiles")
    return (CropDataset(train_dir, d["crop"], True, d.get("train_limit")),
            CropDataset(val_dir, d["crop"], False, d.get("val_limit", 64)))
