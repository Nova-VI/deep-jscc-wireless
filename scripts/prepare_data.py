"""Download and prepare the datasets.

    python scripts/prepare_data.py kodak            # 24 PNG test images            (~15 MB)
    python scripts/prepare_data.py cifar10          # prototyping only              (~170 MB)
    python scripts/prepare_data.py div2k            # training set, 384x384 tiles   (~3.8 GB download)
    python scripts/prepare_data.py uvg [--clips Beauty,Jockey] [--frames 96]
                                                    # UVG 1080p clips -> 960x512 RGB PNG frames
                                                    # (0.4-0.9 GB download per clip)

UVG frames are written for two frame rates: 120fps (first N frames) and 30fps (every 4th
frame, first N of them). Frames are converted from 8-bit YUV 4:2:0 (BT.709, limited range):
luma is averaged 2x2 to the chroma resolution (960x540), converted to RGB, then the central
512 rows are kept (960x512, a multiple of 16 as required by the JSCC models).
With --full-res the frames are 1920x1024 instead (chroma upsampled, central 1024 rows).
"""

from __future__ import annotations

import argparse
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
KODAK_URL = "http://r0k.us/graphics/kodak/kodak/kodim{:02d}.png"
DIV2K_URL = "https://data.vision.ee.ethz.ch/cvl/DIV2K/{}.zip"
UVG_URL = "https://ultravideo.fi/video/{}_1920x1080_120fps_420_8bit_YUV_RAW.7z"
UVG_CLIPS = ["Beauty", "Bosphorus", "HoneyBee", "Jockey", "ReadySetGo", "ShakeNDry", "YachtRide"]


def download(url: str, dest: Path) -> Path:
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"downloading {url}", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length", 0))
        done = 0
        while chunk := r.read(1 << 20):
            f.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r  {done / 2**20:8.1f} / {total / 2**20:.1f} MiB", end="", flush=True)
    print()
    tmp.rename(dest)
    return dest


def prepare_kodak(_args):
    for i in range(1, 25):
        download(KODAK_URL.format(i), DATA / "kodak" / f"kodim{i:02d}.png")
    print(f"Kodak ready in {DATA / 'kodak'}")


def prepare_cifar10(_args):
    from torchvision.datasets import CIFAR10

    CIFAR10(DATA / "cifar10", train=True, download=True)
    CIFAR10(DATA / "cifar10", train=False, download=True)


def tile_folder(src: Path, dst: Path, tile: int) -> int:
    dst.mkdir(parents=True, exist_ok=True)
    count = 0
    for path in sorted(src.glob("*.png")):
        with Image.open(path) as im:
            im = im.convert("RGB")
            w, h = im.size
            for top in range(0, h - tile + 1, tile):
                for left in range(0, w - tile + 1, tile):
                    im.crop((left, top, left + tile, top + tile)).save(
                        dst / f"{path.stem}_{top:04d}_{left:04d}.png")
                    count += 1
    return count


def prepare_div2k(args):
    for split, name in (("train", "DIV2K_train_HR"), ("valid", "DIV2K_valid_HR")):
        out = DATA / "div2k" / f"{split}_tiles"
        if out.exists() and any(out.iterdir()):
            print(f"{out} exists, skipping")
            continue
        archive = download(DIV2K_URL.format(name), DATA / "div2k" / f"{name}.zip")
        with zipfile.ZipFile(archive) as z:
            z.extractall(DATA / "div2k")
        n = tile_folder(DATA / "div2k" / name, out, args.tile)
        print(f"{split}: {n} tiles of {args.tile}x{args.tile} in {out}")
        if not args.keep:
            shutil.rmtree(DATA / "div2k" / name)
            archive.unlink()


def yuv420_to_rgb(y: np.ndarray, u: np.ndarray, v: np.ndarray, full_res: bool) -> np.ndarray:
    """8-bit BT.709 limited-range YUV 4:2:0 -> uint8 RGB."""
    y = y.astype(np.float32)
    if full_res:
        u = u.repeat(2, 0).repeat(2, 1)
        v = v.repeat(2, 0).repeat(2, 1)
    else:  # average luma 2x2 to the chroma grid
        y = y.reshape(y.shape[0] // 2, 2, y.shape[1] // 2, 2).mean(axis=(1, 3))
    yy = (y - 16) / 219
    cb = (u.astype(np.float32) - 128) / 224
    cr = (v.astype(np.float32) - 128) / 224
    rgb = np.stack([yy + 1.5748 * cr, yy - 0.1873 * cb - 0.4681 * cr, yy + 1.8556 * cb], -1)
    return (rgb.clip(0, 1) * 255 + 0.5).astype(np.uint8)


def prepare_uvg(args):
    import py7zr

    width, height = 1920, 1080
    frame_bytes = width * height * 3 // 2
    clips = args.clips.split(",") if args.clips else UVG_CLIPS
    for clip in clips:
        clip_dir = DATA / "uvg" / clip
        if all((clip_dir / f"{fps}fps").is_dir() for fps in (120, 30)) and not args.force:
            print(f"{clip}: already prepared")
            continue
        archive = download(UVG_URL.format(clip), DATA / "uvg" / "archives" / f"{clip}.7z")
        tmp = DATA / "uvg" / "tmp" / clip
        with py7zr.SevenZipFile(archive) as z:
            z.extractall(tmp)
        yuv = next(tmp.rglob("*.yuv"))
        n_total = yuv.stat().st_size // frame_bytes
        for fps, step in ((120, 1), (30, 4)):
            out = clip_dir / f"{fps}fps"
            out.mkdir(parents=True, exist_ok=True)
            indices = list(range(0, n_total, step))[: args.frames]
            for i, idx in enumerate(indices):
                raw = np.fromfile(yuv, np.uint8, frame_bytes, offset=idx * frame_bytes)
                y = raw[: width * height].reshape(height, width)
                u = raw[width * height: width * height * 5 // 4].reshape(height // 2, width // 2)
                v = raw[width * height * 5 // 4:].reshape(height // 2, width // 2)
                rgb = yuv420_to_rgb(y, u, v, args.full_res)
                rows = 1024 if args.full_res else 512
                top = (rgb.shape[0] - rows) // 2
                Image.fromarray(rgb[top: top + rows]).save(out / f"frame_{i:04d}.png")
            print(f"{clip}: {len(indices)} frames at {fps} fps -> {out}", flush=True)
        shutil.rmtree(tmp)
        if not args.keep:
            archive.unlink()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=["kodak", "cifar10", "div2k", "uvg"])
    ap.add_argument("--clips", default="", help="UVG clips (default: the 7 classic sequences)")
    ap.add_argument("--frames", type=int, default=96, help="UVG frames kept per frame rate")
    ap.add_argument("--full-res", action="store_true", help="UVG at 1920x1024 instead of 960x512")
    ap.add_argument("--tile", type=int, default=384, help="DIV2K tile size")
    ap.add_argument("--keep", action="store_true", help="keep downloaded archives")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    {"kodak": prepare_kodak, "cifar10": prepare_cifar10, "div2k": prepare_div2k,
     "uvg": prepare_uvg}[args.dataset](args)


if __name__ == "__main__":
    sys.exit(main())
