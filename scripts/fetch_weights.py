"""Download every pretrained network once (useful before a long unattended queue, or to fill the
cache on a machine with internet access before copying ~/.cache to an offline GPU node).

    python scripts/fetch_weights.py              # loss + metric networks (~1.3 GB)
    python scripts/fetch_weights.py --compressai # + the 8 CompressAI codecs of system A

Caches: ~/.cache/torch/hub/checkpoints (torchvision, CompressAI), ~/.cache/huggingface (CLIP).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--compressai", action="store_true")
    args = ap.parse_args()

    from p07.losses import Objective
    from p07.metrics import MetricSuite

    print("training-loss networks: LPIPS-VGG16, ResNet-50", flush=True)
    Objective({"lpips": 1.0, "sem": 1.0})
    print("metric networks: LPIPS-AlexNet, ConvNeXt-Tiny, CLIP ViT-B/32", flush=True)
    MetricSuite("full")
    if args.compressai:
        from compressai.zoo import bmshj2018_hyperprior

        for q in range(1, 9):
            print(f"CompressAI bmshj2018-hyperprior quality {q}", flush=True)
            bmshj2018_hyperprior(quality=q, pretrained=True)
    print("all weights cached")


if __name__ == "__main__":
    main()
