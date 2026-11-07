"""End-to-end smoke test of the whole pipeline with tiny settings (runs on CPU in minutes).

    python scripts/smoke_test.py            # full metrics (downloads the pretrained networks)
    python scripts/smoke_test.py --basic    # PSNR/SSIM only, no pretrained metric networks
    python scripts/smoke_test.py --device cuda

It trains B and C for a few steps (C with every loss term, including adversarial and task),
checks resume/skip, evaluates on 2 Kodak images and on a synthetic clip built from Kodak,
runs system A (JPEG + LDPC/QAM, H.264) with a short BLER simulation, and draws the plots.
Everything is written under a temporary directory (printed at the end); the real runs/ and
results/ folders are not touched. Requires data/kodak (python scripts/prepare_data.py kodak).
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

TINY = ["data.train_dir=kodak", "data.val_dir=kodak", "data.crop=128", "data.val_limit=2",
        "train.steps=4", "train.grad_accum_steps=1", "train.batch_size=2", "train.num_workers=0", "train.log_every=2",
        "train.val_every=2", "train.ckpt_every=2"]


def run(stage: str, args: list[str], results: dict):
    t0 = time.time()
    proc = subprocess.run([sys.executable, *args], cwd=ROOT, capture_output=True, text=True)
    ok = proc.returncode == 0
    results.append((stage, ok, time.time() - t0))
    print(f"[{'PASS' if ok else 'FAIL'}] {stage} ({time.time() - t0:.0f} s)", flush=True)
    if not ok:
        print(proc.stdout[-3000:], proc.stderr[-3000:], sep="\n")
    return proc


def make_clip(dst: Path, frames: int = 4):
    from PIL import Image

    img = Image.open(ROOT / "data" / "kodak" / "kodim23.png").convert("RGB").resize((1200, 800))
    out = dst / "uvg" / "Synthetic" / "30fps"
    out.mkdir(parents=True, exist_ok=True)
    for t in range(frames):
        img.crop((50 + 5 * t, 100 + 2 * t, 50 + 5 * t + 960, 100 + 2 * t + 512)).save(
            out / f"frame_{t:04d}.png")
    return dst / "uvg"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--basic", action="store_true", help="skip the pretrained metric networks")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    if not (ROOT / "data" / "kodak" / "kodim24.png").exists():
        sys.exit("data/kodak missing: run  python scripts/prepare_data.py kodak")

    tmp = Path(tempfile.mkdtemp(prefix="p07_smoke_"))
    runs, res = tmp / "runs", tmp / "results"
    metrics = "basic" if args.basic else "full"
    dev = ["--device", args.device]
    results: list = []

    run("channel sanity", ["-c", (
        "import sys; sys.path.insert(0, '.'); import math, torch;"
        "from p07.comm.channel import awgn, power_normalize, to_complex;"
        "x = power_normalize(to_complex(torch.randn(2, 400000)));"
        "y = awgn(x, 10.0); m = 10*math.log10(x.abs().pow(2).mean()/(y-x).abs().pow(2).mean());"
        "assert abs(m - 10) < 0.05, m")], results)
    train = ["scripts/train.py", "--runs-dir", str(runs), *dev]
    tiny = [a for s in TINY for a in ("--set", s)]
    run("train B (MSE)", [*train, "--config", "configs/runs/B_r1-24_s7.yaml", *tiny], results)
    c_loss = "loss={l1: 1.0, lpips: 1.0, sem: 0.1, task: 0.5, adv: 0.05}"
    run("train C (all loss terms, warm start from B)",
        [*train, "--config", "configs/runs/C_r1-24_s7.yaml", *tiny, "--set", c_loss], results)
    p = run("skip finished run", [*train, "--config", "configs/runs/B_r1-24_s7.yaml", *tiny], results)
    if "[skip]" not in p.stdout:
        results[-1] = ("skip finished run", False, 0)
        print("[FAIL] finished run was not skipped")

    ev = ["scripts/evaluate_learned.py", str(runs / "B_r1-24_s7"), str(runs / "C_r1-24_s7"),
          "--out", str(res), "--metrics", metrics, *dev]
    run("evaluate B, C on Kodak", [*ev, "--dataset", "kodak", "--limit", "2", "--snr", "1,7",
                                   "--realizations", "2", "--examples", "kodim01",
                                   "--example-snr", "1,7"], results)
    uvg = make_clip(tmp / "data")
    run("evaluate B, C on a video clip", [*ev, "--dataset", "uvg", "--uvg", str(uvg), "--snr", "1,7",
                                          "--realizations", "1", "--batch", "4",
                                          "--save-video-snr", "1"], results)
    sep = ["scripts/run_separate.py", "--out", str(res), "--metrics", metrics, "--rhos", "1/24",
           "--mcs", "qpsk-1/2,16qam-3/4", "--snr", "1,7", "--max-codewords", "200", *dev]
    run("system A on Kodak (JPEG)", [*sep, "--dataset", "kodak", "--limit", "2",
                                      "--realizations", "2"], results)
    run("system A on video (JPEG, H.264)", [*sep, "--dataset", "uvg", "--uvg", str(uvg),
                                            "--codecs", "jpeg,h264", "--gop", "2",
                                            "--realizations", "1", "--no-capacity"], results)
    run("plots", ["scripts/make_plots.py", "--results", str(res), "--runs", str(runs)], results)
    figures = sorted(p.name for p in (res / "figures").glob("*.png"))
    print(f"\nfigures: {', '.join(figures)}")
    failed = [s for s, ok, _ in results if not ok]
    print(f"\n{len(results) - len(failed)}/{len(results)} stages passed; outputs in {tmp}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
