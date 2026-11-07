"""Evaluate trained JSCC runs (systems B and C) over a grid of test SNRs.

Images (Kodak):
    python scripts/evaluate_learned.py runs/B_r1-24_s7 runs/C_r1-24_s7 --dataset kodak
Video, frame by frame (UVG clips prepared by scripts/prepare_data.py):
    python scripts/evaluate_learned.py runs/C_r1-24_s7 --dataset uvg --snr=-5:25:2 --realizations 2
(write --snr=... with '=' when the grid starts with a negative value)

Writes results/<dataset>/<run>.csv (shared schema, see p07/evaluation.py), example
reconstructions in results/examples/<run>/, and for video optional side-by-side MP4 files.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torchvision.utils import save_image  # noqa: E402

from p07.data import NamedImages  # noqa: E402
from p07.evaluation import RowWriter, meta, noise_seed, parse_grid  # noqa: E402
from p07.metrics import MetricSuite, quantize  # noqa: E402
from p07.utils import load_run, pick_device, snr_label  # noqa: E402


def system_of(cfg) -> tuple[str, str]:
    return (cfg["system"], "deep-jscc-mse" if cfg["system"] == "B" else "semantic-jscc")


@torch.no_grad()
def eval_kodak(run_dir, cfg, model, suite, args, device):
    system, method = system_of(cfg)
    base = meta(system, method, cfg["name"], cfg["rho"], snr_label(cfg["channel"]["snr_train"]),
                channel=args.channel or cfg["channel"]["kind"], dataset="kodak")
    ds = NamedImages(args.kodak, limit=args.limit)
    out = RowWriter(Path(args.out) / "kodak" / f"{cfg['name']}{args.tag}.csv")
    ex_dir = Path(args.out) / "examples" / cfg["name"]
    examples, ex_snrs = set(args.examples.split(",")), parse_grid(args.example_snr)
    for idx in range(len(ds)):
        name, x = ds[idx]
        x = x[None].to(device)
        ref = suite.reference(x)
        for snr in args.snr_grid:
            g = torch.Generator(device=device).manual_seed(noise_seed(idx, snr))
            for r0 in range(0, args.realizations, args.batch):
                n = min(args.batch, args.realizations - r0)
                xs = x.expand(n, -1, -1, -1)
                x_hat = quantize(model(xs, snr, generator=g).float())
                rows = suite.compare(xs, x_hat, {k: v.expand(n, -1) for k, v in ref.items()})
                for j, m in enumerate(rows):
                    out.write(base, m, item=name, frame=-1, snr_test=snr, realization=r0 + j,
                              success=1, bpp="")
                if r0 == 0 and name in examples and snr in ex_snrs:
                    ex_dir.mkdir(parents=True, exist_ok=True)
                    save_image(x_hat[0], ex_dir / f"{name}_snr{snr:g}.png")
        print(f"  {cfg['name']}: {name} done", flush=True)
    out.close()


@torch.no_grad()
def eval_uvg(run_dir, cfg, model, suite, args, device):
    import imageio_ffmpeg

    system, method = system_of(cfg)
    base = meta(system, method, cfg["name"], cfg["rho"], snr_label(cfg["channel"]["snr_train"]),
                channel=args.channel or cfg["channel"]["kind"], dataset=f"uvg{args.fps}")
    out = RowWriter(Path(args.out) / f"uvg{args.fps}" / f"{cfg['name']}{args.tag}.csv")
    clips = sorted(p.name for p in Path(args.uvg).iterdir() if (p / f"{args.fps}fps").is_dir())
    if args.clips:
        clips = [c for c in clips if c in args.clips.split(",")]
    video_snrs = parse_grid(args.save_video_snr) if args.save_video_snr else []
    for ci, clip in enumerate(clips):
        ds = NamedImages(Path(args.uvg) / clip / f"{args.fps}fps", limit=args.frames)
        frames = torch.stack([ds[i][1] for i in range(len(ds))])
        # Originals do not depend on the channel draw. Reuse their frozen-network
        # features rather than evaluating the same references at every SNR.
        references = {f0: suite.reference(quantize(frames[f0:f0 + args.batch]))
                      for f0 in range(0, len(frames), args.batch)}
        for snr in args.snr_grid:
            for r in range(args.realizations):
                writer = None
                if r == 0 and snr in video_snrs:
                    vid_dir = Path(args.out) / "videos" / cfg["name"]
                    vid_dir.mkdir(parents=True, exist_ok=True)
                    h, w = frames.shape[-2:]
                    writer = imageio_ffmpeg.write_frames(
                        str(vid_dir / f"{clip}_snr{snr:g}.mp4"), (2 * w, h), fps=min(args.fps, 30),
                        codec="libx264", quality=8, macro_block_size=8, ffmpeg_log_level="error")
                    writer.send(None)
                for f0 in range(0, len(frames), args.batch):
                    x = frames[f0:f0 + args.batch].to(device)
                    g = torch.Generator(device=device).manual_seed(noise_seed(ci, f0, snr, r))
                    x_hat = quantize(model(x, snr, generator=g).float())
                    for j, m in enumerate(suite.compare(x, x_hat, references[f0])):
                        out.write(base, m, item=clip, frame=f0 + j, snr_test=snr, realization=r,
                                  success=1, bpp="")
                    if writer is not None:
                        pair = torch.cat([quantize(x), x_hat], dim=-1)
                        for fr in pair:
                            frame = (fr.permute(1, 2, 0) * 255 + 0.5).byte().cpu().numpy()
                            writer.send(np.ascontiguousarray(frame))
                if writer is not None:
                    writer.close()
            print(f"  {cfg['name']}: {clip} snr={snr:g} done", flush=True)
    out.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="run directories (runs/<name>)")
    ap.add_argument("--dataset", choices=["kodak", "uvg"], default="kodak")
    ap.add_argument("--snr", default="-5:25:1", help="test SNR grid, 'lo:hi:step' or 'a,b,c'")
    ap.add_argument("--realizations", type=int, default=10)
    ap.add_argument("--metrics", choices=["basic", "full"], default="full")
    ap.add_argument("--channel", default=None, help="override test channel (awgn|rayleigh)")
    ap.add_argument("--batch", type=int, default=10)
    ap.add_argument("--kodak", default=str(ROOT / "data" / "kodak"))
    ap.add_argument("--uvg", default=str(ROOT / "data" / "uvg"))
    ap.add_argument("--fps", type=int, default=30, help="UVG version: 30 (subsampled) or 120")
    ap.add_argument("--clips", default="", help="comma-separated UVG clips (default: all)")
    ap.add_argument("--frames", type=int, default=96)
    ap.add_argument("--limit", type=int, default=None, help="only the first N Kodak images")
    ap.add_argument("--examples", default="kodim04,kodim14,kodim23")
    ap.add_argument("--example-snr", default="1,7,13")
    ap.add_argument("--save-video-snr", default="1", help="SNRs for side-by-side MP4 ('' = none)")
    ap.add_argument("--which", default="best", choices=["best", "last"])
    ap.add_argument("--tag", default="", help="suffix of the output CSV name")
    ap.add_argument("--out", default=str(ROOT / "results"))
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    args.snr_grid = parse_grid(args.snr)

    device = pick_device(args.device)
    suite = MetricSuite(args.metrics, device)
    for run_dir in args.runs:
        cfg, model = load_run(run_dir, device, args.which)
        if args.channel:
            model.channel.kind = args.channel
        print(f"[eval] {cfg['name']} on {args.dataset}", flush=True)
        (eval_kodak if args.dataset == "kodak" else eval_uvg)(run_dir, cfg, model, suite, args, device)


if __name__ == "__main__":
    main()
