"""System A: separate source coding + LDPC + QAM over AWGN.

Images (Kodak), JPEG and the learned CompressAI codec, every MCS + the capacity bound:
    python scripts/run_separate.py --dataset kodak --codecs jpeg,compressai
Video (UVG), frame-wise JPEG and H.264 (closed GOPs of --gop frames):
    python scripts/run_separate.py --dataset uvg --codecs jpeg,h264 --snr=-5:25:2 --realizations 2
(write --snr=... with '=' when the grid starts with a negative value)

Rows: one per (item[, frame], rho, MCS, test SNR, realisation); the capacity bound
(mcs="capacity", error-free, B = k log2(1+SNR)) has a single realisation.
Output: results/<dataset>/A_<codec>.csv and the BLER cache results/separate/bler.csv.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from p07.comm.rate import MCS_TABLE, capacity_bits, channel_uses, mcs_budget  # noqa: E402
from p07.comm.separate import (CompressAICodec, H264Codec, JpegCodec, bler_table,  # noqa: E402
                               mean_image, success_probability)
from p07.data import NamedImages  # noqa: E402
from p07.evaluation import RowWriter, meta, noise_seed, parse_grid  # noqa: E402
from p07.metrics import MetricSuite  # noqa: E402
from p07.utils import pick_device  # noqa: E402


def make_codec(name: str, device, fps: int):
    if name == "jpeg":
        return JpegCodec()
    if name == "compressai":
        return CompressAICodec(device)
    if name == "h264":
        return H264Codec(fps=fps)
    raise ValueError(name)


# --------------------------------------------------------------------------------- images
def run_kodak(args, suite, table, device):
    ds = NamedImages(args.kodak, limit=args.limit)
    for codec_name in args.codecs:
        codec = make_codec(codec_name, device, 30)
        method = f"{codec.name}+ldpc"
        out = RowWriter(Path(args.out) / "kodak" / f"A_{codec_name}.csv")
        for idx in range(len(ds)):
            name, x = ds[idx]
            h, w = x.shape[-2:]
            ref = suite.reference(x[None])
            cache: dict = {}

            def metrics_of(q):
                if q not in cache:
                    rec = mean_image(x) if q is None else codec.decode(name, x, q)
                    cache[q] = suite.compare(x[None], rec[None], ref)[0]
                return cache[q]

            for rho in args.rhos:
                k = channel_uses(h, w, rho)
                for mi, mcs_name in enumerate(args.mcs):
                    n_cw, budget = mcs_budget(k, MCS_TABLE[mcs_name])
                    fit = codec.fit(name, x, budget)
                    base = meta("A", method, f"A_{codec_name}", rho, mcs=mcs_name)
                    for snr in args.snr_grid:
                        p = success_probability(table[(mcs_name, snr)], n_cw) if fit else 0.0
                        rng = np.random.default_rng(noise_seed(idx, snr, mi, k))
                        for r in range(args.realizations):
                            ok = bool(rng.random() < p)
                            out.write(base, metrics_of(fit[0] if ok else None), item=name,
                                      frame=-1, snr_test=snr, realization=r, success=int(ok),
                                      bpp=fit[1] / (h * w) if fit else 0.0)
                if args.capacity:
                    base = meta("A", method, f"A_{codec_name}", rho, mcs="capacity")
                    for snr in args.snr_grid:
                        fit = codec.fit(name, x, capacity_bits(k, snr))
                        out.write(base, metrics_of(fit[0] if fit else None), item=name, frame=-1,
                                  snr_test=snr, realization=0, success=int(fit is not None),
                                  bpp=fit[1] / (h * w) if fit else 0.0)
            print(f"  A_{codec_name}: {name} done", flush=True)
        out.close()


# --------------------------------------------------------------------------------- video
class ClipTransmitter:
    """Units = single frames (image codecs) or closed GOPs (H.264). A lost unit is concealed
    by repeating the last delivered frame (mean image if nothing was delivered yet)."""

    def __init__(self, codec, clip, frames, suite, gop):
        self.codec, self.clip, self.frames, self.suite = codec, clip, frames, suite
        size = gop if isinstance(codec, H264Codec) else 1
        self.units = [list(range(s, min(s + size, len(frames)))) for s in range(0, len(frames), size)]
        self.unit_of = {t: u for u, idx in enumerate(self.units) for t in idx}
        self.refs = [suite.reference(frames[t:t + 1]) for t in range(len(frames))]
        self._rec: dict = {}
        self._metrics: dict = {}

    def _key(self, u):
        return f"{self.clip}/{u}"

    def _unit_input(self, u):
        idx = self.units[u]
        return self.frames[idx] if isinstance(self.codec, H264Codec) else self.frames[idx[0]]

    def fit(self, u, budget):
        return self.codec.fit(self._key(u), self._unit_input(u), budget)

    def recon(self, u, q) -> torch.Tensor:
        """uint8 reconstruction of all frames of unit u at quality q (cached)."""
        if (u, q) not in self._rec:
            rec = self.codec.decode(self._key(u), self._unit_input(u), q)
            rec = rec if rec.dim() == 4 else rec[None]
            self._rec[(u, q)] = (rec * 255 + 0.5).byte()
        return self._rec[(u, q)]

    def frame_metrics(self, t, source):
        """Metrics of frame t displayed from `source` = (unit, q, index in unit) or None."""
        if (t, source) not in self._metrics:
            x = self.frames[t:t + 1]
            if source is None:
                shown = mean_image(x[0])[None]
            else:
                u, q, j = source
                shown = self.recon(u, q)[j:j + 1].float() / 255
            self._metrics[(t, source)] = self.suite.compare(x, shown, self.refs[t])[0]
        return self._metrics[(t, source)]

    def play(self, delivered: list[bool], fits) -> list[tuple[int, object]]:
        """Frame-by-frame displayed source for one realisation."""
        shown, last = [], None
        for u, idx in enumerate(self.units):
            if delivered[u]:
                q = fits[u][0]
                for j, t in enumerate(idx):
                    shown.append((t, (u, q, j)))
                last = (u, q, len(idx) - 1)
            else:
                shown.extend((t, last) for t in idx)
        return shown


def run_uvg(args, suite, table, device):
    clips = sorted(p.name for p in Path(args.uvg).iterdir() if (p / f"{args.fps}fps").is_dir())
    if args.clips:
        clips = [c for c in clips if c in args.clips.split(",")]
    dataset = f"uvg{args.fps}"
    for codec_name in args.codecs:
        method = {"jpeg": "jpeg-framewise+ldpc", "compressai": "compressai-framewise+ldpc",
                  "h264": f"h264-gop{args.gop}+ldpc"}[codec_name]
        out = RowWriter(Path(args.out) / dataset / f"A_{codec_name}.csv")
        for ci, clip in enumerate(clips):
            codec = make_codec(codec_name, device, min(args.fps, 30))
            ds = NamedImages(Path(args.uvg) / clip / f"{args.fps}fps", limit=args.frames)
            frames = torch.stack([ds[i][1] for i in range(len(ds))])
            h, w = frames.shape[-2:]
            tx = ClipTransmitter(codec, clip, frames, suite, args.gop)
            for rho in args.rhos:
                k_frame = channel_uses(h, w, rho)
                for mi, mcs_name in enumerate(args.mcs):
                    mcs = MCS_TABLE[mcs_name]
                    budgets = [mcs_budget(k_frame * len(idx), mcs) for idx in tx.units]
                    fits = [tx.fit(u, b[1]) for u, b in enumerate(budgets)]
                    base = meta("A", method, f"A_{codec_name}", rho, mcs=mcs_name, dataset=dataset)
                    for snr in args.snr_grid:
                        probs = [success_probability(table[(mcs_name, snr)], n) if f else 0.0
                                 for (n, _), f in zip(budgets, fits)]
                        for r in range(args.realizations):
                            rng = np.random.default_rng(noise_seed(ci, snr, mi, k_frame, r))
                            delivered = [bool(rng.random() < p) for p in probs]
                            displayed = tx.play(delivered, fits)
                            for t, src in displayed:
                                u = tx.unit_of[t]
                                out.write(base, tx.frame_metrics(t, src), item=clip, frame=t,
                                          snr_test=snr, realization=r, success=int(delivered[u]),
                                          bpp=fits[u][1] / (h * w * len(tx.units[u])) if fits[u] else 0.0)
                            if args.save_video_snr and r == 0 and snr in parse_grid(args.save_video_snr):
                                save_video(tx, displayed, args, codec_name, rho, mcs_name, snr)
                    print(f"  A_{codec_name}: {clip} rho={rho} {mcs_name} done", flush=True)
                if args.capacity:
                    base = meta("A", method, f"A_{codec_name}", rho, mcs="capacity", dataset=dataset)
                    for snr in args.snr_grid:
                        fits = [tx.fit(u, capacity_bits(k_frame * len(idx), snr))
                                for u, idx in enumerate(tx.units)]
                        for t, src in tx.play([f is not None for f in fits], fits):
                            u = tx.unit_of[t]
                            out.write(base, tx.frame_metrics(t, src), item=clip, frame=t,
                                      snr_test=snr, realization=0, success=int(fits[u] is not None),
                                      bpp=fits[u][1] / (h * w * len(tx.units[u])) if fits[u] else 0.0)
                    print(f"  A_{codec_name}: {clip} rho={rho} capacity done", flush=True)
                tx._rec.clear()
        out.close()


def save_video(tx, displayed, args, codec_name, rho, mcs_name, snr):
    """Save the actual first delivery draw; encoding is for display, not scoring."""
    import imageio_ffmpeg

    directory = (Path(args.out) / 'videos' / f'A_{codec_name}' /
                 f"r{rho.replace('/', '-')}" / mcs_name.replace('/', '-'))
    directory.mkdir(parents=True, exist_ok=True)
    h, w = tx.frames.shape[-2:]
    writer = imageio_ffmpeg.write_frames(
        str(directory / f'{tx.clip}_snr{snr:g}.mp4'), (2 * w, h),
        fps=min(args.fps, 30), codec='libx264', quality=8,
        macro_block_size=8, ffmpeg_log_level='error')
    writer.send(None)
    try:
        for t, source in displayed:
            if source is None:
                shown = mean_image(tx.frames[t])
            else:
                u, q, j = source
                shown = tx.recon(u, q)[j].float() / 255
            pair = torch.cat([tx.frames[t], shown], dim=-1)
            frame = (pair.permute(1, 2, 0).clamp(0, 1) * 255 + 0.5).byte().numpy()
            writer.send(np.ascontiguousarray(frame))
    finally:
        writer.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["kodak", "uvg"], default="kodak")
    ap.add_argument("--codecs", default="jpeg", help="comma list: jpeg, compressai, h264 (video)")
    ap.add_argument("--rhos", default="1/48,1/24,1/12,1/6")
    ap.add_argument("--mcs", default=",".join(MCS_TABLE), help="comma list of MCS names")
    ap.add_argument("--snr", default="-5:25:1")
    ap.add_argument("--realizations", type=int, default=10)
    ap.add_argument("--no-capacity", dest="capacity", action="store_false")
    ap.add_argument("--metrics", choices=["basic", "full"], default="full")
    ap.add_argument("--ldpc-iter", type=int, default=20)
    ap.add_argument("--max-codewords", type=int, default=10_000, help="BLER simulation budget")
    ap.add_argument("--kodak", default=str(ROOT / "data" / "kodak"))
    ap.add_argument("--uvg", default=str(ROOT / "data" / "uvg"))
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--clips", default="")
    ap.add_argument("--frames", type=int, default=96)
    ap.add_argument("--gop", type=int, default=8, help="H.264 GOP length (closed GOPs)")
    ap.add_argument("--save-video-snr", default="", help="SNRs for first-draw source/received videos")
    ap.add_argument("--limit", type=int, default=None, help="only the first N Kodak images")
    ap.add_argument("--out", default=str(ROOT / "results"))
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    args.snr_grid = parse_grid(args.snr)
    args.codecs = args.codecs.split(",")
    args.rhos = args.rhos.split(",")
    args.mcs = args.mcs.split(",")

    device = pick_device(args.device)
    print("[A] BLER table (cached in results/separate/bler.csv)", flush=True)
    table = bler_table(args.mcs, args.snr_grid, Path(args.out) / "separate" / "bler.csv", device,
                       args.ldpc_iter, args.max_codewords)
    suite = MetricSuite(args.metrics, device)
    (run_kodak if args.dataset == "kodak" else run_uvg)(args, suite, table, device)


if __name__ == "__main__":
    main()
