"""Train one deep JSCC model (system B or C) from a YAML config.

    python scripts/train.py --config configs/runs/B_r1-24_s7.yaml
    python scripts/train.py --config ... --set train.steps=200 --set train.batch_size=4  # overrides

Output: runs/<name>/{config.yaml, log.csv, val.csv, ckpt_last.pt, ckpt_best.pt, samples/, done.json}
The run resumes automatically from ckpt_last.pt if it exists, and is skipped if done.json exists.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402
from torchvision.utils import save_image  # noqa: E402

from p07.comm.channel import sample_snr  # noqa: E402
from p07.data import build_datasets  # noqa: E402
from p07.losses import Objective, discriminator_loss  # noqa: E402
from p07.metrics import psnr, quantize  # noqa: E402
from p07.models.discriminator import PatchGAN  # noqa: E402
from p07.models.jscc import build_model  # noqa: E402
from p07.training import ValidationMonitor  # noqa: E402
from p07.utils import load_config, pick_device, save_config, set_seed  # noqa: E402


def infinite(loader):
    while True:
        yield from loader


def atomic_save(state, path):
    temporary = path.with_name(path.name + ".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def val_snr(spec) -> float:
    """Validation SNR: the training SNR, or the middle of a random-SNR range."""
    if isinstance(spec, (list, tuple)):
        return (float(spec[0]) + float(spec[1])) / 2
    return float(spec)


class CsvLog:
    def __init__(self, path: Path):
        self.path = path

    def write(self, row: dict):
        new = not self.path.exists()
        with open(self.path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)


@torch.no_grad()
def validate(model, objective, loader, snr, device, sample_path: Path | None):
    model.eval()
    gen = torch.Generator(device=device).manual_seed(0)
    tot, ps, n = 0.0, 0.0, 0
    for i, x in enumerate(loader):
        x = x.to(device)
        x_hat = model(x, snr, generator=gen).float()
        loss, _ = objective(x, x_hat)
        tot += float(loss) * len(x)
        ps += float(psnr(x, quantize(x_hat)).sum())
        n += len(x)
        if i == 0 and sample_path is not None:
            k = min(4, len(x))
            save_image(torch.cat([x[:k], x_hat[:k]]), sample_path, nrow=k)
    model.train()
    return tot / n, ps / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", action="append", default=[], help="override, e.g. train.steps=100")
    ap.add_argument("--runs-dir", default=str(ROOT / "runs"))
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config, args.set)
    run_dir = Path(args.runs_dir) / cfg["name"]
    if (run_dir / "done.json").exists():
        print(f"[skip] {cfg['name']} already finished")
        return
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "samples").mkdir(exist_ok=True)
    save_config(cfg, run_dir / "config.yaml")

    t = cfg["train"]
    set_seed(t.get("seed", 0))
    device = pick_device(args.device)
    model = build_model(cfg).to(device)
    objective = Objective(cfg["loss"]).to(device)
    use_disc = objective.w["adv"] > 0
    accumulation = int(t.get("grad_accum_steps", 1))
    if accumulation < 1:
        raise ValueError("train.grad_accum_steps must be positive")
    if use_disc and accumulation != 1:
        raise ValueError("gradient accumulation currently supports non-adversarial runs only")
    disc = PatchGAN().to(device) if use_disc else None

    opt = torch.optim.Adam(model.parameters(), lr=t["lr"])
    milestone = int(t["steps"] * t.get("lr_decay_at", 0.8))
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, [milestone], gamma=0.1)
    early_cfg = t.get("early_stopping", {})
    monitor = ValidationMonitor(early_cfg)
    plateau = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min", factor=float(early_cfg.get("lr_factor", 0.5)),
        patience=int(early_cfg.get("lr_patience", 1)),
        threshold=monitor.min_relative_improvement, threshold_mode="rel",
        min_lr=float(early_cfg.get("min_lr", 1e-6)),
    ) if monitor.enabled else None
    disc_opt = torch.optim.Adam(disc.parameters(), lr=t.get("disc_lr", 1e-4),
                                betas=(0.5, 0.999)) if use_disc else None

    start, best, best_step = 0, math.inf, None
    last = run_dir / "ckpt_last.pt"
    if last.exists():
        state = torch.load(last, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        if use_disc and state.get("disc") is not None:
            disc.load_state_dict(state["disc"])
            disc_opt.load_state_dict(state["disc_opt"])
        start, best = state["step"], state["best"]
        best_step = state.get("best_step")
        if state.get("early_stopping") is not None:
            monitor.load_state_dict(state["early_stopping"])
        elif monitor.enabled and (run_dir / "val.csv").exists():
            with open(run_dir / "val.csv", newline="") as history:
                for row in csv.DictReader(history):
                    if monitor.last_step < int(row["step"]) <= start:
                        monitor.observe(int(row["step"]), float(row["val_loss"]))
        if plateau is not None and state.get("plateau") is not None:
            plateau.load_state_dict(state["plateau"])
        if best_step is None and (run_dir / "ckpt_best.pt").exists():
            best_step = torch.load(run_dir / "ckpt_best.pt", map_location="cpu", weights_only=False)["step"]
        del state
        print(f"[resume] {cfg['name']} from step {start}")
    elif t.get("init_from"):
        src = Path(t["init_from"])
        src = src if src.is_absolute() else Path(args.runs_dir) / src
        ckpt = src / "ckpt_best.pt" if (src / "ckpt_best.pt").exists() else src / "ckpt_last.pt"
        if not ckpt.exists():
            raise FileNotFoundError(f"init_from checkpoint missing: {ckpt} (train that run first)")
        model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=False)["model"])
        print(f"[init] {cfg['name']} from {ckpt}")

    train_ds, val_ds = build_datasets(cfg)
    if monitor.enabled:
        print(f"[policy] validation_items={len(val_ds)} val_every={t.get('val_every', 5000)} "
              f"min_steps={monitor.min_steps} patience={monitor.patience} "
              f"relative_improvement={monitor.min_relative_improvement:g}", flush=True)
    workers = t.get("num_workers", 4)
    loader = DataLoader(train_ds, batch_size=t["batch_size"], shuffle=True, drop_last=True,
                        num_workers=workers, pin_memory=device.type == "cuda",
                        persistent_workers=workers > 0)
    val_loader = DataLoader(val_ds, batch_size=min(8, t["batch_size"]), shuffle=False,
                            num_workers=min(workers, 2))
    batches = infinite(loader)
    log, val_log = CsvLog(run_dir / "log.csv"), CsvLog(run_dir / "val.csv")
    snr_spec = cfg["channel"]["snr_train"]
    amp = bool(t.get("amp", False)) and device.type == "cuda"

    def save(path, step):
        atomic_save({"model": model.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "step": step, "best": best,
                    "best_step": best_step, "early_stopping": monitor.state_dict(),
                    "plateau": plateau.state_dict() if plateau is not None else None,
                    "disc": disc.state_dict() if use_disc else None,
                    "disc_opt": disc_opt.state_dict() if use_disc else None}, path)

    model.train()
    tick, acc = time.time(), {}
    # The 1/24 B7 run ended before the decay milestone of its original schedule.
    end_step = min(t["steps"], t.get("stop_after", t["steps"]))
    if end_step < 1 or end_step < start:
        raise ValueError("Invalid training limit for this checkpoint")
    step = start
    stop_reason = "compute_budget" if end_step < t["steps"] else "max_steps"
    for step in range(start + 1, end_step + 1):
        use_adv = use_disc and step >= t.get("adv_start", 0)
        opt.zero_grad(set_to_none=True)
        terms = {}
        for _ in range(accumulation):
            x = next(batches).to(device, non_blocking=True)
            snr = sample_snr(snr_spec, x.shape[0], device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                x_hat = model(x, snr)
            x_hat = x_hat.float()
            loss, micro_terms = objective(x, x_hat, disc, use_adv)
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at step {step}: {micro_terms}")
            (loss / accumulation).backward()
            micro_terms["loss"] = float(loss.detach())
            micro_terms["psnr"] = float(psnr(x, quantize(x_hat.detach())).mean())
            for key, value in micro_terms.items():
                terms[key] = terms.get(key, 0.0) + value / accumulation
        opt.step()
        sched.step()
        if use_adv:
            d_loss = discriminator_loss(disc, x, x_hat)
            disc_opt.zero_grad(set_to_none=True)
            d_loss.backward()
            disc_opt.step()
            terms["disc"] = float(d_loss)

        for k, v in terms.items():
            acc[k] = acc.get(k, 0.0) + v
        acc["_n"] = acc.get("_n", 0) + 1

        if step % t.get("log_every", 100) == 0 or step == end_step:
            n = acc.pop("_n")
            elapsed = time.time() - tick
            row = {"step": step, "lr": opt.param_groups[0]["lr"], "sec_per_step": elapsed / n,
                   "tx_power": model.channel.last_power}
            row.update({k: v / n for k, v in sorted(acc.items())})
            log.write(row)
            print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}"
                           for k, v in row.items()), flush=True)
            tick, acc = time.time(), {}

        if step % t.get("val_every", 5000) == 0 or step == end_step:
            v_loss, v_psnr = validate(model, objective, val_loader, val_snr(snr_spec), device,
                                      run_dir / "samples" / f"step_{step:07d}.png")
            if not math.isfinite(v_loss) or not math.isfinite(v_psnr):
                raise RuntimeError(f"non-finite validation at step {step}")
            val_log.write({"step": step, "val_loss": v_loss, "val_psnr": v_psnr})
            print(f"[val] step={step} loss={v_loss:.5f} psnr={v_psnr:.2f}", flush=True)
            if v_loss < best:
                best, best_step = v_loss, step
                atomic_save({"model": model.state_dict(), "step": step, "val_loss": v_loss},
                           run_dir / "ckpt_best.pt")
            should_stop = monitor.observe(step, v_loss)
            if plateau is not None:
                old_lr = opt.param_groups[0]["lr"]
                plateau.step(v_loss)
                if opt.param_groups[0]["lr"] < old_lr:
                    print(f"[lr-plateau] step={step} lr={opt.param_groups[0]['lr']:.6g}", flush=True)
                print(f"[early-stop] stale_checks={monitor.bad_checks}/{monitor.patience} "
                      f"meaningful_loss={monitor.reference:.6g} min_steps={monitor.min_steps}", flush=True)
            if should_stop:
                stop_reason = "early_stopping"
                save(last, step)
                print(f"[early-stop] stopping at {step}; best validation at {best_step}", flush=True)
                break
        if step % t.get("ckpt_every", 5000) == 0 or step == end_step:
            save(last, step)

    with open(run_dir / "done.json", "w") as f:
        json.dump({"name": cfg["name"], "steps": step, "configured_steps": t["steps"],
                   "stop_reason": stop_reason, "best_step": best_step, "best_val_loss": best}, f)
    print(f"[done] {cfg['name']}")


if __name__ == "__main__":
    main()
