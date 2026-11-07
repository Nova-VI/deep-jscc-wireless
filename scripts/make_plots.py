"""Plot Kodak and UVG results and export aggregate metrics from the score CSVs."""

from __future__ import annotations

import argparse
import math
import sys
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from p07.comm.rate import MCS_TABLE, channel_uses, mcs_budget  # noqa: E402

METRICS = {  # name: (label, higher is better)
    "psnr": ("PSNR (dB)", True),
    "ssim": ("SSIM", True),
    "msssim": ("MS-SSIM", True),
    "lpips": ("LPIPS-Alex (lower is better)", False),
    "cls_top1_agree": ("Classifier top-1 agreement", True),
    "clip_cos": ("CLIP cosine similarity", True),
    "cls_top5_agree": ("Classifier top-5 agreement", True),
    "cls_kl": ("Classifier KL (lower is better)", False),
}
MAIN_METRICS = ["psnr", "ssim", "msssim", "lpips", "cls_top1_agree", "clip_cos"]
GROUP = ["system", "method", "run", "rho", "rho_value", "snr_train", "mcs", "snr_test"]
SYS_COLOR = {"B": "tab:blue", "C": "tab:red"}
CODEC_COLOR = {"jpeg": "black", "bmshj2018-hyperprior": "tab:green", "compressai": "tab:green",
               "h264": "tab:purple"}
TRAIN_STYLE = ["-", "--", ":", "-.", (0, (5, 1)), (0, (1, 1))]


def say(msg):
    print(f"[plots] {msg}", flush=True)


def rho_file(rho: str) -> str:
    return rho.replace("/", "-")


def savefig(fig, out: Path, name: str):
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(out / f"{name}.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    say(f"wrote {name}")


def codec_of(method: str) -> str:
    return method.split("+")[0].split("-framewise")[0].split("-gop")[0]


# ------------------------------------------------------------------------------ loading
def load_dataset(results: Path, ds: str) -> pd.DataFrame | None:
    files = sorted(p for p in (results / ds).glob("*.csv") if not p.stem.endswith("_desktop-trial"))
    if not files:
        return None
    text = {"snr_train": str, "mcs": str, "item": str, "rho": str}
    df = pd.concat([pd.read_csv(f, dtype=text) for f in files], ignore_index=True)
    df[["snr_train", "mcs"]] = df[["snr_train", "mcs"]].fillna("")
    return df


def aggregate(df: pd.DataFrame) -> pd.DataFrame:
    """Mean and 95 % CI half-width (1.96 std / sqrt(n)) over items, frames and realisations."""
    metrics = [m for m in METRICS if m in df and df[m].notna().any()]
    g = df.groupby(GROUP, dropna=False)
    mean = g[metrics + ["success", "bpp"]].mean()
    ci = 1.96 * g[metrics].std() / np.sqrt(g[metrics].count())
    ci.columns = [f"{c}_ci" for c in ci.columns]
    out = mean.join(ci).reset_index()
    out["n"] = g.size().values
    return out


def envelope(agg: pd.DataFrame, metric: str) -> pd.DataFrame:
    """System A: best MCS at every test SNR (descriptive per-metric envelope)."""
    a = agg[(agg.system == "A") & (agg.mcs != "capacity")].dropna(subset=[metric])
    if a.empty:
        return a
    better = METRICS[metric][1]
    idx = a.groupby(["method", "rho", "snr_test"])[metric].idxmax() if better else \
        a.groupby(["method", "rho", "snr_test"])[metric].idxmin()
    return a.loc[idx.values].sort_values("snr_test")


def train_order(labels):
    def key(s):
        try:
            return (0, float(s))
        except ValueError:
            return (1, s)
    return sorted(labels, key=key)


def main_runs(agg: pd.DataFrame) -> pd.DataFrame:
    """B/C runs of the main grid (no ablation/sweep suffix)."""
    learned = agg[agg.system.isin(["B", "C"])]
    return learned[learned.run.str.fullmatch(r"[BC]_r\d+-\d+_s[^_]+")]


# ------------------------------------------------------------------------------ A1
def plot_quality_vs_snr(agg, ds, out, train_snrs, show_mcs=True):
    metrics = [m for m in MAIN_METRICS if m in agg and agg[m].notna().any()]
    learned = main_runs(agg)
    for rho in sorted(agg.rho.unique(), key=Fraction):
        sub = agg[agg.rho == rho]
        if sub.empty:
            continue
        ncol = 3
        nrow = math.ceil(len(metrics) / ncol)
        fig, axes = plt.subplots(nrow, ncol, figsize=(5 * ncol, 3.6 * nrow), squeeze=False)
        for ax, m in zip(axes.flat, metrics):
            for method in sorted(sub[sub.system == "A"].method.unique()):
                color = CODEC_COLOR.get(codec_of(method), "gray")
                a = sub[(sub.system == "A") & (sub.method == method)]
                if show_mcs:
                    for mcs in [x for x in MCS_TABLE if x in set(a.mcs)]:
                        c = a[a.mcs == mcs].sort_values("snr_test")
                        ax.plot(c.snr_test, c[m], color=color, lw=0.6, alpha=0.35)
                env = envelope(a, m)
                if not env.empty:
                    ax.plot(env.snr_test, env[m], color=color, lw=2, label=f"A {method} (best MCS)")
                cap = a[a.mcs == "capacity"].sort_values("snr_test")
                if not cap.empty:
                    ax.plot(cap.snr_test, cap[m], color=color, lw=1.2, ls="--",
                            label=f"A {codec_of(method)} capacity bound")
            for system in ("B", "C"):
                runs = learned[(learned.system == system) & (learned.rho == rho)]
                labels = [s for s in train_order(runs.snr_train.unique()) if s in train_snrs]
                for i, s in enumerate(labels):
                    c = runs[runs.snr_train == s].sort_values("snr_test")
                    ax.plot(c.snr_test, c[m], color=SYS_COLOR[system], ls=TRAIN_STYLE[i % 6],
                            lw=1.8, label=f"{system} trained at {s} dB")
                    if f"{m}_ci" in c:
                        ax.fill_between(c.snr_test, c[m] - c[f"{m}_ci"], c[m] + c[f"{m}_ci"],
                                        color=SYS_COLOR[system], alpha=0.12, lw=0)
            ax.set_xlabel("Test SNR (dB)")
            ax.set_ylabel(METRICS[m][0])
            ax.grid(alpha=0.3)
        for ax in list(axes.flat)[len(metrics):]:
            ax.axis("off")
        handles, labels = axes.flat[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8, frameon=False,
                   bbox_to_anchor=(0.5, -0.02 - 0.03 * math.ceil(len(labels) / 4)))
        fig.suptitle(f"{ds}: quality and meaning vs SNR, rho = {rho} (thin lines: individual MCS)")
        fig.tight_layout()
        savefig(fig, out, f"quality_vs_snr_{ds}_r{rho_file(rho)}")


# ------------------------------------------------------------------------------ A2
def plot_quality_vs_rate(agg, ds, out, test_snrs):
    metrics = [m for m in ("psnr", "msssim", "lpips", "cls_top1_agree") if m in agg and agg[m].notna().any()]
    learned = main_runs(agg)
    for snr in test_snrs:
        sub = agg[np.isclose(agg.snr_test, snr)]
        if sub.empty or sub.rho.nunique() < 2:
            continue
        fig, axes = plt.subplots(1, len(metrics), figsize=(4.4 * len(metrics), 3.6), squeeze=False)
        for ax, m in zip(axes.flat, metrics):
            for method in sorted(sub[sub.system == "A"].method.unique()):
                color = CODEC_COLOR.get(codec_of(method), "gray")
                env = envelope(sub[sub.method == method], m).sort_values("rho_value")
                if not env.empty:
                    ax.plot(env.rho_value, env[m], "o-", color=color, label=f"A {method} (best MCS)")
                cap = sub[(sub.method == method) & (sub.mcs == "capacity")].sort_values("rho_value")
                if not cap.empty:
                    ax.plot(cap.rho_value, cap[m], "o--", color=color, lw=1, label=f"A {codec_of(method)} capacity")
            for system in ("B", "C"):
                l = learned[(learned.system == system) & np.isclose(learned.snr_test, snr)]
                matched = l[l.snr_train == f"{snr:g}"].sort_values("rho_value")
                if not matched.empty:
                    ax.plot(matched.rho_value, matched[m], "s-", color=SYS_COLOR[system],
                            label=f"{system} trained at {snr:g} dB")
                rnd = l[l.snr_train.str.startswith("rand")].sort_values("rho_value")
                if not rnd.empty:
                    ax.plot(rnd.rho_value, rnd[m], "s:", color=SYS_COLOR[system],
                            label=f"{system} random-SNR training")
            ax.set_xscale("log", base=2)
            ax.set_xlabel("Bandwidth ratio rho = k/n")
            ax.set_ylabel(METRICS[m][0])
            ax.grid(alpha=0.3)
        axes.flat[0].legend(fontsize=7)
        fig.suptitle(f"{ds}: quality vs bandwidth ratio at test SNR = {snr:g} dB")
        fig.tight_layout()
        savefig(fig, out, f"quality_vs_rate_{ds}_snr{snr:g}")


# ------------------------------------------------------------------------------ A3
def cliff_table(agg, ds, tables, train_snr="7"):
    rows = []
    a = agg[(agg.system == "A") & (agg.mcs != "capacity")]
    for (method, rho, mcs), c in a.groupby(["method", "rho", "mcs"]):
        c = c.sort_values("snr_test")
        ok = c[c.success >= 0.5]
        if ok.empty:
            continue
        cliff = ok.snr_test.iloc[0]
        plateau = c[c.snr_test >= cliff].psnr.mean()
        below = c[c.snr_test < cliff].psnr
        rows.append({"system": "A", "config": f"{method} {mcs}", "rho": rho, "cliff_snr_db": cliff,
                     "psnr_plateau": plateau,
                     "psnr_drop_1db_below": plateau - below.iloc[-1] if len(below) else np.nan,
                     "psnr_gain_per_db_above": 0.0})
    learned = main_runs(agg)
    for (system, run, rho, s), c in learned.groupby(["system", "run", "rho", "snr_train"]):
        try:
            t = float(s)
        except ValueError:
            continue
        c = c.set_index("snr_test").psnr

        def at(v):
            return c.get(v, np.nan)
        rows.append({"system": system, "config": run, "rho": rho, "cliff_snr_db": np.nan,
                     "psnr_plateau": np.nan,
                     "psnr_drop_1db_below": (at(t) - at(t - 4)) / 4,
                     "psnr_gain_per_db_above": (at(t + 4) - at(t)) / 4})
    if rows:
        df = pd.DataFrame(rows)
        tables.mkdir(parents=True, exist_ok=True)
        df.to_csv(tables / f"cliff_{ds}.csv", index=False)
        (tables / f"cliff_{ds}.md").write_text(
            "For A: cliff SNR = first test SNR with P(delivery) >= 0.5; plateau = mean PSNR above it; "
            "drop = PSNR lost 1 dB below the cliff. For B/C: average PSNR change per dB over the 4 dB "
            "below and above the training SNR.\n\n" + df.to_markdown(index=False, floatfmt=".2f"))
        say(f"wrote table cliff_{ds}")


def plot_cliff(agg, ds, out, train_snr="7"):
    learned = main_runs(agg)
    for rho in sorted(agg.rho.unique(), key=Fraction):
        a = agg[(agg.system == "A") & (agg.rho == rho) & (agg.mcs != "capacity")]
        l = learned[(learned.rho == rho) & (learned.snr_train == train_snr)]
        if a.empty or l.empty:
            continue
        fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
        for ax, m in zip(axes, ("psnr", "cls_top1_agree")):
            if m not in agg or agg[m].isna().all():
                ax.axis("off")
                continue
            for method in sorted(a.method.unique()):
                for i, mcs in enumerate([x for x in MCS_TABLE if x in set(a.mcs)]):
                    c = a[(a.method == method) & (a.mcs == mcs)].sort_values("snr_test")
                    ax.plot(c.snr_test, c[m], color=plt.cm.viridis(i / 5), lw=1.3,
                            ls="-" if codec_of(method) == "jpeg" else "--", label=f"A {codec_of(method)} {mcs}")
            for system in ("B", "C"):
                c = l[l.system == system].sort_values("snr_test")
                ax.plot(c.snr_test, c[m], color=SYS_COLOR[system], lw=2.5, label=f"{system} trained at {train_snr} dB")
            ax.axvline(float(train_snr), color="gray", lw=0.8, ls=":")
            ax.set_xlabel("Test SNR (dB)")
            ax.set_ylabel(METRICS[m][0])
            ax.grid(alpha=0.3)
        axes[0].legend(fontsize=7, ncol=2)
        fig.suptitle(f"{ds}: cliff effect (A, fixed MCS) vs graceful degradation (B, C), rho = {rho}")
        fig.tight_layout()
        savefig(fig, out, f"cliff_{ds}_r{rho_file(rho)}")


def plot_link(agg, ds, out):
    a = agg[(agg.system == "A") & (agg.mcs != "capacity")]
    if not a.empty:
        rhos = sorted(a.rho.unique(), key=Fraction)
        fig, axes = plt.subplots(1, len(rhos), figsize=(4.2 * len(rhos), 3.4), squeeze=False)
        for ax, rho in zip(axes.flat, rhos):
            first = sorted(a.method.unique())[0]
            for i, mcs in enumerate([x for x in MCS_TABLE if x in set(a.mcs)]):
                c = a[(a.rho == rho) & (a.mcs == mcs) & (a.method == first)].sort_values("snr_test")
                ax.plot(c.snr_test, c.success, color=plt.cm.viridis(i / 5), label=mcs)
            ax.set_title(f"rho = {rho} ({first})")
            ax.set_xlabel("Test SNR (dB)")
            ax.set_ylabel("P(delivered); 0 if the codec\ncannot fit the bit budget", fontsize=8)
            ax.grid(alpha=0.3)
        axes.flat[0].legend(fontsize=7)
        fig.tight_layout()
        savefig(fig, out, f"link_success_{ds}")


def plot_bler(results, out):
    bler = results / "separate" / "bler.csv"
    if bler.exists():
        b = pd.read_csv(bler)
        fig, ax = plt.subplots(figsize=(5.5, 3.6))
        for i, (mcs, c) in enumerate(b.groupby("mcs")):
            c = c.sort_values("snr_db")
            ax.semilogy(c.snr_db, c.bler.clip(lower=1e-5), "o-", ms=3, label=mcs,
                        color=plt.cm.viridis(list(MCS_TABLE).index(mcs) / 5 if mcs in MCS_TABLE else i / 5))
        ax.set_xlabel("SNR per complex symbol (dB)")
        ax.set_ylabel("Codeword error rate (6144 bits)")
        ax.set_ylim(1e-5, 1.5)
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=7)
        fig.tight_layout()
        savefig(fig, out, "bler")


# ------------------------------------------------------------------------------ A4
def plot_mismatch(agg, ds, out):
    learned = main_runs(agg)
    for (system, rho), l in learned.groupby(["system", "rho"]):
        labels = train_order(l.snr_train.unique())
        if len(labels) < 2:
            continue
        metrics = [m for m in ("psnr", "cls_top1_agree") if m in l and l[m].notna().any()]
        fig, axes = plt.subplots(2, len(metrics), figsize=(6.5 * len(metrics), 7.5), squeeze=False)
        for j, m in enumerate(metrics):
            pivot = l.pivot_table(index="snr_train", columns="snr_test", values=m).reindex(labels)
            ax = axes[0, j]
            im = ax.imshow(pivot.values, aspect="auto", cmap="viridis" if METRICS[m][1] else "viridis_r")
            ax.set_yticks(range(len(labels)), [f"{s} dB" for s in labels])
            cols = list(pivot.columns)
            step = max(1, len(cols) // 10)
            ax.set_xticks(range(0, len(cols), step), [f"{c:g}" for c in cols[::step]])
            ax.set_xlabel("Test SNR (dB)")
            ax.set_ylabel("Training SNR")
            ax.set_title(METRICS[m][0])
            fig.colorbar(im, ax=ax)
            ax = axes[1, j]
            for i, s in enumerate(labels):
                c = l[l.snr_train == s].sort_values("snr_test")
                ax.plot(c.snr_test, c[m], color=plt.cm.plasma(i / max(1, len(labels) - 1)),
                        label=f"trained at {s} dB")
            ax.set_xlabel("Test SNR (dB)")
            ax.set_ylabel(METRICS[m][0])
            ax.grid(alpha=0.3)
            ax.legend(fontsize=7)
        fig.suptitle(f"{ds}: train/test SNR mismatch, system {system}, rho = {rho}")
        fig.tight_layout()
        savefig(fig, out, f"mismatch_{ds}_{system}_r{rho_file(rho)}")


# ------------------------------------------------------------------------------ A6 + ablation
def plot_tradeoff(agg, ds, out, tables, rho="1/24", train_snr="7"):
    pts = agg[(agg.system.isin(["B", "C"])) & (agg.rho == rho) & (agg.snr_train == train_snr)]
    if pts.empty:
        return
    test_snrs = [s for s in (1.0, float(train_snr), 13.0) if np.isclose(pts.snr_test, s).any()]
    metrics = [m for m in ("lpips", "cls_top1_agree", "clip_cos") if m in pts and pts[m].notna().any()]
    if not metrics:
        return
    fig, axes = plt.subplots(len(test_snrs), len(metrics), figsize=(4.6 * len(metrics), 3.8 * len(test_snrs)),
                             squeeze=False)
    for i, snr in enumerate(test_snrs):
        p = pts[np.isclose(pts.snr_test, snr)]
        env = {m: envelope(agg[(agg.rho == rho) & np.isclose(agg.snr_test, snr)], m) for m in metrics}
        for j, m in enumerate(metrics):
            ax = axes[i, j]
            for _, r in p.iterrows():
                ax.scatter(r[m], r.psnr, color=SYS_COLOR[r.system], s=30)
                ax.annotate(r.run.replace(f"_r{rho_file(rho)}_s{train_snr}", ""), (r[m], r.psnr),
                            fontsize=7, xytext=(3, 3), textcoords="offset points")
            for _, r in env[m].iterrows():
                ax.scatter(r[m], r.psnr, color="black", marker="x")
                ax.annotate(f"A {codec_of(r.method)} {r.mcs}", (r[m], r.psnr), fontsize=7,
                            xytext=(3, -9), textcoords="offset points")
            ax.set_xlabel(METRICS[m][0])
            ax.set_ylabel("PSNR (dB)")
            ax.set_title(f"test SNR {snr:g} dB")
            ax.grid(alpha=0.3)
    fig.suptitle(f"{ds}: fidelity vs perceptual/semantic quality (rho = {rho}, trained at {train_snr} dB)")
    fig.tight_layout()
    savefig(fig, out, f"tradeoff_{ds}")

    keep = [m for m in METRICS if m in pts and pts[m].notna().any()]
    tab = pts[pts.snr_test.isin(test_snrs)][["run", "snr_test"] + keep].sort_values(["snr_test", "run"])
    tables.mkdir(parents=True, exist_ok=True)
    tab.to_csv(tables / f"ablation_{ds}.csv", index=False)
    (tables / f"ablation_{ds}.md").write_text(tab.to_markdown(index=False, floatfmt=".4f"))
    say(f"wrote table ablation_{ds}")


def plot_visual(agg, ds, out, results, data_root, rho="1/24", train_snr="7"):
    if ds != "kodak":
        return
    from p07.comm.separate import JpegCodec, mean_image
    from p07.data import load_image

    ex_root = results / "examples"
    runs = {s: f"{s}_r{rho_file(rho)}_s{train_snr}" for s in ("B", "C")}
    if not all((ex_root / r).is_dir() for r in runs.values()):
        return
    files = sorted((ex_root / runs["C"]).glob("*.png"))
    combos = sorted({(f.stem.split("_snr")[0], float(f.stem.split("_snr")[1])) for f in files})
    if not combos:
        return
    raw = load_dataset(results, ds)
    a = raw[(raw.system == "A") & (raw.method == "jpeg+ldpc") & (raw.rho == rho)] if raw is not None else None
    codec = JpegCodec()
    fig, axes = plt.subplots(len(combos), 4, figsize=(16, 3.6 * len(combos)), squeeze=False,
                             constrained_layout=True)
    for i, (item, snr) in enumerate(combos):
        x = load_image(data_root / "kodak" / f"{item}.png")
        panels = [("original", x, "")]
        if a is not None and not a.empty:
            pts = a[(a["item"] == item) & np.isclose(a.snr_test, snr) & (a.realization == 0) & (a.mcs != "capacity")]
            if not pts.empty:
                best = pts.loc[pts.psnr.idxmax()]
                img = mean_image(x)
                if best.success:
                    k = channel_uses(*x.shape[-2:], rho)
                    fit = codec.fit(item, x, mcs_budget(k, MCS_TABLE[best.mcs])[1])
                    img = codec.decode(item, x, fit[0])
                panels.append((f"A JPEG+LDPC {best.mcs}", img,
                               f"PSNR {best.psnr:.2f}" + (f"  LPIPS {best.lpips:.3f}" if not pd.isna(best.lpips) else "")))
            else:
                panels.append(("A (no data)", None, ""))
        else:
            panels.append(("A (no data)", None, ""))
        for s in ("B", "C"):
            path = ex_root / runs[s] / f"{item}_snr{snr:g}.png"
            row = raw[(raw.run == runs[s]) & (raw["item"] == item) & np.isclose(raw.snr_test, snr)
                      & (raw.realization == 0)] if raw is not None else pd.DataFrame()
            txt = ""
            if not row.empty:
                r = row.iloc[0]
                txt = f"PSNR {r.psnr:.2f}" + (f"  LPIPS {r.lpips:.3f}" if not pd.isna(r.lpips) else "")
            panels.append((f"{s} ({runs[s]})", load_image(path) if path.exists() else None, txt))
        for ax, (title, img, txt) in zip(axes[i], panels):
            if img is not None:
                ax.imshow(img.permute(1, 2, 0).numpy())
            ax.set_title(f"{title}\n{item}, test SNR {snr:g} dB" if title == "original" else title, fontsize=8)
            ax.set_xlabel(txt, fontsize=8)
            ax.set_xticks([])
            ax.set_yticks([])
    savefig(fig, out, f"visual_{ds}")


def plot_video_frames(df, ds, out, rho="1/24", train_snr="7", snrs=(1.0, 13.0)):
    if not ds.startswith("uvg") or df is None:
        return
    clip = sorted(df["item"].unique())[0]
    d = df[(df["item"] == clip) & (df.rho == rho) & (df.realization == 0)]
    if d.empty:
        return
    fig, axes = plt.subplots(1, len(snrs), figsize=(6 * len(snrs), 3.6), squeeze=False)
    for ax, snr in zip(axes.flat, snrs):
        e = d[np.isclose(d.snr_test, snr)]
        for method in sorted(e[e.system == "A"].method.unique()):
            a = e[(e.method == method) & (e.mcs != "capacity")]
            if a.empty:
                continue
            best = a.groupby("mcs").psnr.mean().idxmax()
            c = a[a.mcs == best].sort_values("frame")
            ax.plot(c.frame, c.psnr, color=CODEC_COLOR.get(codec_of(method), "gray"), label=f"A {method} {best}")
        for s in ("B", "C"):
            c = e[e.run == f"{s}_r{rho_file(rho)}_s{train_snr}"].sort_values("frame")
            if not c.empty:
                ax.plot(c.frame, c.psnr, color=SYS_COLOR[s], label=f"{s} trained at {train_snr} dB")
        ax.set_title(f"{clip}, rho = {rho}, test SNR {snr:g} dB")
        ax.set_xlabel("Frame")
        ax.set_ylabel("PSNR (dB)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.tight_layout()
    savefig(fig, out, f"video_frames_{ds}_{clip}")


def plot_training(runs_dir: Path, out: Path):
    for system in ("B", "C"):
        runs = sorted(p for p in runs_dir.glob(f"{system}_*") if (p / "log.csv").exists() and not p.name.endswith("_desktop-trial"))
        if not runs:
            continue
        fig, axes = plt.subplots(1, 3, figsize=(16, 3.8))
        for i, r in enumerate(runs):
            log = pd.read_csv(r / "log.csv")
            color = plt.cm.tab20(i % 20)
            axes[0].plot(log.step, log.loss, color=color, lw=0.8, label=r.name)
            axes[1].plot(log.step, log.psnr, color=color, lw=0.8)
            if (r / "val.csv").exists():
                val = pd.read_csv(r / "val.csv")
                axes[2].plot(val.step, val.val_psnr, "o-", ms=2, color=color, lw=0.8)
        for ax, t in zip(axes, ("training loss", "training PSNR (dB)", "validation PSNR (dB)")):
            ax.set_xlabel("step")
            ax.set_title(t)
            ax.grid(alpha=0.3)
        axes[0].set_yscale("log")
        axes[0].legend(fontsize=6, ncol=2)
        fig.tight_layout()
        savefig(fig, out, f"training_{system}")


def write_summary(agg, ds, tables):
    tables.mkdir(parents=True, exist_ok=True)
    agg.to_csv(tables / f"summary_{ds}.csv", index=False)
    say(f"wrote table summary_{ds}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(ROOT / "results"))
    ap.add_argument("--runs", default=str(ROOT / "runs"))
    ap.add_argument("--data", default=str(ROOT / "data"))
    ap.add_argument("--datasets", default="kodak,uvg30,uvg120")
    ap.add_argument("--train-snrs", default="1,7,13,rand0-20", help="B/C curves in quality_vs_snr")
    ap.add_argument("--rate-snrs", default="1,7,13,19", help="test SNRs of quality_vs_rate")
    ap.add_argument("--no-mcs-lines", action="store_true")
    args = ap.parse_args()
    results = Path(args.results)
    out, tables = results / "figures", results / "tables"
    train_snrs = args.train_snrs.split(",")
    for ds in args.datasets.split(","):
        df = load_dataset(results, ds)
        if df is None:
            say(f"no results for {ds}, skipping")
            continue
        agg = aggregate(df)
        write_summary(agg, ds, tables)
        plot_quality_vs_snr(agg, ds, out, train_snrs, not args.no_mcs_lines)
        plot_quality_vs_rate(agg, ds, out, [float(s) for s in args.rate_snrs.split(",")])
        cliff_table(agg, ds, tables)
        plot_cliff(agg, ds, out)
        plot_link(agg, ds, out)
        plot_mismatch(agg, ds, out)
        plot_tradeoff(agg, ds, out, tables)
        plot_visual(agg, ds, out, results, Path(args.data))
        plot_video_frames(df, ds, out)
    plot_bler(results, out)
    plot_training(Path(args.runs), out)


if __name__ == "__main__":
    main()
