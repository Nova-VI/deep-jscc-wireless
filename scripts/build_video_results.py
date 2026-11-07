"""Validate framewise video scores and generate plots and comparison clips."""
from pathlib import Path
import hashlib
import json
import sys
import importlib.metadata
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont
import imageio_ffmpeg

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from p07.metrics import FULL_KEYS

OUT = ROOT / 'results' / 'video_mandatory'
FIG = OUT / 'figures'
TAB = OUT / 'tables'
DEMO = OUT / 'demos'
COLORS = {'A': '#39465b', 'B': '#157f91', 'C': '#cb603c'}
METRICS = [('psnr', 'PSNR (dB; higher is better)'),
           ('ssim', 'SSIM (higher is better)'),
           ('msssim', 'MS-SSIM (higher is better)'),
           ('lpips', 'LPIPS-Alex (lower is better)'),
           ('clip_cos', 'CLIP similarity (higher is better)'),
           ('cls_top1_agree', 'Classifier agreement (higher is better)')]


def save(fig, name):
    fig.savefig(FIG / f'{name}.png', dpi=180, bbox_inches='tight', facecolor='white')
    fig.savefig(FIG / f'{name}.pdf', bbox_inches='tight', facecolor='white')
    plt.close(fig)


def load_validate():
    protocol = json.loads((OUT / 'protocol.json').read_text())
    rows = []
    metric_keys = list(FULL_KEYS)
    for path in sorted((OUT / 'uvg30').glob('*.csv')):
        df = pd.read_csv(path)
        expected = 25920 if path.stem == 'A_jpeg' else 2160
        assert len(df) == expected, (path, len(df), expected)
        assert set(df.item) == set(protocol['clips'])
        assert set(df.snr_test) == set(protocol['snrs_db'])
        assert set(df.realization) == {0, 1}
        assert set(df.frame) == set(range(60))
        assert np.isfinite(df[metric_keys].to_numpy()).all(), path
        assert not df.duplicated(['run', 'rho', 'mcs', 'item', 'frame', 'snr_test', 'realization']).any()
        assert set(df.channel) == {'awgn'}
        assert all(size == 2160 for size in df.groupby(['run', 'rho', 'mcs'], dropna=False).size())
        if path.stem != 'A_jpeg':
            assert set(df.snr_train) == {7}
            assert set(df.run) == {path.stem}
        else:
            assert df.mcs.nunique() == 6 and set(df.rho) == {'1/24', '1/12'}
        rows.append(df)
    assert len(rows) == 5, 'Need four neural runs and one baseline CSV'
    return pd.concat(rows, ignore_index=True), protocol


def summaries(df):
    keys = ['system', 'rho', 'run', 'mcs', 'item', 'snr_test']
    clip = df.groupby(keys, dropna=False)[list(FULL_KEYS) + ['success', 'bpp']].mean().reset_index()
    clip.to_csv(TAB / 'per_clip.csv', index=False)
    grouped = clip.groupby(['system', 'rho', 'run', 'mcs', 'snr_test'], dropna=False)
    avg = grouped[list(FULL_KEYS) + ['success', 'bpp']].mean().reset_index()
    avg.to_csv(TAB / 'all_mcs_by_snr.csv', index=False)
    a = avg[avg.system == 'A'].copy()
    # One MCS selected by overall PSNR per rate/SNR, reused across all metrics/clips.
    envelope = a.loc[a.groupby(['rho', 'snr_test']).psnr.idxmax()].copy()
    envelope.to_csv(TAB / 'jpeg_descriptive_envelope.csv', index=False)
    main = pd.concat([avg[avg.system != 'A'], envelope], ignore_index=True)
    main.to_csv(TAB / 'main_comparison.csv', index=False)
    selected = envelope[['rho', 'snr_test', 'mcs']]
    a_clip = clip[clip.system == 'A'].merge(selected, on=['rho', 'snr_test', 'mcs'])
    main_clip = pd.concat([clip[clip.system != 'A'], a_clip], ignore_index=True)
    main_clip.to_csv(TAB / 'main_per_clip.csv', index=False)
    return avg, main, main_clip, envelope


def plots(avg, main, clip):
    for rho in ['1/24', '1/12']:
        fig, axes = plt.subplots(3, 2, figsize=(11, 10), layout='constrained')
        for ax, (metric, label) in zip(axes.flat, METRICS):
            for system in ['A', 'B', 'C']:
                g = main[(main.rho == rho) & (main.system == system)].sort_values('snr_test')
                name = 'JPEG, descriptive MCS envelope' if system == 'A' else f'{system}, trained at 7 dB'
                ax.plot(g.snr_test, g[metric], '-o', color=COLORS[system], label=name, markersize=4)
            ax.set(xlabel='Test SNR (dB)', ylabel=label)
            ax.grid(alpha=.2)
        axes[0, 0].legend(fontsize=8)
        fig.suptitle(f'Framewise video | channel-use ratio {rho}\n3 clips, 60 frames each, 2 noise draws; equal weight per clip')
        save(fig, f'quality_vs_snr_r{rho.replace("/", "-")}')
        fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout='constrained')
        for mcs, g in avg[(avg.system == 'A') & (avg.rho == rho)].groupby('mcs'):
            g = g.sort_values('snr_test')
            axes[0].plot(g.snr_test, g.psnr, '-o', markersize=3, label=mcs)
            axes[1].plot(g.snr_test, g.success, '-o', markersize=3, label=mcs)
        for s in ['B', 'C']:
            g = main[(main.system == s) & (main.rho == rho)].sort_values('snr_test')
            axes[0].plot(g.snr_test, g.psnr, '-o', lw=2.5, color=COLORS[s], label=s)
        axes[0].set(xlabel='Test SNR (dB)', ylabel='PSNR (dB)')
        axes[1].set(xlabel='Test SNR (dB)', ylabel='Delivered frame fraction', ylim=(-.03, 1.03))
        axes[0].legend(fontsize=7, ncol=2)
        for ax in axes:
            ax.grid(alpha=.2)
        fig.suptitle(f'Fixed-MCS cliff behavior | ratio {rho} | last-delivered-frame concealment')
        save(fig, f'cliff_r{rho.replace("/", "-")}')
    fig, axes = plt.subplots(3, 2, figsize=(11, 10), layout='constrained')
    for ax, (metric, label) in zip(axes.flat, METRICS):
        for s in ['A', 'B', 'C']:
            g = main[(main.snr_test == 7) & (main.system == s)].copy()
            g['rate'] = g.rho.map({'1/24': 1/24, '1/12': 1/12})
            g = g.sort_values('rate')
            ax.plot(g.rate, g[metric], '-o', color=COLORS[s], label=s)
        ax.set(xticks=[1/24, 1/12], xticklabels=['1/24', '1/12'], xlabel='Complex uses / source value', ylabel=label)
        ax.grid(alpha=.2)
    axes[0, 0].legend()
    fig.suptitle('Video quality versus channel-use budget at 7 dB\nDescriptive comparison: 1/24 B base trained 46k, 1/12 B base 10k; C adds 5k')
    save(fig, 'quality_vs_budget_snr7')
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout='constrained')
    for ax, rho in zip(axes, ['1/24', '1/12']):
        for (item, system), g in clip[(clip.rho == rho) & (clip.system != 'A')].groupby(['item', 'system']):
            g = g.sort_values('snr_test')
            ax.plot(g.snr_test, g.lpips, '-o' if system == 'B' else '--s', label=f'{item}: {system}', markersize=3)
        ax.set(title=f'Ratio {rho}', xlabel='Test SNR (dB)', ylabel='LPIPS-Alex (lower is better)')
        ax.grid(alpha=.2)
        ax.legend(fontsize=7)
    fig.suptitle('Per-clip results: frames and noise draws are averaged within each clip')
    save(fig, 'per_clip_lpips')


def right_frames(path):
    reader = imageio_ffmpeg.read_frames(str(path), pix_fmt='rgb24')
    metadata = next(reader)
    w, h = metadata['size']
    assert (w, h) == (960, 256), (path, metadata)
    try:
        for raw in reader:
            frame = np.frombuffer(raw, np.uint8).reshape(h, w, 3)
            yield Image.fromarray(frame[:, 480:].copy())
    finally:
        reader.close()


def image_budget_plot():
    """Use the newly imported pair to complete the descriptive image rate comparison."""
    rows = []
    for rho in ['1/24', '1/12']:
        rate = rho.replace('/', '-')
        for system in ['B', 'C']:
            df = pd.read_csv(ROOT / 'results' / 'kodak' / f'{system}_r{rate}_s7.csv')
            assert len(df) == 7440
            means = df[df.snr_test == 7].groupby('item')[list(FULL_KEYS)].mean().mean()
            rows.append({'system': system, 'rho': rho, 'rate': eval_fraction(rho), **means.to_dict()})
        a = pd.read_csv(ROOT / 'results' / 'kodak' / 'A_jpeg.csv')
        a = a[(a.rho == rho) & (a.snr_test == 7) & (a.mcs != 'capacity')]
        means = a.groupby(['mcs', 'item'])[list(FULL_KEYS)].mean().groupby('mcs').mean()
        chosen = means.psnr.idxmax()
        rows.append({'system': 'A', 'rho': rho, 'rate': eval_fraction(rho), 'mcs': chosen, **means.loc[chosen].to_dict()})
    summary = pd.DataFrame(rows)
    summary.to_csv(TAB / 'image_quality_vs_budget_snr7.csv', index=False)
    fig, axes = plt.subplots(3, 2, figsize=(11, 10), layout='constrained')
    for ax, (metric, label) in zip(axes.flat, METRICS):
        for system in ['A', 'B', 'C']:
            g = summary[summary.system == system].sort_values('rate')
            ax.plot(g.rate, g[metric], '-o', color=COLORS[system], label=system)
        ax.set(xticks=[1/24, 1/12], xticklabels=['1/24', '1/12'], xlabel='Complex uses / source value', ylabel=label)
        ax.grid(alpha=.2)
    axes[0, 0].legend()
    fig.suptitle('Kodak image quality versus channel-use budget at 7 dB\nUnequal training exposure: 46k vs 10k base B updates; C adds 5k. JPEG uses descriptive MCS envelope.')
    save(fig, 'image_quality_vs_budget_snr7')


def image_snr_plots():
    """Complete image A/B/C curves using a common PSNR-selected MCS for all metrics."""
    baseline = pd.read_csv(ROOT / 'results' / 'kodak' / 'A_jpeg.csv')
    all_rows = []
    for rho in ['1/24', '1/12']:
        rate = rho.replace('/', '-')
        rows = []
        for system in ['B', 'C']:
            data = pd.read_csv(ROOT / 'results' / 'kodak' / f'{system}_r{rate}_s7.csv')
            means = data.groupby(['snr_test', 'item'])[list(FULL_KEYS)].mean().groupby('snr_test').mean().reset_index()
            means['system'], means['rho'] = system, rho
            rows.append(means)
        data = baseline[(baseline.rho == rho) & (baseline.mcs != 'capacity')]
        means = data.groupby(['snr_test', 'mcs', 'item'])[list(FULL_KEYS)].mean().groupby(['snr_test', 'mcs']).mean().reset_index()
        means = means.loc[means.groupby('snr_test').psnr.idxmax()].copy()
        means['system'], means['rho'] = 'A', rho
        rows.append(means)
        summary = pd.concat(rows, ignore_index=True)
        all_rows.append(summary)
        fig, axes = plt.subplots(3, 2, figsize=(11, 10), layout='constrained')
        for ax, (metric, label) in zip(axes.flat, METRICS):
            for system in ['A', 'B', 'C']:
                g = summary[summary.system == system].sort_values('snr_test')
                label_system = 'JPEG, descriptive MCS envelope' if system == 'A' else f'{system}, trained at 7 dB'
                ax.plot(g.snr_test, g[metric], '-', color=COLORS[system], label=label_system)
            ax.set(xlabel='Test SNR (dB)', ylabel=label)
            ax.grid(alpha=.2)
        axes[0, 0].legend(fontsize=8)
        fig.suptitle(f'Kodak images | channel-use ratio {rho}\n24 images, 31 test SNRs, 10 noise draws; equal weight per image')
        save(fig, f'image_quality_vs_snr_r{rate}')
    pd.concat(all_rows, ignore_index=True).to_csv(TAB / 'image_main_comparison.csv', index=False)


def eval_fraction(text):
    from fractions import Fraction
    return float(Fraction(text))


def demos(envelope, protocol):
    font_path = Path('C:/Windows/Fonts/arial.ttf')
    font = ImageFont.truetype(str(font_path), 19) if font_path.exists() else ImageFont.load_default()
    small = ImageFont.truetype(str(font_path), 15) if font_path.exists() else ImageFont.load_default()
    selected = []
    for rho in ['1/24', '1/12']:
        rate = rho.replace('/', '-')
        directory = DEMO / f'r{rate}'
        directory.mkdir(parents=True, exist_ok=True)
        for clip in protocol['clips']:
            for snr in [1, 7, 13]:
                match = envelope[(envelope.rho == rho) & (envelope.snr_test == snr)].iloc[0]
                mcs = match.mcs
                paths = [OUT / 'videos' / 'A_jpeg' / f'r{rate}' / mcs.replace('/', '-') / f'{clip}_snr{snr}.mp4',
                         *[OUT / 'videos' / f'{s}_r{rate}_s7' / f'{clip}_snr{snr}.mp4' for s in ['B', 'C']]]
                streams = [right_frames(p) for p in paths]
                dest = directory / f'{clip}_snr{snr}.mp4'
                writer = imageio_ffmpeg.write_frames(str(dest), (960, 608), fps=30, codec='libx264',
                                                    quality=8, macro_block_size=8, ffmpeg_log_level='error')
                writer.send(None)
                try:
                    for frame in range(60):
                        src = ROOT / 'data' / 'uvg_mandatory' / clip / '30fps' / f'frame_{frame:04d}.png'
                        with Image.open(src) as source:
                            panels = [source.copy(), *[next(stream) for stream in streams]]
                        canvas = Image.new('RGB', (960, 608), '#101a26')
                        draw = ImageDraw.Draw(canvas)
                        for i, (panel, label) in enumerate(zip(panels, ['Source', f'A: JPEG + LDPC/QAM ({mcs})', 'B: pixel fidelity', 'C: perceptual / semantic'])):
                            x, y = (i % 2) * 480, (i // 2) * 288
                            draw.text((x + 10, y + 5), label, font=font, fill='white')
                            canvas.paste(panel, (x, y + 32))
                        draw.text((10, 583), f'{clip} | ratio {rho} | test {snr} dB | first noise draw | frame {frame+1}/60', font=small, fill='white')
                        writer.send(np.asarray(canvas))
                        if frame == 30:
                            canvas.save(directory / f'{clip}_snr{snr}.png')
                finally:
                    writer.close()
                    for stream in streams:
                        stream.close()
                selected.append({'rho': rho, 'clip': clip, 'snr': snr, 'mcs': mcs,
                                 'file': str(dest.relative_to(OUT)), 'frames': 60, 'fps': 30})
                print('Demo', dest, flush=True)
    (OUT / 'demo_provenance.json').write_text(json.dumps(selected, indent=2) + '\n')


def write_completion(df, protocol):
    complete = {'status': 'complete', 'learned_models': 4, 'clips': protocol['clips'],
                'frames_per_clip': 60, 'snrs_db': protocol['snrs_db'], 'noise_draws': 2,
                'raw_rows': len(df), 'learned_rows': int((df.system != 'A').sum()),
                'jpeg_rows': int((df.system == 'A').sum()),
                'raw_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                               for p in sorted((OUT / 'uvg30').glob('*.csv'))}}
    complete['dependencies'] = {name: importlib.metadata.version(name) for name in
                                ['torch', 'torchvision', 'numpy', 'pandas', 'matplotlib',
                                 'pillow', 'lpips', 'open_clip_torch', 'pytorch-msssim']}
    complete['source_sha256'] = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                                for p in [*sorted((ROOT / 'p07').rglob('*.py')),
                                          *[ROOT / 'scripts' / n for n in ['run_mandatory_video.py',
                                           'build_video_results.py', 'evaluate_learned.py', 'run_separate.py']]]}
    (OUT / 'completion.json').write_text(json.dumps(complete, indent=2) + '\n')


def main():
    for p in [FIG, TAB, DEMO]:
        p.mkdir(parents=True, exist_ok=True)
    df, protocol = load_validate()
    avg, main, clip, envelope = summaries(df)
    plots(avg, main, clip)
    image_budget_plot()
    image_snr_plots()
    demos(envelope, protocol)
    write_completion(df, protocol)


if __name__ == '__main__':
    main()
