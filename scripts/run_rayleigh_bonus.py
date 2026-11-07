"""Evaluate AWGN-trained B7/C7 on block Rayleigh fading."""
from pathlib import Path
import hashlib
import importlib.metadata
import json
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / 'results' / 'rayleigh_bonus'
SNRS = [-5, 1, 7, 13, 19, 25]
RUNS = ['B_r1-24_s7', 'C_r1-24_s7']


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare():
    manifest = {
        'experiment': 'AWGN-trained model robustness under channel mismatch',
        'dataset': 'Kodak', 'image_count': 24, 'rho': '1/24', 'snrs_db': SNRS,
        'realizations': 10, 'batch': 1, 'metrics': 'full eight metrics',
        'fading': 'block; one independent CN(0,1) coefficient per image transmission',
        'receiver': 'perfect channel knowledge; MMSE equalization',
        'channel_equations': 'y=h*x+n; x_hat=conj(h)*y/(abs(h)^2+sigma2)',
        'snr_definition': 'average transmit power / AWGN variance; E[abs(h)^2]=1',
        'transmit_power_per_complex_use': 1, 'training_channel': 'AWGN',
        'training_snr_db': 7, 'training_performed': False,
        'seed': 'p07.evaluation.noise_seed(image_index, test_snr); sequential draws, batch 1',
        'precision': 'Float32, existing defaults', 'cpu_threads': 4,
        'models': {}, 'inputs': {},
    }
    for run in RUNS:
        directory = ROOT / 'runs' / run
        manifest['models'][run] = {
            'checkpoint_sha256': sha(directory / 'ckpt_best.pt'),
            'config_sha256': sha(directory / 'config.yaml'),
            'completion': json.loads((directory / 'done.json').read_text()),
            'awgn_evaluation_sha256': sha(ROOT / 'results' / 'kodak' / f'{run}.csv'),
        }
    manifest['inputs'] = {p.name: sha(p) for p in sorted((ROOT / 'data' / 'kodak').glob('*.png'))}
    assert len(manifest['inputs']) == 24
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'protocol.json'
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise RuntimeError('Existing protocol differs; do not mix changed inputs with completed results.')
    path.write_text(json.dumps(manifest, indent=2) + '\n')
    return manifest


def run_evaluations():
    import pandas as pd
    for run in RUNS:
        result = OUT / 'kodak' / f'{run}_rayleigh.csv'
        if result.exists():
            assert len(pd.read_csv(result)) == 1440
            print('SKIP completed', run, flush=True)
            continue
        args = [sys.executable, '-u', 'scripts/evaluate_learned.py', str(ROOT / 'runs' / run),
                '--dataset', 'kodak', '--channel', 'rayleigh', '--batch', '1',
                '--snr=' + ','.join(map(str, SNRS)), '--realizations', '10',
                '--metrics', 'full', '--tag', '_rayleigh', '--out', str(OUT)]
        logpath = ROOT / 'logs' / f'rayleigh_{run}.log'
        print('RUN', run, 'log:', logpath, flush=True)
        logpath.parent.mkdir(exist_ok=True)
        with logpath.open('w', encoding='utf-8') as log:
            subprocess.run(args, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
        print('DONE', run, flush=True)


def analyze(protocol):
    import numpy as np
    import pandas as pd
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from PIL import Image
    from p07.metrics import FULL_KEYS

    figdir, tabledir = OUT / 'figures', OUT / 'tables'
    figdir.mkdir(exist_ok=True)
    tabledir.mkdir(exist_ok=True)
    metrics = list(FULL_KEYS)
    rows = []
    for run in RUNS:
        for channel, path in [('awgn', ROOT / 'results' / 'kodak' / f'{run}.csv'),
                              ('rayleigh', OUT / 'kodak' / f'{run}_rayleigh.csv')]:
            data = pd.read_csv(path)
            data = data[data.snr_test.isin(SNRS)].copy()
            assert len(data) == 1440, (run, channel, len(data))
            assert data.item.nunique() == 24 and set(data.realization) == set(range(10))
            assert set(data.snr_test) == set(SNRS) and set(data.channel) == {channel}
            assert set(data.rho) == {'1/24'} and set(data.snr_train) == {7}
            assert set(data.run) == {run}
            assert not data.duplicated(['item', 'snr_test', 'realization']).any()
            assert np.isfinite(data[metrics].to_numpy()).all()
            assert (data.groupby(['item', 'snr_test']).size() == 10).all()
            if channel == 'awgn':
                reference = OUT / 'reference_awgn'
                reference.mkdir(exist_ok=True)
                data.to_csv(reference / f'{run}_awgn_subset.csv', index=False)
            rows.append(data)
    data = pd.concat(rows, ignore_index=True)
    image_means = data.groupby(['system', 'channel', 'snr_test', 'item'])[metrics].mean().reset_index()
    image_means.to_csv(tabledir / 'per_image_means.csv', index=False)
    means = image_means.groupby(['system', 'channel', 'snr_test'])[metrics].mean().reset_index()
    means.to_csv(tabledir / 'comparison_by_snr.csv', index=False)
    means[means.snr_test.isin([1, 7, 13])].to_csv(tabledir / 'selected_snrs.csv', index=False)

    indices = np.random.default_rng(20261108).integers(0, 24, size=(20000, 24))
    differences = []
    for system in ['B', 'C']:
        for snr in SNRS:
            subset = image_means[(image_means.system == system) & (image_means.snr_test == snr)]
            awgn = subset[subset.channel == 'awgn'].set_index('item')[metrics].sort_index()
            fading = subset[subset.channel == 'rayleigh'].set_index('item')[metrics].reindex(awgn.index)
            delta = fading.to_numpy() - awgn.to_numpy()
            bootstrap = delta[indices].mean(axis=1)
            lo, hi = np.quantile(bootstrap, [.025, .975], axis=0)
            for j, metric in enumerate(metrics):
                differences.append({'system': system, 'snr_test': snr, 'metric': metric,
                                    'difference': 'Rayleigh minus AWGN', 'mean': delta[:, j].mean(),
                                    'ci95_low': lo[j], 'ci95_high': hi[j], 'image_count': 24})
    pd.DataFrame(differences).to_csv(tabledir / 'channel_difference_image_bootstrap.csv', index=False)
    quantiles = data.groupby(['system', 'channel', 'snr_test'])[['psnr', 'lpips', 'clip_cos']].quantile([.1, .5, .9])
    quantiles.to_csv(tabledir / 'reconstruction_quantiles.csv')

    def save(fig, name):
        fig.savefig(figdir / f'{name}.png', dpi=180, bbox_inches='tight', facecolor='white')
        fig.savefig(figdir / f'{name}.pdf', bbox_inches='tight', facecolor='white')
        plt.close(fig)

    colors = {'B': '#157f91', 'C': '#cb603c'}
    labels = [('psnr', 'PSNR (dB; higher is better)'), ('ssim', 'SSIM (higher is better)'),
              ('msssim', 'MS-SSIM (higher is better)'), ('lpips', 'LPIPS-Alex (lower is better)'),
              ('clip_cos', 'CLIP similarity (higher is better)'),
              ('cls_top1_agree', 'Classifier agreement (higher is better)')]
    fig, axes = plt.subplots(3, 2, figsize=(11, 10), layout='constrained')
    for ax, (metric, label) in zip(axes.flat, labels):
        for system in ['B', 'C']:
            for channel in ['awgn', 'rayleigh']:
                g = means[(means.system == system) & (means.channel == channel)].sort_values('snr_test')
                ax.plot(g.snr_test, g[metric], '-o' if channel == 'awgn' else '--s',
                        color=colors[system], label=f'{system}: {channel.upper() if channel == "awgn" else "Rayleigh"}', markersize=4)
        ax.set(xlabel='Average test SNR (dB)', ylabel=label)
        ax.grid(alpha=.2)
    axes[0, 0].legend(fontsize=8, ncol=2)
    fig.suptitle('Channel mismatch | AWGN-trained B7/C7 | ratio 1/24\n24 Kodak images, 10 draws; block Rayleigh, perfect receiver CSI, MMSE equalization')
    save(fig, 'awgn_vs_rayleigh')

    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout='constrained')
    for ax, (metric, label) in zip(axes, [labels[0], labels[3], labels[4]]):
        for system in ['B', 'C']:
            for channel in ['awgn', 'rayleigh']:
                values = np.sort(data[(data.system == system) & (data.channel == channel) & (data.snr_test == 7)][metric])
                ax.step(values, np.arange(1, len(values)+1)/len(values), where='post',
                        color=colors[system], linestyle='-' if channel == 'awgn' else '--', label=f'{system}: {channel}')
        ax.set(xlabel=label, ylabel='Empirical cumulative fraction')
        ax.grid(alpha=.2)
    axes[0].legend(fontsize=8)
    fig.suptitle('Reconstruction distributions at 7 dB | 240 outcomes per curve\nVariation combines image content and channel draws; not a universal outage estimate')
    save(fig, 'distribution_snr7')

    provenance = []
    for item in ['kodim04', 'kodim14', 'kodim23']:
        fig, axes = plt.subplots(3, 5, figsize=(15, 9), layout='constrained')
        for row, snr in enumerate([1, 7, 13]):
            paths = [ROOT / 'data' / 'kodak' / f'{item}.png']
            titles = ['Source']
            for system in ['B', 'C']:
                for channel in ['awgn', 'rayleigh']:
                    base = ROOT / 'results' if channel == 'awgn' else OUT
                    paths.append(base / 'examples' / f'{system}_r1-24_s7' / f'{item}_snr{snr}.png')
                    titles.append(f'{system}: {channel.upper() if channel == "awgn" else "Rayleigh"}')
            for col, (path, title) in enumerate(zip(paths, titles)):
                with Image.open(path) as im:
                    axes[row, col].imshow(im)
                axes[row, col].set_xticks([])
                axes[row, col].set_yticks([])
                if row == 0:
                    axes[row, col].set_title(title)
                if col == 0:
                    axes[row, col].set_ylabel(f'Test {snr} dB', fontsize=11)
                if col > 0:
                    system = 'B' if col <= 2 else 'C'
                    channel = 'awgn' if col in [1, 3] else 'rayleigh'
                    score = data[(data.system == system) & (data.channel == channel) &
                                 (data.item == item) & (data.snr_test == snr) & (data.realization == 0)].iloc[0]
                    axes[row, col].set_xlabel(f'PSNR {score.psnr:.2f} dB | LPIPS {score.lpips:.3f}', fontsize=8)
                    provenance.append({'item': item, 'snr': snr, 'system': system,
                                       'channel': channel, 'realization': 0, 'sha256': sha(path)})
        fig.suptitle(f'{item}: first channel draw, predetermined example images\nDifferent channel laws consume different random draws; these are not identical noise samples')
        save(fig, f'visual_{item}')
    (OUT / 'visual_provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')

    at7 = means[means.snr_test == 7]
    print('Test SNR 7 dB:', flush=True)
    print(at7[['system', 'channel', 'psnr', 'ssim', 'lpips', 'clip_cos', 'cls_top1_agree']].to_string(index=False), flush=True)
    completion = {
        'status': 'complete', 'new_rayleigh_rows': 2880, 'reused_awgn_rows': 2880,
        'rows_per_model_per_channel': 1440, 'image_count': 24, 'snrs_db': SNRS,
        'checkpoint_hashes_unchanged': True, 'summary_snr7': at7.to_dict(orient='records'),
        'raw_sha256': {p.name: sha(p) for p in sorted((OUT / 'kodak').glob('*.csv'))},
        'dependencies': {name: importlib.metadata.version(name) for name in
                         ['torch', 'torchvision', 'numpy', 'pandas', 'matplotlib', 'pillow', 'lpips', 'open_clip_torch']},
        'source_sha256': {str(p.relative_to(ROOT)): sha(p) for p in
                          [*sorted((ROOT / 'p07').rglob('*.py')),
                           ROOT / 'scripts' / 'run_rayleigh_bonus.py', ROOT / 'scripts' / 'evaluate_learned.py']},
    }
    for run, model in protocol['models'].items():
        assert sha(ROOT / 'runs' / run / 'ckpt_best.pt') == model['checkpoint_sha256']
    (OUT / 'completion.json').write_text(json.dumps(completion, indent=2) + '\n')


def main():
    os.environ['OMP_NUM_THREADS'] = '4'
    os.environ['MKL_NUM_THREADS'] = '4'
    os.environ.setdefault('PYTHONUTF8', '1')
    protocol = prepare()
    run_evaluations()
    analyze(protocol)


if __name__ == '__main__':
    main()
