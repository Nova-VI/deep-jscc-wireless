"""Prepare UVG frames and evaluate the four 7 dB models and JPEG."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import subprocess
import sys
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
CLIPS = ['Beauty', 'HoneyBee', 'ShakeNDry']
SNRS = [-5, 1, 7, 13, 19, 25]
RUNS = [f'{system}_r{rate}_s7' for rate in ['1-24', '1-12'] for system in ['B', 'C']]
DEST = ROOT / 'data' / 'uvg_mandatory'
OUT = ROOT / 'results' / 'video_mandatory'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare():
    manifest = {'clips': CLIPS, 'frames_per_clip': 60, 'fps': 30,
                'size': [480, 256], 'resize': 'Pillow LANCZOS from prepared 960x512 RGB',
                'source': 'UVG first 240 source frames, every fourth frame; first 60 retained',
                'snrs_db': SNRS, 'realizations': 2, 'channel': 'AWGN',
                'rhos': ['1/24', '1/12'], 'evaluation': 'framewise, no temporal neural state',
                'metrics': 'full eight metrics; score uncompressed reconstructions',
                'baseline': 'JPEG + LDPC/QAM BLER abstraction, all six MCS, last-frame concealment',
                'seed': 'p07.evaluation.noise_seed; batch=1',
                'precision': 'Float32; unchanged model/channel/loss definitions',
                'cpu_threads': 4,
                'frames': {}, 'models': {}}
    for clip in CLIPS:
        files = sorted((ROOT / 'data' / 'uvg' / clip / '30fps').glob('*.png'))[:60]
        if len(files) != 60:
            raise RuntimeError(f'{clip}: need 60 prepared frames, found {len(files)}')
        target = DEST / clip / '30fps'
        target.mkdir(parents=True, exist_ok=True)
        manifest['frames'][clip] = []
        for src in files:
            dst = target / src.name
            with Image.open(src) as im:
                assert im.size == (960, 512), (src, im.size)
                im.resize((480, 256), Image.Resampling.LANCZOS).save(dst)
            manifest['frames'][clip].append({'name': src.name, 'source_sha256': sha(src),
                                              'evaluation_sha256': sha(dst)})
    for run in RUNS:
        directory = ROOT / 'runs' / run
        manifest['models'][run] = {'weights_sha256': sha(directory / 'ckpt_best.pt'),
                                   'config_sha256': sha(directory / 'config.yaml'),
                                   'completion': json.loads((directory / 'done.json').read_text())}
    OUT.mkdir(parents=True, exist_ok=True)
    cached = OUT / 'separate' / 'bler.csv'
    cached.parent.mkdir(parents=True, exist_ok=True)
    # The recorded protocol hashes the CSV with CRLF line endings.
    bler = ROOT / 'results' / 'separate' / 'bler.csv'
    cached.write_bytes(bler.read_bytes().replace(b'\r\n', b'\n').replace(b'\n', b'\r\n'))
    manifest['bler_sha256'] = sha(cached)
    manifest_path = OUT / 'protocol.json'
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text())
        if previous != manifest:
            raise RuntimeError('Existing video protocol differs. Use a separate output directory for changed data/models.')
    manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
    print('Prepared 180 frames and recorded hashes.', flush=True)


def run_job(label, argv, expected=None):
    import pandas as pd
    if expected and expected.exists():
        df = pd.read_csv(expected)
        expected_rows = 60 * 3 * 6 * 2 * (12 if label == 'A_jpeg' else 1)
        assert len(df) == expected_rows, (expected, len(df), expected_rows)
        print(f'SKIP verified complete {label}: {len(df)} rows', flush=True)
        return
    command = [sys.executable, '-u', *argv]
    logfile = ROOT / 'logs' / f'video_{label}.log'
    print(f'RUN {label}: {subprocess.list2cmdline(command)}; log={logfile}', flush=True)
    logfile.parent.mkdir(exist_ok=True)
    with logfile.open('w', encoding='utf-8') as log:
        subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
    print(f'DONE {label}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    os.environ.setdefault('PYTHONUTF8', '1')
    os.environ['OMP_NUM_THREADS'] = '4'
    os.environ['MKL_NUM_THREADS'] = '4'
    prepare()
    if args.prepare_only:
        return
    common = ['--dataset', 'uvg', '--uvg', str(DEST), '--clips', ','.join(CLIPS),
              '--frames', '60', '--fps', '30', '--snr=' + ','.join(map(str, SNRS)),
              '--realizations', '2', '--metrics', 'full', '--out', str(OUT),
              '--save-video-snr', '1,7,13']
    for run in RUNS:
        run_job(run, ['scripts/evaluate_learned.py', str(ROOT / 'runs' / run),
                      '--batch', '1', *common], OUT / 'uvg30' / f'{run}.csv')
    run_job('A_jpeg', ['scripts/run_separate.py', '--codecs', 'jpeg', '--rhos', '1/24,1/12',
                       '--no-capacity', *common], OUT / 'uvg30' / 'A_jpeg.csv')
    run_job('figures', ['scripts/build_video_results.py'])
    print('Video evaluation complete. See results/video_mandatory/README.md', flush=True)


if __name__ == '__main__':
    main()
