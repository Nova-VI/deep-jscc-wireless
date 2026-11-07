"""Export selected model weights and training records as a ZIP archive."""
import argparse
from importlib.metadata import version
import json
from pathlib import Path
import zipfile


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('runs', nargs='+', type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--include-resume', action='store_true')
    args = parser.parse_args()
    if args.out.exists():
        parser.error('Output already exists; choose a new archive name')
    for run in args.runs:
        for required in ('config.yaml', 'ckpt_best.pt'):
            if not (run / required).is_file():
                parser.error(f'Missing {run / required}')
        if args.include_resume and not (run / 'ckpt_last.pt').is_file():
            parser.error(f'Missing resume checkpoint in {run}')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_name(args.out.name + '.part')
    with zipfile.ZipFile(temporary, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        for run in args.runs:
            names = ['config.yaml', 'ckpt_best.pt', 'done.json', 'val.csv', 'log.csv']
            if args.include_resume:
                names.append('ckpt_last.pt')
            for name in names:
                path = run / name
                if path.is_file():
                    archive.write(path, arcname=f'{run.name}/{name}')
        archive.writestr('environment.json', json.dumps({
            package: version(package) for package in
            ('torch', 'torchvision', 'numpy', 'lpips', 'pytorch-msssim', 'pillow', 'pyyaml')
        }, indent=2))
    temporary.replace(args.out)
    print(args.out.resolve())
    print('Extract model folders under runs/ on a machine using the same source revision.')


if __name__ == '__main__':
    main()
