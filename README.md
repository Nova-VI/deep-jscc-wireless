# Image and video transmission over noisy channels

INSAT · Future Mobile Networks · Project 07

Ali Dridi, Aymen Chahed, Ghaith Gtari and Rayenne Abid · Prof. Afif Meryem

[Article](report/article.pdf) · [Slides](report/slides.pdf) · [Experiments](EXPERIMENTS.md) · [Model downloads](https://github.com/Nova-VI/deep-jscc-wireless/releases)

We compared JPEG and CompressAI with LDPC/QAM (A) against two learned image transceivers. B minimizes mean squared error. C starts from B and fine-tunes the same network with L1, LPIPS and ResNet feature losses.

## Kodak results at 7 dB

Both learned models were trained at 7 dB. Each mean covers 24 images and ten noise draws per image. The channel-use ratio counts complex symbols per RGB source value.

| Channel-use ratio | Model | PSNR (dB) ↑ | LPIPS ↓ | CLIP similarity ↑ |
|---|---|---:|---:|---:|
| 1/24 | B7 | 28.60 | 0.199 | 0.971 |
| 1/24 | C7 | 27.06 | 0.146 | 0.980 |
| 1/12 | B7 | 26.37 | 0.385 | 0.947 |
| 1/12 | C7 | 25.90 | 0.272 | 0.980 |

At 1/24, fine-tuning reduced perceptual distance by 26.5% and cost 1.54 dB of PSNR. The 1/24 base received 46,000 updates and the 1/12 base received 10,000. This difference limits comparisons between budgets.

![JPEG, B7 and C7 on Kodak over AWGN at 1/24](results/video_mandatory/figures/image_quality_vs_snr_r1-24.png)

[Full Kodak results](results/tables/summary_kodak.csv) · [Framewise video](results/video_mandatory/) · [Rayleigh fading](results/rayleigh_bonus/)

## Checkpoints

| Budget | Training SNR | Download |
|---|---|---|
| 1/24 | 1, 7, 13 dB and uniform 0–20 dB | [Eight B and C models](https://github.com/Nova-VI/deep-jscc-wireless/releases/tag/r1-24-checkpoints) |
| 1/12 | 7 dB | [B7 and C7](https://github.com/Nova-VI/deep-jscc-wireless/releases/tag/r1-12-bc7-kodak-20261108) |

Extract each model ZIP into `runs/`. For example, `runs/B_r1-24_s7/` should contain `config.yaml`, `ckpt_best.pt` and `done.json`. The [SHA-256 manifest](checksums.sha256) covers all ten archives and the score download.

## Run a Kodak evaluation

The experiments used Python 3.12, PyTorch 2.9.1 and torchvision 0.24.1. In a new virtual environment, install the PyTorch build for the target device. The commands below use the default wheels.

~~~sh
python -m pip install torch==2.9.1 torchvision==0.24.1
python -m pip install -r requirements.txt -c constraints-training.txt
python -m pip install --no-deps compressai==1.2.8
python scripts/prepare_data.py kodak
python scripts/evaluate_learned.py runs/B_r1-24_s7 runs/C_r1-24_s7 --dataset kodak --snr 7 --batch 1 --metrics basic --out results/quick-check
~~~

The example uses the two 1/24 models trained at 7 dB. Full evaluation downloads additional networks for perceptual and semantic metrics. CompressAI is installed separately because its declared NumPy constraint conflicts with Sionna.

Run `python -m unittest discover -s tests -v` for the protocol, channel and training tests. See [EXPERIMENTS.md](EXPERIMENTS.md) for training, full evaluation and analysis.
