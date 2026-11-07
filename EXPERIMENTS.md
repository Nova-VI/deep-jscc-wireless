# Experimental protocol

## Scores and uncertainty

The [score archive](https://github.com/Nova-VI/deep-jscc-wireless/releases/download/r1-24-checkpoints/evaluation-scores.zip) contains the per-transmission CSVs. Extract it at the repository root for analysis in a fresh checkout. It contains no source images, video frames or weights. Model ZIPs extract separately into `runs/`.

| Experiment | Inputs | Rows | Results |
|---|---|---:|---|
| Kodak, AWGN | 24 images, 31 SNRs from −5 to 25 dB | 437,472 | [Summary](results/tables/summary_kodak.csv) |
| UVG, AWGN | Three clips, 60 frames each, six SNRs, two draws | 34,560 | [Video](results/video_mandatory/README.md) |
| Kodak, Rayleigh | 24 images, six SNRs, ten draws, B7 and C7 at 1/24 | 2,880 | [Fading](results/rayleigh_bonus/README.md) |

The ten learned Kodak models contribute 7,440 rows each. Conventional coding also covers 1/48 and 1/6, six modulation and coding schemes (MCS) and an ideal capacity reference. The latter uses one draw. The article compares methods at the two budgets shared by A, B and C.

The article selects one MCS per SNR and budget by mean PSNR, then uses that choice for every metric. This selection uses test outcomes. The exploratory plots in `results/figures/` show the best MCS separately for each metric. Their shaded intervals and the summary CSV's `_ci` columns use 1.96 standard errors across rows. Repeated draws share the same image. For paired inference, use the bootstrap intervals over image means at [1/24](results/tables/paired_image_bootstrap_r1-24.csv) and [1/12](results/tables/model12_paired_bootstrap_snr7.csv).

## Training

Use a separate checkout for training from scratch. The queue skips runs with `done.json` and resumes interrupted runs from `ckpt_last.pt`. Released models contain the selected weights and training records. Optimizer states are excluded.

~~~sh
python scripts/prepare_data.py div2k
python scripts/fetch_weights.py --compressai
python scripts/run_queue.py --dry-run
python scripts/run_queue.py --max-priority 1
~~~

The [queue](jobs/experiments.yaml) uses CUDA. Each [configuration](configs/runs/) uses a microbatch of eight and two gradient accumulation steps. B7 starts from scratch at each budget. At 1/24 the other three B runs start from B7 and train for 10,000 more updates. Each C starts from its matching B and adds 5,000 updates.

The 1/24 B7 run stopped at update 46,000. Its `steps` field retains the original 150,000-update schedule for the learning-rate calculation. The `stop_after` field sets the actual limit. The other B7 run used 10,000 updates. All ten selected checkpoints correspond to their final saved updates. A single seed was used for training.

## Evaluation from checkpoints

For a fresh evaluation, start without extracted score CSVs. The full Kodak sweep uses batch size one and ten noise draws per test SNR. The learned models transmit power-normalized symbols through additive white Gaussian noise (AWGN). The conventional link draws delivery outcomes from simulated LDPC block error rates.

~~~sh
python scripts/prepare_data.py kodak
python scripts/run_queue.py --min-priority 2 --max-priority 2
python scripts/run_separate.py --dataset kodak --codecs jpeg,compressai
python scripts/make_plots.py --datasets kodak
~~~

The plotting command also works with the downloaded scores. Each C run received more training than its B counterpart. Classifier agreement and CLIP similarity measure consistency with the source image. A classifier can agree on two incorrect labels.

## Video and fading

The four B7/C7 models process each video frame independently. The Rayleigh experiment uses the 1/24 pair with perfect receiver channel knowledge and MMSE equalization. Both studies use −5, 1, 7, 13, 19 and 25 dB.

~~~sh
python scripts/prepare_data.py uvg --clips Beauty,HoneyBee,ShakeNDry --frames 60
python scripts/run_mandatory_video.py
python scripts/run_rayleigh_bonus.py
~~~

Run these commands after Kodak evaluation to generate the reconstruction panels and video demos. Score CSVs alone cannot reconstruct the examples. The runners check inputs against `protocol.json`. For runs with different data, models or score hashes, use a separate results directory in a fresh checkout and preserve the published protocol files separately. The `completion.json` files record hashes at measurement time, before later source edits.
