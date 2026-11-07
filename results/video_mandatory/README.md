# Framewise video over AWGN

Three UVG clips (Beauty, HoneyBee, ShakeNDry), each 60 frames at 30 fps (2 seconds),
480x256 RGB. The first 60 prepared 30fps frames are resized from 960x512 using
Pillow LANCZOS. All systems receive identical source frames. No training is performed.

## Systems and protocol

- A: JPEG framewise + 5G-NR LDPC/QAM BLER-based link abstraction, six fixed MCS.
- B: selected MSE-trained B7 checkpoint.
- C: selected perceptual/semantic C7 checkpoint, initialized from matching B7.
- Both channel-use ratios: 1/24 and 1/12. Average transmit power: one per complex use.
- AWGN test SNRs: -5, 1, 7, 13, 19, 25 dB; two fixed-seed noise draws.
- Full eight metrics; batch 1; scores computed before MP4 display encoding.
- A loses entire independently encoded frames on delivery failure and repeats the last
  delivered frame; before any successful delivery it uses a constant ImageNet-mean image.
- No ideal capacity bound is included in this video study.

## Outputs

- `uvg30/`: raw scores (2,160 rows per learned model; 25,920 JPEG rows).
- `tables/`: per-clip and aggregate scores, fixed-MCS and descriptive envelope results.
- `figures/`: quality/SNR curves, fixed-MCS cliff plots, per-clip LPIPS and quality/budget.
  An additional image-quality/budget plot uses the complete Kodak evaluations at both ratios.
- `demos/`: labeled 2x2 source/A/B/C MP4s and frame-30 PNGs, at 1/7/13 dB.
- `protocol.json`: source/prepared frame hashes, model hashes and actual training updates.
- `completion.json`: coverage and final raw-score hashes.

The JPEG envelope chooses the single MCS with the highest overall PSNR for each
budget/SNR across all three clips. That same choice is used for every metric and demo.
This is a descriptive, test-set-selected envelope, not a validated deployment policy.
Fixed-MCS curves are also provided to avoid hiding the conventional cliff effect.

## Limits and interpretation

Each frame is coded independently. The experiment does not measure temporal compression. The selected
clips and 2-second segments are a small test set. Consecutive frames are correlated;
the aggregate weights the three clips equally and does not treat frames as independent
samples for uncertainty intervals. Two noise draws do not establish robust tail behavior.
Classifier agreement and CLIP similarity are consistency proxies, not labelled accuracy.
MP4 demos have additional lossy display encoding and are not the data used for scoring.
The clips play at 30 fps. Inference throughput was not measured.
The BLER cache uses finite Monte Carlo samples; an estimated zero BLER is not proof
of zero physical error probability.

The 1/24 B base has 46,000 updates; the 1/12 B base has 10,000. Each C adds 5,000
updates to its B base. Budget comparisons therefore confound bandwidth with training
exposure; B/C comparisons also differ in total training and objective. Neither comparison
establishes a pure causal effect of bandwidth or semantic loss. Convergence is not assumed.

## Reproduction

See [the experiment protocol](../../EXPERIMENTS.md) for the image scores and
checkpoints used by the video analysis. The runner checks row counts before
skipping an existing evaluation. Rebuilding the demo clips requires the original
prepared frames and the per-system videos produced during evaluation.
