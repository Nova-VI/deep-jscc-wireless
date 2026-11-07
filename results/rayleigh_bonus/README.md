# Block Rayleigh fading

Two fixed AWGN-trained checkpoints, B7 and C7 at channel-use ratio 1/24, are evaluated
on all 24 Kodak images at average test SNR -5, 1, 7, 13, 19 and 25 dB. Each image/SNR
has ten independent channel draws, batch 1, full eight metrics. This produces 1,440
new reconstructions per model, 2,880 total. Matching AWGN results are reused from
their existing complete evaluations (same images, SNRs, metrics, batch and draw count).

## Channel and receiver assumptions

For each image transmission, one complex coefficient h ~ CN(0,1) multiplies all
encoded complex symbols. Noise is CN(0,sigma2), with sigma2=10^(-SNR/10) and normalized
transmit power one. Receiver channel knowledge is perfect; MMSE equalization is
conj(h)*y/(abs(h)^2+sigma2). There is no pilot overhead or channel estimation error.
SNR denotes average transmit power / noise variance; instantaneous receive SNR varies
with abs(h)^2. Fading is constant within one image and independent between transmissions.

Both models were trained on AWGN at 7 dB. No model was retrained or adapted to fading.
The JPEG and CompressAI baselines were evaluated only on AWGN.

## Outputs and interpretation

- `kodak/`: raw Rayleigh scores.
- `reference_awgn/`: exact SNR subsets of the previously completed AWGN scores.
- `figures/awgn_vs_rayleigh`: six quality metrics against SNR, B/C on both channels.
- `figures/distribution_snr7`: empirical score distributions across images and draws.
- `figures/visual_kodim04|14|23`: source and actual B/C outputs at 1, 7, 13 dB.
- `tables/`: image means, aggregate scores, quantiles and image-level bootstrap differences.
- `protocol.json`: channel/receiver assumptions, original data and checkpoint hashes.
- `completion.json`: validation, raw-score/dependency/source hashes and summary values.

Confidence intervals are 95% percentile bootstrap intervals (20,000 resamples, seed
20261108), pairing the 24 image means after averaging ten draws per channel. They do
not treat 240 reconstructions as independent images and do not cover training-seed
variation. Ten draws per image are limited for fading-tail characterization. Random
draw index zero is not the same physical noise sample across different channel laws.
The examples are predefined Kodak 04/14/23, first draw, not selected for favorable results.

Classifier agreement and CLIP are consistency proxies, not labelled accuracy or proof
of factual preservation. C has 5,000 additional updates on the 46,000-update B base;
the comparison is not controlled for total training. Reduced training does not prove
convergence. Perfect CSI/MMSE is an idealized receiver assumption.

## Reproduction

The runner pairs Rayleigh scores with the original Kodak AWGN measurements.
The [experiment protocol](../../EXPERIMENTS.md) lists the required files and commands.
