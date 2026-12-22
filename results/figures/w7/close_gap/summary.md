# W7 T18 close the gap: auto-generated tables

mean +- SD over seeds x folds (3 x 5); fold SD = SD of the 5 seed-averaged fold means; delta = vs the baseline of the same wiring (control: CEBRA o10 + kmeans4; fresh: the same on the fresh episodes); recall b / h / t / a; probe = latent linear probe (inner-CV C) of the latents of that row.

| part | variant | data | wiring | n | bacc | fold SD | delta | recall b / h / t / a | AMI state | AMI word | probe | K |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base | baseline: CEBRA o10 + kmeans K 4 (T17 primary) | control | real | 15 | 0.721 +- 0.073 | 0.061 | +0.000 | 0.41 / 0.88 / 0.68 / 0.92 | 0.587 | 0.103 | 0.802 | 4.0 |
| base | baseline: CEBRA o10 + kmeans K 4 (T17 primary) | control | shuffled | 15 | 0.560 +- 0.049 | 0.042 | +0.000 | 0.37 / 0.65 / 0.34 / 0.88 | 0.313 | 0.136 | 0.612 | 4.0 |
| A | kmeans K 8, many-to-one | control | real | 15 | 0.781 +- 0.024 | 0.018 | +0.060 | 0.72 / 0.88 / 0.53 / 0.99 | 0.520 | 0.145 | 0.802 | 8.0 |
| A | kmeans K 8, many-to-one | control | shuffled | 15 | 0.589 +- 0.022 | 0.018 | +0.029 | 0.44 / 0.70 / 0.34 / 0.87 | 0.298 | 0.180 | 0.612 | 8.0 |
| A | kmeans K 12, many-to-one | control | real | 15 | 0.781 +- 0.024 | 0.012 | +0.060 | 0.70 / 0.89 / 0.55 / 0.99 | 0.482 | 0.157 | 0.802 | 12.0 |
| A | kmeans K 12, many-to-one | control | shuffled | 15 | 0.588 +- 0.039 | 0.033 | +0.028 | 0.44 / 0.71 / 0.33 / 0.87 | 0.289 | 0.193 | 0.612 | 12.0 |
| A | kmeans K 16, many-to-one | control | real | 15 | 0.784 +- 0.020 | 0.014 | +0.063 | 0.73 / 0.88 / 0.54 / 0.98 | 0.464 | 0.167 | 0.802 | 16.0 |
| A | kmeans K 16, many-to-one | control | shuffled | 15 | 0.599 +- 0.032 | 0.029 | +0.039 | 0.43 / 0.73 / 0.37 / 0.87 | 0.280 | 0.201 | 0.612 | 16.0 |
| A | kmeans K by silhouette (label-free pick) | control | real | 15 | 0.721 +- 0.073 | 0.061 | +0.000 | 0.41 / 0.88 / 0.68 / 0.92 | 0.587 | 0.103 | 0.802 | 4.0 |
| A | kmeans K by silhouette (label-free pick) | control | shuffled | 15 | 0.560 +- 0.049 | 0.042 | +0.000 | 0.37 / 0.65 / 0.34 / 0.88 | 0.313 | 0.136 | 0.612 | 4.0 |
| B | CEBRA offset 20 (1 s) + kmeans4 | control | real | 15 | 0.707 +- 0.083 | 0.070 | -0.014 | 0.45 / 0.82 / 0.67 / 0.89 | 0.568 | 0.097 | 0.789 | 4.0 |
| B | CEBRA offset 20 (1 s) + kmeans4 | control | shuffled | 15 | 0.578 +- 0.045 | 0.043 | +0.018 | 0.40 / 0.62 / 0.41 / 0.89 | 0.287 | 0.084 | 0.605 | 4.0 |
| B | CEBRA offset 40 (2 s) + kmeans4 | control | real | 15 | 0.424 +- 0.063 | 0.059 | -0.296 | 0.28 / 0.35 / 0.33 / 0.74 | 0.146 | 0.082 | 0.571 | 4.0 |
| B | CEBRA offset 40 (2 s) + kmeans4 | control | shuffled | 15 | 0.393 +- 0.044 | 0.034 | -0.167 | 0.35 / 0.36 / 0.26 / 0.61 | 0.081 | 0.095 | 0.480 | 4.0 |
| B | offset by consistency (label-free pick = 10) | control | real | 15 | 0.721 +- 0.073 | 0.061 | +0.000 | 0.41 / 0.88 / 0.68 / 0.92 | 0.587 | 0.103 | 0.802 | 4.0 |
| B | offset by consistency (label-free pick = 10) | control | shuffled | 15 | 0.560 +- 0.049 | 0.042 | +0.000 | 0.37 / 0.65 / 0.34 / 0.88 | 0.313 | 0.136 | 0.612 | 4.0 |
| C1 | sticky HMM K 4 (full cov, per episode) | control | real | 15 | 0.569 +- 0.079 | 0.062 | -0.151 | 0.63 / 0.52 / 0.44 / 0.70 | 0.475 | 0.114 | 0.802 | 4.0 |
| C1 | sticky HMM K 4 (full cov, per episode) | control | shuffled | 15 | 0.449 +- 0.046 | 0.044 | -0.111 | 0.41 / 0.37 / 0.49 / 0.53 | 0.243 | 0.109 | 0.612 | 4.0 |
| C2 | rSLDS K 4 (ssm, per episode) | control | real | 15 | 0.355 +- 0.054 | 0.020 | -0.366 | 0.29 / 0.17 / 0.27 / 0.69 | 0.098 | 0.114 |  | 4.0 |
| C2 | rSLDS K 4 (ssm, per episode) | control | shuffled | 15 | 0.306 +- 0.037 | 0.025 | -0.254 | 0.25 / 0.43 / 0.23 / 0.31 | 0.062 | 0.076 |  | 4.0 |
| D | NDT z 8 (label-free pick) + kmeans4 | control | real | 15 | 0.475 +- 0.020 | 0.013 | -0.246 | 0.23 / 0.68 / 0.07 / 0.92 | 0.395 | 0.203 | 0.526 | 4.0 |
| D | NDT z 8 (label-free pick) + kmeans4 | control | shuffled | 15 | 0.262 +- 0.044 | 0.013 | -0.298 | 0.22 / 0.44 / 0.13 / 0.26 | 0.036 | 0.109 | 0.300 | 4.0 |
| D | NDT z 16 (not selected) + kmeans4 | control | real | 15 | 0.477 +- 0.026 | 0.025 | -0.243 | 0.19 / 0.68 / 0.13 / 0.91 | 0.384 | 0.207 | 0.570 | 4.0 |
| D | NDT z 32 (not selected) + kmeans4 | control | real | 15 | 0.481 +- 0.027 | 0.028 | -0.240 | 0.18 / 0.73 / 0.09 / 0.91 | 0.399 | 0.210 | 0.583 | 4.0 |
| E | combined: cebra_o10 + sticky HMM K 8, many-to-one | control | real | 15 | 0.668 +- 0.051 | 0.035 | -0.052 | 0.64 / 0.76 / 0.37 / 0.90 | 0.460 | 0.169 | 0.802 | 8.0 |
| E | combined: cebra_o10 + sticky HMM K 8, many-to-one | control | shuffled | 15 | 0.517 +- 0.047 | 0.045 | -0.043 | 0.44 / 0.56 / 0.27 / 0.80 | 0.272 | 0.197 | 0.612 | 8.0 |
| E | combined on FRESH: cebra_o10 + sticky HMM K 8 | fresh | real | 15 | 0.671 +- 0.044 | 0.022 | -0.062 | 0.54 / 0.76 / 0.58 / 0.79 | 0.455 | 0.182 | 0.778 | 8.0 |
| E | combined on FRESH: cebra_o10 + sticky HMM K 8 | fresh | shuffled | 15 | 0.539 +- 0.043 | 0.037 | -0.048 | 0.31 / 0.56 / 0.51 / 0.78 | 0.292 | 0.187 | 0.607 | 8.0 |
| E | fresh reference: baseline (CEBRA o10 + kmeans4) | fresh | real | 15 | 0.732 +- 0.096 | 0.074 | +0.000 | 0.45 / 0.91 / 0.68 / 0.89 | 0.591 | 0.104 | 0.778 | 4.0 |
| E | fresh reference: baseline (CEBRA o10 + kmeans4) | fresh | shuffled | 15 | 0.588 +- 0.035 | 0.034 | +0.000 | 0.35 / 0.69 / 0.45 / 0.86 | 0.333 | 0.132 | 0.607 | 4.0 |
| extra | baseline latents + sticky HMM K 8 | control | real | 15 | 0.668 +- 0.051 | 0.035 | -0.052 | 0.64 / 0.76 / 0.37 / 0.90 | 0.460 | 0.169 | 0.802 | 8.0 |
| extra | baseline latents + sticky HMM K 8 | control | shuffled | 15 | 0.517 +- 0.047 | 0.045 | -0.043 | 0.44 / 0.56 / 0.27 / 0.80 | 0.272 | 0.197 | 0.612 | 8.0 |
| extra | NDT z 8 + kmeans K 8 | control | real | 15 | 0.491 +- 0.027 | 0.014 | -0.230 | 0.15 / 0.68 / 0.19 / 0.94 | 0.333 | 0.221 | 0.526 | 8.0 |
| extra | NDT z 8 + kmeans K 8 | control | shuffled | 15 | 0.255 +- 0.040 | 0.019 | -0.305 | 0.09 / 0.56 / 0.06 / 0.31 | 0.040 | 0.116 | 0.300 | 8.0 |
| extra | NDT z 8 + sticky HMM K 8 | control | real | 15 | 0.456 +- 0.041 | 0.028 | -0.264 | 0.19 / 0.53 / 0.19 / 0.91 | 0.301 | 0.264 | 0.526 | 8.0 |
| extra | NDT z 8 + sticky HMM K 8 | control | shuffled | 15 | 0.268 +- 0.032 | 0.019 | -0.292 | 0.16 / 0.44 / 0.09 / 0.38 | 0.073 | 0.234 | 0.300 | 8.0 |
| extra | NDT small (2 layers, d 64) z 8 + kmeans4 | control | real | 15 | 0.468 +- 0.027 | 0.026 | -0.252 | 0.17 / 0.69 / 0.12 / 0.89 | 0.367 | 0.209 | 0.541 | 4.0 |
| extra | NDT small (2 layers, d 64) z 8 + kmeans K 16 | control | real | 15 | 0.502 +- 0.033 | 0.027 | -0.219 | 0.23 / 0.64 / 0.19 / 0.94 | 0.279 | 0.244 | 0.541 | 16.0 |
| extra | fresh, post hoc: cebra_o10 + kmeans8 | fresh | real | 15 | 0.770 +- 0.030 | 0.027 | +0.038 | 0.64 / 0.89 / 0.55 / 0.99 | 0.521 | 0.137 | 0.778 | 8.0 |
| extra | fresh, post hoc: cebra_o10 + kmeans8 | fresh | shuffled | 15 | 0.571 +- 0.030 | 0.029 | -0.016 | 0.31 / 0.63 / 0.51 / 0.83 | 0.308 | 0.168 | 0.607 | 8.0 |
| extra | fresh, post hoc: cebra_o10 + kmeans12 | fresh | real | 15 | 0.771 +- 0.030 | 0.026 | +0.039 | 0.63 / 0.91 / 0.57 / 0.98 | 0.488 | 0.154 | 0.778 | 12.0 |
| extra | fresh, post hoc: cebra_o10 + kmeans12 | fresh | shuffled | 15 | 0.583 +- 0.024 | 0.022 | -0.004 | 0.29 / 0.70 / 0.48 / 0.86 | 0.301 | 0.185 | 0.607 | 12.0 |
| extra | fresh, post hoc: cebra_o10 + kmeans16 | fresh | real | 15 | 0.772 +- 0.033 | 0.026 | +0.040 | 0.63 / 0.90 / 0.58 / 0.98 | 0.460 | 0.163 | 0.778 | 16.0 |
| extra | fresh, post hoc: cebra_o10 + kmeans16 | fresh | shuffled | 15 | 0.588 +- 0.022 | 0.021 | +0.000 | 0.31 / 0.66 / 0.52 / 0.85 | 0.288 | 0.188 | 0.607 | 16.0 |
| extra | fresh, post hoc: cebra_o10 + shmm4 | fresh | real | 15 | 0.593 +- 0.051 | 0.035 | -0.140 | 0.57 / 0.57 / 0.49 / 0.74 | 0.460 | 0.140 | 0.778 | 4.0 |
| extra | fresh, post hoc: cebra_o10 + shmm4 | fresh | shuffled | 15 | 0.474 +- 0.049 | 0.024 | -0.113 | 0.45 / 0.39 / 0.52 / 0.53 | 0.271 | 0.114 | 0.607 | 4.0 |
| extra | CEBRA o10 + sticky HMM K 8 | control | real | 15 | 0.668 +- 0.051 | 0.035 | -0.052 | 0.64 / 0.76 / 0.37 / 0.90 | 0.460 | 0.169 | 0.802 | 8.0 |
| extra | CEBRA o10 + sticky HMM K 8 | control | shuffled | 15 | 0.517 +- 0.047 | 0.045 | -0.043 | 0.44 / 0.56 / 0.27 / 0.80 | 0.272 | 0.197 | 0.612 | 8.0 |

## Label-free picks

Offset (run-to-run consistency, real wiring): 10: 0.827, 20: 0.817, 40: 0.522 -> **10**
NDT dim (validation masked Poisson loss, real wiring): 8: 0.07987 +- 0.02094, 16: 0.08502 +- 0.01899, 32: 0.08513 +- 0.01725 -> **8**
Silhouette K on the baseline latents (per unit): K 4: 30, K 8: 0, K 12: 0, K 16: 0
Sticky HMM on the baseline latents: prior strength median 30000, fitted expected dwell 33.1 bins, mean Viterbi run 8.9 bins
Combined method (rule fixed in the brief): {"src": "cebra_o10", "clustering": "shmm8", "baseline_kmeans4": 0.720552640510361, "ndt_kmeans4": 0.47461590241185825, "ndt_dim": 8, "offset": 10, "rule": "NDT if ndt kmeans4 >= baseline + 0.02 (control, real) else CEBRA at the B offset"}

## Few-label curve (L2 logistic, C = 1, on n labelled training episodes; 3 draws x 3 seeds x 5 folds)

| latents | n episodes | bacc | n |
|---|---|---|---|
| cebra_o10 | 5 | 0.676 +- 0.096 | 45 |
| cebra_o10 | 20 | 0.772 +- 0.031 | 45 |
| cebra_o10 | 50 | 0.797 +- 0.015 | 45 |
| ndt_z8 | 5 | 0.448 +- 0.086 | 45 |
| ndt_z8 | 20 | 0.487 +- 0.050 | 45 |
| ndt_z8 | 50 | 0.515 +- 0.048 | 45 |

## Hypotheses

| | statement | verdict | numbers |
|---|---|---|---|
| H1 | K = 8-16 many-to-one beats K = 4 by >= 0.03 (control, real) | **holds** | {"baseline": 0.720552640510361, "deltas": {"8": 0.06046258194419962, "12": 0.06038893452680216, "16": 0.0632925127024393}, "silhouette_pick_delta": 0.0, "silhouette_K_mean": 4.0} |
| H2 | offset 20 or 40 beats offset 10 by >= 0.03, and baseline-state recall rises | **partly** | {"deltas": {"20": -0.013759712101623855, "40": -0.29620092502813083}, "baseline_recall": {"10": 0.406026936026936, "20": 0.4455673400673401, "40": 0.2812946127946127}, "label_free_pick": 10} |
| H3 | sticky HMM or rSLDS beats k-means by >= 0.03 (control, real) | **does not hold** | {"deltas": {"shmm4": -0.15107397422838598, "rslds4": -0.36593022718022716}} |
| H4 | NDT + kmeans4 >= 0.72 and its latent probe >= 0.80 | **does not hold** | {"ndt_dim": 8, "kmeans4": 0.47461590241185825, "sd": 0.020056167078749715, "probe": 0.5258623992429139, "baseline_probe": 0.801686832503009} |
| H5 | combined >= 0.78 on fresh (real) and above shuffled by > one fold SD | **partly** | {"fresh_real": 0.6706675114781733, "fresh_real_sd": 0.043647181454665555, "fresh_shuffled": 0.5392025640481523, "gap": 0.13146494743002102, "fold_sd": 0.03736464273339319} |

## Resources

| part | units | fitted | worker-h | mean unit s | peak RSS MB |
|---|---|---|---|---|---|
| A + C1 (+ few-label) on baseline latents | 30 | 0 | 1.11 | 133 | 749 |
| B offsets | 60 | 60 | 3.84 | 230 | 2336 |
| D NDT (incl. the one-fold projection) | 60 | 53 | 8.14 | 489 | 2442 |
| D extra: small NDT (outside the brief) | 15 | 15 | 1.27 | 305 | 2428 |
| E fresh | 30 | 0 | 0.97 | 117 | 739 |
| C2 rSLDS | 30 | 30 | 0.99 | 119 | 0 |
| **total** | | | **16.3** | | |

| run | jobs | workers | wall h | finished |
|---|---|---|---|---|
| C2one | 1 | 1 | 0.05 | 2026-12-21 20:08:58 |
| Done | 1 | 1 | 0.15 | 2026-12-21 20:18:10 |
| A | 29 | 2 | 0.55 | 2026-12-21 20:38:58 |
| C2 | 29 | 1 | 0.95 | 2026-12-21 21:06:02 |
| B | 50 | 2 | 1.60 | 2026-12-21 22:42:29 |
| Dsweep | 17 | 2 | 0.69 | 2026-12-21 23:24:26 |
| Dsweep | 44 | 2 | 2.89 | 2026-12-21 23:32:17 |
| Dshuf | 15 | 4 | 0.75 | 2026-12-22 00:17:32 |
| Dsmall | 15 | 4 | 0.36 | 2026-12-22 00:38:58 |
| E | 30 | 4 | 0.26 | 2026-12-22 00:57:29 |
