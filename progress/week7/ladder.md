# W7 T17: the observation ladder

Brief: `progress/week5/team/T17_observation_ladder_brief.md` (on the project mount; method locked 14 Dec before any
T17 run). Basis: T16 (`progress/week6/decoder_fixes.md`, PR #30).
Code: `scripts/w7_ladder.py` (rung transforms, dataset switch, job lists, resumable runner),
`scripts/w7_ladder_summary.py` (tables, hypotheses, resources, figures), `scripts/w7_ladder_driver.sh` (retrying
driver), `scripts/w7_chain.sh` (simulation -> Part A -> Part B chain), `scripts/w7_resume_partB.sh` (the resume used
after the container restart), the `fresh` profile of `scripts/w5_hidden_state.py`, tests `tests/test_w7_ladder.py`.
Figures and tables (git): `results/figures/w7/ladder/` (`summary.md` = every auto-generated table, `results.csv`
(ladder, all methods), `partA.csv`, `results_all_units.csv` (every method / dim / clustering), `hypotheses.json`,
`resources.csv`, `selection.json`, `ladder_curve.png` (headline), `ladder_methods.png`).
Outputs (mount): `results/w7/fresh/` (Part A episodes + `FRESH_dataset_md5.txt`), `results/w7/ladder/` (`units/`
one JSON per unit, `ceiling/`, `selection/`, `val_latents/`, `run_log.txt`, `cuts.json`, `geometry.json`,
`interim.md`, `resources.csv`, `summary.md`, `eta.txt`). 139 MB in all.

## Answer
The locked primary (early-stopped CEBRA + k-means K = 4) **replicates on fresh episodes: 0.732 ± 0.096** (H1 holds).
Down the ladder, recovery depends on *how* the brain is observed much more than on how many signals there are:

- **Pooling helps, random sparse sampling hurts.** Summing spikes over 64 regions gives 0.765 (as good as all
  ~6,000 active neurons, 0.721), while 1 % of the active neurons (~60) gives 0.515 and 0.1 % (~6) gives 0.327.
- **EEG-like recordings sit at about 0.44 whatever the channel count.** 8, 16 and 32 channels at SNR 3 give 0.433,
  0.447 and 0.441; at SNR 10 0.445, 0.460, 0.459. That is above chance and above shuffled wiring (0.25-0.27), and
  equal to the supervised biGRU on the same channels (0.44-0.48): the channels themselves carry little more.
  Going from 8 to 32 channels does not help; better SNR helps by about 0.015.
- **Blood flow (0.5 s samples) keeps 0.408**, a third of rung 1's margin above chance, not half.
- **Wiring still matters after pooling.** The real-over-shuffled gap is +0.16 on rung 1 and +0.23 on the pooled
  rung; on EEG it is +0.18-0.19. Shuffled wiring loses its signal (≤ 0.28) on every degraded rung except
  pooling (0.53) and blood flow (0.33).

For the dog question: a scalp-like recording with 8 channels recovers as much as one with 32 (about 0.44 on this
model); the gain comes from SNR and from region-level (pooled) signals, not from more far-field channels.

## Part A: fresh episodes (H1)
120 new episodes per wiring (T7 generator, control settings, words seeds 82000 + k, state seeds 83000 + k),
`results/w7/fresh/`, 363-line checksum file. Label-free dim rule picked d 32. 3 seeds x 5 folds, full track.

| method | wiring | bacc ± SD | fold SD | gap | recall b / h / t / a | probe | biGRU |
|---|---|---|---|---|---|---|---|
| CEBRA-ES + kmeans4 (primary) | real | **0.732 ± 0.096** | 0.074 | +0.145 | 0.45 / 0.91 / 0.68 / 0.89 | 0.778 | 0.886 |
| CEBRA-ES + kmeans4 (primary) | shuffled | 0.588 ± 0.035 | 0.034 | | 0.35 / 0.69 / 0.45 / 0.86 | 0.607 | 0.739 |
| CEBRA-ES + cp4 | real | 0.505 ± 0.072 | 0.056 | +0.154 | 0.79 / 0.29 / 0.30 / 0.64 | 0.778 | 0.886 |
| CEBRA-ES + cp4 | shuffled | 0.352 ± 0.055 | 0.045 | | | | |
| VAE z4 + kmeans4 | real | 0.455 ± 0.027 | 0.023 | +0.143 | 0.46 / 0.15 / 0.40 / 0.82 | 0.541 | 0.886 |
| VAE z4 + kmeans4 | shuffled | 0.312 ± 0.063 | 0.022 | | | | |
| PCA-PA + kmeans4 | real | 0.445 ± 0.042 | 0.026 | +0.194 | 0.00 / 0.01 / 0.98 / 0.78 | 0.716 | 0.886 |
| PCA-PA + kmeans4 | shuffled | 0.251 ± 0.002 | 0.002 | | | | |

Control reference (same seeds 0-2, T16 units): primary 0.721 ± 0.073 real, 0.560 ± 0.049 shuffled. The fresh
result is within 0.011 of it.

## The ladder (control dataset, full track)
Primary method; mean ± SD over seeds x draws x folds (n = 15, or 75 for r2 and 45 for r3); fold SD = SD of the 5
fold means; recall per state baseline / hunger / thirst / arousal; probe = latent linear probe; biGRU = supervised
ceiling on the same signals (T11 rows for rung 1). Every rung selected CEBRA d 32 by the label-free rule.

| rung | signals | wiring | bacc ± SD | fold SD | gap | recall b / h / t / a | probe | biGRU |
|---|---|---|---|---|---|---|---|---|
| 1 all active neurons | ~6,100 | real | 0.721 ± 0.073 | 0.061 | +0.160 | 0.41 / 0.88 / 0.68 / 0.92 | 0.802 | 0.887 |
| | ~4,800 | shuffled | 0.560 ± 0.049 | 0.042 | | 0.37 / 0.65 / 0.34 / 0.88 | 0.612 | 0.811 |
| 2 1 % of neurons (5 draws) | 57-66 | real | 0.515 ± 0.081 | 0.005 | +0.236 | 0.32 / 0.48 / 0.30 / 0.96 | 0.533 | 0.567 |
| | 41-57 | shuffled | 0.279 ± 0.036 | 0.012 | | 0.26 / 0.27 / 0.34 / 0.24 | 0.300 | 0.386 |
| 3 0.1 % of neurons (3 draws) | 5-7 | real | 0.327 ± 0.105 | 0.007 | +0.064 | 0.27 / 0.32 / 0.35 / 0.38 | 0.327 | 0.337 |
| | 3-7 | shuffled | 0.263 ± 0.044 | 0.020 | | 0.23 / 0.30 / 0.32 / 0.19 | 0.281 | 0.273 |
| 4 pooled, 64 regions | 47 / 64 | real | **0.765 ± 0.084** | 0.050 | +0.234 | 0.58 / 0.85 / 0.71 / 0.93 | 0.807 | 0.891 |
| | | shuffled | 0.530 ± 0.037 | 0.025 | | 0.34 / 0.57 / 0.36 / 0.85 | 0.551 | 0.718 |
| 5 EEG 32 ch, SNR 10 | 32 | real | 0.459 ± 0.030 | 0.025 | +0.191 | 0.27 / 0.61 / 0.08 / 0.87 | 0.472 | 0.481 |
| | | shuffled | 0.268 ± 0.015 | 0.009 | | 0.27 / 0.24 / 0.24 / 0.32 | 0.287 | 0.227 |
| 5 EEG 16 ch, SNR 10 | 16 | real | 0.460 ± 0.029 | 0.027 | +0.190 | 0.33 / 0.43 / 0.21 / 0.87 | 0.466 | 0.474 |
| | | shuffled | 0.270 ± 0.016 | 0.012 | | 0.26 / 0.23 / 0.24 / 0.35 | 0.275 | 0.254 |
| 5 EEG 8 ch, SNR 10 | 8 | real | 0.445 ± 0.031 | 0.030 | +0.178 | 0.34 / 0.49 / 0.15 / 0.80 | 0.466 | 0.442 |
| | | shuffled | 0.268 ± 0.015 | 0.013 | | 0.24 / 0.26 / 0.25 / 0.32 | 0.282 | 0.266 |
| 5 EEG 32 ch, SNR 3 | 32 | real | **0.441 ± 0.015** | 0.014 | +0.182 | 0.21 / 0.60 / 0.12 / 0.83 | 0.455 | 0.447 |
| | | shuffled | 0.259 ± 0.011 | 0.007 | | 0.26 / 0.24 / 0.26 / 0.27 | 0.264 | 0.262 |
| 5 EEG 16 ch, SNR 3 | 16 | real | 0.447 ± 0.016 | 0.014 | +0.194 | 0.40 / 0.43 / 0.12 / 0.84 | 0.447 | 0.437 |
| | | shuffled | 0.253 ± 0.014 | 0.008 | | 0.26 / 0.26 / 0.24 / 0.25 | 0.264 | 0.256 |
| 5 EEG 8 ch, SNR 3 | 8 | real | 0.433 ± 0.020 | 0.019 | +0.180 | 0.24 / 0.49 / 0.21 / 0.80 | 0.440 | 0.454 |
| | | shuffled | 0.253 ± 0.012 | 0.005 | | 0.24 / 0.25 / 0.25 / 0.27 | 0.262 | 0.254 |
| 6 blood flow (0.5 s) | 23 voxels | real | 0.408 ± 0.077 | 0.052 | +0.074 | 0.39 / 0.34 / 0.32 / 0.58 | 0.463 | 0.428 |
| | | shuffled | 0.333 ± 0.068 | 0.063 | | 0.29 / 0.30 / 0.32 / 0.42 | 0.362 | 0.399 |
| 1 no-hop-1 track | ~5,100 | real | 0.477 ± 0.024 | 0.012 | +0.113 | 0.26 / 0.39 / 0.29 / 0.97 | 0.492 | 0.499 |
| | ~2,700 | shuffled | 0.363 ± 0.043 | 0.033 | | 0.27 / 0.30 / 0.30 / 0.58 | 0.371 | 0.495 |

Secondary methods on every rung (VAE, PCA, CEBRA + cp4) and the AMI with states / words / looming / bg tercile:
`results/figures/w7/ladder/summary.md` and `results.csv`. The primary is the best label-free method on every rung.
The secondaries are 0.03-0.4 lower, and PCA and the VAE collapse to one or two clusters on the sparse rungs
(hunger recall 0.9-0.98, other states ~0).

![headline curve](../../results/figures/w7/ladder/ladder_curve.png)

`ladder_curve.png`: primary, real (blue) and shuffled (orange) wiring, ± SD; triangles = supervised biGRU ceiling;
dashed = chance; EEG at SNR 3 with SNR 10 as small markers. `ladder_methods.png`: all four methods per wiring.

Three observations beyond the hypotheses:
1. **On degraded rungs, label-free recovery is at the supervised ceiling.** On rungs 2, 3, 5 and 6 the primary is
   within about 0.05 of the biGRU trained with labels on the same signals. Only on rungs 1 and 4 is there headroom (0.89 vs
   0.72-0.77). So losses down the ladder come from information lost in the observation, not from the label-free
   decoder.
2. **Sparse sampling varies a lot between draws** (SD 0.08-0.10 across draws, while the fold SD is under 0.01); which
   60 neurons you record matters more than the fold.
3. **The EEG transform loses most of the information,** even at SNR 10. With 1/r² weights, a channel is probably dominated
   by the neurons nearest its electrode. All channel counts reach the same ~0.45, and the biGRU does no better.

## Hypotheses

| | statement | numbers | verdict |
|---|---|---|---|
| H1 | fresh episodes, primary ≥ 0.65, full track, real | 0.732 ± 0.096 (fold SD 0.074) | **holds** |
| H2 | r1 > r2 > r3 and EEG 32 > 16 > 8; primary ≥ 0.40 at 32 ch, SNR 3 | r1/r2/r3 0.721 > 0.515 > 0.327 (holds); EEG SNR 3: 0.441 / 0.447 / 0.433, SNR 10: 0.459 / 0.460 / 0.445 (not monotonic: 16 ≥ 32); 32 ch SNR 3 = 0.441 ≥ 0.40 (holds) | **fails** (EEG channel order only; the differences are inside one SD) |
| H3 | gap > 1 fold SD on r1, < 1 fold SD by r4 | r1 +0.160 vs 0.061 (exceeds); r2 +0.236 vs 0.012; r3 +0.064 vs 0.020; r4 +0.234 vs 0.050 (still exceeds) | **fails** (the gap does not vanish with pooling) |
| H4 | r6 ≥ 0.25 + (r1 − 0.25) / 2 | r6 0.408 < threshold 0.485 (r1 0.721) | **fails** (keeps 34 % of the margin) |

Fold SD in H3 = the larger of the real and shuffled fold SDs of the rung (as in the summary code). For r2 and r3 the
fold SD averages over draws, which makes it small; with the draw SD (0.08-0.10) instead, the r3 gap (0.064) would
not exceed it.

## Acceptance criteria
- **O1** Control untouched: `md5sum -c CONTROL_dataset_md5.txt` run from `dataset/` after Part B: 602/602 OK;
  `git diff origin/main -- sim/` is empty. Fresh episodes in `results/w7/fresh/` with their own
  `FRESH_dataset_md5.txt`: 363/363 OK. Nothing written into `results/w5/hidden_state/`.
- **O2** `tests/test_w7_ladder.py` (21 tests): subsample counts and determinism, pooling (sum per group, a known
  neuron), k-means, EEG electrodes on the sphere and the 1/r² weight of a known neuron, noise SD at SNR 1 / 3 / 10,
  kernel peak delay 1.5 s and resampling, 0.5 s sample-to-majority-label mapping, voxels, the r6 design shape and
  delay, rung names, training-only z-scoring, the fresh generator (seeds differ from the control, labels match the
  spec), no label access in the ladder code, and the constant-label test on the new rungs and methods. Full
  suite: 163 passed, 3 skipped.
- **O3** Tables above and in `summary.md`; headline figure `ladder_curve.png` (both wirings, chance, ceiling).
- **O4** H1-H4 marked above (`hypotheses.json`).
- **O5** `resources.csv` (per part, rung and method: units, fitted units, worker-hours, mean unit s, peak RSS; plus
  wall-clock rows per run segment).
- **O6** This PR, branch `claude/project-thread-im7vpq` from origin/main.

## Resources (4 workers, 1 thread each)

| part | wall | worker-h |
|---|---|---|
| A simulation (calib + shuffle in parallel, 2 threads each) | 5.3 h | 10.1 (process-h) |
| A decoders (fresh) | 1.22 h | 4.8 |
| B projection (one fold per rung) | 0.48 h | (included in B) |
| B ladder | 3.27 h + 9.06 h (restart in between) | 49.4 |

Part B worker-hours by rung (all methods + biGRU ceiling): r1 1.4 (CEBRA d 32, VAE and PCA reused from T16's
identical units; only the d 3 / 8 / 16 sweep was fitted), r1nh 0.6, r2 14.0, r3 15.7, r4 2.5, EEG 2.1-2.7 per
setting (14.5 for the six), r6 0.7. Total 49.4, under the 53.6 projected after the cuts and the 60 stop, above the
40 aim.

## Deviations
1. **Cuts (logged, `cuts.json`).** The one-fold projection gave 74.2 worker-h for the full plan. Per the brief's
   order: rung 3 draws 5 -> 3 (62.6), then drop SNR 1 (53.6). The third cut (secondary methods only on some rungs)
   was not needed. So rung 3 has 3 draws, and EEG has SNR 3 and 10 only. The projection was measured while the Part A
   simulation used about 3 of the 4 cores.
2. **Container restart.** Part B ran from 14 Dec 22:01 to 15 Dec 01:17 UTC, when the container restarted. It was
   resumed at 01:55 with the same command (`scripts/w7_resume_partB.sh`; finished units are skipped, 1,892 of 2,775
   jobs left). Units in flight at 01:17 were lost and rerun; no result was affected. It finished at 10:58 with 0 errors.
3. **Regions for rung 4.** The metadata has no neuropil column, and the super-classes give only about 10 groups in
   the brain. So "region" = 64 k-means parcels of soma positions (seed 17100). In the real wiring 47 of them contain
   neurons that pass the ≥ 5-spike filter.
4. **Neuron positions** come from the body-annotation `somaLocation` (8 nm voxels). The traced metadata has no
   coordinates. 8,742 of 133,105 full-track neurons have no soma location and get the median of their type, then of
   their super-class.
5. **"1 % / 0.1 % of neurons"** is of the active full-track population (the rung-1 neurons, ~6,000). That is 57-66
   and 5-7 signals after the spike filter, not 1 % of all 133k model neurons. Same draw seed for both wirings.
6. **EEG:** sphere centre = median soma position, radius = 1.1 x the 99th percentile soma distance; r clipped at
   20 µm; SNR as a power ratio over all bins of the wiring. Positions and seeds are in `geometry.json`.
7. **Blood flow:** 100 x 100 x 300 µm voxels by parcel centroid (23 voxels); gamma kernel peaking at 1.5 s; the
   known-input design is convolved and resampled the same way, with 2 lags of 0.5 s. CEBRA uses a
   receptive-field-1 network with time offset 1 sample, and cp4's range and penalty are scaled to 8 samples, since an
   episode has only 8 samples.
8. **Continuous rungs (5, 6):** z-scoring only (no sqrt or spike filter), and the VAE uses a Gaussian likelihood.
9. **Rung 1** reuses T16's cached units for seeds 0-2 (the same data, spec, seed and fold). Its biGRU ceiling is
   T11's rows; every other rung has its own biGRU (5 folds per wiring).
10. VAE z = 4 is fixed at T16's validation-NLL choice; it was not reselected per rung.
