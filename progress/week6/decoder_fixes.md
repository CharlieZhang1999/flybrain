# W6 T16: fixes to the label-free decoders

Brief: `progress/week5/team/T16_decoder_fixes_brief.md` (on the project mount). Basis: the audit report
`progress/week6/Label free decoder practice and audit.md`. T15 (`progress/week6/label_free.md`) is the v0 row
of every table.
Code: `scripts/w6_decoder_fixes.py` (front end, methods, clustering suite, change-point decoder, selection,
runner), `scripts/w6_decoder_fixes_summary.py` (tables, hypotheses, figures), `scripts/w6_decoder_fixes_driver.sh`
(the ablation steps in order, resumable), additions to the scorer `scripts/w6_label_free_score.py` (still the
only module that reads `labels/`), tests `tests/test_w6_decoder_fixes.py`.
Figures and tables (git): `results/figures/w6/decoder_fixes/` (`summary.md` = every auto-generated table,
`ablation.csv/png`, `results.csv` (v0 + final, all tracks), `results_all_steps.csv`, `size_sweep.csv/png`,
`iterations.csv`, `confusion.json`, `hypotheses.json`, `resources.csv`, `selection.json`, `latent_view.png`).
Outputs (mount): `results/w6/decoder_fixes/` (`units/` one JSON per unit, `cache/latents` CEBRA / VAE latents
of every seed, `cache/clusters`, `run_log.txt`, `fits.csv`, `resources.csv`, `interim.md`).

## Answer
The fixes work, but the pre-specified change-point decoder that was meant to be the headline clustering does not.
At the final step, CEBRA latents carry far more state than in T15. The latent probe rises from 0.55 to 0.73 (0.79 with
early stopping). bg_hz is gone from the clusters: AMI with the bg tercile falls from 0.32 to 0.06, at the shuffled level.
The real-over-shuffled gap is now clear for every method. But the primary clustering, the per-episode change-point
decoder (cp4), reaches only **0.518 ± 0.081** on the full track, real wiring. That misses H1's 0.60. The plain T15
clusterings on the same final latents score higher: k-means K = 4 gets 0.659 ± 0.065 and the HMM gets 0.646 ± 0.068.
With label-free early stopping (an extra row, outside the brief), k-means gets 0.704 ± 0.085. These are post-hoc
rows: they were not chosen before scoring, so they do not count for H1.

Three findings matter for Week 7:
1. **Input removal is the big win.** Removal alone (v1) took CEBRA + HMM from 0.49 to 0.63, and the probe from 0.55
   to 0.73 (H3).
2. **10k CEBRA iterations overfit.** On every fit, the validation InfoNCE is lowest at 250–1,000 iterations and then
   rises, while the training loss keeps falling. v2 (10k) therefore fell back to 0.44, and the 3k diagnostic gives
   0.62–0.71. Early stopping on validation InfoNCE fixes this without labels, in a third of the fit time.
3. **The change-point decoder makes episodes "baseline".** In its pooled-likelihood choice, one broad GMM component
   wins whole episodes: 50–63 % of hunger and thirst bins go to "baseline". Bin-level clusterings on the same latents
   do not do this.

## What changed (ablation steps)

| step | change | how (label-free) |
|---|---|---|
| v0 | T15 as merged | 3 seeds; CEBRA sklearn API 3k iterations, 8-D; HMM / k-means K 4 and 8 |
| v1 | + known-input removal (rank 1) | Ridge of each neuron's z-scored sqrt counts on the known inputs, fitted on the training bins of the fold. Design from `specs.json` only: 17 words (looming included) × 6 causal lags (0–5 bins) of the fraction of the bin the word is on × rate_hz / 100, 7 modalities × 6 lags as 0/1 overlap, and bg_hz; intercept. Penalty per neuron from 15 values (10⁻² … 10⁵) by inner 4-fold CV by episode on the training episodes (reconstruction MSE). The residual goes to PCA / CEBRA / VAE. 3 seeds, the T15 clustering. |
| v2 | + 10 seeds, CEBRA ≥ 10k iterations (rank 2) | CEBRA now runs in our own loop (same `offset10-model`, `FixedCosineInfoNCE` temperature 1, Adam 3e-4, batch 512, offset 10) so that the samplers of v4 and a validation loss can be added; 10,000 iterations, the cebra 0.7 time sampler (episodes concatenated). 12 of the 96 training episodes of each fold are held out of the network fit as inner validation (validation InfoNCE, VAE validation Poisson NLL). The VAE gets the same known-input design as a linear pathway into its Poisson decoder, so its latents need not explain the stimulus drive. 10 seeds × 5 folds. |
| v3 | + robust clustering and the change-point decoder (rank 3) | On whitened latents: full-covariance GMM, 10 %-trimmed k-means, sticky full-covariance HMM (Dirichlet self-transition pseudo-count κ, the smallest κ in {0, 300, …, 10⁵} whose fitted expected dwell on the training data is ≥ 20 bins = 1 s), and the **change-point decoder** (primary, fixed before any scoring): for each held-out episode, "one state throughout" vs "one switch at τ ∈ [4, 76]" (two free states) by summed GMM component log-likelihood with a BIC penalty ln 80 for the switch model; each bin gets the state of its segment. K = 4 fixed and K* = smallest K in 2…8 within one SE of the best 3-fold inner-CV held-out GMM log-likelihood on the training episodes (BIC reported too). Consensus across the 10 seeds: k-means (K 4) on the concatenated one-hot cluster ids (= co-association distance), separate row. |
| v4 | + episode-aware and bg-invariant CEBRA (ranks 4, 5) | Sampler `episode_bg`: positive pairs never cross an episode edge; every episode is padded as the transform pads it (replicate 5 left / 4 right), so training and transform see the same windows; each batch is drawn from the episodes of one bg_hz tercile (tercile edges from the fit episodes), so references, positives and negatives share the tercile and bg_hz cannot separate a positive from the negatives. |
| final | + label-free sizes (rank 6) | PCA: parallel analysis (Horn, 95th percentile of 3 column-permuted copies). CEBRA dim ∈ {3, 8, 16, 32} and VAE latent ∈ {4, 8, 16} on 3 seeds × 5 folds: candidates = sizes whose mean validation loss is within one SD of the best size; CEBRA takes the candidate with the highest run-to-run consistency (R² of a linear map between seeds' validation latents), the VAE the smallest candidate. Rule written before the sweep ran. |
| final + ES (extra, not in the brief) | final CEBRA with early stopping | Same as final, but the weights with the lowest validation InfoNCE (checked every 250 iterations, patience 2,000) are kept. Added because the validation InfoNCE of every 10k fit rises after 500–1,000 iterations (see "Iterations"). |

The probe is now L2 logistic regression with C from {0.01, 0.1, 1, 10} by inner 4-fold CV on the training
episodes (C = 1, as T15, also stored). AMIs are reported with the states, the words, looming-on and the bg_hz
tercile. The "best seed" (figure, saved latents) is the one with the lowest validation InfoNCE.

## Ablation, full track (mean ± SD over seeds × folds; the primary clustering was fixed before scoring)

Primary clustering: T15's HMM K = 4 for v0–v2, the change-point decoder cp4 from v3 on. The hmm4 and kmeans4
columns are T15's clustering kinds on the same latents. They are shown at every step, so the gain from the
latents can be told apart from the gain from the clustering. They are not used for any choice.

| step | method | wiring | n | **primary** | hmm4 | kmeans4 | consensus cp4 | probe (inner-CV C) | AMI state | AMI bg | AMI word | AMI loom |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| v0 | PCA | real | 15 | 0.351 ± 0.029 | 0.351 ± 0.029 | 0.252 ± 0.004 | | 0.605 | 0.106 | 0.026 | 0.374 | 0.075 |
| v0 | CEBRA | real | 15 | 0.492 ± 0.057 | 0.492 ± 0.057 | 0.484 ± 0.056 | | 0.554 | 0.310 | 0.322 | 0.096 | 0.009 |
| v0 | VAE | real | 15 | 0.407 ± 0.052 | 0.407 ± 0.052 | 0.456 ± 0.027 | | 0.559 | 0.247 | 0.025 | 0.350 | 0.111 |
| v0 | PCA | shuffled | 15 | 0.269 ± 0.022 | 0.269 ± 0.022 | 0.252 ± 0.012 | | 0.417 | 0.015 | 0.011 | 0.372 | 0.114 |
| v0 | CEBRA | shuffled | 15 | 0.538 ± 0.036 | 0.538 ± 0.036 | 0.559 ± 0.033 | | 0.594 | 0.266 | 0.074 | 0.127 | 0.026 |
| v0 | VAE | shuffled | 15 | 0.290 ± 0.032 | 0.290 ± 0.032 | 0.250 ± 0.019 | | 0.405 | 0.033 | 0.016 | 0.331 | 0.181 |
| v1 | PCA | real | 15 | 0.344 ± 0.041 | 0.344 ± 0.041 | 0.358 ± 0.122 | | 0.662 | 0.110 | 0.019 | 0.258 | 0.079 |
| v1 | CEBRA | real | 15 | **0.629 ± 0.072** | 0.629 ± 0.072 | 0.627 ± 0.060 | | 0.732 | 0.404 | 0.215 | 0.092 | 0.007 |
| v1 | VAE | real | 15 | 0.440 ± 0.030 | 0.440 ± 0.030 | 0.459 ± 0.019 | | 0.590 | 0.306 | 0.031 | 0.386 | 0.072 |
| v2 | PCA | real | 50 | 0.342 ± 0.043 | 0.342 ± 0.043 | 0.342 ± 0.117 | | 0.662 | 0.105 | 0.019 | 0.254 | 0.079 |
| v2 | CEBRA | real | 50 | 0.443 ± 0.083 | 0.443 ± 0.083 | 0.432 ± 0.085 | | 0.653 | 0.192 | 0.229 | 0.085 | 0.010 |
| v2 | VAE | real | 50 | 0.440 ± 0.036 | 0.440 ± 0.036 | 0.461 ± 0.025 | | 0.592 | 0.305 | 0.031 | 0.390 | 0.066 |
| v3 | PCA | real | 50 | 0.284 ± 0.075 | 0.342 ± 0.043 | 0.342 ± 0.117 | 0.289 ± 0.053 | 0.662 | 0.078 | 0.049 | 0.154 | 0.054 |
| v3 | CEBRA | real | 50 | 0.448 ± 0.103 | 0.443 ± 0.083 | 0.432 ± 0.085 | 0.480 ± 0.089 | 0.653 | 0.276 | 0.257 | 0.097 | 0.012 |
| v3 | VAE | real | 50 | 0.396 ± 0.061 | 0.440 ± 0.036 | 0.461 ± 0.025 | 0.381 ± 0.033 | 0.592 | 0.275 | 0.067 | 0.142 | 0.030 |
| v4 | CEBRA | real | 50 | 0.544 ± 0.102 | 0.647 ± 0.081 | 0.651 ± 0.085 | 0.597 ± 0.091 | 0.720 | 0.439 | 0.071 | 0.084 | 0.012 |
| final | PCA (PA, 220 PCs) | real | 50 | 0.289 ± 0.060 | 0.325 ± 0.013 | 0.346 ± 0.118 | 0.301 ± 0.040 | 0.714 | 0.064 | 0.032 | 0.118 | 0.034 |
| final | CEBRA (d 32) | real | 50 | **0.518 ± 0.081** | 0.646 ± 0.068 | 0.659 ± 0.065 | 0.576 ± 0.054 | 0.734 | 0.362 | 0.056 | 0.099 | 0.014 |
| final | VAE (z 4) | real | 50 | 0.392 ± 0.068 | 0.436 ± 0.029 | 0.456 ± 0.027 | 0.409 ± 0.064 | 0.541 | 0.272 | 0.069 | 0.153 | 0.030 |
| final | PCA | shuffled | 50 | 0.243 ± 0.034 | 0.252 ± 0.024 | 0.252 ± 0.018 | 0.233 ± 0.024 | 0.563 | 0.012 | 0.012 | 0.108 | 0.037 |
| final | CEBRA | shuffled | 50 | 0.400 ± 0.068 | 0.535 ± 0.030 | 0.553 ± 0.030 | 0.413 ± 0.072 | 0.580 | 0.214 | 0.084 | 0.094 | 0.015 |
| final | VAE | shuffled | 50 | 0.281 ± 0.052 | 0.323 ± 0.042 | 0.288 ± 0.050 | 0.310 ± 0.070 | 0.390 | 0.057 | 0.049 | 0.175 | 0.074 |
| final + ES (extra) | CEBRA | real | 50 | 0.509 ± 0.081 | 0.671 ± 0.078 | **0.704 ± 0.085** | 0.537 ± 0.074 | 0.792 | 0.358 | 0.063 | 0.101 | 0.018 |
| final + ES (extra) | CEBRA | shuffled | 50 | 0.406 ± 0.063 | 0.528 ± 0.039 | 0.557 ± 0.038 | 0.435 ± 0.056 | 0.614 | 0.212 | 0.062 | 0.092 | 0.015 |

v4 changes only CEBRA, so its PCA and VAE rows equal v3. The AMIs are those of the primary clustering. The consensus
rows have one value per fold (n = 5). Every clustering kind (gmm, gmmK, cpK, tkm4, shmm4, K = 8 and all consensus
kinds) is in `results/figures/w6/decoder_fixes/summary.md` and `results_all_steps.csv`.

Step by step:
- **v1 removal.** The ridge explains 47 % of training-bin variance (45 % on held-out episodes). The median penalty is
  10. CEBRA gains +0.14 at the HMM and +0.18 in the probe. The PCA probe rises +0.06, but its clusters do not.
- **v2 seeds + 10k iterations.** The CEBRA drop is caused by the iterations, not by the seeds or our loop (see
  "Iterations" below). The seed × fold SD of CEBRA doubles to 0.08–0.10.
- **v3 robust clustering.** The change-point decoder is not better than the T15 HMM on any method. Trimmed k-means
  helps PCA (0.43 ± 0.10 at v3), and the VAE gets 0.49 ± 0.04. The K* rule (inner-CV GMM likelihood, 1-SE) picks
  K ≈ 7 for CEBRA / VAE and ≈ 3.5–3.9 for PCA. BIC picks 8 almost always. The sticky HMM needs no stickiness for CEBRA
  d 8 (κ = 0, dwell already ≥ 20 bins) but κ ≈ 1,000–5,000 for the VAE and PCA.
- **v4 episode-aware, bg-matched CEBRA.** AMI(clusters, bg tercile) falls from 0.26 to 0.07. bg_hz R² from the
  latents falls from 0.50 to 0.01. CEBRA's T15-kind clusterings rise to 0.65, and its probe to 0.72.
- **final sizes.** These change little: CEBRA d 32 vs d 8 and VAE z 4 vs z 8 are within 0.03 at every clustering.

## Final results, all tracks (selected sizes; mean ± SD over seeds × folds; recall b / h / t / a)

Calib no-direct is the same as calib no-hop-1: the 275 extra neurons it removes are silent on calib, as in T11 / T15.
The shuffled no-hop-1 and no-direct rows use 3 seeds (n = 15). All other rows use 10 seeds (n = 50).

| track | wiring | method | cp4 (primary) | recall cp4 | hmm4 | kmeans4 | recall kmeans4 | probe |
|---|---|---|---|---|---|---|---|---|
| full | real | PCA | 0.288 ± 0.060 | 0.11 / 0.41 / 0.11 / 0.52 | 0.325 ± 0.013 | 0.346 ± 0.117 | 0.00 / 0.98 / 0.01 / 0.40 | 0.714 |
| full | real | CEBRA | **0.518 ± 0.081** | 0.73 / 0.40 / 0.28 / 0.66 | 0.646 ± 0.068 | 0.659 ± 0.065 | 0.57 / 0.71 / 0.57 / 0.79 | 0.734 |
| full | real | VAE | 0.392 ± 0.068 | 0.18 / 0.63 / 0.20 / 0.56 | 0.436 ± 0.029 | 0.456 ± 0.027 | 0.22 / 0.65 / 0.16 / 0.80 | 0.541 |
| full | shuffled | PCA | 0.243 ± 0.034 | 0.13 / 0.62 / 0.08 / 0.14 | 0.252 ± 0.024 | 0.252 ± 0.018 | 0.00 / 0.98 / 0.01 / 0.02 | 0.563 |
| full | shuffled | CEBRA | 0.400 ± 0.068 | 0.28 / 0.33 / 0.57 / 0.42 | 0.535 ± 0.030 | 0.553 ± 0.030 | 0.39 / 0.65 / 0.33 / 0.84 | 0.580 |
| full | shuffled | VAE | 0.281 ± 0.052 | 0.17 / 0.47 / 0.09 / 0.41 | 0.323 ± 0.042 | 0.288 ± 0.050 | 0.20 / 0.62 / 0.06 / 0.27 | 0.390 |
| no-hop-1 (= no-direct) | real | PCA | 0.241 ± 0.049 | 0.14 / 0.44 / 0.20 / 0.19 | 0.309 ± 0.035 | 0.248 ± 0.003 | 0.00 / 0.98 / 0.00 / 0.01 | 0.495 |
| no-hop-1 (= no-direct) | real | CEBRA | **0.367 ± 0.059** | 0.15 / 0.52 / 0.34 / 0.46 | 0.443 ± 0.039 | 0.462 ± 0.028 | 0.34 / 0.31 / 0.30 / 0.90 | 0.471 |
| no-hop-1 (= no-direct) | real | VAE | 0.337 ± 0.051 | 0.11 / 0.72 / 0.12 / 0.41 | 0.401 ± 0.036 | 0.410 ± 0.037 | 0.20 / 0.63 / 0.16 / 0.65 | 0.436 |
| no-hop-1 | shuffled | PCA | 0.240 ± 0.054 | 0.18 / 0.47 / 0.06 / 0.25 | 0.241 ± 0.019 | 0.250 ± 0.001 | 0.00 / 0.99 / 0.01 / 0.00 | 0.331 |
| no-hop-1 | shuffled | CEBRA | 0.288 ± 0.055 | 0.15 / 0.63 / 0.25 / 0.11 | 0.354 ± 0.035 | 0.356 ± 0.035 | 0.24 / 0.29 / 0.28 / 0.62 | 0.368 |
| no-hop-1 | shuffled | VAE | 0.268 ± 0.061 | 0.19 / 0.31 / 0.21 / 0.36 | 0.274 ± 0.022 | 0.263 ± 0.031 | 0.21 / 0.67 / 0.06 / 0.10 | 0.282 |
| no-direct | shuffled | PCA | 0.234 ± 0.050 | 0.13 / 0.54 / 0.05 / 0.21 | 0.243 ± 0.018 | 0.248 ± 0.005 | 0.00 / 0.98 / 0.01 / 0.00 | 0.330 |
| no-direct | shuffled | CEBRA | 0.290 ± 0.061 | 0.14 / 0.57 / 0.30 / 0.14 | 0.339 ± 0.043 | 0.348 ± 0.036 | 0.27 / 0.28 / 0.23 / 0.61 | 0.355 |
| no-direct | shuffled | VAE | 0.300 ± 0.045 | 0.16 / 0.32 / 0.18 / 0.54 | 0.274 ± 0.027 | 0.254 ± 0.027 | 0.19 / 0.68 / 0.05 / 0.08 | 0.283 |
| no-hop-1 | real | CEBRA + ES (extra) | 0.370 ± 0.049 | 0.13 / 0.73 / 0.15 / 0.47 | 0.450 ± 0.030 | 0.482 ± 0.026 | 0.28 / 0.36 / 0.31 / 0.97 | 0.493 |

The v0 rows for every track are in `results.csv` / `summary.md`. For reference, v0 CEBRA hmm4 scores 0.431 ± 0.076 on
no-hop-1 real and 0.325 ± 0.028 on no-hop-1 shuffled.

Confusion, final CEBRA, full / real. Rows are the true state, columns the mapped cluster (baseline, hunger, thirst,
arousal):
- cp4: baseline [0.73 0.08 0.18 0.01], hunger [0.50 0.40 0.09 0.01], thirst [0.62 0.08 0.28 0.01],
  arousal [0.27 0.02 0.05 0.66].
- hmm4: [0.64 0.08 0.23 0.05], [0.23 0.66 0.07 0.04], [0.38 0.04 0.53 0.05], [0.04 0.06 0.15 0.75].

The change-point decoder sends whole hunger and thirst episodes to the "baseline" cluster. It also switches in 93 % of
held-out episodes; the true rate is 77 %. In T15, arousal was the only state that separated. With the final latents,
the HMM recovers hunger (0.66) and thirst (0.53) as well. The remaining confusion is mainly thirst ↔ baseline. All
confusions are in `confusion.json`.

## Size sweep (the label-free criterion picks; the accuracy columns were not used)

Sweep on calib / full, 3 seeds × 5 folds, the v4 front end.

| method | size | criterion (lower is better) | ± SD | consistency | selected | cp4 (NOT USED) | hmm4 (NOT USED) | probe (NOT USED) |
|---|---|---|---|---|---|---|---|---|
| CEBRA | 3 | val InfoNCE 6.036 | 0.067 | 0.456 | | 0.672 | 0.637 | 0.711 |
| CEBRA | 8 | val InfoNCE 6.016 (best) | 0.050 | 0.479 | | 0.521 | 0.665 | 0.717 |
| CEBRA | 16 | val InfoNCE 6.022 | 0.046 | 0.496 | | 0.490 | 0.635 | 0.732 |
| CEBRA | 32 | val InfoNCE 6.021 | 0.057 | **0.516** | **yes** | 0.541 | 0.650 | 0.733 |
| VAE | 4 | val Poisson NLL / bin 507.5 | 85.0 | | **yes** | 0.400 | 0.434 | 0.544 |
| VAE | 8 | 483.3 | 74.1 | | | 0.403 | 0.443 | 0.589 |
| VAE | 16 | 472.9 (best) | 65.1 | | | 0.394 | 0.442 | 0.631 |
| PCA | T15: 90 % / cap 50 → 50 PCs | – | | | | 0.272 | 0.344 | 0.662 |
| PCA | parallel analysis → 220 PCs (213–230) | Horn, 95th pct | | 90 % variance not reached in 300 PCs | **yes** | 0.301 | 0.324 | 0.715 |

The rule was set before the sweep: keep every size within one SD of the best validation loss; among those, CEBRA
takes the size with the highest run-to-run consistency, and the VAE the smallest size. All four CEBRA sizes, and all
three VAE sizes, fall within one SD, so the validation loss barely separates them. On the residual features, 300 PCs
hold less than 90 % of the variance, so the brief's 90 % count cannot be given. The count is above 300.

## Iterations (CEBRA, label-free diagnosis)

| variant | n | val InfoNCE at the end | lowest val InfoNCE at | training-loss change over the last 2k iterations | hmm4 (NOT USED) | probe (NOT USED) |
|---|---|---|---|---|---|---|
| concat, d 8, 3k | 15 | 5.892 | 500 (median) | −0.088 | 0.615 ± 0.082 | 0.719 |
| concat, d 8, 10k (v2) | 50 | 5.969 | 500 | −0.010 | 0.443 ± 0.083 | 0.653 |
| episode + bg, d 8, 3k | 15 | 5.957 | 500 | −0.088 | 0.706 ± 0.079 | 0.769 |
| episode + bg, d 8, 10k (v4) | 50 | 6.017 | 500 | −0.013 | 0.647 ± 0.081 | 0.720 |
| episode + bg, d 32, 10k (final) | 50 | 6.020 | 500 | −0.013 | 0.646 ± 0.068 | 0.734 |
| episode + bg, d 32, early stop | 50 | 5.894 (at the kept weights) | 500 (median kept iteration; stop at 2,500) | – | 0.671 ± 0.078 | 0.792 |

The training loss plateaus, as the brief asked to check: it changes by only about −0.01 over the last 2,000 of 10k
iterations. The validation InfoNCE, on 12 held-out training episodes, rises over the same stretch: the mean curve of the
final spec goes 5.90 at 500 → 6.02 at 10k. In 40 of 50 v2 units the lowest point is at 500–1,000 iterations. The
network overfits the 84 fit episodes, and nothing in that diagnosis uses labels. The brief's "≥ 10,000 iterations"
is kept for every brief row. Early stopping is reported only as an extra row.

## Hypotheses

| | hypothesis | verdict | numbers |
|---|---|---|---|
| H1 | final best method ≥ 0.60, full / real | **does not hold** with the pre-specified primary clustering | CEBRA cp4 0.518 ± 0.081 (PCA 0.288, VAE 0.392). Post hoc, not used for the verdict: CEBRA kmeans4 0.659 ± 0.065, hmm4 0.646 ± 0.068, consensus cp4 0.576 ± 0.054; with early stopping, kmeans4 0.704 ± 0.085 |
| H2 | final real − shuffled > one fold SD for ≥ 1 method | **holds** (all three) | cp4: CEBRA 0.518 vs 0.400 (gap 0.118; fold SD 0.033; seed × fold SD 0.081), VAE 0.392 vs 0.281 (0.111; 0.037), PCA 0.289 vs 0.243 (0.046; 0.020). T15-kind clusterings also show it: CEBRA kmeans4 0.659 vs 0.553. In T15 CEBRA had real < shuffled |
| H3 | v1 raises the CEBRA probe by ≥ 0.10 | **holds** | 0.554 → 0.732 (+0.178, C = 1 as in T15; 0.732 with inner-CV C) |
| H4 | v4 AMI(clusters, bg tercile) < 0.15, real | **holds** | v4 cp4 0.071 (hmm4 0.041), from 0.257 at v3 and 0.322 at v0; bg_hz R² from the latents 0.50 → 0.006; final 0.056 |
| H5 | final best ≥ 0.45 on no-hop-1 | **does not hold** with cp4 | CEBRA cp4 0.367 ± 0.059. Post hoc: CEBRA kmeans4 0.462 ± 0.028, hmm4 0.443 ± 0.039; with early stopping, kmeans4 0.482 ± 0.026 |

H2's fold SD is the SD of the 5 seed-averaged fold means; the larger of real and shuffled is used. The seed × fold SD
gives the same verdict for CEBRA and the VAE, but not for PCA.

## Acceptance
- **D1**: `md5sum -c CONTROL_dataset_md5.txt`, run from `dataset/` after all runs, passes 602/602.
  `git diff origin/main -- sim/` is empty.
- **D2**: The constant-label test (`test_constant_labels_give_identical_units`) runs with `bl.labels` made to raise.
  It covers removal, PCA (T15 and parallel analysis), the CEBRA loop with the episode / bg samplers (10k and
  early-stop), the VAE, every clustering variant (T15 kinds, gmm, gmmK, cp4, cpK, tkm4, shmm4), K* and κ selection,
  and consensus. All of them give bit-identical latents and clusters. `test_label_free_code_has_no_label_access`
  checks the source and the signature of every label-free function, including the size / seed selection
  (`select_size`, `best_seed`, `consistency`). Grep check: `grep -n "labels/\|'labels'\|bl.labels(\|state_labels(" scripts/w6_decoder_fixes.py`
  finds only the module docstring. In the summary, the only label read is `sc.state_labels()`, which colours the
  latent figure, through the scorer. `scripts/w6_label_free_score.py` (via `bl.labels`) stays the only reader of
  `labels/`.
- **D3** (`tests/test_w6_decoder_fixes.py`, 18 tests pass locally; the sklearn / hmmlearn / cebra tests skip in CI):
  - Ridge removal: removes a planted lagged stimulus response and keeps a planted 2 s step.
  - Change-point decoder: recovers a planted switch, "no switch", and several episodes.
  - Episode sampler: never pairs across an episode edge, and pads like the transform (the concat sampler does cross,
    as cebra's does).
  - bg sampler: draws references and negatives within one tercile.
  - Consensus: recovers a shared partition.
  - Selection rules: read only validation numbers.
  - Early stopping: keeps the weights with the lowest validation loss.
- **D4–D6**: the tables above. **D7**: `resources.csv` and the table below.

## Resources (4 workers × 1 thread, no GPU; peak RSS per worker ≤ 2.5 GB)

| step | units | wall h | worker h |
|---|---|---|---|
| timing (one fold per step) | 8 | 0.17 | – |
| v1 | 45 | 0.52 | 2.0 |
| v2 / v3 (shared latents, full suite) | 150 | 2.58 | 10.5 |
| v4 | 50 | 0.98 | 3.8 |
| diagnostics (3k iterations) | 30 | 0.24 | 0.9 |
| sweep (CEBRA 3/16/32, VAE 4/16 on 3 seeds; PCA-PA on 10) | 125 | 2.67 | 10.5 |
| final calib / full (adds seeds 3–9) | 70 | 1.54 | 6.0 |
| final shuffle / full | 150 | 2.88 | 11.4 |
| final calib / no-hop-1 | 150 | 3.41 | 13.4 |
| final shuffle / no-hop-1, no-direct (3 seeds) | 90 | 1.77 | 6.6 |
| final + ES (calib full, shuffle full, calib no-hop-1) | 150 | 1.91 | 7.2 |
| **total** | 1,010 (+8 timing) | **≈ 18.7** (incl. idle gaps: 19 h) | **72** |

Per unit, full track: CEBRA 10k ≈ 260 s fit + 50–80 s for the clustering suite; CEBRA with early stopping ≈ 85 s fit;
VAE ≈ 260 s; PCA-PA ≈ 11 s fit + 300 s of clustering (220-D GMMs and the sticky HMM).

**Projected cost per Week 7 rung** (final specs, one track, 10 seeds × 5 folds, both wirings, 4 workers):
- All neurons: ≈ 26 worker h (≈ 6.5 h wall), or ≈ 22 worker h (≈ 5.5 h) with early-stopped CEBRA.
- Rungs with ≤ 100 signals: the VAE and PCA clustering shrink with the input. CEBRA does not (≈ 85–260 s fixed).
  Expect ≈ 8–12 worker h per rung (2–3 h wall) at 10 seeds.
- Rungs 2–3 with 5 draws: multiply by 5, unless the seeds per draw drop to 2 (5 draws × 2 seeds ≈ 10 fits per fold).
The full ladder at 10 seeds would therefore exceed T17's 16 h stop. Suggested settings: CEBRA with early stopping, 3
seeds per draw, and the shuffled wiring on 3 seeds.

## Deviations from the brief
1. **Budget.** The plan projected about 19 h of wall time. It ended at 18.7 h of wall time, but 72 worker hours (4
   workers in parallel). The brief's cuts were applied: no nonlinear removal variant; CEBRA dims (and VAE sizes) swept
   on 3 seeds; no-direct only for the final row. In addition, the shuffled no-hop-1 / no-direct final rows use 3 seeds
   instead of 10. If "20 h of compute" means worker hours, the run passed 20 h without stopping to report.
2. **CEBRA in our own loop** from v2 on, with the same model, loss and optimiser as cebra 0.7. This was needed for the
   episode / bg samplers and the validation loss. v1 still uses the sklearn API at 3k iterations, like T15.
3. **bg invariance**, in the simplest form: every batch, references, positives and negatives, comes from one bg_hz
   tercile. cebra's multi-session / auxiliary-variable mechanism was not used.
4. **Removal design.** Word columns and modality columns are separate regressors, not a word × modality product.
   The VAE also gets the known design as a linear input to its decoder (an addition).
5. **Extra row: early stopping.** It keeps the weights with the lowest validation InfoNCE (every 250 iterations,
   patience 2,000). It is not in the brief and does not replace the "final" row or count for any hypothesis.
6. **Primary clustering.** The change-point decoder cp4 was pre-specified as the primary clustering for v3 and later.
   All other clusterings, including the higher T15 kinds, are post hoc.
7. **HMM robustness.** When EM leaves a state empty, the transition row is reset and renormalised (`_sanitize_hmm`).
   6 v1 PCA units crashed in hmmlearn before this fix and were rerun with it. Results are identical when no state is
   empty.
8. **Labels in the summary.** The latent figure (`latent_view.png`, seed chosen by the lowest validation InfoNCE) is
   coloured by state via the scorer's `state_labels()`. Labels are used for display only.
9. **Process.** A session handover left two copies of the driver running for about 30 s. The duplicate was killed;
   all writes are atomic, and the consensus files were checked.

