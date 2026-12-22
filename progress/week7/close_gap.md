# W7 T18: closing the label-free gap (ideas 2–5)

Brief: `progress/week5/team/T18_close_gap_brief.md` (on the project mount). It was set up on 21 Dec, before any T18 run.
Basis: T16 (`progress/week6/decoder_fixes.md`) and T17 (`progress/week7/ladder.md`).
Code: `scripts/w7_close_gap.py` covers the latent sources, the clusterings, NDT, the label-free picks, the jobs and
the runner. `scripts/w7_close_gap_summary.py` builds the tables, hypotheses, resources and figures. The few-label
curve was added to the scorer `scripts/w6_label_free_score.py`, which is still the only module that reads `labels/`.
Tests are in `tests/test_w7_close_gap.py`.
Figures and tables (git): `results/figures/w7/close_gap/`. `summary.md` holds every auto-generated table. Also there:
`results.csv` (the G4 table), `results_all_units.csv`, `hypotheses.json`, `resources.csv`, `deltas.png` and
`few_label.png`.
Outputs (mount): `results/w7/close_gap/`, 3 MB in all. It holds `units/` and `units_rslds/` (one JSON per unit),
`run_log.txt`, `selection_offset.json`, `selection_ndt.json`, `combined.json`, `fresh_first_read.txt`,
`diag_hmm.json`, `wall.csv` and `resources.csv`.

## Answer
Of the four ideas, **only more clusters helps**. k-means with K = 8–16 and many-to-one naming raises the control
score from 0.721 to **0.78** (+0.06, real wiring). The SD across seeds and folds also falls from 0.07 to 0.02. On
the fresh episodes the same clusterings reach **0.77** (post hoc row, see below). The other three ideas all lose:
- Longer offsets: −0.01 at 1 s, −0.30 at 2 s.
- Regime-switching models: −0.15 for the sticky HMM, −0.37 for the rSLDS.
- NDT masked pretraining: −0.25. Its probe is 0.53, against 0.80 for CEBRA.

The combined method was fixed in the brief as CEBRA with the B offset plus a sticky HMM with K = 8. It inherits the
HMM loss: **0.671 ± 0.044 on the fresh set** against 0.732 for the baseline, so H5 is only partly met. The way the
clusters were named (K = 4 vs K = 8–16) mattered more than the HMM step. The rule picked that step from the brief's
hypotheses, before any result was known.

What is left of the gap: the best label-free number is 0.78 on the control. The latent probe is 0.80 and the
supervised biGRU is 0.887. So the clustering step is now nearly closed: 0.78 vs a 0.80 probe. The remaining ~0.09
is information CEBRA's latents do not hold, and none of ideas 2, 3 or 5 added it. With 20 labelled episodes, a
linear read-out of the same CEBRA latents gives 0.77. With 50, it gives 0.80.

## G4 table (control unless marked; full track; 3 seeds × 5 folds; mean ± SD; delta vs the baseline of the same wiring)

| part | variant | wiring | bacc | fold SD | delta | recall b / h / t / a | AMI state | AMI word | probe |
|---|---|---|---|---|---|---|---|---|---|
| base | CEBRA o10 + k-means K 4 (T17 primary) | real | **0.721 ± 0.073** | 0.061 | | 0.41 / 0.88 / 0.68 / 0.92 | 0.587 | 0.103 | 0.802 |
| | | shuffled | 0.560 ± 0.049 | 0.042 | | 0.37 / 0.65 / 0.34 / 0.88 | 0.313 | 0.136 | 0.612 |
| A | k-means K 8, many-to-one | real | 0.781 ± 0.024 | 0.018 | +0.060 | 0.72 / 0.88 / 0.53 / 0.99 | 0.520 | 0.145 | |
| | | shuffled | 0.589 ± 0.022 | 0.018 | +0.029 | 0.44 / 0.70 / 0.34 / 0.87 | 0.298 | 0.180 | |
| A | k-means K 12 | real | 0.781 ± 0.024 | 0.012 | +0.060 | 0.70 / 0.89 / 0.55 / 0.99 | 0.482 | 0.157 | |
| | | shuffled | 0.588 ± 0.039 | 0.033 | +0.028 | 0.44 / 0.71 / 0.33 / 0.87 | 0.289 | 0.193 | |
| A | k-means K 16 | real | **0.784 ± 0.020** | 0.014 | **+0.063** | 0.73 / 0.88 / 0.54 / 0.98 | 0.464 | 0.167 | |
| | | shuffled | 0.599 ± 0.032 | 0.029 | +0.039 | 0.43 / 0.73 / 0.37 / 0.87 | 0.280 | 0.201 | |
| A | K by silhouette (label-free pick; K 4 in 30/30 units) | real | 0.721 ± 0.073 | 0.061 | 0 | = baseline | | | |
| B | offset 20 (1 s) | real | 0.707 ± 0.083 | 0.070 | −0.014 | 0.45 / 0.82 / 0.67 / 0.89 | 0.568 | 0.097 | 0.789 |
| | | shuffled | 0.578 ± 0.045 | 0.043 | +0.018 | 0.40 / 0.62 / 0.41 / 0.89 | 0.287 | 0.084 | 0.605 |
| B | offset 40 (2 s) | real | 0.424 ± 0.063 | 0.059 | −0.296 | 0.28 / 0.35 / 0.33 / 0.74 | 0.146 | 0.082 | 0.571 |
| | | shuffled | 0.393 ± 0.044 | 0.034 | −0.167 | 0.35 / 0.36 / 0.26 / 0.61 | 0.081 | 0.095 | 0.480 |
| B | offset by consistency (label-free pick = 10) | real | 0.721 ± 0.073 | | 0 | = baseline | | | |
| C1 | sticky HMM K 4 (full cov, per episode) | real | 0.569 ± 0.079 | 0.062 | −0.151 | 0.63 / 0.52 / 0.44 / 0.70 | 0.475 | 0.114 | |
| | | shuffled | 0.449 ± 0.046 | 0.044 | −0.111 | 0.41 / 0.37 / 0.49 / 0.53 | 0.243 | 0.109 | |
| C2 | rSLDS K 4 (ssm) | real | 0.355 ± 0.054 | 0.020 | −0.366 | 0.29 / 0.17 / 0.27 / 0.69 | 0.098 | 0.114 | |
| | | shuffled | 0.306 ± 0.037 | 0.025 | −0.254 | 0.25 / 0.43 / 0.23 / 0.31 | 0.062 | 0.076 | |
| D | NDT z 8 (label-free pick) + k-means 4 | real | 0.475 ± 0.020 | 0.013 | −0.246 | 0.23 / 0.68 / 0.07 / 0.92 | 0.395 | 0.203 | 0.526 |
| | | shuffled | 0.262 ± 0.044 | 0.013 | −0.298 | 0.22 / 0.44 / 0.13 / 0.26 | 0.036 | 0.109 | 0.300 |
| D | NDT z 16 / z 32 (not selected) | real | 0.477 / 0.481 | | −0.24 | | | | 0.570 / 0.583 |
| E | combined: CEBRA o10 + sticky HMM K 8, control | real | 0.668 ± 0.051 | 0.035 | −0.052 | 0.64 / 0.76 / 0.37 / 0.90 | 0.460 | 0.169 | |
| | | shuffled | 0.517 ± 0.047 | 0.045 | −0.043 | | | | |
| **E** | **combined, FRESH (headline)** | real | **0.671 ± 0.044** | 0.022 | −0.062 | 0.54 / 0.76 / 0.58 / 0.79 | 0.455 | 0.182 | 0.778 |
| | | shuffled | 0.539 ± 0.043 | 0.037 | −0.048 | 0.31 / 0.56 / 0.51 / 0.78 | 0.292 | 0.187 | 0.607 |
| E ref | fresh baseline (CEBRA o10 + k-means 4) | real | 0.732 ± 0.096 | 0.074 | | 0.45 / 0.91 / 0.68 / 0.89 | 0.591 | 0.104 | 0.778 |
| | | shuffled | 0.588 ± 0.035 | 0.034 | | | | | |

The supervised biGRU ceiling is 0.887 on the control and 0.886 on the fresh set (real wiring). The probe column is
the probe of that row's latents. It equals the baseline's for A, C and E, because those rows use the same latents.

Extra rows. None was used for a hypothesis or a choice, and all are in `summary.md`:

| extra row | wiring | bacc |
|---|---|---|
| fresh, post hoc (declared in the run log before the fresh read): CEBRA o10 + k-means K 8 / 12 / 16 | real | **0.770 / 0.771 / 0.772** (±0.03) |
| same rows | shuffled | 0.571 / 0.583 / 0.588 |
| fresh, post hoc: CEBRA o10 + sticky HMM K 4 | real | 0.593 |
| NDT small (2 layers, d 64, the brief's fallback) z 8 + k-means 4 / K 16 | real | 0.468 / 0.502; probe 0.541 |
| NDT z 8 + k-means 8 / sticky HMM 8 | real | 0.491 / 0.456 |

![deltas](../../results/figures/w7/close_gap/deltas.png)

## Few-label curve

An L2 logistic classifier (C = 1) was trained on n labelled training episodes and graded on the held-out fold.
Each cell is 3 draws × 3 seeds × 5 folds. The draws depend on the fold and n only, so CEBRA and NDT see the same
episodes.

| latents | 5 episodes | 20 | 50 | all 96 (probe, inner-CV C) | label-free k-means 4 |
|---|---|---|---|---|---|
| CEBRA o10 (baseline) | 0.676 ± 0.096 | 0.772 ± 0.031 | 0.797 ± 0.015 | 0.802 | 0.721 |
| NDT z 8 | 0.448 ± 0.086 | 0.487 ± 0.050 | 0.515 ± 0.048 | 0.526 | 0.475 |

What a few labels buy on CEBRA latents:
- 5 labelled episodes are worse than no labels with good clustering (0.68, and noisy).
- 20 episodes match label-free K = 16 (0.77 vs 0.78).
- 50 episodes reach the full probe (0.80).

Labels do not get past what the latents carry. The step to 0.887 needs a supervised encoder.

![few-label](../../results/figures/w7/close_gap/few_label.png)

## Why each idea did what it did (label-free diagnoses)
- **More clusters.** With K = 4, each state must own one cluster, and "baseline" (recall 0.41) is the state that
  loses. With 8–16 clusters, baseline gets its own clusters: recall goes 0.41 → 0.72, and thirst falls 0.68 → 0.53.
  The shuffled wiring gains less (+0.03 vs +0.06), so the real − shuffled gap widens to 0.19.
  Caveat: many-to-one naming uses the training labels to name 8–16 clusters instead of 4. That is still "naming
  on training folds", but it is more label use than Hungarian matching on K = 4. The label-free silhouette pick
  chose K = 4 in all 30 units, so the gain does not come from a label-free choice of K.
- **Offsets.** The validation consistency picked offset 10 (0.827 vs 0.817 at 20 and 0.522 at 40). Offset 40 =
  2 s is exactly the length of a state segment, and an episode has 80 bins. Every positive pair therefore runs
  from the first segment (bins 0–39) to the second (bins 40–79). Those pairs straddle the state switch in about
  77 % of episodes, so the contrastive loss pulls the two states together. Offset 20 straddles the switch in about
  half of its pairs. Baseline recall rises slightly (0.41 → 0.45), but accuracy does not.
- **Sticky HMM.** The prior mode has a dwell of 40 bins. Its strength is the smallest in {10³ … 10⁵} whose fitted
  expected dwell on the training latents is ≥ 30 bins (median 3 × 10⁴; fitted dwell 33 bins). Even so, the Viterbi
  paths switch every ~9 bins. Two diagnostics (`diag_hmm.json`, seed 0) gave the same accuracy: without
  whitening, 0.589, and with no stickiness at all, 0.573. So the problem is the Gaussian emission model, not the
  stickiness. CEBRA's cosine latents lie on the unit sphere, where full-covariance Gaussian states fit worse than
  k-means' nearest-centroid cells.
- **rSLDS.** Settings: ssm, K 4, continuous dim 4, Laplace-EM, 25 iterations, held-out posterior with 10
  iterations. The discrete states mostly track dynamics regimes, not hidden states (AMI with state 0.10). It is
  the worst variant. It ran in 2 min per unit, so the 2 h install / fit allowance was not needed.
- **NDT.** Masked-count pretraining overfits the 84 fit episodes fast. The validation masked loss is lowest at
  a median of epoch 75, while the training loss keeps falling to a third of it. The latents explain spikes but hold
  little state: probe 0.53, and thirst recall 0.07. The brief's smaller fallback network does the same (probe 0.54).
  NDT pretrains on many sessions and hours of data. With 96 two-second episodes it has no advantage over the
  contrastive objective, which uses time directly.

## Hypotheses (written before any T18 run)

| | statement | verdict | numbers |
|---|---|---|---|
| H1 | K = 8–16 many-to-one beats K = 4 by ≥ 0.03 (control, real) | **holds** | +0.060 / +0.060 / +0.063 for K 8 / 12 / 16 (0.781 / 0.781 / 0.784 vs 0.721). The label-free silhouette pick is K 4 in every unit (+0.000) |
| H2 | offset 20 or 40 beats offset 10 by ≥ 0.03, and baseline recall rises | **partly** (the accuracy part fails, only the recall part holds) | offset 20 −0.014, offset 40 −0.296; baseline recall 0.41 → 0.45 at 20 (0.28 at 40); the label-free pick is 10 |
| H3 | sticky HMM or rSLDS beats k-means by ≥ 0.03 | **does not hold** | sticky HMM −0.151 (0.569), rSLDS −0.366 (0.355) |
| H4 | NDT + k-means 4 ≥ 0.72 and NDT probe ≥ 0.80 | **does not hold** | 0.475 ± 0.020 (z 8, label-free pick); probe 0.526 (z 16 / 32: 0.477 / 0.481, probe 0.570 / 0.583) |
| H5 | combined ≥ 0.78 on fresh (real) and above shuffled by > 1 fold SD | **partly** | 0.671 ± 0.044 < 0.78; gap +0.131 vs fold SD 0.037 (holds) |

## Acceptance
- **G1.** No simulation was run. `md5sum -c ../CONTROL_dataset_md5.txt`, run from `results/w5/hidden_state/dataset/`
  after every run, gave 602/602 OK. `results/w7/fresh/FRESH_dataset_md5.txt` gave 363/363 OK.
  `git diff origin/main -- sim/` is empty.
- **G2.** Fresh-set timing:
  - First fresh read: 2026-12-22 00:41:55 UTC (`fresh_first_read.txt`, written by `use_dataset('fresh')`).
  - Parts A–D finished before it: Dshuf at 00:17:32, and the extra small NDT at 00:38:58.
  - The combined-method choice (`combined.json`) was written at 00:41:47.

  E reused T17's cached fresh CEBRA latents, which have the identical spec, seed and fold. No label touches
  pretraining, HMM fitting, the K choice, the offset choice or the NDT dim choice:
  - `test_close_gap_code_has_no_label_access` checks the source and signature of every label-free function.
  - `test_constant_labels_give_identical_units`, with `bl.labels` made to raise, covers removal, NDT, CEBRA offset
    20, the k-means sweep + silhouette K, both sticky HMMs and consistency. They are bit-identical, and the scorer
    sees the same clusters under different labels.
  - `test_rslds_is_label_free_and_per_episode` covers the rSLDS.

  The scorer is still the only reader of `labels/`.
- **G3** (`tests/test_w7_close_gap.py`, 15 tests). These tests cover:
  - many-to-one naming is fitted on training bins only;
  - the sticky prior gives an expected dwell of 40 bins (2 s) at K 4 and 8 and at any strength;
  - the HMM gets one sequence per episode (lengths captured, and score = the sum of the per-episode scores);
  - the NDT mask covers exactly 20 bins per window plus ~10 % of cells, and the output is invariant to the
    masked (scored) values;
  - the NDT loss sees only masked cells (the gradient is zero elsewhere);
  - the few-label sampler uses only training episodes;
  - the offset specs change only the offset.

  Full suite locally: 177 passed, 3 skipped, before the final tweaks. After them, the T18 tests pass. The sklearn,
  hmmlearn, cebra and ssm tests skip in CI.
- **G4–G6.** The tables above, `results.csv`, `deltas.png` (supervised ceiling marked), `few_label.png`,
  `hypotheses.json` and `resources.csv`.

## Resources (4 workers × 1 thread, no GPU)

| part | units | worker-h (sum of unit wall times) |
|---|---|---|
| A + C1 + few-label (baseline latents reused from T16) | 30 | 1.1 |
| B offsets 20 / 40 (60 CEBRA fits) | 60 | 3.8 |
| C2 rSLDS | 30 | 1.0 |
| D NDT (45 sweep + 15 shuffled, incl. the one-fold projection) | 60 | 8.1 |
| D extra: small NDT | 15 | 1.3 |
| E fresh (latents reused from T17) | 30 | 1.0 |
| **total** | 225 | **16.3** (by units). Allocated worker time is ≈ 19 h: 4 workers × the run walls, including idle tails, one killed and restarted B runner and ~7 NDT units that two runners both scored |

Wall time: 20:00 21 Dec → 00:57 22 Dec (≈ 5 h). The one-fold projection of D was 531 s per unit, about 9 worker-h
for D, so the full network was kept. The total stayed under the 40 h aim, so no cut was applied.

## Deviations and notes
1. **Sticky prior strength.** The brief asks for a prior "so the expected dwell is about 2 s". The prior mode is
   fixed at a 40-bin dwell. The strength (pseudo-transitions per row) is the smallest of {10³, 3 × 10³, 10⁴,
   3 × 10⁴, 10⁵} whose fitted expected dwell on the training latents reaches 30 bins (1.5 s). The choice is
   label-free. At 10³, the fitted dwell was only 17 bins.
2. **NDT details the brief leaves open.**
   - Masked bins are zeroed and marked with a learned mask token. Masked cells are zeroed.
   - The rate is `readout(bottleneck(encoder)) + linear(known design)`. The known-input pathway is the same as T16's
     VAE, because the input is the known-input residual but the Poisson targets are raw counts.
   - Pre-norm transformer with feed-forward width 256; Adam with learning rate 10⁻³; batch 8 episodes.
   - Validation masked loss every 5 epochs on 4 fixed mask draws; patience 60 epochs; at most 600 epochs.
   - Dim pick: lowest mean validation masked loss over the 15 real-wiring units: z 8 (0.0799) vs 16 (0.0850) and
     32 (0.0851). On the fresh set the control's choice would have been kept; it was not needed.
3. **rSLDS.** ssm does not build with the system setuptools. It was installed from a GitHub clone with an added
   `pyproject.toml` (build requirements cython and numpy). That took about 10 min. Settings: continuous dim 4 on
   the whitened 32-D latents, recurrent transitions.
4. **Silhouette** was computed on 4,000 random training bins per unit. Silhouette was chosen over BIC.
5. **Process.**
   - The first B runner (1 worker) was stopped at 21:06 and restarted with 2 workers once C2 had freed a core. The
     unit in flight was rerun.
   - A second Dsweep runner (reverse order) was started at 22:43. A few units were scored by both runners. Every
     write is atomic, and the latents were cached, so the results are identical.
6. **Extra rows** (outside the brief, used for no hypothesis):
   - the small-NDT row;
   - the post hoc fresh rows (k-means K 8 / 12 / 16 and sticky HMM K 4 on the combined latents), declared in the
     run log before the first fresh read;
   - the HMM diagnostics.

## Suggestion for the next step
The data support one candidate, which is not pre-registered yet: CEBRA o10 + k-means K 16 with many-to-one naming.
It scored 0.784 on the control and 0.772 on the fresh set (post hoc). If it is locked, it needs a fresh confirmation
set of its own. The remaining gap of ~0.1 to the ceiling is in the latents, not in the clustering.
