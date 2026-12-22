# W8 T19: calibrated confidence and abstention

Brief: `progress/week5/team/T19_calibration_brief.md` (on the project mount). It was set up on 22 Dec, before any T19
run, after Charlie picked "Adopt 16 clusters, go to Week 8".
Basis: the T18 adopted method (`progress/week7/close_gap.md`, PR #32) and the T17 ladder rungs
(`progress/week7/ladder.md`).
Code: `scripts/w8_calibration.py` holds the label-free part: latents, decoders, cross-fitting, label-free confidences,
jobs and the runner. `scripts/w8_calibration_summary.py` builds the tables, hypotheses, resources and figures. Every
quantity fitted with labels lives in the scorer `scripts/w6_label_free_score.py` (T19 section), which is still the
only module that reads `labels/`. Tests: `tests/test_w8_calibration.py`.
Figures and tables (git): `results/figures/w8/calibration/`. There:
- `summary.md`: every auto-generated table, including per-state conformal results and the low-confidence profile.
- `results.csv`: the K4 table.
- `hypotheses.json` and `resources.csv`.
- Figures: `reliability.png`, `risk_coverage.png`, `confidence_vs_rung.png`.

Outputs (mount): `results/w8/calibration/`, about 55 MB. It holds:
- `units/`: one JSON per dataset × rung × wiring × seed × fold, 150 in all.
- `latents/`: the 120 refitted CEBRA latents.
- `units_v1/`: the first control run, from before the post hoc `km_val` row was added. Moved there, not deleted.
- `run_log.txt`, `wall.csv`, `resources.csv` and `summary.md`.

## Answer
Each 50 ms bin now gets a state guess and a confidence. Three findings:
- **The label-assisted probability can be trusted on the control.** ECE is 0.028 there. It is 0.055 on the fresh
  episodes, just over the 0.05 bound.
- **Abstaining buys accuracy.** Dropping the least confident 20 % of bins raises accuracy from 0.80 to 0.86. The best
  label-free confidence (temporal stability) gets +0.058.
- **Confidence falls with recording quality, at the rate accuracy falls.** This is the property the dog work needs.
  Mean confidence goes from 0.80 (all neurons) to 0.48 (EEG) and 0.43 (blood flow), while accuracy goes 0.80 → 0.48 →
  0.44. On shuffled-wiring EEG, where nothing can be decoded, confidence drops to 0.29: the decoder spreads its
  probability over all four states (it says "I don't know") instead of guessing with false certainty.

What did not work as planned: the pre-specified conformal sets **under-cover**. They reach 0.87 instead of 0.90, on
the control and on the fresh set. The cause is that the calibration bins are training-fold bins, and CEBRA trained on
those very bins, so they look easier than held-out bins. A post hoc fix gives 0.900 on the fresh set: take the
threshold from CEBRA's own 12 early-stopping validation episodes, which are still training-fold episodes but were
never used for a gradient step. That fix was added after the first control run and is labelled post hoc everywhere.

Abstention lands mostly on baseline bins. The baseline state is 24 % of the bins but 48 % of the low-confidence 20 %.
Arousal is almost never in it (2 %). The brief expected segment edges as well. Only temporal stability puts its
low-confidence bins at the 2 s state switch: 14 % of its low bins, against a 10 % base. p(state) does not (9.5 %).

## K4 table (headline rows; real wiring unless marked; mean ± SD over 3 seeds × 5 folds)
p(state) rows grade their own argmax. The label-free rows grade the adopted hard decoder: k-means K 16 with majority
naming, which gives 0.784 bacc on the control and 0.772 on the fresh set, exactly T18's numbers. Every row, including
GMM, the post hoc `km_val` row, both wirings and all rungs, is in `results.csv` / `summary.md`.

| dataset | confidence | ECE | Brier | AUROC | acc 100 / 80 / 50 % | bacc 100 / 80 / 50 % | conformal cov | set size |
|---|---|---|---|---|---|---|---|---|
| control | p(state) k-means | **0.028 ± 0.012** | 0.286 | 0.791 | 0.804 / **0.864** / 0.943 | 0.794 / 0.829 / 0.635 | 0.871 | 1.20 |
| control | p(state) GMM | 0.030 ± 0.010 | 0.280 | 0.840 | 0.795 / 0.871 / 0.964 | 0.784 / 0.841 / 0.765 | 0.872 | 1.21 |
| control | p(state) km, CEBRA-val calib. (post hoc) | 0.040 | 0.287 | 0.791 | 0.804 / 0.863 / 0.940 | 0.794 / 0.828 / 0.629 | **0.903** | 1.35 |
| control | margin | | | 0.660 | 0.794 / 0.823 / 0.877 | 0.784 / 0.801 / 0.826 | | |
| control | seed agreement | | | 0.720 | 0.794 / 0.840 / 0.906 | 0.784 / 0.816 / 0.867 | | |
| control | temporal stability | | | 0.771 | 0.794 / **0.853** / 0.926 | 0.784 / 0.830 / 0.895 | | |
| control | mean rank | | | **0.780** | 0.794 / 0.851 / 0.933 | 0.784 / 0.827 / 0.895 | | |
| control shuffled | p(state) k-means | 0.052 ± 0.018 | 0.477 | 0.769 | 0.611 / 0.670 / 0.805 | 0.601 / 0.631 / 0.598 | 0.857 | 1.79 |
| fresh | p(state) k-means | **0.055 ± 0.025** | 0.317 | 0.791 | 0.758 / 0.821 / 0.927 | 0.775 / 0.806 / 0.651 | **0.870** | 1.27 |
| fresh | p(state) GMM | 0.054 ± 0.027 | 0.310 | 0.816 | 0.757 / 0.824 / 0.940 | 0.774 / 0.817 / 0.753 | 0.865 | 1.27 |
| fresh | p(state) km, CEBRA-val calib. (post hoc) | 0.054 | 0.318 | 0.797 | 0.756 / 0.820 / 0.929 | 0.774 / 0.806 / 0.641 | **0.900** | 1.36 |
| fresh | mean rank | | | 0.754 | 0.761 / 0.811 / 0.901 | 0.772 / 0.797 / 0.841 | | |
| fresh shuffled | p(state) k-means | 0.089 ± 0.054 | 0.489 | 0.779 | 0.566 / 0.627 / 0.767 | 0.591 / 0.627 / 0.595 | 0.847 | 1.71 |

## Ladder (p(state), k-means softmax; K 16 naming; each rung's T17 settings)

| rung | wiring | mean conf | acc (argmax p) | ECE (per unit) | ECE pooled | AUROC | acc 80 % | conformal cov / size |
|---|---|---|---|---|---|---|---|---|
| 1 all neurons | real | 0.801 | 0.804 | 0.028 ± 0.012 | 0.006 | 0.791 | 0.864 | 0.871 / 1.20 |
| | shuffled | 0.634 | 0.611 | 0.052 ± 0.018 | 0.032 | 0.769 | 0.670 | 0.857 / 1.79 |
| 4 pooled (64 regions) | real | 0.818 | 0.814 | 0.033 ± 0.010 | 0.015 | 0.821 | 0.884 | 0.869 / 1.17 |
| | shuffled | 0.566 | 0.550 | 0.053 ± 0.014 | 0.023 | 0.734 | 0.605 | 0.869 / 2.09 |
| 5 EEG 16 ch, SNR 3 | real | **0.479** | 0.479 | 0.071 ± 0.015 | 0.011 | 0.678 | 0.508 | 0.898 / 2.42 |
| | shuffled | 0.291 | 0.288 | 0.029 ± 0.025 | 0.015 | 0.504 | 0.289 | 0.922 / 3.77 |
| 6 blood flow | real | **0.426** | 0.435 | 0.085 ± 0.038 | 0.022 | 0.654 | 0.473 | 0.889 / 2.93 |
| | shuffled | 0.337 | 0.370 | 0.081 ± 0.036 | 0.036 | 0.583 | 0.397 | 0.923 / 3.49 |

Mean confidence follows accuracy to within 0.01 on every real-wiring rung. On the degraded rungs the conformal sets
grow to 2.4–2.9 of the 4 states. They grow to 3.8 on shuffled EEG, which amounts to "any state". That is the honest
answer when the recording carries almost nothing.

Per-unit ECE has a small-sample floor. Rung 6 has only 192 scored samples per unit (24 episodes × 8 samples), and
EEG has 1,920 bins spread across many confidence bins. Pooled over the 15 units, the same predictions give ECE 0.011
(EEG) and 0.022 (blood flow). The verdicts below use the pre-specified per-unit mean.

![reliability](../../results/figures/w8/calibration/reliability.png)
![risk-coverage](../../results/figures/w8/calibration/risk_coverage.png)
![confidence vs rung](../../results/figures/w8/calibration/confidence_vs_rung.png)

## Per state: who gets the low-confidence bins (control, real)
Share of the least confident 20 % of held-out bins, against the base share. The order is baseline / hunger / thirst /
arousal.
- p(state): low 0.48 / 0.16 / 0.34 / 0.02, base 0.24 / 0.29 / 0.22 / 0.25. Baseline and thirst get the doubt.
  These are the two states T18's confusion mixes up: thirst recall is 0.54. Arousal is near-certain.
- Temporal stability: 0.33 / 0.27 / 0.34 / 0.07. It is the only confidence whose low bins pile up at the segment
  switch: 14.4 % against a 9.6 % base. On the fresh set the figures are 17.1 % against 9.9 %. All other confidences
  sit at the base rate there.

So the brief's expectation holds for baseline, and for edges only with the stability score. The per-state conformal
coverage shows the same pattern. On the control, coverage is 0.85 / 0.90 / 0.72 / 0.99 per state: thirst
under-covers most and arousal over-covers. Set sizes are 1.42 / 1.07 / 1.34 / 1.01.

## Hypotheses (written before any T19 run)

| | statement | verdict | numbers |
|---|---|---|---|
| H1 | p(state) calibrated: ECE ≤ 0.05 on control held-out folds and fresh episodes, real | **partly** | control 0.028 ± 0.012 (holds); fresh 0.055 ± 0.025 (misses by 0.005). Pooled: 0.006 / 0.027. GMM: 0.030 / 0.054 |
| H2 | abstaining on the least confident 20 % raises accuracy by ≥ 0.05 (control, real, best label-free confidence) | **partly** | best = temporal stability. Accuracy 0.794 → 0.853 (**+0.058**, holds). Balanced accuracy 0.784 → 0.830 (+0.046, misses). Other gains: mean rank +0.057, seed +0.045, margin +0.029. p(state) itself +0.060 |
| H3 | best label-free confidence: AUROC ≥ 0.70 for right vs wrong | **holds** | mean rank 0.780 ± 0.042, stability 0.771, seed 0.720, margin 0.660. Fresh: 0.754 / 0.747 / 0.709 / 0.647 |
| H4 | EEG and blood flow: ECE ≤ 0.08, and mean confidence below rung 1 | **partly** | confidence part holds: 0.479 (EEG) and 0.426 (blood flow) vs 0.801. ECE: EEG 0.071 (holds), blood flow 0.085 ± 0.038 (misses). Pooled ECE 0.011 / 0.022 |
| H5 | conformal sets reach 90 % ± 2 % coverage on the fresh episodes | **does not hold** | 0.870 ± 0.024 (set size 1.27); control 0.871. Post hoc, with the threshold from CEBRA-validation episodes: fresh 0.900 ± 0.031 (size 1.36), control 0.903 |

H2 uses "accuracy" as the brief does. I report both plain accuracy and balanced accuracy (the T18 headline metric),
and I mark H2 partly because only one of the two clears 0.05. Under abstention, balanced accuracy is pulled down
because the dropped bins are mostly baseline. At 50 % coverage, p(state) keeps few baseline bins and its balanced
accuracy falls to 0.635.

## Method (as run)
- **Units.** 5 datasets/rungs × 2 wirings × 3 CEBRA seeds × 5 folds = 150. Folds, seeds and the rng convention
  (`bl.SEED + 1000 seed + fold`) are those of T16–T18.
- **Latents.**
  - Control rung 1 reuses T16's cached `cebra_v4_d32_es` units (30). This is the identical spec, seed and fold to
    T18's `cebra_o10`.
  - The T17/T18 fresh and ladder latents had been in a local cache that did not survive the container replacement.
    So 120 were refitted with T17's code and settings (`w7_ladder.fit_rung_latents`, `cebra_d32`).
  - The refits are bit-identical to T17: the stored validation latents differ by max 0.0000 in all 60 real-wiring
    units. The hard K 16 decoder reproduces T18's `kmeans16` balanced accuracy exactly in all 60 rung-1 units
    (control and fresh).
- **Hard decoder.** sklearn `KMeans(16, n_init=10, random_state=rng seed)` on all training bins, with majority
  naming, as in T18.
- **p(state).** Logits are −d² to the 16 centroids (k-means) or the GMM's weighted log-likelihoods (diagonal
  covariance, `reg_covar` 1e-4). p = softmax(logits / T) @ mix, where mix is each cluster's training-fold state
  distribution with a pseudo-count of 1.
  - **Cross-fitting.** The training episodes are split into 4 inner groups (seed 19000 + fold). For each group, the
    clustering is refitted, label-free, on the other three. Its logits on the held group and its own mix give
    calibration bins: all 96 × 80 training bins, each scored by a clustering that never saw it.
  - The temperature is fitted by NLL on those bins (bounded search over log T in [−9, 9]). The split-conformal
    threshold (LAC score 1 − p_true, rank ⌈(n + 1) · 0.9⌉) uses the same bins.
  - The full-training clustering and mix are then applied to the scored fold. Nothing is fitted on the scored fold.
- **Label-free confidences** of the hard decoder:
  - margin: 2nd-nearest minus nearest centroid distance;
  - seed agreement: the share of the 3 seeds of the same fold whose cluster, Hungarian-aligned to this seed's on the
    training bins, equals this seed's;
  - temporal stability: the share of the ±5 neighbouring bins of the episode with the same cluster (±5 samples on
    rung 6);
  - mean rank: the mean of the three normalised ranks.

  Ties are broken at random with a fixed seed for coverage.
- **Metrics.**
  - ECE uses 10 equal-width bins of max p.
  - Brier is the multi-class sum of squares.
  - AUROC is of the confidence for "this bin is right".
  - Risk–coverage keeps the most confident share. AURC is the mean error rate over k = 1..n kept bins.
  - Position classes are fixed by the design: start = first 0.25 s, switch = ±0.25 s around the 2 s segment boundary
    in episodes whose state changes, end = last 0.25 s.
- **Rung 6.** Each 0.5 s sample is scored against the majority 50 ms label of its window, as in T17.

## Acceptance
- **K1.** No simulation was run.
  - `md5sum -c ../CONTROL_dataset_md5.txt`, run from `results/w5/hidden_state/dataset/` after all runs: 602/602 OK.
  - `results/w7/fresh/FRESH_dataset_md5.txt`: 363/363 OK.
  - `git diff origin/main -- sim/` is empty.
  - Nothing was written into `results/w5/` or `results/w7/`; all outputs are under `results/w8/calibration/`.
- **K2.** The scorer is the only reader of `labels/`. The state mix, the temperature and the conformal threshold
  are fitted in `sc.fit_calibration` from training-fold labels only.
  - `test_changing_heldout_labels_leaves_fitted_quantities_unchanged`: T, q and the mix are bit-identical when the
    held-out labels change. A changed training label does move them, so the test has power.
  - `test_calibration_scores_fits_only_on_training_labels`: the same through the full scorer entry point. The
    held-out labels reach only the metrics.
  - The label-free confidences touch no label. `test_label_free_code_has_no_label_access` checks the source and the
    signature of every label-free function. `test_constant_labels_label_free_confidences` makes `bl.labels` raise
    and checks that the decoders, the inner splits and all four confidences run and reproduce.
- **K3.** `tests/test_w8_calibration.py` has 16 tests:
  - ECE on toy cases with known answers (0.1, 0.05, 0);
  - Brier and AUROC on toy cases;
  - risk–coverage on a toy case (accuracy at 50 %, exact AURC) and reproducible tie-breaking;
  - split-conformal coverage on 20,000 synthetic bins, within ±2 % for calibrated and miscalibrated probabilities;
  - the conformal rank rule;
  - recovery of a seed alignment from a cluster permutation;
  - probability rows that sum to 1;
  - recovery of the generating temperature;
  - the label-free confidences and the position classes on toy cases;
  - the hard decoder uses T18's settings.

  The sklearn test skips in CI. Full suite locally: 192 passed, 4 skipped. CI (cpu-tests) is green.
- **K4–K6.** The tables above and `results.csv`, the three figures, `hypotheses.json` and `resources.csv`.

## Resources (4 workers × 1 thread, no GPU)

| part | units | latents fitted | worker-h |
|---|---|---|---|
| control rung 1 (T16 latents reused) | 30 | 0 | 0.03 |
| fresh rung 1 | 30 | 30 | 0.99 |
| rung 4 pooled | 30 | 30 | 0.77 |
| rung 5 EEG 16 ch SNR 3 | 30 | 30 | 0.63 |
| rung 6 blood flow | 30 | 30 | 0.31 |
| **total** | 150 | 120 | **2.7** by units (2.9 allocated: 4 workers × the 43 min fit run, plus the two 40 s control runs) |

That is well under the 15 h aim, so no cut was applied: the blood-flow rung, the GMM variant and the seed agreement
on the ladder rungs all ran. Wall time was 18:48 → 20:27 on 22 Dec. About 50 min of that went to rebuilding the
Python environment in the new container (see deviation 1).

## Deviations and notes
1. **Environment.** The CPU torch index (download.pytorch.org) is blocked from this container. PyPI's torch 2.16 has
   dropped `torch.jit.script`, which cebra 0.7.0 needs. I installed torch 2.11.0 (the CI version, a CUDA build from
   PyPI, run on CPU) with cebra 0.7.0, numpy 2.4.6 and scikit-learn 1.10.0. The refits are bit-identical to T17's
   latents, so the change of environment does not touch the numbers.
2. **Post hoc row `km_val`.** The first control run gave conformal coverage 0.871. The likely cause: training-fold
   bins are in-sample for CEBRA, so their scores look better than held-out bins. I added one variant: the same
   k-means decoder with T and q fitted on CEBRA's 12 early-stopping validation episodes (`df.val_split`), with
   k-means refitted on the other 84. It reaches 0.903 (control) and 0.900 (fresh). It was added after the
   pre-specified result was known and is not used for any verdict. The first run's unit files are kept in
   `units_v1/`; the pre-specified numbers in them are identical to the rerun's.
3. **Seed agreement** is computed on Hungarian-aligned clusters, not on named states, so that it stays label-free.
   Naming would use training labels.
4. **Accuracy under abstention.** I report plain accuracy and balanced accuracy at each coverage (see H2).
5. **Per-unit vs pooled ECE.** The brief does not say which. The per-unit mean is the verdict metric; pooled is
   reported beside it.

## What this means for the dog path
On a far-field recording (EEG, blood flow), this decoder lowers its confidence to match its accuracy. It still guesses
about 45 % right, but it says it is unsure, and the conformal set lists 2–3 candidate states. When the wiring carries
nothing (shuffled EEG), the probabilities go flat. The decoder then prefers "I don't know" to a false guess. Two
things need fixing before real data:
- the coverage gap of the conformal sets: calibrate on episodes the encoder never trained on, as `km_val` does;
- the doubt about baseline versus thirst.
