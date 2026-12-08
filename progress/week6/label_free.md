# W6 T15: label-free decoders on the frozen control

Brief: `progress/week5/team/T15_label_free_decoders_brief.md` (on the project mount).
Code: `scripts/w6_label_free.py` (fitting, clustering, runner, summary, figures),
`scripts/w6_label_free_score.py` (the scorer: the only T15 module that reads `labels/`),
`scripts/w6_label_free_driver.sh` (one process per method, resumable), tests `tests/test_w6_label_free.py`.
Figures and tables (git): `results/figures/w6/label_free/` (`results.csv` full table, `best.csv`, `summary.md`,
`resources.csv`, `hypotheses.json`, `bacc_by_track.png`, `latent_view.png`).
Full outputs (mount): `results/w6/label_free/`. This holds one JSON per unit (method × wiring × track × seed × fold, 270),
`run_log.txt`, `resources.csv`, `results.csv`, and `latents_best/` (held-out latents of the best seed only, 1.4 MB in all).

## Answer
Without labels, a model of the full brain recovers the hidden state only partly. The best label-free decoder is CEBRA-Time
with an HMM, at 0.49 ± 0.06 balanced accuracy on real wiring (chance 0.25; the supervised GRU gets 0.89). That is just
short of the 0.50 target. PCA + clustering mostly finds the stimulus words, not the state (word AMI 0.28 vs state AMI 0.02
with k-means). The two learned models turn this around: CEBRA's clusters follow the state (AMI 0.29–0.31) far more than
the words (0.09–0.10). The VAE's k-means clusters do the same, but less strongly (0.37 vs 0.31).

The real wiring is not what makes the state recoverable. CEBRA scores slightly *higher* on the shuffled wiring
(0.56 ± 0.03 vs 0.49 ± 0.06). Only the VAE separates the two wirings (0.46 ± 0.03 real vs 0.29 ± 0.03 shuffled). Without
hop 1, CEBRA still reaches 0.43 ± 0.08 on real wiring. That is 84 % of the supervised linear ceiling there (0.51) and
above the 0.35 bound H3 expected.

## Design (as in the brief; hyperparameters fixed before any scoring)
- Data: the control dataset only, read-only. Bins are 50 ms (80 per episode); there are 120 episodes and two wirings
  (calib = real, shuffle = fixed-order shuffle). The three T11 tracks come from `w5_three_arm_decode.track_sets` / `inputs`
  (arm A). The folds are the T7/T11 5-fold CV by episode (`bl.folds(arange(120), 5, 7500)`).
- Preprocessing, on the training episodes of each fold only (the T9 `full` front): neurons with ≥ 5 training spikes,
  sqrt counts, z-scored on the training bins.
- **M1**: PCA keeping 90 % of the variance, at most 50 PCs. The cap always binds: 50 PCs hold 41–75 % of the variance of
  the ~4–7 k z-scored neurons. The PCs are then clustered with k-means and with a Gaussian HMM.
- **M2**: CEBRA-Time with the `cebra` 0.7.0 package, which installed, so the fallback was not needed. Settings:
  `conditional='time'`, `time_offsets=10`, output dimension 8, `offset10-model`, cosine distance, temperature 1,
  batch 512, lr 3e-4, 3000 iterations. Input: the 50-PC projection of M1, fitted on the training fold. Transform is per episode.
- **M3**: LFADS-lite. Input dropout 0.2 → linear 64 + ReLU → bidirectional GRU 64 → per-bin Gaussian latent (8) →
  linear Poisson decoder of the raw counts. ELBO with the KL weight warmed up over 50 epochs, 150 epochs, Adam 1e-3,
  batch 8 episodes. The latent is the posterior mean.
- **Clustering**, fitted on the training bins and applied to the held-out bins:
  - k-means: `n_init` 10.
  - Gaussian HMM (hmmlearn): diagonal covariances; transitions initialised at stay = 1 − 1/40, since states last 2 s =
    40 bins; all parameters learned by EM over the training episodes as separate sequences; Viterbi per held-out episode.
- **Scoring** (`w6_label_free_score.py`):
  - K = 4: Hungarian map fitted on the training bins.
  - K = 8: many-to-one map, each cluster → its majority training state.
  - Also balanced accuracy, AMI with the states, and AMI with the words. The word label of a bin is the set of words on
    at the bin centre, or `none`: 92 classes; 62 % of bins are `none` and 6 % have 2+ words.
  - Latent probe: L2 logistic regression with C = 1 on standardised latents. It is not label-free.
- Seeds 0, 1, 2 per method. All numbers are mean ± SD over the 15 seed × fold values.
- On calib, no-hop-1 and no-direct give identical numbers. The 275 extra neurons removed by no-direct are all silent on
  calib, so both tracks have the same 6,280 active neurons (as in T11).

## Results (best K = 4 clustering per method × track × wiring; full table in `results.csv` / `summary.md`)

| track | wiring | M1 PCA | M2 CEBRA | M3 VAE | supervised linear | supervised GRU (bi) |
|---|---|---|---|---|---|---|
| full | real | 0.351 ± 0.029 (hmm) | **0.492 ± 0.057** (hmm) | 0.456 ± 0.027 (k-means) | 0.718 ± 0.015 | 0.887 ± 0.036 |
| full | shuffled | 0.269 ± 0.022 (hmm) | **0.559 ± 0.033** (k-means) | 0.290 ± 0.032 (hmm) | 0.494 ± 0.027 | 0.811 ± 0.041 |
| no-hop-1 | real | 0.349 ± 0.052 (hmm) | **0.431 ± 0.076** (hmm) | 0.327 ± 0.066 (k-means) | 0.515 ± 0.015 | 0.499 ± 0.040 |
| no-hop-1 | shuffled | 0.283 ± 0.020 (hmm) | **0.352 ± 0.042** (k-means) | 0.277 ± 0.028 (hmm) | 0.296 ± 0.013 | 0.495 ± 0.037 |
| no-direct | real | 0.349 ± 0.052 (hmm) | **0.431 ± 0.076** (hmm) | 0.327 ± 0.066 (k-means) | 0.515 ± 0.015 | 0.499 ± 0.040 |
| no-direct | shuffled | 0.283 ± 0.020 (hmm) | **0.328 ± 0.033** (k-means) | 0.272 ± 0.024 (hmm) | 0.296 ± 0.013 | 0.455 ± 0.046 |

Picking the better of k-means and HMM after scoring flatters each row slightly. The two are within one SD in most rows.

Full track, real wiring: every clustering, with AMIs and the probe:

| method | clust | K | bacc | AMI state | AMI word | latent probe |
|---|---|---|---|---|---|---|
| M1 PCA | k-means | 4 | 0.252 ± 0.004 | 0.021 ± 0.012 | 0.279 ± 0.021 | 0.605 ± 0.024 |
| M1 PCA | HMM | 4 | 0.351 ± 0.029 | 0.106 ± 0.043 | 0.374 ± 0.014 | 0.605 ± 0.024 |
| M1 PCA | HMM | 8 | 0.367 ± 0.044 | 0.110 ± 0.041 | 0.455 ± 0.029 | 0.605 ± 0.024 |
| M2 CEBRA | k-means | 4 | 0.484 ± 0.056 | 0.287 ± 0.065 | 0.093 ± 0.017 | 0.554 ± 0.038 |
| M2 CEBRA | HMM | 4 | 0.492 ± 0.057 | 0.310 ± 0.066 | 0.096 ± 0.014 | 0.554 ± 0.038 |
| M2 CEBRA | k-means | 8 | 0.534 ± 0.016 | 0.282 ± 0.048 | 0.123 ± 0.012 | 0.554 ± 0.038 |
| M3 VAE | k-means | 4 | 0.456 ± 0.027 | 0.370 ± 0.061 | 0.308 ± 0.051 | 0.559 ± 0.038 |
| M3 VAE | HMM | 4 | 0.407 ± 0.052 | 0.247 ± 0.109 | 0.350 ± 0.074 | 0.559 ± 0.038 |
| M3 VAE | k-means | 8 | 0.455 ± 0.025 | 0.289 ± 0.033 | 0.526 ± 0.037 | 0.559 ± 0.038 |

K = 8 with the many-to-one map scores about the same as K = 4, or a little higher (best: CEBRA k-means 0.534 ± 0.016 on
real wiring, 0.505 without hop 1). The latent probe is 0.55–0.61 on the full real track for every method. The state is
in all three latent spaces at a similar level. PCA's clusters miss it because the word responses dominate its variance.

Figures:
- `bacc_by_track.png`: balanced accuracy per method on the three tracks, real vs shuffled, with the supervised GRU and
  chance marked.
- `latent_view.png`: first two CEBRA dimensions, seed 2, fold 0 held-out, coloured by state and by word. The embedding
  forms 2 s streaks per segment. Arousal and hunger segments separate, while baseline and thirst overlap. Words do not
  organise it.

## Hypotheses

| | hypothesis | verdict | numbers |
|---|---|---|---|
| H1 | best label-free method ≥ 0.50 on full, real wiring | **does not hold** (narrowly) | CEBRA + HMM 0.492 ± 0.057 at K = 4. The K = 8 sensitivity row reaches 0.534 ± 0.016 (CEBRA k-means). |
| H2 | best method real > shuffled by more than one fold SD on full | **does not hold** | CEBRA + HMM 0.492 ± 0.057 real vs 0.538 ± 0.036 shuffled (−0.046); best shuffled row 0.559. Only the VAE shows the gap: 0.456 ± 0.027 vs 0.290 ± 0.032 (+0.17). M1: 0.351 vs 0.269 (+0.08). |
| H3 | every label-free method < 0.35 on no-hop-1 | **does not hold** | CEBRA 0.431 ± 0.076 (real) and 0.352 ± 0.042 (shuffled k-means); M1 0.349 ± 0.052, M3 0.327 ± 0.066. |
| H4 | M1 k-means clusters align more with words than states; M2 or M3 reverses that | **holds** | M1 k-means real: word AMI 0.279 vs state AMI 0.021 (shuffled 0.197 vs 0.027). M2 reverses: k-means 0.093 vs 0.287, HMM 0.096 vs 0.310. M3 k-means reverses on real wiring only (0.308 vs 0.370); the M3 HMM does not (0.350 vs 0.247). |

## Reading
- Time-contrastive learning pulls out whatever changes slowly. Here that is the 2 s state segments, which is why CEBRA
  ignores the brief words. It works just as well on the shuffled wiring, where the supervised GRU also stays at 0.81: the
  state drive moves enough downstream activity on either wiring for a temporal model to find it. The real-vs-shuffle gap
  in the control comes from the linear readout (0.72 vs 0.49), not from what a temporal model can find.
- The VAE reconstructs every neuron, so the word responses compete with the state for its 8 dims. It still finds the state
  on real wiring but not on shuffled wiring. This matches the linear supervised gap: on real wiring the state signal is
  spread linearly over more neurons.
- For the Week 7 ladder, CEBRA (≈ 70 s per fit) and M1 (≈ 17 s) are cheap enough to rerun many times. The VAE costs
  ≈ 165 s per fit.

## Acceptance
- **L1**: `sim/`, the dataset and the labels are unchanged (`git diff origin/main -- sim/` is empty). `md5sum -c
  CONTROL_dataset_md5.txt`, run from `dataset/`, passes 602/602 after the full run.
- **L2**: `fit_latents` / `cluster` / `fit_unit` take no labels (checked by signature and source). With labels replaced
  by a constant, `process_unit` gives bit-identical latents and clusters for all three methods (tests pass locally;
  they skip in CI without sklearn / hmmlearn / torch / cebra). Only `w6_label_free_score.py` reads `labels/`.
  cebra 0.7 seeds its sampling generators from the OS, so `_cebra` reseeds them from the seeded torch RNG to make a fit
  reproducible. M2 units fitted before that fix were discarded and rerun (`run_log.txt`).
- **L3**: scorer tests (numpy / scipy only, so they run in CI). A known permutation scores 1.0. Random clusters score
  0.25 ± 0.02 (K = 4 and K = 8). A map fitted on training bins applied to permuted held-out clusters scores 0.0, and the
  map ignores held-out labels. The many-to-one map is checked. AMI matches sklearn to 1e-6.
- **L4**: `results/figures/w6/label_free/results.csv` / `summary.md`. **L5**: the two figures above. **L6**: the table above.
- **L7** (`resources.csv`; 4 CPU threads, no GPU):

| method | units | fit s / unit | clustering s / unit | wall s / unit | total h | peak RSS |
|---|---|---|---|---|---|---|
| M1 PCA | 90 | 4.4 | 11.4 | 16.8 | 0.42 | 1.7 GB |
| M2 CEBRA | 90 | 67.4 | 3.5 | 71.0 | 1.78 | 1.9 GB |
| M3 VAE | 90 | 162.6 | 2.6 | 165.3 | 4.13 | 2.1 GB |

Total 6.3 h of compute (plus ≈ 1 h of discarded M2 units), within the 8 h aim. One fold per method was timed first;
the projection was ≈ 6.4 h.

## Deviations and caveats
- sqrt counts before z-scoring (the T7/T9/T11 preprocessing) rather than raw z-scored counts.
- CEBRA takes the 50-PC projection, not the raw ~7 k neurons, to keep it cheap on the CPU. Training episodes are
  concatenated, so a few positive pairs straddle an episode edge.
- calib no-hop-1 and no-direct were both run, and they are identical because the inputs are the same.
- Per-bin latents of every seed are kept in a local cache (`~/w6_label_free_cache`, 22 MB, not on the mount). Only the
  best seed's (CEBRA, calib full, seed 2) are on the mount.
- `pip install cebra hmmlearn` downgraded numpy locally from 2.5.5 to 2.4.6. CI is unaffected: neither package is in
  `requirements-ci.txt`, and the tests that need them skip there.
