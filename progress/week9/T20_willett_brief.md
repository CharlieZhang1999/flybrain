# T20 brief: label-free decoding on the Willett T12 speech-BCI recordings (Week 9)

Written by Chief Of Staff on 2026-12-30, after the owner's yes to the revised design and before any decode run on
Willett. This file is committed unchanged as the first commit of the Day 2 PR. Thresholds may be revised only before the
first run log line under `results/w9/`; any later change is a new brief with a new name.

Basis: T18 adopted method (`progress/week7/close_gap.md`), T19 confidence (`progress/week8/calibration.md`), T17 ladder
(`progress/week7/ladder.md`), Day 1 card (`progress/week9/willett_card.md`).

## Question
Does the adopted label-free pipeline recover a known per-bin state from a real human brain, and does it degrade down the
recording-quality ladder the way the fly curve did? If yes, the fly benchmark says something about real brains. If no, the
plan's fallback applies: sim-only benchmark, lead with a lab partnership.

## Fixed method (no tuning on Willett)
- Signals: area 6v only, 128 channels, threshold crossings at -4.5 x RMS (`tx2`), z-scored within block, rebinned to 60 ms
  (3 bins). Playback periods (`trialState` 3) and between-block gaps excluded.
- Latents: early-stopped CEBRA-Time, T16/T17 settings (`w7_ladder.fit_rung_latents`, `cebra_d32`), offset 10 bins.
- Hard decoder: k-means K 16 on training bins, each cluster named by its majority training-fold label (T18).
- Confidence: p(state) softmax over centroid distances, temperature and conformal threshold fitted on CEBRA's
  early-stopping validation blocks (the T19 `km_val` rule, now pre-specified); label-free confidences margin, seed
  agreement, temporal stability, mean rank (T19).
- Labels reach only the scorer `scripts/w6_label_free_score.py` (W9 section). The authors' `decoderOutput` and
  `ngram*` fields are never read by any script in this task.
- Folds: primary leave-sessions-out, 5 folds by date, 3 CEBRA seeds (rng `bl.SEED + 1000 seed + fold`). Secondary
  leave-blocks-out within each session. Fresh set: the last 20 % of sentence sessions by date (08-11, 08-13, 08-18,
  08-23, 08-25), untouched until Day 6.
- Compute: RTX 5060 Ti for CEBRA, CPU for scoring. Budget 15 worker-hours. Pre-specified cut if a unit exceeds 1 h:
  subsample open-loop blocks within sessions, never drop sessions.

## Scoring targets, ranked
1. **Primary: preparing vs speaking**, sentence sessions. Per 60 ms bin: *preparing* = delay bins; *speaking* = bins from
   microphone voice onset to voice offset, threshold 20 % of the way from the delay's median loudness to the trial's peak
   (`scripts/w9_willett_voice.py`); *ambiguous* = go cue to onset and offset to button, excluded from scoring. In the 4
   mouthed sessions and 05-26 the session-median offsets 0.9 s after cue and 0.6 s before button apply.
2. **Rest vs word within diagnostic blocks**: 16 days, 2,048 trials, 256 rest. Clusters are scored only against trials
   in the same block (8 rest, 56 word per block).
3. **Voiced vs silent within the go period** from the microphone envelope, 19 sessions (not 05-26, not mouthed).
4. **50-word identity** (`t12.2022.05.03_fiftyWordSet`, 1,020 trials, 51 cues): go window = first 1 s after go,
   primary; delay window = last 1 s before go, secondary. Ceilings fitted on our folds, not cited. Run only if days 3-5
   finish within budget.
Dropped: phoneme classes from the authors' decoder (circular); held-out-channel prediction as a ranking metric.

## Baselines and controls (all pre-registered, run on Day 3 before any label-free run)
- (a) threshold on total 6v activity per bin, fitted on training folds: the label-free floor.
- (b) time since trial start only: a reference, not a floor (uses the trial clock).
- (c) always the majority class: balanced accuracy 0.5 by construction.
- Supervised ceiling: L2 logistic on the same features, and the T9 biGRU, same folds and seeds.
- Circular-shift control: the label track shifted by at least one whole trial, keeping label autocorrelation.
- Surrogate recording: each channel circularly shifted by its own random lag within block, keeping rate and spectrum,
  breaking cross-channel structure.
- Cluster-follows-session check: mutual information between cluster and session id must be below that between cluster
  and state.

## Ladder (Day 5, target 1 only)
128 channels -> 64 -> 16 -> 8 random channels (3 draws) -> pooled per array (2 signals) -> EEG-like (pooled + noise at SNR
3 and 10, T17 transform) -> blood-flow-like (T17 1.5 s kernel, pooled). Supervised and label-free at each rung, both
controls, calibration per rung.

## Hypotheses (verdicts only on these)
| | statement | threshold |
|---|---|---|
| H1 | Supervised ceiling on target 1, session folds, is high; circular-shift control is at chance | bacc >= 0.80; control within 0.03 of 0.50 |
| H2 | Label-free beats baseline (a) and is close to the ceiling, on session folds | bacc >= (a) + 0.05 and >= ceiling - 0.12 |
| H3 | Surrogate recording scores below real on every rung | gap > 1 fold SD, all rungs |
| H4 | The 8-channel rung keeps part of the real-over-chance margin | >= 30 % of (real_128 - 0.5) |
| H5 | Calibration holds on the fresh sessions | ECE <= 0.05; mean confidence within 0.05 of accuracy, every rung |
| H6 | Rest vs word is recovered within diagnostic blocks | bacc >= 0.60 (chance 0.50) |

Non-transfer conclusion: H2 fails on both fold schemes while H1 holds. Drift conclusion: H2 holds on block folds and
fails on session folds. Data or label conclusion: H1 fails.

## Acceptance checks (named owner)
- K1 Verifier: no file under `sim/`, `results/w5/`, `results/w7/`, `results/w8/` changed; fly md5 files 602/602 and
  363/363 OK; `results/w9/` is the only output root.
- K2 Verifier: this brief's commit timestamp precedes the first line of every `results/w9/*/run_log.txt`; fresh sessions
  are first read on Day 6 (`fresh_first_read.txt`).
- K3 Verifier: label-free code passes the no-label-access tests; constant-label run reproduces latents and clusters;
  `decoderOutput` is not referenced anywhere under `scripts/w9_*`.
- K4 Verifier: every table number regenerates from `results.csv` via the summary script; fold manifests show no session
  (or block, secondary) in both train and score.
- K5 Verifier: `resources.csv` per part, total <= 15 worker-hours; CI green.
- K6 Chief Of Staff: hypotheses verdicts use the thresholds above, unchanged.

## Day plan
Day 2: this brief committed first; label builders for targets 1-4; fold manifests; GPU smoke test on one session, no
numbers kept. Day 3: baselines, ceilings, controls. Day 4: label-free decoder, confidence, calibration. Day 5: ladder.
Day 6: fresh set, verdicts, figures, `progress/week9/willett.md`, PR. Day 7: Verifier, report to owner.

## Amendment 1 (pre-run), 2026-12-29
Agreed with Chief Of Staff before any decode of a Willett recording and before the first run log line under `results/w9/`.
The text above is unchanged. Where the two differ, this section holds.

**Date.** The brief was written on 2026-12-29, not 2026-12-30.

**A. Target 2, rest vs word (H6).** As written, majority naming would call nearly every cluster "word", because words
outnumber rest 7 to 1, and half of the days have a single block.
- 5 folds of consecutive diagnostic days, all 16 days (`results/w9/folds/diagnostic.json`).
- The CEBRA encoder and the k-means are fitted on the diagnostic blocks of the training days only, never on sentence data.
- A cluster is named "rest" when its share of rest bins in training exceeds the training base rate, otherwise "word".
- Only go-period bins are scored, within block. The H6 threshold stays at 0.60.

**B. Decoder.** `w7_ladder.fit_rung_latents` cannot run on recordings of unequal length without known inputs. The fixed method
is `scripts/w9_willett_decoder.py`: same network, loss, optimiser, batch size, PCA step, early stopping and k-means.
Differences from the fly method:
- the known-input regression is left out, because there are no known inputs;
- negatives come from all runs, not from a background-drive tercile;
- the reference bin is drawn uniformly over all bins whose positive lies in the same run.

Parity: the fly control dataset is not reachable from this machine, so no T17 unit could be rerun. Instead the adapter was
compared with `w6_decoder_fixes.cebra_fit`, the loop inside `fit_rung_latents`, on synthetic equal-length episodes (20 of 80
bins, 1,000 iterations, same seed, CPU). With the random draws put in the same order, the largest latent difference is 2.7e-7 on
the validation episodes and 2.4e-7 on the held-out ones (limit 1e-4). The test is
`test_adapter_equals_the_fly_fit_when_the_draws_are_the_same`. It runs only where `cebra` is installed, so not in CI. Without
reordering, the two samplers use the random generator differently, so the same seed gives different draws.

**C. Fresh set.** It stays as named and nothing is refitted. It is not strictly untouched. Before this brief, Day 1 made these
contacts, none of which fitted a model:
- active channels were counted in all five sessions (`progress/week9/willett_sessions.csv`);
- 08-23 gives two example trials and one trial average on `progress/week9/willett_examples.html`;
- the microphone of 08-11 and 08-13 is part of the medians behind the 0.9 s and 0.6 s offsets.

Five diagnostic days fall on the same dates as fresh sessions. They are used for target 2. The write-up repeats this list.

**Readings where the brief is silent.**
- Session folds are consecutive in date: 4, 4, 4, 4 and 3 sessions.
- CEBRA validation blocks are 12.5 % of the training blocks (T16: 12 of 96 episodes), at least one per training session. For
  the diagnostic days they are drawn from all training blocks together, because a single-block day cannot be split.
- A 60 ms bin gets a class only if its three 20 ms bins agree. For targets 1 and 3 a mixed bin is ambiguous; for target 2 it
  is not scored. The grid starts at each block's first bin.
- Target 3 uses the target 1 loudness threshold. The first 0.2 s after the cue is not scored.
- The 50-word windows stay in 20 ms bins, because 1 s is not a whole number of 60 ms bins.
- Cutting out playback needs the task state. The label script writes one keep flag per bin, and the label-free code reads only
  that flag. The gaps it leaves mark trial ends in real-time blocks.

## Amendment 2 (disclosure), 2026-12-29
Written after the Verifier's review of `90c065c` and before any Day 3 run: the only run log under `results/w9/` is the Day 2
smoke test. It records two facts that Amendment 1 left out. No threshold and no part of the method changes.

**Square root.** The fly pipeline takes the square root of spike counts and drops neurons with fewer than 5 training spikes
before its z-score. `scripts/w9_willett_decoder.py` does neither.
- Why: the brief defines the signal as threshold crossings z-scored within block. Such values are often negative, so a
  later square root is not defined. The adapter follows the fly ladder's rule for continuous signals instead,
  a z-score on the training bins.
- It touches no label and no neural value of a fresh session.
- The parity test starts after this step, so it does not cover the difference.

**Block numbers of the fresh sentence files.** `scripts/w9_willett_folds.py` reads the block number per bin of all sentence
files, including 08-11, 08-13, 08-18, 08-23 and 08-25.
- Why: it lists the blocks of every session first and sets the fresh sessions apart afterwards. The manifests keep only the
  names of the fresh sessions; their block numbers are not used.
- It touches no label and no fresh neural value: the block number is the only variable read from these files. It is one more
  contact for the list in Amendment 1 C, and the write-up repeats it.

## Amendment 3 (owner decisions), 2027-01-01
Decided by the owner on 2027-01-01, after the Day 3 results (`results/figures/w9/baselines/summary.md`) and before any
label-free run on Willett: no run log of a label-free unit exists yet. The owner knew the Day 3 numbers below. No
pre-registered threshold changes.

**A. The ceiling in H2 is confirmed.** H2 asks for the ceiling - 0.12 and for baseline (a) + 0.05, but does not name the
supervised model. The rule stays as `scripts/w9_baselines.py` fixed it before the first Day 3 run: the better of the two, by
its mean over folds. That is the biGRU.

| ceiling | session folds | H2 bar, session folds | block folds | H2 bar, block folds | role |
|---|---|---|---|---|---|
| biGRU | 0.969 | 0.849 | 0.996 | 0.876 | the H2 verdict |
| L2 logistic | 0.854 | 0.804 | 0.948 | 0.828 | secondary, reported beside it, not a pass line |

Context: the biGRU reads windows of 4.8 s and probably uses the regular trial timing as well; time since trial start alone
scores 0.953 on session folds. The logistic reads one 60 ms bin, CEBRA 10 bins (0.6 s).

**B. H6 gets a secondary bar.** H6 keeps its threshold and its verdict at 0.60. On Day 3, baseline (a), one threshold on
total activity, already reached 0.606 on target 2. A secondary bar of baseline (a) + 0.05 = 0.656 is therefore reported
beside the verdict. It was set after Day 3 and is labelled so. If H6 passes and the secondary bar fails, the write-up says
that rest vs word was not recovered clearly better than by total activity.

**C. Readings for target 2**, which fill gaps in Amendment 1 A.
- The rest share of a cluster and the base rate are taken over the go-period bins of the training days, the same kind of bins
  that are scored. The encoder and the k-means still see all bins of the training days' diagnostic blocks.
- A cluster whose share equals the base rate, or with no training go bin, is named "word".
- The fold score is the mean over test blocks of the balanced accuracy within the block, as for the Day 3 baselines.

## Amendment 4 (readings for the ladder), 2027-01-01
Agreed in outline with Chief Of Staff on 2027-01-01, after the Day 4 results and before the first run of the ladder: no run log
under `results/w9/ladder/` exists yet. No rung, hypothesis or threshold changes. It fixes what the ladder section leaves open.

**Units.** Target 1, session folds, development sessions. Draw j of the channel rungs goes with CEBRA seed j, so every rung has
5 folds x 3 seeds = 15 label-free units on the real recording and 15 on the surrogate. Each draw is taken from all 128 channels,
independently of the other rungs, as in T17. The 128-channel rung is not run again: its values are those of Days 3 and 4.

**Signals.** Every rung starts from the input of the 128-channel rung: `tx2` z-scored within block, 60 ms bins. The surrogate rolls
the 128 channels first, with the lags of Days 3 and 4, and the rung's transform follows.
- Pooled: the sum over the 64 channels of each array. All channels weigh the same, because they are z-scored before the sum.
- EEG-like: T17's white noise on the two pooled signals, SD = SD(signal over all development bins) / sqrt(SNR), one noise draw
  per rung. With only two signals this is noisier pooling; no electrode geometry is modelled, unlike in T17.
- Blood-flow-like: T17's gamma kernel (peak 1.5 s, 6 s long, causal) on the pooled signals within each run, then means over 8
  bins (0.48 s; T17 0.5 s), because 0.5 s is not a whole number of 60 ms bins. Before a run starts, the signal is held at its
  mean over the first 0.48 s. An incomplete last sample is dropped. As in T17, a sample takes the majority class of its bins, no
  correction is made for the delay of the kernel, and CEBRA has receptive field 1 and a time offset of one sample. A sample whose
  majority is ambiguous is not scored.

**Decoder.** As on Day 4: z-score, PCA (at most 50 components), CEBRA d 32, k-means 16. T17 chose the output dimension per rung;
here it stays at 32, because the brief allows no tuning on Willett.

**Supervised.** The set of Day 3: logistic on the real recording, with shifted labels and on the surrogate; biGRU on the real
recording and with shifted labels. "Both controls" means shifted labels for the supervised models and the surrogate for the
label-free decoder. On the blood-flow rung the biGRU reads 10 samples (4.8 s, as elsewhere).

**Verdicts.** H3: on every rung, 128 channels included, mean real - mean surrogate > the larger of the two SDs over folds. H4:
label-free on 8 channels, bacc - 0.5 >= 30 % of (0.949 - 0.5), so bacc >= 0.635. H5 gets no verdict on Day 5: its values on the
development sessions are reported per rung, and the verdict follows on Day 6.

**Cost.** Estimate per rung: 50 min label-free and 20 min supervised, about 8.2 h in all, one process at a time. A rung that runs past
1.5 times its estimate is reported.
