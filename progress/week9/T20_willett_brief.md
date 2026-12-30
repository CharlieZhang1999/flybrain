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
