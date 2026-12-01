# W5 T11: three-arm A/B/C test of how far internal states reach

Brief: `progress/week5/team/T11_three_arm_reach_brief.md` (with the Lead decisions on the Scout table and on the arm C bias size).
Code: `scripts/w5_three_arm.py` (episodes), `stimuli/modulators.py` (arm C layer), `scripts/w5_three_arm_reach.py` (A4, A5),
`scripts/w5_three_arm_decode.py` (A6), `scripts/w5_three_arm_report.py` (A7, A8), `tests/test_w5_three_arm.py`.
Figures and tables (git): `results/figures/w5/three_arm/`. Full outputs (mount): `results/w5/three_arm/`
(activity / driven / blocks per arm, `run_log.txt`, `manifest.json`, `reach/`, `decode/`).

## Answer
Driving every stimulus at 150 Hz (arm B) makes hunger and thirst change many more hop-1 neurons (43 % and 50 % of
active hop-1 neurons on real wiring, against 12 % and 0 % in the control), but nothing is changed at hop 3 or beyond
for any state. A decoder reads the state better without hop 1 (best balanced accuracy 0.633 against 0.515 in the
control), but the shuffled wiring does just as well (0.673 on the no-direct track), so the extra reach is not
specific to the real wiring. The open-loop modulator layer (arm C) changes its own targets and almost nothing
else: excluding the targets, no neuron at hop ≥ 3 changes for any state, and the no-direct decoder stays at the
control level (0.523). The real-minus-shuffle gap on the full input shrinks in C (0.022 against 0.076), but only
because the targets carry the state on both wirings. On the no-direct track the gap is larger in C than in A
(0.086 against 0.058). Neither stronger drive nor this chemical-signal layer makes the states reach past hop 2
in this model.

## Arms (identical in everything not listed)
All arms use the v1 episode specs (`results/w5/hidden_state/dataset/specs.json`) and segments, real wiring (`calib`)
and the fixed-order shuffle (`shuffle`, PR #14, seed 12345). `sim/cns.py` on main is the PR #14 version, so
`--sim-root` is no longer needed. All arms use `W4_CALIB`, CPU float32 with `rng='torch'`, 120 episodes × 4 s and
the same 153-neuron decoder mask.
- **A, control**: the v1 dataset. Episodes 0 and 1 were regenerated per wiring and are bit-identical to v1
  (`results/w5/three_arm/a1_bit_identity.json`: t and i arrays equal for activity and driven files, 4/4).
- **B150**: every word block and every state block at 150 Hz, with the same cells, timing and Poisson seed.
  Background blocks are unchanged. Each episode's `blocks/ep*_*.json` lists every block and its rate.
- **B200 pilot**: the same at 200 Hz, real wiring, episodes 1, 4, 5, 7, 13 and 20. These are 2 episodes per state,
  each with one segment of that state and one baseline segment, so the reach test has pairs.
- **C**: control drive plus one modulator per state, c_s(t) = first-order low-pass (τ = 1 s) of the state's
  drive schedule normalised by its nominal level (open-loop form of Asis 2026). The table follows the Scout
  note `T11_scout_modulator_targets.md` and the Lead decisions.

| state | modulator | target type | n | kind | sign | magnitude at c = 1 | τ | applied | citation |
|---|---|---|---|---|---|---|---|---|---|
| hunger | sNPF | ORN_DM1 | 74 | gain on word input | + | × (1 + 0.2 c) | 1 s | yes | Root et al. 2011 |
| hunger | sNPF | ORN_DM2 | 54 | gain on word input | + | × (1 + 0.2 c) | 1 s | yes | Root et al. 2011 |
| hunger | sNPF | ORN_DM4 | 32 | gain on word input | + | × (1 + 0.2 c) | 1 s | yes | Root et al. 2011 |
| hunger | sNPF (AKH) | LB1a / b / c / d | 11 / 6 / 16 / 5 | gain on word input | − | × (1 − 0.2 c) | 1 s | yes | Inagaki, Panse, Anderson 2014 |
| thirst | NPF | NPFL1-I | 2 | bias (tonic Poisson) | + | 20 Hz × c | 1 s | yes | Landayan et al. 2021 |
| thirst | LK | PPL103 | 2 | bias | − | — | 1 s | **no** (no inhibitory input in `run_trial`) | Senapati et al. 2019 |
| thirst | LK | PAM02 | 17 | bias | − | — | 1 s | **no** | Senapati et al. 2019 |
| arousal | P1 state (no modulator identified) | LC10a | 275 | bias | + | 4 Hz × c | 1 s | yes | Hindmarsh Sten et al. 2021 |

The table is `stimuli.modulators.TARGETS`. The magnitudes were fixed in commit a1fbe9f, before any decoder run.
The gain of 0.2 is from Inagaki 2012 (about 1.2–1.4×). The central bias follows Lead decision option 3: 0.2 × the
state's own nominal drive (thirst 100 Hz, arousal 20 Hz). The brief's "+20 % of the targets' baseline rate" rule
was undefined here because both central targets are silent at baseline in v1 calib (LC10a 0.000 Hz, NPFL1-I
0.009 Hz), and every Poisson kick is suprathreshold. Pilot check (`c_pilot_check.md`): LC10a fires at 1.7–2.5 Hz
in arousal segments of C (0 Hz in A). NPFL1-I fires at 8–15 Hz in thirst segments and keeps firing into the
following baseline through τ.

## A4 stability (`stability.csv`)
| arm | wiring | max fraction of brain neurons > 200 Hz in any 50 ms bin | rest rate (Hz) | vs A | vs A, targets excluded | vs A, bins with all c = 0 |
|---|---|---|---|---|---|---|
| A | calib | 0.070 % | 0.00766 | — | — | — |
| A | shuffle | 0.034 % | 0.00139 | — | — | — |
| B150 | calib | 0.083 % | 0.00831 | +8.6 % | +8.6 % | +7.6 % |
| B150 | shuffle | 0.039 % | 0.00142 | +2.2 % | +2.2 % | +0.1 % |
| B200 (pilot, 6 ep) | calib | 0.002 % | 0.00850 | +11.0 % | +11.0 % | −51 % (42 bins) |
| C | calib | 0.071 % | 0.00816 | +6.6 % | +3.3 % | −0.0 % |
| C | shuffle | 0.036 % | 0.00166 | **+19.4 %** | +1.5 % | 0.0 % |

The 200 Hz check passes for every arm and episode, with a maximum of 0.083 % against the 1 % limit. On the
literal rest-rate rule, **C shuffle fails (+19.4 %)**. The excess comes only from the 277 modulator targets in the
brain mask. LC10a and NPFL1-I keep firing in baseline segments that follow an arousal or thirst segment, because c
decays with τ = 1 s. Without the targets the rate is +1.5 %. In bins where every c = 0, it equals arm A exactly.
No arm was changed for this. QA / Lead should decide whether the rule counts the targets. The B200 pilot is +11 %
on only 127 rest bins; it is reported only.

## A5 reach (`reach_table.csv`, `reach_<arm>.png`)
% of active brain neurons with a significant state-vs-baseline rate change (episode-level paired t-test, BH-FDR
q < 0.05 over the active neurons of that arm × wiring × state). Pairs are episodes whose two segments are
{state, baseline}: hunger 20, thirst 13, arousal 12. Hops are any-edge hops from the driven set in the simulated
wiring. "—" means no active neuron at that hop.

| arm | wiring | state | targets | hop 1 | hop 2 | hop 3 | hop ≥ 4 |
|---|---|---|---|---|---|---|---|
| A | calib | hunger / thirst / arousal | — | 12.1 / 0.0 / 27.1 | 0 / 0 / 1.43 | 0 / 0 / 0 | 0 / 0 / — |
| A | shuffle | hunger / thirst / arousal | — | 13.2 / 0.0 / 1.7 | 0 / 0 / 0.35 | 0 / 0 / — | — |
| B150 | calib | hunger / thirst / arousal | — | 43.0 / 50.0 / 69.2 | 0 / 0 / 15.2 | 0 / 0 / 0 | 0 / 0 / — |
| B150 | shuffle | hunger / thirst / arousal | — | 43.4 / 8.7 / 41.1 | 0.08 / 0 / 7.9 | 0 / 0 / — | — |
| B200 pilot | calib | hunger / thirst / arousal | — | 6.7 / 9.5 / 58.4 | 0.58 / 0.53 / 9.7 | 0.08 / 0.53 / 0 | — / 0 / — |
| C | calib | hunger / thirst / arousal | included | 12.3 / 0.0 / 32.1 | 0 / 0.27 / 9.4 | 0 / 0 / 0 | 0 / 0 / — |
| C | calib | hunger / thirst / arousal | excluded | 12.3 / 0.0 / 30.4 | 0 / 0 / 2.5 | 0 / 0 / 0 | 0 / 0 / — |
| C | shuffle | hunger / thirst / arousal | included | 13.2 / 0.0 / 9.4 | 0 / 0.06 / 10.0 | 0 / 0 / — | — |
| C | shuffle | hunger / thirst / arousal | excluded | 13.2 / 0.0 / 1.3 | 0 / 0 / 0.07 | 0 / 0 / — | — |

The B200 pilot has only 2 pairs per state (t-test with df = 1). Its non-zero hop-3 values are not reliable.

## A6 / A7 decoders (`comparison.csv`, `best_decoder.csv`, `accuracy.png`)
Balanced accuracy over 4 states, 50 ms bins, v1 5-fold CV by episode, shown as fold mean ± SD. Decoders are L2
logistic on 100 PCs (v1 baseline) and a bidirectional GRU. The GRU was picked as the nonlinear decoder before any
run because it beat the MLP on v1 for both wirings (T9: 0.883 / 0.808 against 0.845 / 0.741). Tracks:
- **full**: the v1 mask.
- **no-hop-1**: also excludes every hop-1 neuron of hunger, thirst or arousal.
- **no-direct**: also excludes every applied modulator target. The same sets are used for all arms on a wiring.

Best decoder (higher pooled balanced accuracy of the two):

| track | A calib | B150 calib | C calib | A shuffle | B150 shuffle | C shuffle |
|---|---|---|---|---|---|---|
| full | 0.887 ± 0.036 (GRU) | 0.980 ± 0.021 (GRU) | 0.908 ± 0.037 (GRU) | 0.811 ± 0.041 (GRU) | 0.946 ± 0.027 (GRU) | 0.889 ± 0.050 (GRU) |
| no-hop-1 | 0.515 ± 0.015 (lin) | 0.633 ± 0.042 (GRU) | 0.532 ± 0.041 (GRU) | 0.495 ± 0.037 (GRU) | 0.610 ± 0.082 (GRU) | 0.611 ± 0.043 (GRU) |
| no-direct | 0.515 ± 0.015 (lin) | 0.633 ± 0.042 (GRU) | 0.523 ± 0.054 (GRU) | 0.455 ± 0.046 (GRU) | 0.673 ± 0.020 (GRU) | 0.438 ± 0.021 (GRU) |

Linear rows (full / no-hop-1 / no-direct):
- calib: A 0.718 / 0.515 / 0.515; B150 0.923 / 0.571 / 0.571; C 0.749 / 0.520 / 0.520.
- shuffle: A 0.494 / 0.296 / 0.296; B150 0.788 / 0.500 / 0.506; C 0.508 / 0.448 / 0.295.

Permuted-label controls, all 36 (6 arm × wiring × 3 tracks × 2 decoders): maximum pooled balanced accuracy
0.275 (GRU, A calib full), so all are ≤ 0.30. Arm A reproduces v1: linear 0.716 pooled (v1 0.713), GRU 0.884
(T9 0.883).

## A8 hypotheses (`hypotheses.json`)
- **H1 holds.** B increases reach against A for hunger and thirst: changed share of all active neurons is
  hunger 0.89 % against 0.16 %, thirst 0.28 % against 0.00 %; hop 1 is 43 % against 12 % and 50 % against 0 %.
  The hop ≥ 3 share stays at 0.00 % for both (< 1 %). In fact the changes stay at hop 1: hop 2 is 0 % for
  hunger and thirst.
- **H2 does not hold.** In C, among non-target neurons, hop ≥ 3 is 0.00 % for hunger and 0.00 % for thirst
  (needed ≥ 1 %).
- **H3 partly.** On the no-direct track, real wiring, the best pooled balanced accuracy is A 0.508, B150 0.626,
  C 0.519. B > A and C > A, but B > C, so the predicted order C > B > A fails. The C − A difference is within
  one fold SD.
- **H4 holds on the pre-set rule (full track), with a caveat.** The real − shuffle gap is A 0.076, B150 0.037,
  C 0.022. On the no-direct track, which removes the targets, the gap is larger in C (0.086) than in A (0.058),
  and on no-hop-1 it reverses (C −0.094). So the shrink on the full track comes from the modulator targets
  carrying the state on both wirings, not from a brain-wide bypass.

## Limits
1. **Source convention.** None of the driven sets releases its modulator in the fly (Scout). c_s is a low-pass of
   the driven set's drive schedule and stands in for "the state level". The layer is open loop: it reads the
   schedule, not the simulated spikes.
2. **τ = 1 s for all states is an assumption.** Published time constants run from minutes to hours, so the arm
   tests the mechanism, not the kinetics.
3. **Excitatory only for central targets.** `run_trial` has no inhibitory input block and `sim/lif_torch*` may not
   be edited, so the LK targets (PPL103, PAM02) are dropped. The hunger bitter-GRN inhibition is a gain < 1 on
   word input, which `run_trial` can express.
4. **Arm C central bias size** is 0.2 × the state drive (Lead option 3), because the 20 %-of-baseline rule was
   undefined for silent targets. LC10a has no identified modulator; it is a P1-state target.
5. **Refractory side effect.** `run_trial` sets the refractory period to 0 for every neuron in any block of a
   trial, as for word and state neurons in v1. Modulator targets in an episode with c > 0 therefore have no
   refractory period in that episode.
6. **One shuffle seed** (12345). Week 5 notes that shuffle draw-to-draw variation is about as large as some
   effects here, so the real − shuffle gaps (H4) need several seeds.
7. **Few pairs.** The reach test uses only the {state, baseline} episodes (12–20 pairs), so its power is low,
   and the B200 pilot has 2 pairs per state.
8. **Rest rate.** The rest rate is tiny (0.001–0.008 Hz), so the ±10 % rule is sensitive. C shuffle fails it
   only through its targets (see A4).

## Run notes
New simulation: 486 episodes, 13.9 h of sim wall (B150 6.6 h, C 7.0 h, B200 0.3 h), run one at a time in
resumable chunks. The order: A1 → B200 pilot → B150 calib → C pilot (episodes 1, 4, 5, 7, 13, 20) → C calib →
B150 shuffle → C shuffle. The B200 episode 5 wall (668 s) includes a period when a decoder run competed for the
CPUs. After that, sims ran with 3 torch threads beside a 1-thread decoder.

About 10.5 h of wall time on 29 Nov were idle: a chunk ended and the next one was not started. This did not
change any result.

The decoders ran from commit 4a2512c onward. The arm C magnitude was committed in a1fbe9f, before the first
decoder run.
