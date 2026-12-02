# W5 T12: synaptic-gain sweep and linear upper bound for the hop-1 fade

Brief: `progress/week5/team/T12_gain_sweep_linear_brief.md` (criteria G1–G8, selection rule, H1–H4 unchanged).
Code: `sim/cns.py` (`weight_scale`, `scale_weights`), `scripts/w5_gain_sweep.py` (episodes, reach, g* rule),
`scripts/w5_gain_sweep_driver.sh` (detached chain), `scripts/w5_gain_linear.py` (Part 2),
`scripts/w5_gain_sweep_report.py` (G2, G3, G7), `scripts/w5_gain_sweep_decode.py` (G5 wrapper, not run: no g*),
`tests/test_w5_gain_sweep.py`.
Figures and tables (git): `results/figures/w5/gain_sweep/`. Full outputs (mount): `results/w5/gain_sweep/`
(`pilot/`, `reach/`, `g1/`, `linear/`, `report/`, `gstar.json`, `run_log.txt`).

## Answer
1. **Raising the global gain does not carry hunger or thirst past hop 1.** Every gain up to 2.0 is stable (at most
   0.24 % of brain neurons above 200 Hz in a 50 ms bin, limit 1 %). At no gain do hunger and thirst change ≥ 1 % of
   active hop ≥ 3 neurons on real wiring. The best values are 0.03 % (1 of 3,723 neurons, hunger, g = 2.0) and
   0.03 % (1 of 3,504, thirst, g = 1.5). Hop 2 is 0 % for both states at every gain on both wirings. Raising the
   gain makes the whole network louder: the rest rate goes from 0.0067 Hz to 0.46 Hz (×69) on real wiring. The
   share of hop-1 neurons that the state changes goes down (hunger 32 % → 4 %), so the state signal gets lost in
   the louder background. **No g* exists, so Part 1b (regeneration and decoders) was skipped, as the brief says.**
   Arousal is the only state that reaches hop 3 (7.4 % at g = 1.5, 2.1 % at g = 1.75, 0 % at g = 2.0).
2. **Without a threshold, the wiring can carry a state deep, but real wiring carries it much less far than
   shuffled wiring.** At α = 0.9 the linear model reaches hop ≥ 3 in 13.7 % of active neurons for hunger on real
   wiring, against 94 % on shuffled wiring. For thirst it is 0.0 % against 95 %. One caveat dominates this
   comparison. The brief normalises W by its own spectral radius. On real wiring, ρ (0.516) comes from a local
   antennal-lobe LN loop (participation ratio 36 neurons, lLN1/lLN2T). On shuffled wiring ρ is 10× smaller
   (0.053). So at the same α the shuffled W is scaled up about 10× relative to the real one. With the same
   absolute scale for both (shuffle W / ρ_calib, a supplementary check), shuffle hop ≥ 3 is 2.5 % for hunger and
   1.8 % for thirst, against 13.7 % and 0.0 % on real wiring.

## Part 1: gain sweep
### G1: bit identity
- `scale_weights(W, apl, presyn, 1.0)` returns the same objects, so nothing is recomputed (unit tests
  `test_weight_scale_one_is_identity` and `test_cns_model_weight_scale_one_bit_identical`; the data test is skipped
  in CI). `results/w5/gain_sweep/g1_weights.json`: W, APL w_kc and presyn Wp are identical at `weight_scale=1.0`
  (nnz 24,519,583). `weight_scale=1.5` gives exactly 1.5 × W, and the gap junctions are unchanged.
- Arm A ep000 (calib) regenerated with the new code at weight_scale 1.0 is bit-identical to v1: activity
  146,575 / 146,575 spikes and driven 9,753 / 9,753, with t and i arrays equal
  (`results/w5/gain_sweep/g1_episode.json`).
- What `weight_scale` scales: every chemical synaptic weight, which means the main W, the rate-APL KC weights
  (built from the KC→APL synapses) and the presynaptic-inhibition weights onto sensory terminals. Gap junctions are
  electrical, and the APL and presyn gains k and K are not weights, so these stay unchanged. The scaling is applied
  last, after the shuffle. The shuffle at gain g is therefore g × the gain-1 shuffle.

### Design (fixed before the runs)
- **Pilot**: v1 episodes 2 (hunger + arousal, with looming) and 11 (arousal + thirst at 127 Hz, 3 words), on real
  wiring, at every gain. These are the most heavily driven early v1 episodes.
- **Reach episodes**: 24 words-free episodes, 8 per state (hunger, thirst, arousal). Each has 2 s baseline and
  2 s state, baseline first in even replicates and state first in odd ones. States run at the v1 nominal level
  (20 / 100 / 20 Hz). Background is v1 class_v2, with bg_hz and the Poisson seed taken from
  `sample_episode(74000 + e, T=4)`. The same specs are used at every gain and on both wirings.
- **Reach test**: per neuron, state minus baseline rate in each episode, then a one-sample t-test over the 8 pairs,
  then BH-FDR (q < 0.05) over the active neurons (≥ 5 spikes summed over the pairs, brain mask minus the decoder
  mask). Hops are any-edge hops from the driven set (`hops_<cfg>.npz`). "Hop ≥ 3" means hop 3 plus hop ≥ 4.

### G2: stability (`stability.csv`)
Max % of brain neurons above 200 Hz in any 50 ms bin, over the pilot episodes (2, calib) and the reach episodes
(24 per wiring). The rest rate is the mean rate of brain neurons in the baseline segments of the reach episodes
(24 segments, no words).

| g | pilot max (calib) | reach max calib | reach max shuffle | rest calib (Hz) | rest shuffle (Hz) | status |
|---|---|---|---|---|---|---|
| 1.00 | 0.055 % | 0.000 % | 0.000 % | 0.0067 | 0.0014 | stable |
| 1.25 | 0.095 % | 0.040 % | 0.000 % | 0.0406 | 0.0033 | stable |
| 1.50 | 0.139 % | 0.042 % | 0.000 % | 0.2030 | 0.0061 | stable |
| 1.75 | 0.177 % | 0.041 % | 0.000 % | 0.3093 | 0.0103 | stable |
| 2.00 | 0.238 % | 0.041 % | 0.000 % | 0.4638 | 0.0176 | stable |

**Excluded gains: none.** No episode at any gain reached 1 %.

### G3: reach (`reach_table.csv`, `reach_vs_gain.png`)
% of active neurons changed, by hop: 1 / 2 / 3 / ≥ 4. There are 8 pairs per row. "—" means no active neuron at that
hop. n_active is the number of active brain neurons.

| g | wiring | hunger | thirst | arousal | n_active (h / t / a) |
|---|---|---|---|---|---|
| 1.00 | calib | 32.1 / 0 / 0 / — | 42.9 / 0 / 0 / 0 | 82.2 / 18.3 / 0 / — | 563 / 579 / 869 |
| 1.00 | shuffle | 31.3 / 0 / 0 / — | 0 / 0 / 0 / — | 26.0 / 8.1 / — / — | 200 / 188 / 222 |
| 1.25 | calib | 18.4 / 0 / 0 / — | 29.4 / 0 / 0 / 0 | 65.7 / 22.4 / 0 / — | 2,299 / 2,406 / 2,228 |
| 1.25 | shuffle | 40.7 / 0 / 0 / — | 16.7 / 0 / 0 / — | 29.3 / 8.1 / — / — | 419 / 418 / 484 |
| 1.50 | calib | 10.7 / 0 / 0 / 0 | 23.5 / 0 / 0.03 / 0 | 56.7 / 26.4 / 7.4 / — | 4,413 / 4,480 / 4,802 |
| 1.50 | shuffle | 26.7 / 0 / 0 / — | 16.7 / 0 / 0 / — | 26.7 / 9.9 / — / — | 791 / 842 / 1,012 |
| 1.75 | calib | 6.7 / 0 / 0 / 0 | 17.5 / 0 / 0.02 / 0 | 15.8 / 5.3 / 2.1 / — | 5,673 / 5,686 / 5,990 |
| 1.75 | shuffle | 21.2 / 0 / 0 / — | 25.0 / 0 / 0 / — | 27.6 / 12.1 / — / — | 1,442 / 1,487 / 1,755 |
| 2.00 | calib | 4.1 / 0 / 0.03 / 0 | 21.1 / 0 / 0 / 0 | 10.6 / 1.0 / 0 / — | 6,906 / 6,840 / 7,105 |
| 2.00 | shuffle | 26.1 / 0 / 0 / — | 18.0 / 0 / 0 / — | 29.4 / 18.2 / — / — | 2,384 / 2,487 / 3,052 |

### G4: g* (logged before any Part 1b run; `gstar.json`, `run_log.txt` 2026-12-01 22:20:44)
The rule: g* is the smallest stable gain at which hunger and thirst both reach ≥ 1 % at hop ≥ 3 on real wiring.
Numbers (significant / active hop ≥ 3 neurons):
g = 1.0: hunger 0/208, thirst 0/510. g = 1.25: 0/1,112 and 0/1,956. g = 1.5: 0/2,172 and 1/3,504 (0.03 %).
g = 1.75: 0/2,909 and 1/4,351 (0.02 %). g = 2.0: 1/3,723 (0.03 %) and 0/5,176.
**g* = none, so Part 1b was skipped (brief: "If no gain qualifies, skip Part 1b and report").**

### G5: decoders
Not run, because there is no g*. `scripts/w5_gain_sweep_decode.py` is in place: it reruns the T11 A6 decoders on
`v1/g<g*>` if a g* is ever set. `decoders.csv` holds only the T11 arm A rows (g = 1) for reference. The best
no-hop-1 accuracy there is 0.508 calib (linear), and the largest permuted-label control is 0.275.

## Part 2: linear upper bound (G6)
Δr = (I − αW/ρ)⁻¹u on the simulated W (`cns_model('cns', cfg, **W4_CALIB)`, signs as in W, post × pre). u = 1 on
the driven set. Solved with GMRES: every relative residual is below 1e-11 (`linear/log.txt`, `rho.json`).
ρ = 0.516 for calib and 0.0534 for shuffle (ARPACK). Reach means |Δr| > 10⁻³ × the mean |Δr| of the active hop-1
neurons. "Active" is the T11 A5 set for arm A of that wiring and state (v1 pair episodes, ≥ 5 spikes).

`linear_reach.csv`: % of active neurons reached, by hop 1 / 2 / 3 / ≥ 4.

| α | wiring | hunger | thirst | arousal |
|---|---|---|---|---|
| 0.5 | calib | 100 / 47.2 / 3.3 / 0 | 100 / 5.4 / 0 / 0 | 100 / 52.8 / 1.6 / — |
| 0.5 | shuffle | 100 / 91.7 / 71.0 / — | 100 / 92.6 / 76.8 / — | 99.7 / 99.1 / — / — |
| 0.9 | calib | 100 / 64.4 / 13.8 / 0 | 100 / 12.1 / 0 / 0 | 99.2 / 69.2 / 6.9 / — |
| 0.9 | shuffle | 100 / 98.3 / 94.1 / — | 100 / 98.1 / 95.2 / — | 99.7 / 99.7 / — / — |
| 0.99 | calib | 100 / 67.8 / 17.9 / 0 | 100 / 13.7 / 0.6 / 0 | 99.0 / 74.4 / 18.6 / — |
| 0.99 | shuffle | 98.5 / 98.7 / 95.8 / — | 100 / 98.2 / 96.2 / — | 99.8 / 99.4 / — / — |

Active neurons per hop on calib: hunger 66 / 1,930 / 3,052 / 14, thirst 12 / 445 / 3,508 / 73, arousal
772 / 3,497 / 247 / 0. On real wiring the median |Δr| at hop 3 is about 10⁻⁴ of the hop-1 mean for hunger and
about 3 × 10⁻⁶ for thirst. The signal falls by roughly 100× per hop, so most hop-3 neurons sit below the 10⁻³
threshold.

**Supplementary, not a criterion** (`linear_reach_supp_shuffle_rho_calib.csv`): the shuffled W divided by the calib
ρ, so both wirings have the same absolute scale. At α = 0.9, hop 2 / 3: hunger 41.4 / 2.5, thirst 50.7 / 1.8,
arousal hop 2 94.2. Real wiring then reaches further for hunger at hop 3 (13.8 against 2.5) and less far for
thirst (0 against 1.8). The large real-versus-shuffle gap in the main table comes mostly from the normalisation.
`linear_eig_localization_calib.json`: the calib top eigenvector is concentrated in antennal-lobe local neurons
(lLN1_bc, lLN1_a, lLN2T_a; the top 20 neurons hold 66 % of the weight).

### LIF vs linear (`linear_vs_lif.csv`; Spearman, active neurons, α = 0.9; the other α are within ±0.03)
| wiring | state | hop 1 (n) | hop 2 (n) |
|---|---|---|---|
| calib | hunger | 0.53 (66) | −0.23 (1,930) |
| calib | thirst | 0.94 (12) | −0.16 (445) |
| calib | arousal | 0.57 (772) | 0.07 (3,497) |
| shuffle | hunger | 0.51 (68) | −0.01 (2,592) |
| shuffle | thirst | 0.03 (25) | −0.02 (1,584) |
| shuffle | arousal | 0.15 (1,171) | 0.05 (1,441) |

The LIF data here is arm A, the v1 pair episodes (20 / 13 / 12 pairs). The linear model predicts which hop-1
neurons change, except for shuffled thirst. At hop 2 the LIF changes are not significant (G3), so the correlation
is near zero or negative. The at-g* validation is not applicable because there is no g*. Supplementary
(`linear_vs_lif_supp_g2.csv`, reach episodes at g = 2.0, 8 pairs): hop 1 is 0.35 / 0.75 / 0.68 (calib h / t / a)
and hop 2 is 0.17 / −0.02 / 0.21.

## G7: hypotheses (`hypotheses.json`)
- **H1 does not hold.** No stable g ≤ 2.0 gives ≥ 1 % at hop ≥ 3 for hunger and thirst. The maxima are 0.03 % and
  0.03 %, each one neuron. All five gains are stable. Arousal alone exceeds 1 % at hop 3 (7.4 % at g = 1.5).
- **H2 not tested** (no g*). Descriptively, hop ≥ 2 is 0 % for hunger and thirst on both wirings at every gain.
  For arousal, real wiring is above shuffled at g = 1.0–1.5 (17.9 / 21.4 / 25.2 % against 8.1 / 8.1 / 9.9 %) and
  below it at g = 1.75–2.0 (5.1 / 1.0 % against 12.1 / 18.2 %).
- **H3 partly.** At α = 0.9 hop ≥ 3 is reached on shuffled wiring (hunger 94.1 %, thirst 95.2 %) and on real wiring
  for hunger (13.7 %), but not for thirst (0.0 %). The profiles differ strongly: real minus shuffle is −34 / −80 pp
  at hop 2 / 3 for hunger and −86 / −95 pp for thirst. Most of this difference is the ρ normalisation (see the
  supplementary check).
- **H4 not tested** (no g*, so the Part 1b decoders were not run).

## G8 / budget
Simulation time was 6.51 h in total (10 pilot, 240 reach and 1 G1 episode; about 90 s per episode), under the
16 h stop. One simulation process ran at a time, as a detached resumable chain (`run_log.txt`, `driver.out`).
Part 1b would have added 240 episodes; it was skipped by rule.

## Limits
1. The reach test has 8 pairs per state, so the t-test has df = 7. With BH over 500–7,000 neurons, small effects
   cannot pass. The selection rule fixes this design, and the brief chose it.
2. The active set grows with gain (hunger calib 563 → 6,906), so the denominators change across gains. Hop 1 falls
   with gain because more weakly driven hop-1 neurons count as active and the background noise grows.
3. On shuffled wiring few neurons at hop ≥ 3 are active: 29–314 for hunger and 36–535 for thirst, across gains.
   Arousal has no shuffled hop-3 neurons at all, because every neuron is within 2 hops of its driven set. Shuffled
   networks are quieter: their rest rate is 5–33× below calib.
4. Linear model: normalising each wiring by its own ρ makes α mean different absolute gains on the two wirings.
   The calib ρ comes from a local AL-LN loop. "Active" uses the arm A LIF activity, as in T11.
5. One shuffle seed (12345), as in T11.
