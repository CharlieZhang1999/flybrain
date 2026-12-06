# W5 T14: graded (threshold-linear rate) model vs the frozen spiking control

Brief: `progress/week5/team/T14_graded_model_brief.md` (model, knobs, R1–R8 and H1–H4 unchanged).
Control: `progress/week5/CONTROL.md` (spiking LIF, commit 5dbfda9, v1 dataset with checksums).
Code: `sim/graded.py` (the model), `tests/test_graded.py` (R2), `tests/test_w5_graded.py` (pipeline),
`scripts/w5_graded.py` (b pilot, episodes, queue), `scripts/w5_graded_driver.sh` + `scripts/w5_graded_after.sh`
(detached chain), `scripts/w5_graded_decode.py` (T11 decoders on the graded v1 episodes),
`scripts/w5_graded_report.py` (R3–R7).
Figures and tables (git): `results/figures/w5/graded/`. Full outputs (mount): `results/w5/graded/`
(`b_pilot.json`, `timing_check.json`, `reach/<arm>/`, `v1/a0.90/`, `decode/`, `report/`, `run_log.txt`).

## Answer
**The graded model is stable at every α, and on this W it behaves almost exactly like the linear bound (H4: Spearman 0.9996 at hop 2 for hunger). Through the Poisson readout the states reach less far than in the spiking control, and they are barely decodable.**
- b = 1.948 Hz gives the 2 Hz resting rate. No arm comes near runaway: max 0.005 % of brain neurons at r_max, limit 1 %.
- Reach (12 pairs, BH q < 0.05, Poisson counts): hunger and thirst change no neuron at any hop on real wiring at any α. Arousal changes 34/4,660 at hop 1 and 1 at hop 2. The control changed 10/29 (hunger) and 271/331 + 167 at hop 2 (arousal). Almost every brain neuron sits at about 2 Hz (133k active), and the state adds about 0.1–0.2 Hz at hop 1 and at most 0.15 Hz at hop 2. That is real in the rates but invisible in 12 × 2 s of counts.
- Decoders: best 0.288 on the full track (control 0.884) and 0.276 on no-hop-1 (control 0.51). Shuffled wiring is at chance. H1 and H3 do not hold, H2 holds trivially, H4 holds.
- Sensitivity: α = 0.5 and 0.95 give the same picture. Only the shuffle normalised by its own ρ (g 10× larger) gives a detectable state signal (hop 1: 2–9 %, hop 2 ≤ 0.07 %).

## Knobs (fixed by the brief, before any run)
| knob | value | where |
|---|---|---|
| equation | τ dv/dt = −v + b + g·W r + u, r = min(max(v − θ, 0), r_max) | `sim/graded.py` |
| Euler step dt | 1 ms | `graded.DT` |
| τ | 20 ms (the control's membrane τ) | `graded.TAU` |
| θ | 0 Hz | `graded.THETA` |
| r_max | 200 Hz | `graded.R_MAX` |
| W | the control's W, `cns_model('cns', cfg, **W4_CALIB)['W']`, real and fixed-order shuffle (seed 12345) | `scripts/w5_graded.model` |
| g | α / ρ_real, ρ_real = 0.516; main α = 0.9 → g = 1.7442, same g on the shuffle | `graded.gain` |
| sensitivity | α = 0.5 (g 0.969), α = 0.95 (g 1.841), shuffle with its own ρ (0.05339, T12 `rho.json`; g 16.858) | `w5_graded.ARMS` |
| b | **1.948338 Hz** (pilot rule below), the same b in every arm and on both wirings | `b_pilot.json` |
| inputs u | the control's block list (words 30–150 Hz, hunger ISN 20 Hz, thirst BiT 100 Hz, arousal pC1/P1 20 Hz, v1 background), each block's rate (Hz) added to u of its cells | `gs.episode_blocks` |
| readout | mean r per neuron and 50 ms bin → Poisson counts, numpy `default_rng(episode seed)` (same seed on both wirings) → spike arrays (t = bin start in 0.1 ms steps, i); raw rates saved too | `graded.poisson_counts` |

Only W enters the model, as in the brief's equation. The control's rate APL, presynaptic inhibition of sensory
terminals and gap junctions are not part of it.

Implementation choices the brief does not fix (none changes a knob or a criterion):
- **Start state.** Each episode starts at the fixed point of its t = 0 input (damped fixed-point iteration,
  float32, max |Δv| < 1e-4 Hz; about 100 iterations on real wiring), so there is no onset transient in the first
  segment. The episode then runs 4,000 Euler steps.
- **b pilot input.** "No words and no state" was read as the v1 background only: class_v2 at bg_hz = 2 Hz, the
  middle of v1's U(1, 3) Hz. The mean is over the 133,105 brain neurons used everywhere in T11–T13
  (`brain_mask` minus the 153-neuron decoder mask), at the steady state.
- **b in the sensitivity arms.** The α = 0.9 value is reused (the rule is stated for the main model). Their
  resting rates are in the R3 table.
- **Spike times.** All spikes of a 50 ms bin sit at the bin's first step, so the T11 50 ms binning gives back
  exactly the Poisson counts (tested).

## b pilot (R3, committed before any episode: commit 4d3b82d)
Bisection on [0, 10] Hz, real wiring, α = 0.9: **b = 1.948338 Hz** gives a mean steady-state brain rate of
1.99999 Hz. Check with the Euler dynamics (2 s from v = b, last 0.5 s): 1.99999 Hz. At rest 0.02 % of brain
neurons are silent and none is at r_max. Recurrent input adds only about 2.7 % to the resting rate (b + network =
2.0 Hz with b = 1.95 Hz). `results/figures/w5/graded/b_pilot.json`, `b_pilot_log.txt`.

## R1: the control is untouched
- `git diff origin/main -- sim/lif_torch.py sim/lif_torch_fast.py sim/cns.py` is empty. `cns_model` defaults
  are unchanged. The graded model is a new module and does not import `sim/lif_torch*`.
- `md5sum -c CONTROL_dataset_md5.txt` in `results/w5/hidden_state/dataset/`: 602 / 602 OK (6 Dec, after all
  episodes and decoders). The control files were only read.

## R2: unit tests (`tests/test_graded.py`; CI cpu-tests green)
- (a) W = 0, constant u: v(t) equals the Euler solution (b + u)(1 − (1 − dt/τ)^k) to float32 precision, is
  within 3 % of the analytic (b + u)(1 − e^(−t/τ)), is 1 − 1/e of the way at t = τ, ends at b + u; a steady start
  does not move.
- (b) r is clipped to [0, r_max] (numpy and torch), and in a run a 500 Hz-driven neuron sits at r_max (flagged)
  while a strongly inhibited one sits at 0.
- (c) the same seed gives identical rates, counts and spike arrays; another seed gives other counts.
- (d) on random signed W (80 neurons, α = 0.9, three seeds) the simulated steady state (3 s, 150 τ) matches the
  linear solve on the active set to 1e-6 Hz, with active and silent neurons present, and the fixed-point solver
  gives the same state.
- Pipeline tests (`tests/test_w5_graded.py`): arms and gains, reach episodes = T13's, readout round trip, and the
  lean decoder preprocessing is bit-identical to T11's (needs sklearn; skipped in CI, run locally).

## R3: stability (`stability.csv`)
| kind | arm | wiring | g | episodes | max % brain neurons at r_max in a 50 ms bin (all neurons) | brain rest in reach baselines (Hz) |
|---|---|---|---|---|---|---|
| reach | a0.90 | calib | 1.744 | 36/36 | 0.0000 (0.0000) | 2.000 |
| reach | a0.90 | shuffle | 1.744 | 36/36 | 0.0000 (0.0000) | 2.047 |
| reach | a0.50 | calib | 0.969 | 36/36 | 0.0000 (0.0000) | 1.984 |
| reach | a0.50 | shuffle | 0.969 | 36/36 | 0.0000 (0.0000) | 2.005 |
| reach | a0.95 | calib | 1.841 | 36/36 | 0.0000 (0.0000) | 2.020 |
| reach | a0.95 | shuffle | 1.841 | 36/36 | 0.0000 (0.0000) | 2.052 |
| reach | a0.90own | shuffle | 16.86 | 36/36 | 0.0000 (0.0000) | 2.930 |
| v1 | a0.90 | calib | 1.744 | 120/120 | 0.0053 (0.0042) | — |
| v1 | a0.90 | shuffle | 1.744 | 120/120 | 0.0000 (0.0000) | — |

Every arm and wiring is stable: the worst bin anywhere is 0.0053 % of brain neurons at r_max (v1 calib), against the 1 % limit. No arm needed the stop.

Wall time: 139 s for the timing pilot (v1 ep 2), 130–157 s per episode on average (4 CPU threads), far under
the 10 min stop. 456 episodes, about 18 h of simulation, one process at a time
(`run_log.txt`, `timing_check.json`).

## R4: reach (`reach.csv`, `reach.png`)
T13's 36 words-free reach episodes (2 s baseline + 2 s state, 12 per state, T13 seeds), episode-level paired
t-test on the Poisson counts, BH-FDR q < 0.05 over active brain neurons (≥ 5 spikes over the pairs). Cells:
significant / active neurons at hop 1, hop 2, hop ≥ 3 (n pairs = 12 in every row).

| arm | wiring | hunger: hop 1 / 2 / ≥ 3 | thirst: hop 1 / 2 / ≥ 3 | arousal: hop 1 / 2 / ≥ 3 |
|---|---|---|---|---|
| a0.90 | calib | 0/346 · 0/12494 · 0/119817 | 0/353 · 0/10170 · 0/122132 | 34/4660 · 1/63228 · 0/64770 |
| a0.90 | shuffle | 0/779 · 0/89224 · 0/42697 | 0/436 · 0/71273 · 0/60991 | 0/27166 · 0/105424 · 0/109 |
| a0.50 | calib | 0/346 · 0/12509 · 0/119833 | 0/353 · 0/10180 · 0/122155 | 0/4663 · 0/63254 · 0/64771 |
| a0.50 | shuffle | 0/780 · 0/89226 · 0/42698 | 0/436 · 0/71276 · 0/60992 | 0/27168 · 0/105427 · 0/109 |
| a0.95 | calib | 0/346 · 0/12484 · 0/119803 | 0/353 · 0/10170 · 0/122108 | 33/4659 · 0/63205 · 1/64770 |
| a0.95 | shuffle | 0/779 · 0/89224 · 0/42695 | 0/436 · 0/71273 · 0/60989 | 0/27166 · 0/105423 · 0/109 |
| a0.90own | shuffle | 14/690 · 8/77723 · 0/39924 | 35/395 · 1/61428 · 1/56469 | 264/23686 · 68/94568 · 0/108 |

About 133k brain neurons are active in every row (118.7k in a0.90own), against about 0.4k–7k in the control.

Control for comparison (T13, σ = 0, 12 pairs, calib): hunger 10/29 at hop 1, 0/373 at hop 2; thirst 3/7, 0/79;
arousal 271/331, 167/645.

Why so little reaches significance: the graded model keeps almost every brain neuron at about 2 Hz (133k active
neurons against about 1k–7k in the control), and the state signal it adds is small. The noise-free rate change
(supplementary, `reach_noisefree_supp.csv`, not a criterion) shows the reach that the Poisson readout hides:

| arm | wiring | state | hop-1 mean abs Δr (Hz) | % with abs Δr > 1e-3 × hop-1 mean, hop 1 / 2 / 3 / ≥ 4 | % > 0.1 Hz, hop 1 / 2 / 3 | max abs Δr hop 2 / 3 (Hz) |
|---|---|---|---|---|---|---|
| a0.90 | calib | hunger | 0.134 | 100.0 / 69.4 / 3.8 / 0.0 | 27.7 / 0.05 / 0.0 | 0.154 / 0.016 |
| a0.90 | calib | thirst | 0.222 | 100.0 / 40.3 / 0.25 / 0.0 | 49.3 / 0.08 / 0.0 | 0.156 / 0.002 |
| a0.90 | calib | arousal | 0.239 | 99.4 / 44.4 / 2.3 / 0.0 | 33.5 / 0.37 / 0.0 | 0.746 / 0.012 |
| a0.90 | shuffle | hunger | 0.061 | 100.0 / 49.6 / 4.2 / 0.0 | 14.6 / 0.0 / 0.0 | 0.076 / 0.002 |
| a0.90 | shuffle | thirst | 0.157 | 100.0 / 41.7 / 0.65 / 0.0 | 48.4 / 0.0 / 0.0 | 0.039 / 0.003 |
| a0.90 | shuffle | arousal | 0.034 | 99.9 / 93.9 / 3.7 / — | 7.4 / 0.00 / 0.0 | 0.139 / 0.000 |
| a0.50 | calib | hunger | 0.075 | 99.7 / 58.6 / 0.93 / 0.0 | 17.6 / 0.0 / 0.0 | 0.046 / 0.002 |
| a0.50 | calib | thirst | 0.124 | 100.0 / 27.5 / 0.02 / 0.0 | 36.8 / 0.0 / 0.0 | 0.049 / 0.000 |
| a0.50 | calib | arousal | 0.127 | 99.5 / 31.0 / 0.32 / 0.0 | 23.4 / 0.04 / 0.0 | 0.235 / 0.002 |
| a0.50 | shuffle | hunger | 0.034 | 100.0 / 34.4 / 0.54 / 0.0 | 7.8 / 0.0 / 0.0 | 0.023 / 0.000 |
| a0.50 | shuffle | thirst | 0.087 | 100.0 / 26.2 / 0.04 / 0.0 | 28.0 / 0.0 / 0.0 | 0.012 / 0.001 |
| a0.50 | shuffle | arousal | 0.019 | 100.0 / 89.3 / 0.0 / — | 2.7 / 0.0 / 0.0 | 0.045 / 0.000 |
| a0.95 | calib | hunger | 0.141 | 99.4 / 70.4 / 4.3 / 0.0 | 28.9 / 0.06 / 0.0 | 0.172 / 0.019 |
| a0.95 | calib | thirst | 0.234 | 100.0 / 41.7 / 0.32 / 0.0 | 49.6 / 0.11 / 0.0 | 0.174 / 0.002 |
| a0.95 | calib | arousal | 0.254 | 99.3 / 46.2 / 2.9 / 0.0 | 34.6 / 0.43 / 0.0 | 0.831 / 0.014 |
| a0.95 | shuffle | hunger | 0.064 | 100.0 / 51.3 / 4.9 / 0.0 | 15.3 / 0.0 / 0.0 | 0.084 / 0.002 |
| a0.95 | shuffle | thirst | 0.166 | 100.0 / 43.2 / 0.80 / 0.0 | 48.4 / 0.0 / 0.0 | 0.044 / 0.003 |
| a0.95 | shuffle | arousal | 0.036 | 100.0 / 94.2 / 3.7 / — | 8.0 / 0.00 / 0.0 | 0.154 / 0.000 |
| a0.90own | shuffle | hunger | 0.594 | 100.0 / 97.5 / 92.9 / 0.0 | 75.2 / 7.2 / 1.1 | 3.635 / 1.088 |
| a0.90own | shuffle | thirst | 1.561 | 100.0 / 95.5 / 86.4 / 0.0 | 99.2 / 10.6 / 1.5 | 3.507 / 1.602 |
| a0.90own | shuffle | arousal | 0.438 | 99.9 / 99.4 / 62.0 / — | 75.3 / 34.2 / 0.0 | 10.848 / 0.084 |

On rates, hunger moves 69 % of hop-2 and 3.8 % of hop-3 neurons by more than 1e-3 of the hop-1 mean (T12's linear rule; T12 linear α = 0.9 gave 13.7 % at hop ≥ 3 over the LIF-active set). But the changes are tiny: the largest hop-2 change is 0.15 Hz for hunger and 0.16 Hz for thirst, and the hop-1 mean is 0.13–0.24 Hz on a 2 Hz baseline. 12 pairs of 2 s Poisson counts cannot resolve that. Normalising the shuffle by its own ρ (g = 16.9, ten times the real-wiring g) is the only arm where the state signal is large (hop-1 mean 0.4–1.6 Hz) and the Poisson test finds hop-1 and a few hop-2 neurons.

## R6: check against the linear bound (`linear_vs_graded.csv`)
Spearman correlation between the graded rate change (mean over the 12 pairs of state-segment minus
baseline-segment mean r, from the saved rates, no Poisson noise) and T12's linear Δr, active neurons:

| graded arm | wiring | linear Δr (T12) | state | hop 1: ρ_s (n) | hop 2: ρ_s (n) | hop 3: ρ_s (n) |
|---|---|---|---|---|---|---|
| a0.90 | calib | calib alpha 0.9 | hunger | 1.000 (346) | 1.000 (12,494) | 0.962 (97,271) |
| a0.90 | calib | calib alpha 0.9 | thirst | 1.000 (353) | 0.996 (10,170) | 0.745 (57,472) |
| a0.90 | calib | calib alpha 0.9 | arousal | 1.000 (4,660) | 0.997 (63,228) | 0.995 (64,646) |
| a0.50 | calib | calib alpha 0.5 | hunger | 1.000 (346) | 0.999 (12,509) | 0.743 (97,287) |
| a0.50 | calib | calib alpha 0.5 | thirst | 1.000 (353) | 1.000 (10,180) | 0.530 (57,495) |
| a0.50 | calib | calib alpha 0.5 | arousal | 1.000 (4,663) | 1.000 (63,254) | 0.956 (64,647) |
| a0.90 | shuffle | shuffle-rhocalib alpha 0.9 | hunger | 1.000 (779) | 1.000 (89,224) | 0.996 (42,687) |
| a0.90 | shuffle | shuffle-rhocalib alpha 0.9 | thirst | 1.000 (436) | 1.000 (71,273) | 0.997 (60,967) |
| a0.90 | shuffle | shuffle-rhocalib alpha 0.9 | arousal | 1.000 (27,166) | 1.000 (105,424) | 0.920 (109) |
| a0.90own | shuffle | shuffle alpha 0.9 | hunger | 0.940 (690) | 0.625 (77,723) | 0.564 (39,914) |
| a0.90own | shuffle | shuffle alpha 0.9 | thirst | 0.986 (395) | 0.725 (61,428) | 0.620 (56,445) |
| a0.90own | shuffle | shuffle alpha 0.9 | arousal | 0.865 (23,686) | 0.756 (94,568) | 0.707 (108) |

The brief's check (a0.90 calib vs linear α = 0.9): hunger 1.000 at hop 1 and 0.9996 at hop 2, thirst 1.000 and 0.996 (all p ≈ 0). At the same g the graded model is, to three decimals, the linear model on its active set: almost no neuron is rectified (0.02 % silent at rest) and none saturates. The rank match drops only where the absolute change approaches float32 resolution (hop 3, thirst, 0.75) and in the own-ρ shuffle, where g is 10× larger and rectification matters (hop 2: 0.63 / 0.73 / 0.76).

## R5: decoders (`decoders.csv`)
The 120 v1 episodes at α = 0.9, real and shuffled, T11 pipeline (linear on 100 PCs and bidirectional GRU, 5-fold CV by episode, T11 neuron sets). Pooled balanced accuracy ± fold SD (chance 0.25):

| track | model | control real / shuffled | graded real / shuffled | graded permuted labels real / shuffled |
|---|---|---|---|---|
| full | linear | 0.716 ± 0.015 / 0.481 ± 0.027 | 0.288 ± 0.037 / 0.243 ± 0.001 | 0.238 ± 0.006 / 0.242 ± 0.004 |
| full | gru_bi | 0.884 ± 0.036 / 0.808 ± 0.041 | GRU skipped for time (see below) | GRU skipped for time (see below) |
| no_hop1 | linear | 0.508 ± 0.015 / 0.292 ± 0.013 | 0.248 ± 0.011 / 0.242 ± 0.005 | 0.240 ± 0.003 / 0.240 ± 0.002 |
| no_hop1 | gru_bi | 0.492 ± 0.040 / 0.484 ± 0.037 | 0.276 ± 0.042 / 0.239 ± 0.012 | 0.223 ± 0.019 / 0.261 ± 0.028 |
| no_direct | linear | 0.508 ± 0.015 / 0.292 ± 0.013 | 0.248 ± 0.012 / 0.241 ± 0.006 | 0.240 ± 0.002 / 0.240 ± 0.002 |
| no_direct | gru_bi | 0.492 ± 0.040 / 0.451 ± 0.046 | GRU skipped for time (see below) | GRU skipped for time (see below) |

- **Scope (Lead, 6 Dec).** GRU was run on no_hop1 (H3's track) on both wirings. On full and no_direct only the linear decoder and its permuted control were run: GRU skipped for time (about 18 h projected, ~133k active neurons against ~7.5k in the control; a GRU row took 1.1–1.8 h, and the 'full' front-end 15–22 min per grid point).
- **Permuted-label controls** are 0.223–0.261 for every graded row (≤ 0.30).
- **The state is barely decodable from the graded readout.** Best graded accuracy is 0.288 (linear, full, real wiring) against the control's 0.716 (linear) and 0.884 (GRU). On no_hop1 it is 0.276 (GRU) and 0.248 (linear) against 0.51. Shuffled wiring is at chance everywhere (0.239–0.243).
- Why: the state adds 0.1–0.2 Hz to a few hundred hop-1 neurons on a dense 2 Hz Poisson background over 127k–133k inputs, so the per-bin counts carry almost no state signal. In the control most neurons are silent, so the few state-driven ones stand out.
- Memory: a lean, bit-identical version of the T11 preprocessing was needed (uint8 counts, one float32 copy, validation features released before the final fit). The first run was killed by the OOM killer at the first GRU final fit; it was restarted with the fix, and cached folds were reused.

## R7: hypotheses (`hypotheses.json`)
- **H1 does not hold.** Hunger changes 0 of 119,817 active hop ≥ 3 neurons on real wiring (α = 0.9; also 0 at α = 0.5 and 0.95). It changes 0 of 346 at hop 1 and 0 of 12,494 at hop 2. On noise-free rates it moves 3.8 % of hop-3 neurons by more than 1e-3 of the hop-1 mean, but by at most 0.016 Hz (supplementary).
- **H2 holds, trivially.** Thirst changes 0 of 122,132 active hop ≥ 3 neurons, but also 0 at hop 1 (0/353) and hop 2 (0/10,170): nothing reaches significance at any hop. On noise-free rates, thirst at hop 3 is 0.08 % over the relative threshold (max 0.25 Hz) and 0 at hop ≥ 4, which matches the linear bound.
- **H3 does not hold.** Best no-hop-1 balanced accuracy on real wiring is 0.276 (GRU; linear 0.248), below the control's 0.51. Real minus shuffle (GRU 0.239) is 0.036, below one fold SD (0.042).
- **H4 holds.** Hunger hop 2: Spearman 0.9996 between graded rate changes and T12's linear Δr (α = 0.9, 12,494 active neurons, p ≈ 0).

## Limits
- **Untrained.** The graded model uses the control's W with one global gain; nothing is fitted to fly data.
  Lappalainen et al. 2024 trained their graded model's per-type parameters on a task.
- **Shared knobs.** τ, θ, r_max, b and g are the same for every neuron. Real neurons differ in all of them.
- **Most central fly neurons spike.** A rate model is a description of averaged activity. It is closer to the
  graded, non-spiking visual neurons Lappalainen modelled than to most central-brain neurons.
- **Weak recurrence on this W.** With g = 0.9 / ρ the network adds only about 2.7 % to the resting rate. The
  state signal is close to the linear bound (R6), so this model cannot reach further than T12's linear Δr.
- **Readout.** A dense 2 Hz Poisson readout of rates is a noisy channel. Small but real rate changes (≤ 0.1 Hz at
  hop 2) are below what 12 pairs of 2 s can detect; reach measured on rates (supplementary) is much wider.
- **Only W.** APL, presynaptic inhibition and gap junctions of the control are not in the graded model.

## Deviations and notes
1. **Scope of R5 (Lead's decision, 6 Dec).** GRU only on no_hop1 (both wirings). Full and no_direct got linear + permuted-label rows only, GRU skipped for time. The decoder runtime, about 18 h projected, was reported to the Lead before the change.
2. **Lean decoder preprocessing.** `scripts/w5_graded_decode.py` replaces `dec.inputs`, `bl.features`, `cz.prep` and `cz.run_fold` with memory-lean versions. They compute the same numbers: features are bit-identical, tested against the T11 functions. The only change in `run_fold` is releasing the validation features before the final fit. The first decoder run was killed by the OOM killer at the first GRU final fit (logged in `run_log.txt`). The driver logged that run as "exit 0", because its log line echoed `$?` of `date`; this is fixed in `w5_graded_after.sh`.
3. **Start state, b-pilot input and b in the sensitivity arms**: see "Implementation choices" above. None changes a brief knob.
4. **Linear pairings for R6.** The brief names linear α = 0.9 only. Rows for α = 0.5, the shuffle at the same g (T12 `shuffle-rhocalib`) and the shuffle at its own ρ are added. α = 0.95 has no T12 linear solution (T12 solved 0.5 / 0.9 / 0.99) and is not paired.
5. **ρ_shuffle** for the own-ρ arm is T12's 0.053387 (`rho.json`). ρ_real is the brief's rounded 0.516; T12's value is 0.51598.
6. **Supplementary** (not criteria): noise-free reach on rates (`reach_noisefree_supp.csv`) and R6 at hop 3.
7. **Nothing skipped among the brief's runs.** That covers 36 reach episodes × (a0.90, a0.50, a0.95) × 2 wirings, a0.90own shuffle, and 120 v1 × 2 wirings: 456 episodes, plus the one timing-pilot episode, which is v1 ep 2 and counts among the 120.
