# W5 T13: background membrane noise vs the frozen control

Brief: `progress/week5/team/T13_background_noise_brief.md` (criteria N1–N8, selection rule and H1–H4 unchanged).
Control: `progress/week5/CONTROL.md` (commit 5dbfda9, v1 dataset with checksums).
Code: `sim/lif_torch.py` and `sim/lif_torch_fast.py` (the opt-in `noise_sigma` and nothing else),
`tests/test_lif_noise.py` (N1, N2), `tests/test_w5_noise.py`, `scripts/w5_noise.py` (episodes, pilot, reach,
σ* rule), `scripts/w5_noise_driver.sh` + `scripts/w5_noise_after.sh` (detached chain),
`scripts/w5_noise_report.py` (N3, N4, N6, N7), `scripts/w5_noise_decode.py` (Part B decoders; not run, because
there is no σ*).
Figures and tables (git): `results/figures/w5/noise/`. Full outputs (mount): `results/w5/noise/`
(`n1/`, `pilot/`, `reach/`, `report/`, `sigma_star.json`, `pilot_checks.json`, `run_log.txt`).

## Answer
**Membrane noise does not carry hunger past hop 1. No σ qualifies, so Part B was skipped, as the brief says.**
σ = 2.0, 3.0 and 3.5 mV are stable. σ = 4.0 mV is excluded because its rest rate is 5.2 Hz, above the 5 Hz limit.
At every stable σ, hunger changes 0 of 72,008–116,671 active hop ≥ 3 neurons on real wiring. The rule needs ≥ 1 %.
Noise does not create new reach. It makes almost every brain neuron active, which grows the denominators. The
count of significant hunger neurons stays at hop 1 (10 at σ = 0, then 8, 9, 9) and stays at 0 at hop 2 (2 at
σ = 3). So the share at hop 1 falls from 34 % to 3 %. Arousal, the only state that reached hop 2 in the control,
loses most of it: 167 → 73 → 64 → 44 significant hop-2 neurons. The noise level that An 2026 used (3.5 mV) puts
this model far above their activity regime: 89 % of brain neurons fire ≥ 1 Hz at rest, against their 25.5 %
at 4.3 Hz.

## Noise model
`run_trial(..., noise_sigma=σ)` (volts). After the exact (v, g) decay of each step, v += σ·sqrt(2·dt/τ_m)·ξ with
ξ ~ N(0, 1). It is applied to every neuron outside refractory. That includes the Poisson-driven neurons, which
have no refractory period in this model. ξ is drawn for all n neurons at every step from a separate torch
generator seeded with `noise_seed(seed)`, a SeedSequence of the episode seed. So the noise is identical on real
and shuffled wiring, across reruns, and is independent of the Poisson draws. The step form is exactly the one in
the brief. With the exact exponential decay, the stationary SD is σ·sqrt(2dt/τ)/sqrt(1 − e^(−2dt/τ)) = 1.0025 σ
(dt = 0.1 ms, τ_m = 20 ms). `noise_sigma=0` (the default) makes no draw and adds no state key. With
`return_state` the noise generator state is saved as `n_gen`, so resumed runs are identical. `lif_torch_fast`
gets the same parameter (same draws), because it falls back to `lif_torch.run_trial` on overflow. The pipeline
itself uses `lif_torch.run_trial`.

## N1: noise off = control
- Unit tests (`tests/test_lif_noise.py`). `noise_sigma=0.0` gives the same counts and t/i as the default call,
  for both simulators, with rng numpy and torch, and with every option on. With noise off, `lif_torch` (float64,
  rng numpy) still matches the untouched NumPy simulator `sim/lif_numpy` spike for spike. Noise off adds no
  state key.
- ep000 calib was regenerated at σ = 0 (`results/w5/noise/n1_episode.json`, git a6df6c7). Activity is
  146,575 / 146,575 spikes and driven is 9,753 / 9,753, with t and i equal to the v1 file. The md5 of the t/i
  bytes is the same for both (a10a0d81…). The v1 file's md5 equals the control checksum (a7091ab6…, driven
  ad8ebf2a…). The regenerated `.npz` cannot have the same file md5: zip entries carry the write time, and the file
  has extra metadata keys. The spike arrays are what was compared.
- T12's reach episode 0 was regenerated at σ = 0 on both wirings and is bit-identical (calib 78,302 / 78,302,
  shuffle 74,910 / 74,910; `n1_reach_check.json`). So the σ = 0 reach replicates 0–7 are T12's g = 1.0 files, read
  in place. Replicates 8–11 are new.
- The diff in `sim/lif_torch*` adds only the noise option: the docstring, `noise_seed()`, the parameter, the
  generator, the draw, the state key, and passing the parameter through in `lif_torch_fast`.
- The whole control dataset still matches `CONTROL_dataset_md5.txt` (`md5sum -c`: all 602 files OK, 4 Dec).

## N2: seeded and reproducible
Tests in `tests/test_lif_noise.py`:
- Two runs of the same trial give identical spikes. A different seed gives different spikes, and noise changes
  the spikes.
- fast = reference with noise on.
- A split, resumed run equals one run.
- With the threshold disabled and no input, v is the same for an empty W and a dense W.
- The stationary SD of v (threshold off, no input, 20,000 neurons, after 10 τ) is within 10 % of σ at 2 and 4 mV,
  for both simulators.

CI (cpu-tests) is green on the PR head.

## N3: stability (`stability.csv`)
Design:
- Pilot: v1 episode 2 (the most driven, T12's pilot) and v1 episode 92, real wiring, every σ. Episode 92 is
  baseline / baseline. Its window 1.04–3.31 s is the longest word- and state-free stretch in v1, and the pilot
  rest rate is measured there.
- Exclusion: ≥ 1 % of brain neurons above 200 Hz in any 50 ms bin, or a rest rate above 5 Hz.
- The reach rest is the brain neurons in the 36 baseline segments of the reach episodes (72 s, words-free).

| σ (mV) | pilot max >200 Hz | reach max calib / shuffle | pilot rest (Hz), % active, their rate | reach rest calib / shuffle (Hz) | % ≥ 1 Hz at rest calib / shuffle | status |
|---|---|---|---|---|---|---|
| 0 | 0.055 % | 0 / 0 % | 0.011, 0.2 %, 5.3 Hz | 0.0074 / 0.0015 | 0.10 / 0.05 % | control |
| 2.0 | 0.059 % | 0.040 / 0 % | 0.22, 22.5 %, 0.97 Hz | 0.16 / 0.15 | 1.1 / 0.3 % | stable |
| 3.0 | 0.071 % | 0.048 / 0 % | 2.01, 90.5 %, 2.2 Hz | 2.01 / 3.09 | 81.5 / 95.8 % | stable |
| 3.5 | 0.070 % | 0.055 / 0 % | 3.53, 93.7 %, 3.8 Hz | 3.54 / 5.86 | 89.2 / 96.5 % | stable |
| 4.0 | 0.076 % | — | 5.22, 94.9 %, 5.5 Hz | — | — | **excluded (rest > 5 Hz)** |

"% active" in the pilot means ≥ 1 spike in the 2.27 s window. Over the 72 s of reach baseline, ≥ 1 spike holds
for > 99 % of brain neurons at every σ > 0 (0.8 % at σ = 0). Compared with An 2026 (25.5 % at 4.3 Hz):
- σ = 2 mV comes closest in fraction (22.5 % with a spike in 2.27 s) but at a lower rate (1 Hz).
- σ = 3.5 mV gives 94 % at 3.8 Hz.

The gap to An 2026 is not resolved here. Possible causes are their noise form or threshold, and the larger
maleCNS network.

Shuffled wiring at σ = 3.5 rests at 5.86 Hz, above 5 Hz. The pilot rule is calib-only (brief), so σ = 3.5 stays
stable. This is noted but changes nothing, because no σ qualifies.

No episode at any σ came near the 1 % runaway limit (overall max 0.076 %).

## N4: reach (`reach_table.csv`, `reach_vs_sigma.png`)
% of active neurons changed, by hop 1 / 2 / 3 / ≥ 4. There are 12 pairs per row. "—" means no active neuron at
that hop. The numbers in brackets are significant / active neurons at hop 1 and hop 2.

| σ | wiring | hunger | thirst | arousal |
|---|---|---|---|---|
| 0 | calib | 34.5 / 0 / 0 / — (10/29, 0/373) | 42.9 / 0 / 0 / 0 (3/7, 0/79) | 81.9 / 25.9 / 0 / — (271/331, 167/645) |
| 0 | shuffle | 42.9 / 0 / 0 / — (9/21, 0/226) | 0 / 0 / 0 / — (0/4, 0/203) | 26.5 / 8.0 / — / — (45/170, 13/163) |
| 2.0 | calib | 3.0 / 0 / 0 / 0 (8/264, 0/7,994) | 8.2 / 0 / 0.003 / 0 (24/294, 0/6,512) | 11.3 / 0.19 / 0.003 / 0 (334/2,954, 73/39,200) |
| 2.0 | shuffle | 1.5 / 0 / 0 / 0 (10/672, 0/66,256) | 0.8 / 0 / 0.002 / 0 | 0.4 / 0.02 / 0 / — |
| 3.0 | calib | 2.7 / 0.017 / 0 / 0 (9/337, 2/11,824) | 8.1 / 0 / 0.002 / 0 (28/346, 0/9,855) | 8.7 / 0.10 / 0.022 / 0 (363/4,179, 64/61,057) |
| 3.0 | shuffle | 0.7 / 0 / 0 / 0 | 1.9 / 0 / 0 / 0 | 0.2 / 0.003 / 0 / — |
| 3.5 | calib | 2.7 / 0 / 0 / 0 (9/336, 0/11,754) | 6.6 / 0 / 0 / 0.002 (23/347, 0/9,914) | 7.7 / 0.07 / 0.009 / 0 (328/4,238, 44/61,154) |
| 3.5 | shuffle | 0.3 / 0 / 0 / 0 | 1.9 / 0 / 0 / 0 | 0.1 / 0 / 0 / — |

The σ = 0 rows are the control (T12's 8 g = 1.0 episodes plus 4 new replicates per state and wiring). With 8
pairs, T12 had hunger at 32.1 / 0 / 0 and arousal hop 2 at 18.3 %.

## N5: σ* (logged before any Part B run; `sigma_star.json`, `run_log.txt` 2026-12-03 22:45:30)
The rule: σ* is the smallest stable σ at which hunger changes ≥ 1 % of active hop ≥ 3 neurons on real wiring.
- σ = 2: 0 / 72,008.
- σ = 3: 0 / 116,548.
- σ = 3.5: 0 / 116,671.

**σ* = none, so Part B was skipped** (brief: "If no σ qualifies, skip Part B and report").

## N6: decoders
Not run, because there is no σ*. `scripts/w5_noise_decode.py` is in place: it reruns the T11 A6 decoders on
`v1/s<σ*>` if a σ* is ever set. `decoders.csv` and `decoders_best.csv` hold only the control rows (T11 arm A).
Best balanced accuracy, real / shuffled:
- full: 0.884 / 0.808
- no-hop-1: 0.508 / 0.484
- no-direct: 0.508 / 0.451

## N7: hypotheses (`hypotheses.json`)
- **H1 does not hold.** No stable σ ≤ 4 mV gives hunger ≥ 1 % at hop ≥ 3 on real wiring. It is 0 significant
  neurons at σ = 2, 3 and 3.5, and σ = 4 is excluded. Thirst, which was not required, peaks at 1 of 72,872
  (σ = 2). Arousal peaks at 14 of 63,623 (0.022 %, σ = 3).
- **H2 not tested** (no σ*). Descriptively, hunger's hop ≥ 2 reach is 0.002 % on real wiring (σ = 3, 2 neurons)
  and 0 % on shuffled wiring. At all other σ it is 0 % on both.
- **H3 not tested** (no σ*, so the Part B decoders were not run).
- **H4 not tested** (no σ*). Supplementary, not a criterion (`lif_vs_linear_supp.csv`): Spearman between the
  LIF rate change and T12's linear Δr (calib, hunger, α = 0.9).
  - Hop 2 is 0.05 / 0.06 / 0.07 at σ = 2 / 3 / 3.5 (7,994–11,824 neurons), below 0.3.
  - Hop 1 is 0.60 / 0.64 / 0.60.

  The linear model still ranks the hop-1 changes, but nothing coherent reaches hop 2. That holds for every state,
  with hop 2 at most 0.14 (arousal, σ = 2).

## N8 / budget
- Simulation time was 7.47 h in total (3 N1 / check episodes, 10 pilot, 240 reach), under the 20 h stop.
- The pilot projected 16.1 h with Part B. Part B (240 episodes) was skipped by rule.
- Noise slowed the pilot episodes ×1.11 / ×1.16 / ×1.30 at σ = 2 / 3 / 3.5 (limit ×2). This is about
  100–130 s per episode.
- One simulation process ran at a time, as a detached resumable chain (`run_log.txt`, `driver.out`).
- The container restarted twice (about 23:38 and 00:58 on 3–4 Dec). Both times the driver was restarted within
  about 1 minute and resumed from the valid files. Both restarts are logged.

## Deviations and notes
1. **Pilot episodes.** The brief says "2 v1 episodes" without naming them. I used ep 2 (T12's runaway pilot) and
   ep 92, so that the rest-rate rule could be measured in a words-free, state-free window. A σ = 0 pilot was also
   run as the reference for the wall-time and rest numbers.
2. **"% active at rest" depends on the window.** The table gives ≥ 1 spike in 2.27 s (pilot), ≥ 1 spike in 72 s
   and ≥ 1 Hz (reach baselines).
3. **Reach seeds.** Replicates 0–7 use T12's seeds, so the σ = 0 episodes could be reused after the bit-identity
   check. Replicates 8–11 use new seeds 74024–74035. The same 36 specs are used at every σ and on both wirings.
4. **Side effect on T12's log.** During the first queue call, `gs.model()` appended three model-build lines (3 Dec
   18:34–18:40) to T12's `results/w5/gain_sweep/run_log.txt`. That log was fixed to write to this run's log from
   the next call on. Nothing else outside `results/w5/noise/` was written. The control dataset was not touched
   (checksums verified).
5. **Both simulators changed.** `sim/lif_torch_fast.py` got the same parameter even though the pipeline uses
   `lif_torch`, because its overflow fallback calls `lif_torch.run_trial` and must pass the noise on. The brief
   allows both.

## Limits
1. A Gaussian OU noise applied to every neuron, at a shared σ. Real background activity is structured and
   cell-type specific.
2. Thresholds and v_0 come from Shiu. At σ ≥ 3 mV almost every neuron fires at rest, so the BH denominators grow
   by about 200× at hop ≥ 3. A fixed set of neurons (for example, the control's active set) would be a different,
   post-hoc test. It was not run.
3. 12 pairs per state (df = 11). One shuffle seed (12345), as in the control.
