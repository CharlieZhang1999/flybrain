# Week 5 perf: where our step sits on the roofline, and whether it can reach the ridge

Question from Charlie (10 Dec): can we group our task as a roofline and push it to the
compute-bound side, since the fly brain is itself like a neural network?

**Answer: no, and we should stop wanting to.** The step cannot be made compute-bound on this
card, by any formulation, and it does not need to be. It is memory-bound by a factor of 90 to
500, and it is *already* running at 60 to 77% of the memory roofline — so the P1 plateau is the
roofline, not a bug. What is left on the table is bytes, not FLOPs, and there is a credible
**9× to 30×** in cutting them. The one thing worth having tensor cores for is a single small
phase (the 830 × 830 gap matmul) at large batch.

Explainer with the roofline diagram: https://claude.ai/artifact/SF28fodkcyYuKLMdDu742g
(source: [docs/w5_roofline_explainer.html](../docs/w5_roofline_explainer.html)).

Model: [bench/w5_roofline_model.py](../bench/w5_roofline_model.py) →
[perf/results/w5/roofline_model.json](results/w5/roofline_model.json). It is analytic, not a
benchmark: byte and FLOP counts read off `sim/lif_torch_fast.py` and `sim/lif_torch_batch.py`,
machine numbers from the Week 4 T4 measurement, network numbers from the P1 looming bundle.
Prior art, with citations: `Neuro/research_notes/gpu_snn_roofline_prior_art.md` in the project
folder.

**Machine.** nvidia-smi on the PC reports **RTX 5060 Ti 16 GB, sm_120**, 36 SMs, and that is
what every Week 4 and Week 5 number was measured on. Charlie has said RTX 4070; the model carries
the 4070's published spec as a second column, and nothing below changes with it (its fp32 ridge
is 57.8 FLOP/B instead of 43.7, which only makes the compute side further away).

## 1. The roofline of this machine, measured

| dtype | peak (measured) | ridge at 385.9 GB/s |
|---|---|---|
| fp64 | 0.347 TFLOP/s | 0.90 FLOP/B |
| fp32 | 16.88 TFLOP/s | 43.74 FLOP/B |
| tf32 | 24.05 TFLOP/s | 62.33 FLOP/B |
| bf16 | 48.29 TFLOP/s | 125.15 FLOP/B |

Bandwidth is the measured 385.9 GB/s (spec 448). To be compute-bound in fp32 a kernel must do
44 FLOPs for every byte it touches.

## 2. Where our step sits

| formulation | B | AI (FLOP/B) | bytes/step | DRAM floor | measured | % of DRAM roofline | % of compute peak |
|---|---|---|---|---|---|---|---|
| shipped fast graph, f64 | 1 | 0.045 | 79 MB | 0.205 ms | 0.474 ms | 43% | 2.2% |
| P1 batch, f64 | 8 | 0.048 | 594 MB | 1.539 ms | 2.038 ms | **76%** | 4.0% |
| P1 batch, f64 | 16 | 0.048 | 1,183 MB | 3.065 ms | 3.994 ms | **77%** | 4.1% |
| P1 batch, f32 | 8 | 0.082 | 345 MB | 0.894 ms | 1.497 ms | 60% | 0.11% |
| P1 batch, f32 | 16 | 0.083 | 687 MB | 1.781 ms | 2.525 ms | 71% | 0.13% |

Two things to read off it.

**The step's arithmetic intensity is 0.05 FLOP/byte.** The fp32 ridge is 43.7. We are 530×
below the ridge in fp32, and even in fp64 — where this card's ridge collapses to 0.90 FLOP/B
because consumer Blackwell runs fp64 at 1/64 rate — we are 19× below it. There is no batch size,
no precision and no kernel that closes a 530× gap, because the gap is not an implementation
detail: see §4.

**We are already near the memory roofline.** At B = 8–16 the step runs at 76% of what 385.9 GB/s
allows for the bytes it moves. The independent check is throughput: the model's bandwidth ceiling
for the shipped f64 formulation is **0.52 trials per wall-second**, and P1 measured 0.395–0.400.
The plateau P1 found at B = 8 is the DRAM roofline arriving, and the sharp knee in the decay
phase is the batch's state outgrowing the 32 MB L2 — the model puts that knee between B = 4 and
B = 8 in f64 (4 × 165,122 × 8 B × 8 = 42 MB) and between B = 8 and B = 16 in f32 (21 MB vs
42 MB), which is exactly where P1 measured it.

At B = 1 the picture is different: only 43% of the roofline, because 173 kernels at ~2.7 µs
each is 0.467 ms, essentially the whole 0.474 ms step. **B = 1 is launch-bound; B ≥ 8 is
bandwidth-bound.** NVIDIA's own guidance is 1–5 µs of driver and hardware cost per launch, and
that workloads with more than 50 kernels per iteration are the ones graphs help most — we are
at 173 against GeNN's 2 and Brian2CUDA's ~5.

## 3. Why the bytes are what they are

Per step, per trial, the shipped f64 path moves 74 MB. Of that, **97% is elementwise state
traffic over all 165,122 neurons** and 2% is the synapse gather. Two separate wastes:

- **Unfused elementwise work.** Week 4 T4 measured `_decay` alone at 244 B/neuron in f64 across
  14 aten ops, against 49 B/neuron if fused. The rest of the step adds another ~200 B/neuron of
  `where`/`copy_`/`index_add_` round trips. A single fused kernel touches ~43 B/neuron in fp32.
  That is a **5–8× cut in the dominant term**, and it is the whole ballgame.
- **Padded gathers.** Every trial reads its full cap of 98,044 synapse entries every step
  whatever it spikes. At 19 spikes and a mean out-degree of 148, a step actually needs **2,819**
  entries: the padding wastes **35×**. But the gathers are only 9.4 MB of the 345 MB at
  B = 8 f32, so capping them from the measured burst saves 12% once the elementwise work is
  fused, and 2.5% before. P1's report called this an obvious next step; the model says it is
  second-order. **Fuse first.**

## 4. Can it be made compute-bound? Four formulations, costed

### 4a. Dense GEMM over the connectome — ruled out, decisively

The appeal of "the fly brain is a neural network" is that a spike vector times a weight matrix
is a GEMM, and GEMMs are what this card is for. The connectome does not permit it.

| | fp32 | bf16 |
|---|---|---|
| dense W resident | 109.1 GB | 54.5 GB |
| fits in 15.9 GB VRAM | no | no |
| compute floor, B = 8 | 25.8 ms/step | 9.0 ms/step |
| DRAM floor if streamed, B = 8 | 282.6 ms/step | 141.3 ms/step |

Even granting infinite memory, the **compute floor alone is 9.0 ms/step** against the 0.44 ms we
measure today — dense is 20× slower in its best case and 320× slower in reality. The reason is
the connectome's shape: density **9.0e-4**, and only **1.15e-4** of neurons spike per step, so a
dense GEMM does 8.7 million times more multiply-adds than the step needs. Brette & Goodman's
standard figure for when dense is wasteful is a useful fraction of F·dt ≈ 1%; ours is 0.0115%,
a hundred times past the regime they already call 99% wasted. SuperNeuroMAT's density sweep has
sparse beating dense by 26–45× at our density, and BrainPy reports event-driven operators beating
dense by two orders of magnitude on GPU. **Nobody in the field does this, and the numbers say why.**

### 4b. Batched SpMM — raises the gather's intensity, but the gather is not the problem

Batching B trials over one shared W amortises each weight read across B right-hand sides, so the
gather's arithmetic intensity grows roughly as B/6: it would cross the fp32 ridge at B ≈ 260 and
the bf16 ridge at B ≈ 750. Published SpMM practice agrees in kind (TiledSpMM reuses each nonzero
across R output columns, R = 16 recommended) and in limit: naive SpMM sits at 0.08–0.17 FLOP/B
and is bounded to ~1.3% of peak fp32.

But the LIF state traffic scales with B too and never amortises, so the **whole step's** intensity
saturates at ~0.47 FLOP/B however wide the batch. The model's V3 row — fused, zero padding,
B = 64 — lands at 0.469 FLOP/B, still 93× below the fp32 ridge. **The ridge is unreachable in
principle, not in practice.**

### 4c. Procedural connectivity — unavailable to us

The one published technique that deliberately pushes SNN simulation toward compute-bound is
Knight & Nowotny's procedural connectivity (Nature Comp. Sci. 2021): regenerate the connectivity
from an RNG inside the kernel instead of reading it, trading FLOPs for bytes, which let them run
4.1 M neurons and 24.2 G synapses on one Titan RTX at 7.7 min per simulated second in 12 GB
instead of >100 GB. It works because their connectivity is *statistical*. Ours is a measured
connectome: there is no generator to re-run. **This door is closed by the nature of our data**,
and that is worth saying out loud, because it is the only honest answer to "why not just make it
compute-bound".

### 4d. The one phase that does cross the ridge

The gap-junction coupling is already a dense 830 × 830 matmul. Batched into a real GEMM its
intensity is B/2:

| B | 1 | 8 | 64 | 256 |
|---|---|---|---|---|
| AI (FLOP/B) | 0.50 | 3.92 | 27.7 | **79.2** |

It crosses the fp32 ridge at B ≈ 88 and the tf32 ridge at B ≈ 190, and tf32/bf16 tensor cores
genuinely apply there. It is 2–5% of the step. **So the true answer to "can tensor cores help"
is: yes, on 3% of the work, at batch sizes above 88.** Worth one afternoon, not a track.

## 5. What to do instead: chase the memory roofline

| variant | B | AI | bytes/step | DRAM floor | ceiling, trials/wall-s | vs today |
|---|---|---|---|---|---|---|
| today, f64 | 8 | 0.048 | 594 MB | 1.54 ms | 0.52 (measured 0.40) | 1× |
| today, f32 | 8 | 0.082 | 345 MB | 0.89 ms | 0.89 (measured 0.53) | 1.3× |
| **V1** fused LIF kernel, f32 | 8 | 0.41 | 69 MB | 0.18 ms | 4.5 | **8–9×** |
| **V2** V1 + caps from the measured burst | 8 | 0.45 | 60 MB | 0.16 ms | 5.1 | **10×** |
| V3 V2 with zero padding (bound) | 64 | 0.47 | 460 MB | 1.19 ms | 5.4 | 10× |
| **V4** V1 + delay-block fusion, f32 | 1 | 1.50 | 1.3 MB | 0.0035 ms | 29 | **30–50×** |
| V4 in bf16 (if parity allows) | 1 | 2.41 | 0.8 MB | 0.0022 ms | 47 | 50–90× |

V1 and V2 are Week 5 target 2 as already planned (Charlie writes the kernel; the perf track wires
the harness and parity). The model's contribution is to say how much they are worth and in which
order: V1 is 5–8×, V2 on its own is 12%.

**V4 is new and is the largest item on the table.** `t_dly` is 1.8 ms and `dt` is 0.1 ms, so
synaptic input at step *t* comes from spikes at step *t − 18*. Nothing a neuron does in steps
*t … t+17* depends on any spike emitted in that window, so state can be read into registers once
and advanced **18 steps per kernel visit** — a dense sweep over *time* rather than over the
connectome, which is the correct way to cash in the "it is a neural network" intuition. That cuts
elementwise traffic from 43 to 6.4 B/neuron/step (6.7×) and raises the step's intensity to 1.5
FLOP/B. Two neuron groups keep the per-step path because they are coupled within a step: the gap
set (830) and the Kenyon cells, whose APL feedback reads the previous step's `kc_rate` (4,064).
That is **3.0% of neurons** on the slow path and 97% on the fast one. GeNN and Brian do not do
this because they support arbitrary per-synapse delays; we have one global delay of 18 steps, so
we can.

Risks on V4, to settle in the brief before any code: Poisson drive draws must stay the
reference's own stream across a block (P1's A3 depends on it); `record`/`bin` buffers must be
written for all 18 steps; and the overflow flag becomes per-block rather than per-step.

## 6. What this unlocks beyond throughput

The central plan gates the optional Minecraft demo on the sim reaching real time, **≤ 0.1 ms per
0.1 ms step**. Today's single trial is 0.44 ms. V1 at B = 1 has a DRAM floor of 0.029 ms and, at
~12 fused kernels × 2.7 µs, a launch floor of 0.032 ms — so **≈ 0.06 ms/step, inside the gate**,
from fusion alone and with no batching. Real time is a fusion problem, not a hardware problem,
and it is reachable this side of the holidays.

## 7. Honest limits of this analysis

- The model is analytic. Byte counts are read off the code and the Week 4 T4 per-op measurement;
  they are not an nsys trace. Treat the DRAM floors as ±25%, which is the spread the five shipped
  rows show against their measurements.
- Per-kernel cost is inferred from one data point (474 µs / 173 ops). No authoritative in-graph
  launch latency for sm_120 is published.
- L2 residency is argued from footprint against 32 MB, not measured with hit-rate counters.
- bf16/fp16 for LIF state has **no published precedent** with spike-count or spike-time
  reproducibility data — the Scout found none. Treat the bf16 row as an upper bound that needs
  the precision study the plan already schedules, and judge it on population statistics, not
  per-spike identity: repeated GPU runs of the same network diverge visibly after ~190 ms even
  in one precision (Hoang/Nowotny).
- No published GPU throughput figure exists for the FlyWire or male-CNS connectome as a spiking
  network. The closest published point is Shiu et al. 2024, which runs the 127,400-neuron FlyWire
  LIF model in Brian2 **on CPU at ~5 min per 1,000 ms trial per thread**. Our 0.44 ms/step is
  ~4.5 s per biological second, about **65× faster than the only published figure for this model
  class** — so the benchmark release in Week 12 has something genuinely new to report.
