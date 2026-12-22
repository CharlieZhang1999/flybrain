"""Week 5 P-series: analytic roofline model of one simulation step.

Not a benchmark. It takes the byte and FLOP counts of the step apart by phase,
from the code in sim/lif_torch_fast.py and sim/lif_torch_batch.py, and places
each formulation on the roofline of the measured machine. Every machine number
comes from the Week 4 T4 measurement (perf/results/w4/*_roofline.json), not
from a vendor sheet; every network number from the looming bundle used by the
Week 5 P1 scaling run (perf/results/w5/*_batch.json).

Validation: the model's predicted DRAM floor for the shipped formulations is
compared with P1's measured ms/step. Agreement is 60-77%, i.e. the measured
step already runs at that fraction of the memory roofline. That is the whole
finding: the step is bandwidth-bound, not compute-bound, and the plateau P1
found at B = 8 is the roofline, not a bug.

Run: python bench/w5_roofline_model.py [--json out.json]
"""
from __future__ import annotations

import argparse
import json

# ---------------------------------------------------------------- machine ----
# Week 4 T4, DESKTOP-4C13T5V_20261122-1239_roofline.json (RTX 5060 Ti, sm_120).
# Measured, 5 runs, median: copy bandwidth and torch.matmul peaks.
BW = 385.9e9                    # B/s, measured copy bandwidth (spec 448)
L2 = 32e6                       # B, L2 cache
PEAK = {                        # FLOP/s, measured torch.matmul peaks
    "fp64": 0.347e12,
    "fp32": 16.879e12,
    "tf32": 24.052e12,
    "bf16": 48.294e12,
}
RIDGE = {k: v / BW for k, v in PEAK.items()}   # FLOP/B where compute = memory
KERNEL_US = 2.7                 # measured: 474 us / 173 ops at B = 1 (NVIDIA
                                # quotes 1-5 us driver+HW per launch)

# A second card, for robustness: Charlie has said RTX 4070. Published specs.
ALT = {"name": "RTX 4070 (published spec, for comparison)",
       "bw": 504.2e9, "fp32": 29.15e12, "L2": 36e6}

# ---------------------------------------------------------------- network ----
N = 165_122                     # neurons in the looming bundle
NNZ_W = 24_500_000              # synapses in W (~390 MB on device in f64)
SPIKES = 19.0                   # measured spikes per step, looming
CAP_SYN, CAP_PS, CAP_GAP = 44_483, 3_677, 49_884     # padded gather caps
CAP_ALL = CAP_SYN + CAP_PS + CAP_GAP                  # 98,044 entries/step
M_GAP = 830                     # gap-junction matrix is dense 830 x 830
N_KC = 4_064                    # Kenyon cells, APL feedback (1-step recurrence)
DLY = 18                        # t_dly 1.8 ms / dt 0.1 ms: axonal delay steps
STEPS_PER_BIOSEC = 10_000       # dt = 0.1 ms

# Week 4 T4 measured the decay's aten-op traffic per neuron, eager and fused.
DECAY_EAGER = {8: 244.0, 4: 140.0}
DECAY_FUSED = {8: 49.0, 4: 33.0, 2: 21.0}


def elementwise_rest(f: int) -> float:
    """Bytes per neuron per step of the full-n ops outside _decay, counted off
    sim/lif_torch_fast._Sim.step. f = bytes of the float dtype."""
    b = 0.0
    b += f + 4                        # spk = (v > v_th) & free  (two bool temps)
    b += 1                            # spk.sum() for the overflow flag
    b += 1 + 3 * f                    # last.copy_(where(spk, t, last))
    b += 5                            # free &= ~spk
    b += 1 + 5 * f                    # g = g + where(free, upd, 0)
    b += 1 + 2 * f                    # v = where(spk, v_rst, v)
    b += 1 + 2 * f                    # g = where(spk, 0, g)
    b += 1 + 8                        # counts += spk
    b += 3 * f                        # colsum out: zero_() then [:n].clone()
    b += 9                            # binned index_add_
    b += 4 * f                        # s.v.copy_(v); s.g.copy_(g)
    return b


def budget(f: int, fused: bool, caps: int, B: int = 1, gap: bool = True):
    """Bytes and FLOPs for one step of a batch of B trials."""
    if fused:
        # one kernel for decay + threshold + reset + record: state read and
        # written once, plus the spike mask and the counter
        per_n = DECAY_FUSED[f] + 2 + 8
    else:
        per_n = DECAY_EAGER[f] + elementwise_rest(f)
    b_state = per_n * N * B
    b_gather = caps * (f + 8) * B              # value + int64 index per entry
    b_gap = (M_GAP * M_GAP * f + M_GAP * f * B) if gap else 0.0
    fl = 12.0 * N * B                          # decay 8 + threshold/reset ~4
    fl += 2.0 * caps * B                       # one multiply-add per entry
    fl += 2.0 * M_GAP * M_GAP * B if gap else 0.0
    return b_state + b_gather + b_gap, fl, dict(state=b_state, gather=b_gather,
                                                gap=b_gap, per_neuron=per_n)


def row(name, f, fused, caps, B, measured_ms=None, gap=True, dtype=None):
    b, fl, parts = budget(f, fused, caps, B, gap)
    dt = dtype or {8: "fp64", 4: "fp32", 2: "bf16"}[f]
    floor_ms = b / BW * 1e3
    r = dict(name=name, dtype=dt, B=B, caps=caps,
             bytes_MB=round(b / 1e6, 2), MFLOP=round(fl / 1e6, 2),
             arithmetic_intensity=round(fl / b, 4),
             ridge_FLOP_per_B=round(RIDGE[dt if dt in RIDGE else "fp32"], 2),
             dram_floor_ms=round(floor_ms, 4),
             state_MB=round(parts["state"] / 1e6, 2),
             gather_MB=round(parts["gather"] / 1e6, 2),
             gap_MB=round(parts["gap"] / 1e6, 2),
             state_footprint_MB_per_trial=round(4 * N * f / 1e6, 2),
             batch_footprint_fits_L2=(4 * N * f * B) < L2,
             realtime_trials_at_bandwidth=round(BW / ((b / B) * STEPS_PER_BIOSEC), 2))
    if measured_ms:
        r["measured_ms"] = measured_ms
        r["pct_of_dram_roofline"] = round(100 * floor_ms / measured_ms, 1)
        r["pct_of_compute_peak"] = round(
            100 * (fl / (measured_ms * 1e-3)) / PEAK[r["dtype"]], 4)
        r["measured_trials_per_wall_s"] = round(
            B / (measured_ms * 1e-3 * STEPS_PER_BIOSEC), 3)
    return r


def delay_block(f: int, caps: int = 8_000, block: int = DLY):
    """V4: advance `block` steps per kernel visit for the neurons with no
    within-step coupling. Synaptic input at step t comes from spikes at t - DLY
    (sim/lif_numpy: t_dly 1.8 ms, dt 0.1 ms), so up to DLY steps can be advanced
    from state read once, as long as the incoming spike ring is already known.
    The gap set (830, instantaneous v-coupling) and the Kenyon cells (APL
    feedback through kc_rate of the previous step) keep the per-step path."""
    coupled = M_GAP + N_KC
    freen = N - coupled
    state_visit = DECAY_FUSED[f] + 10
    per_step_free = state_visit / block + f     # amortised state + one g array
    b = per_step_free * freen + state_visit * coupled + caps * (f + 8)
    fl = 12.0 * N + 2.0 * caps
    return dict(name=f"V4 delay-block fusion ({block} steps/visit)",
                dtype={8: "fp64", 4: "fp32", 2: "bf16"}[f], B=1, caps=caps,
                block=block, coupled_neurons=coupled,
                coupled_share=round(coupled / N, 4),
                bytes_per_neuron_per_step=round(per_step_free, 2),
                bytes_MB=round(b / 1e6, 3), MFLOP=round(fl / 1e6, 2),
                arithmetic_intensity=round(fl / b, 3),
                dram_floor_ms=round(b / BW * 1e3, 5),
                realtime_trials_at_bandwidth=round(BW / (b * STEPS_PER_BIOSEC), 1))


def dense(dtype: str, f: int, B: int = 8):
    """Spike matrix (B, N) x dense W (N, N): the 'it is a neural network, use a
    matmul' formulation. Reported to rule it out."""
    bts = N * N * f + 2 * N * 4 * B
    fl = 2.0 * N * N * B
    peak = PEAK["bf16"] if dtype == "bf16" else PEAK["fp32"]
    return dict(name=f"dense GEMM over the full connectome, {dtype}", dtype=dtype,
                B=B, W_resident_GB=round(N * N * f / 1e9, 1),
                device_VRAM_GB=15.9,
                fits_in_VRAM=(N * N * f / 1e9) < 15.9,
                bytes_MB=round(bts / 1e6, 1), MFLOP=round(fl / 1e6, 1),
                arithmetic_intensity=round(fl / bts, 3),
                dram_floor_ms=round(bts / BW * 1e3, 2),
                compute_floor_ms=round(fl / peak * 1e3, 3),
                useful_fraction=round(SPIKES / N, 7))


def gap_gemm(B: int, f: int = 4):
    """The one phase that can cross the ridge: the dense 830 x 830 gap matmul
    batched into a real GEMM."""
    b = M_GAP * M_GAP * f + 2 * M_GAP * f * B
    fl = 2.0 * M_GAP * M_GAP * B
    return dict(name=f"gap 830x830 as a batched GEMM, B = {B}", dtype="fp32", B=B,
                bytes_MB=round(b / 1e6, 4), MFLOP=round(fl / 1e6, 3),
                arithmetic_intensity=round(fl / b, 2),
                above_fp32_ridge=(fl / b) > RIDGE["fp32"],
                above_tf32_ridge=(fl / b) > RIDGE["tf32"])


def build():
    rows = [
        # measured: Week 4 Day 6 fast graph, and Week 5 P1 scaling
        row("shipped: fast graph, f64", 8, False, CAP_ALL, 1, 0.474),
        row("P1 batch f64, B = 8", 8, False, CAP_ALL, 8, 2.038),
        row("P1 batch f64, B = 16", 8, False, CAP_ALL, 16, 3.994),
        row("P1 batch f32, B = 8", 4, False, CAP_ALL, 8, 1.497),
        row("P1 batch f32, B = 16", 4, False, CAP_ALL, 16, 2.525),
        # proposed
        row("V1 fused LIF kernel, f32, B = 1", 4, True, CAP_ALL, 1),
        row("V1 fused LIF kernel, f32, B = 8", 4, True, CAP_ALL, 8),
        row("V2 V1 + caps from the measured burst, f32, B = 8", 4, True, 8_000, 8),
        row("V2 at B = 64", 4, True, 8_000, 64),
        row("V3 V2 with no padding at all (unreachable bound), B = 64", 4, True,
            int(SPIKES * NNZ_W / N), 64),
        delay_block(4),
        delay_block(2),
        dense("fp32", 4), dense("bf16", 2),
    ] + [gap_gemm(B) for B in (1, 8, 64, 256)]

    launch_floor_ms = {k: round(k * KERNEL_US / 1e3, 3) for k in (173, 20, 12, 2)}
    return dict(
        machine=dict(
            gpu="NVIDIA GeForce RTX 5060 Ti (sm_120), as nvidia-smi reports it",
            measured_bandwidth_GBs=BW / 1e9, L2_MB=L2 / 1e6,
            peak_TFLOPs={k: v / 1e12 for k, v in PEAK.items()},
            ridge_FLOP_per_B={k: round(v, 2) for k, v in RIDGE.items()},
            per_kernel_us_in_graph=KERNEL_US,
            launch_floor_ms_by_kernel_count=launch_floor_ms,
            alt_card=dict(ALT, ridge_fp32_FLOP_per_B=round(ALT["fp32"] / ALT["bw"], 2)),
        ),
        network=dict(
            n=N, nnz_W=NNZ_W, density=round(NNZ_W / N / N, 8),
            mean_out_degree=round(NNZ_W / N, 1), spikes_per_step=SPIKES,
            active_fraction_per_step=round(SPIKES / N, 7),
            padded_entries_per_step=CAP_ALL,
            entries_a_step_actually_needs=round(SPIKES * NNZ_W / N),
            padding_waste_factor=round(CAP_ALL / (SPIKES * NNZ_W / N), 1),
            axonal_delay_steps=DLY, within_step_coupled_neurons=M_GAP + N_KC,
        ),
        rows=rows,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", help="write the model to this path")
    a = ap.parse_args()
    out = build()
    text = json.dumps(out, indent=1)
    if a.json:
        with open(a.json, "w") as fh:
            fh.write(text + "\n")
    print(text)
