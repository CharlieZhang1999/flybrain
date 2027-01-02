#!/usr/bin/env python
"""W9 T20 Day 5, label-free part: the recording-quality ladder on target 1, session folds, development sessions.

  python scripts/w9_ladder.py prepare                                     the 128 channels and Day 4's three surrogates on disk
  python scripts/w9_ladder.py run --rung c64 --control real --seed 0      one process per rung, control and seed

NO LABEL IS READ HERE. Specification: progress/week9/T20_willett_brief.md, section Ladder, with Amendment 4. Clusters go to
results/w9/ladder/clusters/; scripts/w9_labelfree_score.py --ladder scores them; scripts/w9_ladder_supervised.py fits the
supervised models on the same recordings (`recording`).

Every rung is made from what the 128-channel rung sees: tx2 of area 6v, z-scored within block, 60 ms bins.
  c64 c16 c8   that many random channels of the 128, draw j with CEBRA seed j (T17: independent draws)
  pooled       the sum of the channels of each of the two 64-channel arrays
  eeg10 eeg3   pooled + white noise of SD = SD(signal) / sqrt(SNR), T17's add_noise, one noise draw per rung
  blood        pooled, per run convolved with T17's gamma kernel (peak 1.5 s, causal, history held at the mean of the first
               0.48 s), then means of 8 bins (0.48 s; T17: 0.5 s). Network of receptive field 1 and time offset 1 sample, as T17.
Surrogate: the 128 channels rolled as on Days 3 and 4 (same generator), then the same transform.
The decoder is the one of Day 4: z-score, PCA (at most 50), early-stopped CEBRA-Time d 32, k-means 16.
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import w5_hidden_state_baseline as bl  # noqa: E402
from scripts import w6_decoder_fixes as df  # noqa: E402
from scripts import w7_ladder as L  # noqa: E402
from scripts import w9_labelfree as LF  # noqa: E402
from scripts import w9_willett_features as FE  # noqa: E402

OUT = FE.OUT / 'ladder'
DATA = OUT / 'data'
CHANNELS = {'c64': 64, 'c16': 16, 'c8': 8}
SNR = {'eeg10': 10, 'eeg3': 3}
RUNGS = (*CHANNELS, 'pooled', *SNR, 'blood')
ARRAYS = (slice(0, 64), slice(64, 128))                        # columns of 6v: one 64-channel array after the other
STEP = 8                                                       # 60 ms bins per blood-flow sample
CONTROLS = ('real', 'surrogate')


# ---------------------------------------------------------------- transforms
def channels(n, draw):
    return np.sort(np.random.default_rng([bl.SEED, 5, n, draw]).choice(128, n, replace=False))


def pool(x):
    """(bins, 128) -> (bins, 2), piece by piece because x may be a memory map."""
    return np.concatenate([np.stack([q[:, a].sum(1, dtype=np.float64) for a in ARRAYS], 1)
                           for q in (np.asarray(x[i:i + 100000]) for i in range(0, len(x), 100000))]).astype(np.float32)


def eeg(p, snr):
    return L.add_noise(p[None], snr, L.EEG_NOISE_SEED + 100 * p.shape[1] + snr)[0][0]


def blood(p, runs):
    """(samples, signals) and the first row of every sample. runs: row numbers of each run; an incomplete last sample is dropped."""
    k, xs, first = L.hrf_kernel(FE.BIN_S), [], []
    for r in runs:
        n = len(r) // STEP
        if n:
            xs.append(L.resample(L.hemo(p[r][None], k, STEP), STEP)[0])
            first.append(r[:n * STEP:STEP])
    return np.concatenate(xs).astype(np.float32), np.concatenate(first)


def transform(rung, seed, x, d):
    """dict(x, ses, block, index, names, step, arch, first) of a rung from the 128 channels x with bins d."""
    out = dict(d, step=1, first=None)
    if rung in CHANNELS:
        return dict(out, x=np.asarray(x[:, channels(CHANNELS[rung], seed)]))
    p = pool(x)
    if rung in SNR:
        p = eeg(p, SNR[rung])
    if rung != 'blood':
        return dict(out, x=p)
    y, first = blood(p, LF.runs_of(d, np.arange(len(p))))
    return dict(out, x=y, step=STEP, arch=df.CEBRA_ARCH_1, first=first, **{k: d[k][first] for k in ('ses', 'block', 'index')})


# ---------------------------------------------------------------- recordings on disk
def prepare():
    """The 128 channels in the order of Day 4, their bins, and the surrogates of the three seeds."""
    DATA.mkdir(parents=True, exist_ok=True)
    d = LF.load_bins(LF.dev_files(), 'ladder')
    (LF.TMP / 'ladder.npy').replace(DATA / 'real.npy')
    np.savez(DATA / 'bins.npz', **{k: d[k] for k in ('ses', 'block', 'index', 'names')})
    for s in LF.SEEDS:
        x = FE.surrogate(np.load(DATA / 'real.npy', mmap_mode='r'), d['ses'] * 1000 + d['block'], np.random.default_rng([bl.SEED, 2, s]))
        np.save(DATA / f'surrogate_s{s}.npy', x)
        del x
    LF.log(f'recordings written: {len(d["ses"])} bins of {len(d["names"])} sessions')


def recording(rung, seed, control='real'):
    with np.load(DATA / 'bins.npz') as f:
        d = {k: f[k] for k in f.files}
    d['names'] = d['names'].tolist()
    x = np.load(DATA / ('real.npy' if control == 'real' else f'surrogate_s{seed}.npy'), mmap_mode='r')
    return transform(rung, seed, x, d)


# ---------------------------------------------------------------- run
def resources(row, out=OUT):
    p = out / 'resources.csv'
    new = not p.exists()
    with open(p, 'a', newline='') as fh:
        w = csv.DictWriter(fh, row)
        if new:
            w.writeheader()
        w.writerow(row)


def run(rung, control, seed):
    t0, tag = time.time(), f'{rung}_{control}_s{seed}'
    LF.log(f'{tag} start, commit {LF.commit()}')

    def source(s):
        q = recording(rung, s, control)
        return dict(q, x=LF.on_disk(q['x'], 'rung'))               # memory mapped: z-score and PCA run in their own process
    n = LF.do_units(None, LF.manifest('sessions'), dict(target='t1', scheme='session', unit=rung), control=control, seeds=(seed,), source=source)
    import torch
    row = dict(part=tag, units=n, wall_s=round(time.time() - t0, 1), gpu_reserved_mb=round(torch.cuda.max_memory_reserved() / 2 ** 20),
               cpu_maxrss_mb=round(df.rss_mb()))
    resources(row)
    LF.log(f'{tag} done {json.dumps(row)}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('command', choices=['prepare', 'run'])
    ap.add_argument('--rung', choices=RUNGS)
    ap.add_argument('--control', choices=CONTROLS, default='real')
    ap.add_argument('--seed', type=int, choices=LF.SEEDS, default=0)
    a = ap.parse_args()
    Path('/proc/self/oom_score_adj').write_text('1000')          # if memory runs out, this process goes first
    LF.use(OUT)
    if a.command == 'prepare':
        return prepare()
    if a.rung is None:
        ap.error('run needs --rung')
    run(a.rung, a.control, a.seed)


if __name__ == '__main__':
    main()
