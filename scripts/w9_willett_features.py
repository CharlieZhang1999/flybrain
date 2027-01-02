#!/usr/bin/env python
"""W9 T20 label-free features: area 6v, tx2, z-scored within block, 60 ms bins, playback and block gaps excluded.

Nothing here reads a label, a trial time or a task state. Playback has to be cut out, and only the task state says
where it is, so scripts/w9_willett_labels.py writes one keep / drop flag per 20 ms bin to results/w9/keep/ and this module
reads that flag and nothing else. The flag does carry one trace of timing: a recording gap marks the end of a trial in
real-time blocks.

The 60 ms grid starts at the first bin of each block, whatever the trials do, and drops an incomplete last bin. A 60 ms
bin is kept only if its three 20 ms bins are. `runs` gives the stretches of consecutive kept bins, the unit that replaces
the fly's 80-bin episodes: no window, positive pair or padding crosses a gap.

The fresh sessions are refused unless fresh_ok=True, which records the first read in results/w9/fresh_first_read.txt.
"""
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import w9_willett as W  # noqa: E402

OUT = ROOT / 'results' / 'w9'
R = 3                                                    # 20 ms bins per 60 ms bin
BIN_S = R * W.BIN_S
FRESH = ('t12.2022.08.11', 't12.2022.08.13', 't12.2022.08.18', 't12.2022.08.23', 't12.2022.08.25')


@dataclass
class Run:
    x: np.ndarray                                        # (bins, 128) z-scored within block, float32
    block: int
    index: np.ndarray                                    # position of each bin in the session's 60 ms grid


def session_of(path):
    return Path(path).stem.split('_')[0]


def is_fresh(path):
    return 'sentences' in Path(path).stem and session_of(path) in FRESH


def grid(blocks):
    """(start, block): first 20 ms bin and block number of every 60 ms bin, from the block number per 20 ms bin."""
    edge = np.r_[0, np.flatnonzero(np.diff(blocks)) + 1, len(blocks)]
    start = [a + R * np.arange((b - a) // R) for a, b in zip(edge[:-1], edge[1:])]
    start = np.concatenate(start)
    return start, np.asarray(blocks)[start]


def zscore(x, keep):
    """z-score per channel over the kept bins only, so excluded bins do not enter the mean."""
    mu, sd = x[keep].mean(0), x[keep].std(0)
    return (x - mu) / np.where(sd > 0, sd, 1)


def split_runs(x, blocks, keep):
    """20 ms activity, block number and keep flag -> list of Run."""
    start, blk = grid(blocks)
    z = np.empty(x.shape, np.float32)
    for b in np.unique(blocks):
        i = blocks == b
        z[i] = zscore(x[i], keep[i]) if keep[i].any() else 0
    tri = start[:, None] + np.arange(R)
    y, ok = z[tri].mean(1), keep[tri].all(1)
    out = []
    cut = np.flatnonzero((np.diff(blk) != 0) | (np.diff(ok.astype(int)) != 0)) + 1
    for i in np.split(np.arange(len(start)), cut):
        if len(i) and ok[i[0]]:
            out.append(Run(y[i], int(blk[i[0]]), i))
    return out


def keep_path(path):
    return OUT / 'keep' / f'{Path(path).stem}.npy'


def note_fresh_read(path, out=None):
    f = (OUT if out is None else out) / 'fresh_first_read.txt'
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(f'{time.strftime("%Y-%m-%dT%H:%M:%S%z")} {Path(path).stem}\n')


def runs(path, fresh_ok=False):
    if is_fresh(path):
        if not fresh_ok:
            raise PermissionError(f'{Path(path).stem} is in the fresh set, untouched until Day 6')
        note_fresh_read(path)
    nd = W.load_neural(path, ('tx2',), '6v')
    blocks = np.concatenate([np.full(len(x), b) for x, b in zip(nd.x, nd.blocks)])
    keep = np.load(keep_path(path))
    if len(keep) != len(blocks):
        raise ValueError(f'{path}: keep flag has {len(keep)} bins, recording has {len(blocks)}')
    return split_runs(np.concatenate(nd.x), blocks, keep)


def surrogate(X, block, rng):
    """Each channel rolled by its own random lag within block."""
    out = np.empty_like(X)
    for b in np.unique(block):
        i = np.flatnonzero(block == b)
        lag = rng.integers(1, len(i), X.shape[1])
        out[i] = np.take_along_axis(X[i], (np.arange(len(i))[:, None] - lag) % len(i), 0)
    return out
