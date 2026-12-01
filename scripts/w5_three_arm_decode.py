#!/usr/bin/env python
"""W5 T11 A6: decoders on the three arms x two wirings x three input tracks.

Reuses scripts/w5_hidden_state_baseline.py (labels, 50 ms bins, folds, features) and
scripts/w5_hidden_state_ceiling.py (run(): the linear PR #19 row and the nets, per-fold cache) by
import; only the input loader and the output folder are new here.

Data   arm A = v1 dataset activity; B150 / C = results/w5/three_arm/<arm>/activity. Labels: the v1
       labels (state id per bin; the arms share the v1 segments, so the state ids are the same).
Tracks (input neurons; all minus the 153-neuron decoder mask, as v1)
  full       sim.cns.brain_mask minus the decoder mask (the v1 input set)
  no_hop1    full minus every hop-1 neuron of hunger, thirst or arousal (any-edge hops in the
             simulated wiring: hops_<cfg>.npz), the same set for every arm on a wiring
  no_direct  no_hop1 minus every applied modulator target of any state (stimuli.modulators;
             the same set for every arm)
Decoders
  linear     L2 logistic regression on 100 PCs, C by inner CV (v1 baseline, ceiling 'linear')
  gru_bi     bidirectional GRU (ceiling 'gru_bi', its 4-point grid). Chosen as the nonlinear
             decoder before any run: it was the best of MLP / GRU on v1 for both wirings (T9:
             0.883 / 0.808 against MLP 0.845 / 0.741). MLP rows can be added with --models.
  each also with permuted labels (label sequences permuted across episodes, seed SEED + 1, as v1):
  must stay <= 0.30.
Folds: the v1 5-fold CV by episode (seed 7500). Output: results/w5/three_arm/decode/<arm>_<cfg>_<track>/
(folds/ cache, row_<model>[_perm].json); summary: results/w5/three_arm/decode/summary.csv.
Usage: python scripts/w5_three_arm_decode.py [--arms A,B150,C] [--cfgs calib,shuffle]
       [--tracks full,no_hop1,no_direct] [--models linear,gru_bi] [--perm both|real|perm] [--threads 4]
       python scripts/w5_three_arm_decode.py summary
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import w5_hidden_state_baseline as bl  # noqa: E402
from scripts import w5_hidden_state_ceiling as cz  # noqa: E402
from scripts import w5_hidden_state as h  # noqa: E402
from scripts import w5_three_arm as ta  # noqa: E402
from stimuli import modulators as mod  # noqa: E402

OUT = ta.OUT / 'decode'
HOPS = ROOT / 'results' / 'w5' / 'hidden_state' / 'hop_heatmap' / 'hops'
TRACKS = ('full', 'no_hop1', 'no_direct')
ARMS = ('A', 'B150', 'C')


def act_file(arm, k, cfg):
    return h.act_path(k, cfg) if arm == 'A' else ta.paths(arm, k, cfg)[0]


def track_sets(meta, cfg):
    from sim.cns import brain_mask
    midx = h.mask_idx(meta)
    bm = brain_mask(meta).copy()
    bm[midx] = False
    full = bm.copy()
    hp = np.load(HOPS / f'hops_{cfg}.npz')
    nh = full.copy()
    for s in ta.DRIVEN_STATES:
        nh &= hp[f'hop_any_{s}'] != 1
    tg, _ = mod.target_indices(meta, exclude=midx)
    nd = nh.copy()
    nd[mod.all_targets(tg)] = False
    return dict(full=np.flatnonzero(full), no_hop1=np.flatnonzero(nh), no_direct=np.flatnonzero(nd)), midx


def inputs(arm, cfg, inp_idx, mask, n):
    """(N_EP, NB, n_active) counts per 50 ms bin, as bl.brain_inputs but from the arm's files."""
    col = -np.ones(n, np.int64)
    col[inp_idx] = np.arange(len(inp_idx))
    eps = []
    for k in range(bl.N_EP):
        f = act_file(arm, k, cfg)
        with np.load(f) as d:
            t, i = d['t'], d['i']
        if np.isin(i, mask).any():
            raise RuntimeError(f'{f}: decoder-mask neurons in the activity file')
        c = col[i.astype(np.int64)]
        ok = c >= 0
        eps.append((np.minimum(t[ok] // int(round(bl.BIN_S / bl.STEP)), bl.NB - 1), c[ok]))
    active = np.unique(np.concatenate([c for _, c in eps]))
    pos = -np.ones(len(inp_idx), np.int64)
    pos[active] = np.arange(len(active))
    X = np.zeros((bl.N_EP, bl.NB, len(active)), np.float32)
    for k, (b, c) in enumerate(eps):
        np.add.at(X[k], (b, pos[c]), 1.0)
    return X


def summary():
    rows = []
    for d in sorted(OUT.glob('*_*_*')):
        if not d.is_dir():
            continue
        for f in sorted(d.glob('row_*.json')):
            r = json.loads(f.read_text())
            arm, cfg, track = r['arm'], r['cfg'], r['track']
            rows.append(dict(arm=arm, cfg=cfg, track=track, model=r['model'], labels='permuted' if r['perm'] else 'real',
                             bacc_pooled=r['bacc'], bacc_fold_mean=float(np.mean(r['bacc_folds'])),
                             bacc_fold_sd=float(np.std(r['bacc_folds'], ddof=1)), n_inputs=r['n_inputs'],
                             n_active=r['n_active'], seg_acc=r['seg_acc'],
                             **{f'recall_{s}': v for s, v in r['recall'].items()}))
    df = pd.DataFrame(rows)
    if len(df):
        df = df.sort_values(['labels', 'model', 'track', 'cfg', 'arm'])
    df.to_csv(OUT / 'summary.csv', index=False)
    return df


def main():
    if sys.argv[1:2] == ['summary']:
        print(summary().to_string(index=False)); return
    ap = argparse.ArgumentParser()
    ap.add_argument('--arms', default=','.join(ARMS))
    ap.add_argument('--cfgs', default='calib,shuffle')
    ap.add_argument('--tracks', default=','.join(TRACKS))
    ap.add_argument('--models', default='linear,gru_bi')
    ap.add_argument('--perm', default='both')
    ap.add_argument('--threads', type=int, default=4)
    a = ap.parse_args()
    import torch
    torch.set_num_threads(a.threads)
    OUT.mkdir(parents=True, exist_ok=True)

    def logf(m):
        print(m, flush=True)
        with open(OUT / 'log.txt', 'a') as fh:
            fh.write(f'{time.strftime("%Y-%m-%d %H:%M:%S")} {m}\n')

    meta = pd.read_parquet(ROOT / 'data' / 'malecns' / 'malecns_traced_meta.parquet')
    y = bl.labels()                                   # v1 labels (bl.DS = the v1 dataset)
    yp = y[np.random.default_rng(bl.SEED + 1).permutation(bl.N_EP)]
    perms = {'both': (False, True), 'real': (False,), 'perm': (True,)}[a.perm]
    for arm in a.arms.split(','):
        for cfg in a.cfgs.split(','):
            missing = [k for k in range(bl.N_EP) if not act_file(arm, k, cfg).exists()]
            if missing:
                logf(f'[{arm}/{cfg}] {len(missing)} episodes missing; skipped')
                continue
            sets, mask = track_sets(meta, cfg)
            for track in a.tracks.split(','):
                d = OUT / f'{arm}_{cfg}_{track}'
                todo = [(m, p) for m in a.models.split(',') for p in perms
                        if not (d / f'row_{m}{"_perm" if p else ""}.json').exists()]
                if not todo:
                    continue
                t0 = time.time()
                X = inputs(arm, cfg, sets[track], mask, len(meta))
                logf(f'[{arm}/{cfg}/{track}] {len(sets[track]):,} input neurons, {X.shape[2]:,} active '
                     f'(loaded in {time.time() - t0:.0f} s)')
                cz.OUT = d
                d.mkdir(parents=True, exist_ok=True)
                for model, perm in todo:
                    tag = cfg + ('_perm' if perm else '')
                    logf(f'  [{model} {"permuted" if perm else "real"} labels]')
                    res = cz.run(model, tag, X, yp if perm else y, logf)
                    res.update(arm=arm, cfg=cfg, track=track, model=model, perm=perm,
                               n_inputs=int(len(sets[track])), n_active=int(X.shape[2]))
                    (d / f'row_{model}{"_perm" if perm else ""}.json').write_text(json.dumps(res, indent=1, default=float))
                    logf(f'  -> {arm}/{cfg}/{track} {model}{" perm" if perm else ""}: pooled bacc {res["bacc"]:.3f} '
                         f'(folds {np.mean(res["bacc_folds"]):.3f} +- {np.std(res["bacc_folds"], ddof=1):.3f})')
    print(summary().to_string(index=False))


if __name__ == '__main__':
    main()
