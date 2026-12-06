#!/usr/bin/env python
"""W5 T14 decoders (R5): the T11 A6 decoders on the 120 v1 episodes of the graded model (a0.90).

Everything is scripts/w5_three_arm_decode.py (linear on 100 PCs + bidirectional GRU, v1 5-fold CV by episode,
permuted-label control, tracks full / no_hop1 / no_direct with the T11 neuron sets, v1 labels); the input files
(results/w5/graded/v1/a0.90/activity) and the output folder (results/w5/graded/decode/graded_<cfg>_<track>/)
change. Control rows are T11 arm A (results/w5/three_arm/decode/summary.csv).

Memory: in the graded model almost every brain neuron is active (about 133k inputs against about 7.5k in the
control), so the float32 input array is about 5 GB and the T11 preprocessing (copy, sqrt, z-score) would need
about 17 GB on this 15 GB machine. Three functions are swapped for lean versions that compute the same numbers:
  inputs        counts per 50 ms bin with np.bincount, stored as uint8 (counts are small integers, checked <= 255),
                same active-neuron set and column order as dec.inputs.
  bl.features   the same steps (training-split neurons with >= N_MIN spikes, sqrt, z-score with the training
                mean/SD, PCA K_PC randomized seed SEED, whitening) on one float32 copy (same memory layout as
                T11's), sqrt and z-score in place.
  cz.prep       'full' front: the same as T11 on one float32 copy, in place; 'pca' front calls bl.features.
  cz.run_fold   T11's code with one change: the validation-split features are released before the final
                fit's features are built (T11 kept both, about 4 GB more at the peak; out of memory here).
The element-wise float32 operations are the same as T11's, so the features are bit-identical
(tests/test_w5_graded.py checks both functions against the originals on random counts).
Usage: python scripts/w5_graded_decode.py [--cfgs calib,shuffle] [--tracks ...] [--models ...] [--perm both]
       [--threads 4]   |   python scripts/w5_graded_decode.py summary
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import w5_graded as gd  # noqa: E402
from scripts import w5_three_arm_decode as dec  # noqa: E402
from scripts import w5_hidden_state_baseline as bl  # noqa: E402
from scripts import w5_hidden_state_ceiling as cz  # noqa: E402

ARM = 'graded'
_ORIG = dict(features=bl.features, prep=cz.prep, inputs=dec.inputs, run_fold=cz.run_fold)


def _keep(X, tr):
    tot = np.zeros(X.shape[2], np.int64)
    for k in tr:
        tot += X[k].sum(0, dtype=np.int64)
    return np.flatnonzero(tot >= bl.N_MIN)


def _sel(X, idx, keep):
    """X[idx][:, :, keep] as float32 rows, with the memory layout of T11's X[idx][:, :, keep].reshape(...) (numpy's
    reductions sum in layout order, so the layout must match for bit-identical means and SDs)."""
    return X[idx][:, :, keep].astype(np.float32, order='K').reshape(-1, len(keep))


def _zscore_inplace(Ftr, Fte, sqrt):
    if sqrt:
        np.sqrt(Ftr, out=Ftr); np.sqrt(Fte, out=Fte)
    mu, sd = Ftr.mean(0), Ftr.std(0)
    sd[sd == 0] = 1.0
    Ftr -= mu; Ftr /= sd
    Fte -= mu; Fte /= sd
    return Ftr, Fte


def features_lean(X, tr, te, brain):
    """bl.features with one copy per split (same numbers)."""
    from sklearn.decomposition import PCA
    keep = _keep(X, tr) if brain else np.arange(X.shape[2])
    Xtr, Xte = _sel(X, tr, keep), _sel(X, te, keep)
    Xtr, Xte = _zscore_inplace(Xtr, Xte, brain)
    if brain:
        p = PCA(n_components=min(bl.K_PC, Xtr.shape[1]), svd_solver='randomized', random_state=bl.SEED).fit(Xtr)
        Xtr, Xte = p.transform(Xtr), p.transform(Xte)
        s = Xtr.std(0); s[s == 0] = 1.0
        Xtr, Xte = Xtr / s, Xte / s
    return Xtr, Xte, len(keep)


def prep_lean(X, tr, te, front):
    """cz.prep with one copy per split (same numbers)."""
    nb = X.shape[1]
    if front == 'pca':
        Ftr, Fte, _ = bl.features(X, tr, te, True)
        return (Ftr.reshape(len(tr), nb, -1).astype(np.float32), Fte.reshape(len(te), nb, -1).astype(np.float32))
    keep = _keep(X, tr)
    Ftr, Fte = _zscore_inplace(_sel(X, tr, keep), _sel(X, te, keep), True)
    return Ftr.reshape(len(tr), nb, -1), Fte.reshape(len(te), nb, -1)   # same layout as T11's astype (order 'K')


def inputs_lean(arm, cfg, inp_idx, mask, n):
    """dec.inputs as uint8 counts (same active set and column order)."""
    col = -np.ones(n, np.int64)
    col[inp_idx] = np.arange(len(inp_idx))
    nbs = int(round(bl.BIN_S / bl.STEP))
    seen = np.zeros(len(inp_idx), bool)
    for k in range(bl.N_EP):
        f = dec.act_file(arm, k, cfg)
        with np.load(f) as d:
            i = d['i']
        if np.isin(i, mask).any():
            raise RuntimeError(f'{f}: decoder-mask neurons in the activity file')
        c = col[i.astype(np.int64)]
        seen[c[c >= 0]] = True
    active = np.flatnonzero(seen)
    pos = -np.ones(len(inp_idx), np.int64)
    pos[active] = np.arange(len(active))
    na = len(active)
    X = np.zeros((bl.N_EP, bl.NB, na), np.uint8)
    for k in range(bl.N_EP):
        with np.load(dec.act_file(arm, k, cfg)) as d:
            t, i = d['t'].astype(np.int64), d['i'].astype(np.int64)
        c = col[i]
        ok = c >= 0
        b = np.minimum(t[ok] // nbs, bl.NB - 1)
        cnt = np.bincount(b * na + pos[c[ok]], minlength=bl.NB * na)
        if cnt.max() > 255:
            raise RuntimeError(f'episode {k}: a count above 255 does not fit uint8')
        X[k] = cnt.reshape(bl.NB, na).astype(np.uint8)
    return X


def run_fold_lean(model, X, y, f, te, logf):
    """cz.run_fold (T11) verbatim, except that the cached validation features are dropped before the final fit."""
    import time
    if model == 'linear':
        return _ORIG['run_fold'](model, X, y, f, te, logf)
    tr = np.setdiff1d(np.arange(bl.N_EP), te)
    ite = bl.folds(tr, bl.N_INNER, bl.SEED + 10 + f)[0]          # validation split
    itr = np.setdiff1d(tr, ite)
    cache_front, scores = {}, []
    for g, hp in enumerate(cz.GRID[model]):
        if hp['front'] not in cache_front:
            cache_front = None
            cache_front = {hp['front']: cz.prep(X, itr, ite, hp['front'])}
        Ftr, Fva = cache_front[hp['front']]
        t0 = time.time()
        ba, be, _ = cz.train(model, hp, Ftr, y[itr], Fva, y[ite], seed=bl.SEED + 100 * f + g)
        scores.append((ba, be))
        logf(f'    grid {g} {hp}: val bacc {ba:.3f} @ epoch {be} ({time.time() - t0:.0f} s)')
    del cache_front, Ftr, Fva                                     # the only change (memory)
    g = max(range(len(scores)), key=lambda j: (scores[j][0], -j))
    hp, n_ep = cz.GRID[model][g], max(1, scores[g][1])
    Ftr, Fte = cz.prep(X, tr, te, hp['front'])
    net = cz.train(model, hp, Ftr, y[tr], n_epochs=n_ep, seed=bl.SEED + 100 * f + g)
    return cz.predict(net, Fte), dict(hp=hp, grid=g, val_bacc=scores[g][0], epochs=n_ep,
                                      val=[dict(bacc=a, epoch=b) for a, b in scores])


def setup():
    dec.OUT = gd.OUT / 'decode'
    dec.act_file = lambda a, k, cfg: gd.paths('v1', gd.MAIN, k, cfg)[0]       # noqa: E731
    dec.inputs = inputs_lean
    bl.features = features_lean
    cz.prep = prep_lean
    cz.run_fold = run_fold_lean


def main():
    setup()
    if sys.argv[1:2] == ['summary']:
        print(dec.summary().to_string(index=False)); return
    sys.argv = [sys.argv[0], '--arms', ARM] + sys.argv[1:]
    dec.main()


if __name__ == '__main__':
    main()
