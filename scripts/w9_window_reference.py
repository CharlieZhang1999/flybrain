#!/usr/bin/env python
"""W9 T20 Day 4, extra reference added AFTER the first label-free numbers and outside every verdict (coordinator's request):
the supervised L2 logistic of Day 3 on the window CEBRA sees, target 1, session folds.

  python scripts/w9_window_reference.py --fold 0        one fold per process; writes results/w9/labelfree/reference/f<fold>.json

Why: the Day 3 logistic reads one 60 ms bin, CEBRA's network 10 bins (5 before the bin, the bin and 4 after, 0.6 s, the first
or last bin of a run repeated at its edges). Here the logistic gets the same 10 x 128 values, so the two are compared like for
like. All else is Day 3's: channels z-scored on the training bins, balanced class weights, C from T9's grid on the validation
blocks, refit on fit + val. SUPERVISED: labels come from the scorer through scripts/w9_baselines.py.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import w9_baselines as B  # noqa: E402
from scripts import w9_labelfree as LF  # noqa: E402
from scripts import w9_willett_decoder as D  # noqa: E402

OUT = LF.OUT / 'reference'
L, R = D.ARCH['left'], D.ARCH['right']
CHUNK = 40000


def window_rows(ses, block, index):
    """(bins, 10) row numbers of CEBRA's window of every bin, replicate-padded inside its run."""
    cut = LF.cut_runs(ses, block, index)
    first = np.repeat(np.r_[0, cut], np.diff(np.r_[0, cut, len(ses)]))
    last = np.repeat(np.r_[cut, len(ses)] - 1, np.diff(np.r_[0, cut, len(ses)]))
    return np.clip(np.arange(len(ses))[:, None] + np.arange(-L, R), first[:, None], last[:, None]).astype(np.int32)


def chunks(X, W, rows, dtype):
    """Window features of `rows` piece by piece with the constant last: nothing of size bins x 1280 is ever held."""
    import torch
    for r in torch.split(rows, CHUNK):
        a = X[W[r].long()].flatten(1).to(dtype)
        yield torch.cat([a, torch.ones(len(r), 1, dtype=dtype, device=a.device)], 1)


def logistic(X, W, rows, y, C, b=None, iters=60, tol=1e-9):
    """B.logistic on windows: same loss, Newton steps with the exact gradient (float64) and a float32 Hessian."""
    import torch
    n, k, f64 = len(rows), X.shape[1] * W.shape[1] + 1, torch.float64
    y = y.to(f64)
    w = torch.where(y > 0, n / (2 * y.sum()), n / (2 * (n - y.sum())))
    ridge = torch.ones(k, dtype=f64, device=X.device)
    ridge[-1] = 0
    b = torch.zeros(k, dtype=f64, device=X.device) if b is None else b.clone()
    times = lambda v: torch.cat([a @ v for a in chunks(X, W, rows, f64)])  # noqa: E731

    def loss(z, b):
        return C * (w * (torch.nn.functional.softplus(z) - y * z)).sum() + (ridge * b * b).sum() / 2
    z = times(b)
    f = loss(z, b)
    for _ in range(iters):
        p = torch.sigmoid(z)
        res, wh = w * (p - y), (w * p * (1 - p)).float()
        g, H, at = ridge * b, torch.zeros(k, k, device=X.device), 0
        for a in chunks(X, W, rows, f64):
            m = len(a)
            g += C * (a.T @ res[at:at + m])
            a = a.float()
            H += a.T @ (a * wh[at:at + m, None])
            at += m
        step = torch.linalg.solve(C * H.to(f64) + torch.diag(ridge), g)
        dz, t = times(step), 1.0
        while (new := loss(z - t * dz, b - t * step)) > f and t > 1e-6:
            t /= 2
        b, z, done = b - t * step, z - t * dz, f - new <= tol * abs(f)
        f = new
        if done:
            return b
    raise RuntimeError('logistic fit did not converge')


def fit_fold(d, parts, device):
    """(predictions, test rows, info) as B.run_logistic."""
    import torch
    fit, val, te = (np.flatnonzero(m & np.isin(d.y, (0, 1))) for m in parts)
    X0, Y = torch.from_numpy(d.X).to(device), torch.from_numpy(d.y).to(device)
    W = torch.from_numpy(window_rows(d.ses, d.block, d.index)).to(device)
    t = lambda r: torch.from_numpy(r).to(device)  # noqa: E731

    def predict(X, b, rows):
        return torch.cat([(a @ b > 0).long() for a in chunks(X, W, t(rows), torch.float64)]).cpu().numpy()
    X, got, b = B.standardise(X0, t(fit)), {}, None
    for C in B.bl.C_GRID:
        b = logistic(X, W, t(fit), Y[t(fit)], C, b)
        got[C] = B.bacc(d.y[val], predict(X, b, val))
    C = max(got, key=lambda c: (got[c], -c))
    tr = np.sort(np.r_[fit, val])
    X = B.standardise(X0, t(tr))
    return predict(X, logistic(X, W, t(tr), Y[t(tr)], C, b), te), te, dict(C=C, val_bacc=got[C])


def main():
    import torch
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--fold', type=int, choices=range(5), required=True)
    k = ap.parse_args().fold
    Path('/proc/self/oom_score_adj').write_text('1000')
    t0 = time.time()
    LF.log(f'reference, logistic on 10 bins, fold {k} start (added after the first label-free numbers, outside every verdict)')
    d = B.Data(B.dev_sentences(), 't1')
    pred, te, info = fit_fold(d, B.split_masks(d, B.manifest('sessions')[k]), 'cuda')
    row = dict(target='t1', scheme='session', unit='all', fold=k, model='logistic_window', control='real', seed=0, **B.score(d, d.y, pred, te),
               info=info, wall_s=round(time.time() - t0, 1))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f'f{k}.json').write_text(json.dumps(row) + '\n')
    LF.log(f'  reference fold {k}: bacc {row["bacc"]:.4f} {json.dumps(info)} ({row["wall_s"]} s, GPU {torch.cuda.max_memory_reserved() >> 20} MB)')


if __name__ == '__main__':
    main()
