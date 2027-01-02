#!/usr/bin/env python
"""W10 T21 target T3, a check: do match and mismatch differ at Fz 206-606 ms after the object? (HD5)

  python scripts/w10_dog_n400.py        # REFUSED until the brief is locked

LABEL SIDE. Epochs and the authors' drop rule: scripts/w10_dog_labels.py. One wave per dog, mismatch minus match over its kept trials, for
dogs with at least 5 kept trials of each kind. Then a cluster permutation test over dogs: t test per 20 ms bin, bins with two-sided
p < 0.05 and the same sign form clusters, cluster mass = sum of t, and the largest mass is compared with that under random sign
flips of whole dogs. The direction is reported, not predicted. The 20 bins whose centres lie in 206-606 ms run from 200 to 600 ms.
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import w10_dog as G  # noqa: E402
from scripts import w10_dog_baselines as BL  # noqa: E402
from scripts import w10_dog_features as FE  # noqa: E402
from scripts import w10_dog_labels as LA  # noqa: E402

WINDOW_S, MIN_TRIALS, N_PERM = (0.206, 0.606), 5, 10000
CENTRES = -0.2 + 0.02 * (np.arange(60) + 0.5)


def difference(fz, match, keep):
    """Mismatch minus match, or None with fewer than MIN_TRIALS kept trials of a kind."""
    a, b = fz[keep & (match == 1)], fz[keep & (match == 0)]
    return None if min(len(a), len(b)) < MIN_TRIALS else b.mean(0) - a.mean(0)


def clusters(t, crit):
    """[(first bin, stop bin, mass)] of neighbouring bins beyond crit with one sign."""
    s = np.where(t > crit, 1, np.where(t < -crit, -1, 0))
    edge = np.r_[0, np.flatnonzero(np.diff(s)) + 1, len(s)]
    return [(int(a), int(b), float(t[a:b].sum())) for a, b in zip(edge[:-1], edge[1:]) if s[a]]


def t_values(D):
    sd = D.std(0, ddof=1)
    return D.mean(0) / np.where(sd > 0, sd, np.inf) * np.sqrt(len(D))


def cluster_test(D, n_perm=N_PERM, seed=0):
    """D (dogs, bins) difference waves. All sign flips when there are no more than n_perm of them."""
    n = len(D)
    crit = stats.t.ppf(0.975, n - 1)
    real = clusters(t_values(D), crit)
    if 2 ** n <= n_perm:
        flips = np.array(list(itertools.product((1, -1), repeat=n)))
    else:
        flips = np.r_[np.ones((1, n)), np.random.default_rng(seed).choice((1, -1), (n_perm - 1, n))]       # the real one counts too
    null = np.array([max([abs(m) for *_, m in clusters(t_values(D * f[:, None]), crit)], default=0.0) for f in flips])
    return [dict(first=a, stop=b, mass=m, p=float((null >= abs(m) - 1e-9).mean())) for a, b, m in real], null


def check(waves):
    """waves: {dog: (60,) difference}. The HD5 result."""
    w = (CENTRES >= WINDOW_S[0]) & (CENTRES <= WINDOW_S[1])
    D = np.array([v[w] for v in waves.values()])
    found, _ = cluster_test(D)
    for c in found:
        c['from_s'], c['to_s'] = (round(float(CENTRES[w][i]) + s, 3) for i, s in ((c['first'], -0.01), (c['stop'] - 1, 0.01)))
        c['direction'] = 'mismatch more negative' if c['mass'] < 0 else 'mismatch more positive'
    return dict(dogs=list(waves), clusters=found, mean_uv=float(D.mean()), significant=any(c['p'] < 0.05 for c in found))


def main():
    BL.require_lock()
    per_dog = {}
    for p in FE.development_files():
        lab = LA.load(p.stem)
        per_dog.setdefault(G.session_key(p)[0], []).append([lab[k] for k in ('t3_fz', 't3_match', 't3_keep')])
    waves = {d: difference(*[np.concatenate(v) for v in zip(*ss)]) for d, ss in per_dog.items()}
    res = check({d: v for d, v in waves.items() if v is not None})
    res['too_few_trials'] = [d for d, v in waves.items() if v is None]
    out = FE.OUT / 'n400'
    out.mkdir(parents=True, exist_ok=True)
    (out / 'n400.json').write_text(json.dumps(res, indent=1) + '\n')


if __name__ == '__main__':
    main()
