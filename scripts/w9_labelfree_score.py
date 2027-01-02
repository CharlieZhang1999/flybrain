#!/usr/bin/env python
"""W9 T20 Day 4, scoring step: cluster files of scripts/w9_labelfree.py -> results/w9/labelfree/units/<unit>.json.

  python scripts/w9_labelfree_score.py [--workers 4]        finished units are skipped

The label-free confidences are computed here without labels (T19's functions, scripts/w8_calibration.py): margin; agreement of
the 3 seeds of a fold, clusters aligned on the training bins; temporal stability over +-5 bins inside a run; mean rank. The
scorer then reads the labels. A fold is scored once its three seeds are there.
"""
import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import w6_label_free_score as sc  # noqa: E402
from scripts import w8_calibration as cal  # noqa: E402
from scripts import w9_labelfree as LF  # noqa: E402
from scripts import w9_willett_decoder as D  # noqa: E402


def read(path):
    with np.load(path) as d:
        u = {k: d[k] for k in d.files if k != 'meta'}
        meta = json.loads(str(d['meta']))
    return dict(u, names=meta.pop('names'), step=meta.get('step', 1)), meta


def run_stability(c, ses, block, index, step=1):
    """Share of the +-5 neighbouring bins of the same run with the same cluster."""
    return np.concatenate([cal.stability(q[None]) for q in np.split(c, LF.cut_runs(ses, block, index, step))])


def confidences(us, me):
    """{name: confidence per test bin} of seed `me`, from the three units of a fold."""
    for u in us:
        if not all(np.array_equal(u[f'{k}_{r}'], us[me][f'{k}_{r}']) for k in ('ses', 'block', 'index') for r in ('fit', 'val', 'test')):
            raise ValueError('the seeds of a fold cover different bins')
    agree = cal.seed_agreement([np.r_[u['c_fit'], u['c_val']] for u in us], [u['c_test'] for u in us], me)
    u = us[me]
    c = dict(margin=cal.margin(u['L_test']), seed=agree, stab=run_stability(u['c_test'], u['ses_test'], u['block_test'], u['index_test'], u.get('step', 1)))
    return dict(c, meanrank=cal.mean_rank(list(c.values())))


def units_of(path):
    """Where the scores of a cluster file go: units/ beside clusters/."""
    return path.parents[1] / 'units'


def score_fold(paths):
    t = time.time()
    got = [read(p) for p in paths]
    us = [u for u, _ in got]
    for i, (u, meta) in enumerate(got):
        if meta['target'] == 't2':
            res = dict(rest_word=sc.w9_score_t2(u, D.K))
        else:
            res = sc.w9_score_t1(u, confidences(us, i), D.K, D.rng_seed(meta['seed'], meta['fold']))
        units = units_of(paths[i])
        units.mkdir(parents=True, exist_ok=True)
        (units / f'{paths[i].stem}.json').write_text(json.dumps(dict(meta, **res), default=float) + '\n')
    return paths[0].stem, round(time.time() - t, 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--workers', type=int, default=3)
    ap.add_argument('--ladder', action='store_true', help='the units of Day 5 (results/w9/ladder/)')
    a = ap.parse_args()
    if a.ladder:
        LF.use(LF.FE.OUT / 'ladder')
    t0, jobs = time.time(), []
    for p in sorted(LF.CLUSTERS.glob('*_s0.npz')):
        three = [p.with_name(p.name.replace('_s0.npz', f'_s{s}.npz')) for s in LF.SEEDS]
        if all(q.exists() for q in three) and not all((units_of(q) / f'{q.stem}.json').exists() for q in three):
            jobs.append(three)
    LF.log(f'scoring start: {len(jobs)} folds')
    with ProcessPoolExecutor(a.workers) as ex:
        for name, s in ex.map(score_fold, jobs):
            print(name, s, 's', flush=True)
    LF.log(f'scoring done: {len(jobs)} folds in {time.time() - t0:.0f} s')


if __name__ == '__main__':
    main()
