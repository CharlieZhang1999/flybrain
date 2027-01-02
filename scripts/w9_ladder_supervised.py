#!/usr/bin/env python
"""W9 T20 Day 5, supervised part: Day 3's logistic regression and biGRU on every rung of scripts/w9_ladder.py, session folds.

  python scripts/w9_ladder_supervised.py --rung c64

SUPERVISED: the models and the label access are those of scripts/w9_baselines.py, unchanged. Same set as on Day 3 for 128
channels: logistic on the real recording, with shifted labels and on the surrogate; biGRU on the real recording and with shifted
labels. Draw j of a channel rung goes with seed j, so the logistic has three seeds there and one on the rungs without draws.
Blood flow: a sample of 8 bins has their majority class (ties: the lower class; a sample whose majority is ambiguous is not scored); the shifted
labels are shifted before that; the biGRU reads windows of 10 samples (4.8 s, as on the other rungs).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import w6_decoder_fixes as df  # noqa: E402
from scripts import w6_label_free_score as sc  # noqa: E402
from scripts import w9_baselines as B  # noqa: E402
from scripts import w9_labelfree as LF  # noqa: E402
from scripts import w9_ladder as LA  # noqa: E402

UNITS = LA.OUT / 'supervised'
MODELS = (('logistic', 'real'), ('logistic', 'shift'), ('logistic', 'surrogate'), ('gru_bi', 'real'), ('gru_bi', 'shift'))


class Rung:
    """The bins of a rung as w9_baselines' functions expect them."""
    mask = B.Data.mask

    def __init__(self, full, q):
        rows = np.arange(len(full.y)) if q['first'] is None else q['first']
        for k in ('block', 'trial', 'ses', 'group'):
            setattr(self, k, getattr(full, k)[rows])
        self.X, self.names, self.target, self.full, self.q = q['x'], full.names, full.target, full, q
        self.win = B.WIN if q['first'] is None else B.WIN // q['step']

    def per_sample(self, y):
        """Full-resolution labels -> one per sample."""
        f = self.q['first']
        return y if f is None else sc.window_majority(y[f[:, None] + np.arange(self.q['step'])], self.q['step'])[:, 0]


def run(rung):
    import torch
    t0, n, dev = time.time(), 0, 'cuda' if torch.cuda.is_available() else 'cpu'
    LF.log(f'{rung}_supervised start, commit {LF.commit()}')
    UNITS.mkdir(parents=True, exist_ok=True)
    full = B.Data(B.dev_sentences(), 't1')
    full.X = None                                                   # the rung's own signals are used
    for seed in B.SEEDS:
        for model, control in MODELS:
            if seed and (model, control) == ('logistic', 'real') and rung not in LA.CHANNELS:
                continue
            keys = [(dict(target='t1', scheme='session', unit=rung, fold=f['fold'], model=model, control=control, seed=seed), f) for f in B.manifest('sessions')]
            keys = [(k, f) for k, f in keys if not (UNITS / f'{B.unit_name(k)}.json').exists()]
            if not keys:
                continue
            d = Rung(full, LA.recording(rung, seed, 'surrogate' if control == 'surrogate' else 'real'))
            y = d.per_sample(full.shifted(seed) if control == 'shift' else full.y)
            scored = (y == 0) | (y == 1)
            Xg = torch.from_numpy(d.X).to(dev)
            for k, f in keys:
                t = time.time()
                parts = B.split_masks(d, f)
                if model == 'logistic':
                    pred, te, info = B.run_logistic(Xg, d, y, parts, scored)
                else:
                    pred, te, info = B.run_gru(Xg, d, y, parts, scored, seed, f['fold'], B.BATCH['session'])
                row = dict(k, **B.score(d, y, pred, te), info=info, wall_s=round(time.time() - t, 2))
                (UNITS / f'{B.unit_name(k)}.json').write_text(json.dumps(row) + '\n')
                n += 1
                LF.log(f'  {B.unit_name(k)}: bacc {row["bacc"]:.4f} {json.dumps(info)} ({row["wall_s"]:.1f} s)')
            del Xg, d
    row = dict(part=f'{rung}_supervised', units=n, wall_s=round(time.time() - t0, 1),
               gpu_reserved_mb=round(torch.cuda.max_memory_reserved() / 2 ** 20) if dev == 'cuda' else 0, cpu_maxrss_mb=round(df.rss_mb()))
    LA.resources(row)
    LF.log(f'{rung}_supervised done {json.dumps(row)}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--rung', choices=LA.RUNGS, required=True)
    a = ap.parse_args()
    Path('/proc/self/oom_score_adj').write_text('1000')
    LF.use(LA.OUT)
    run(a.rung)


if __name__ == '__main__':
    main()
