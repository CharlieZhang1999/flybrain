#!/usr/bin/env python
"""W10 T21 summary: collects the per-dog files of w10_dog_baselines.py and w10_dog_n400.py and writes the verdicts of the brief.

  python scripts/w10_dog_summary.py      # results/w10/summary/verdicts.json and per_dog.csv. REFUSED until the brief is locked

It fits nothing and reads no recording. A verdict needs every dog the brief asks for: if files are missing, the verdict is
"incomplete" and the missing dogs are named.
  HD1  logistic T1 over all development dogs: w10_dog_baselines.hd1
  HD3  T2, main window, dogs with at least MIN_TRIALS usable sounds: p < 0.05 and ceiling >= baseline (e) + 0.05, in at least a
       third of them: w10_dog_baselines.hd3 per dog
  HD5  any cluster with p < 0.05 at Fz; the direction is reported
Also, without a verdict: T1 dogs where F7 and F8 alone come within 0.05 of all channels (baseline d), flagged as possibly movement.
"""
import json
import math
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import w10_dog_baselines as BL  # noqa: E402
from scripts import w10_dog_features as FE  # noqa: E402

MIN_TRIALS, SHARE, NEAR = 100, 1 / 3, 0.05              # HD3: usable sounds per dog, share of dogs; baseline (d): distance


def qualifying(counts):
    """Dogs with at least MIN_TRIALS usable sounds in the main window, from the rows of class_counts.csv."""
    n = counts.groupby('dog')['t2_late'].sum()
    return sorted(int(d) for d in n.index[n >= MIN_TRIALS])


def read(folder, name, dogs):
    """({dog: content}, missing dogs)"""
    have = {d: json.loads((folder / f'{name}_dog{d}.json').read_text()) for d in dogs if (folder / f'{name}_dog{d}.json').exists()}
    return have, [d for d in dogs if d not in have]


def verdict_hd1(files, missing):
    if missing:
        return dict(verdict='incomplete', missing=missing)
    r = BL.hd1({d: f['rows'] for d, f in files.items()})
    return dict(verdict='pass' if r['passed'] else 'fail', **r)


def verdict_hd3(files, missing):
    """files: T2 main window, qualifying dogs only. The counts are made again from the scores, not taken from the files."""
    if missing:
        return dict(verdict='incomplete', missing=missing)
    dogs = {d: BL.hd3(f['rows'], f['perm_p']) for d, f in files.items()}
    yes, need = [d for d, r in dogs.items() if r['counts']], math.ceil(len(dogs) * SHARE - 1e-9)
    return dict(verdict='pass' if dogs and len(yes) >= need else 'fail', dogs_that_count=yes, needed=need, qualifying=len(dogs), dogs=dogs)


def verdict_hd5(n400):
    if n400 is None:
        return dict(verdict='incomplete')
    good = [c for c in n400['clusters'] if c['p'] < 0.05]
    return dict(verdict='pass' if good else 'fail', directions=sorted({c['direction'] for c in good}), clusters=n400['clusters'],
                dogs=len(n400['dogs']), mean_uv=n400['mean_uv'])


def movement_flags(files):
    """{dog: True if F7 and F8 alone are within 0.05 of all channels, None if the dog has neither channel}"""
    out = {}
    for d, f in files.items():
        s = {r['model']: r['bacc'] for r in f['rows'] if r['control'] == 'real' and r['model'] in ('f7f8', 'logistic')}
        out[d] = bool(s['f7f8'] >= s['logistic'] - NEAR - 1e-12) if 'f7f8' in s else None
    return out


def per_dog(files):
    """One row per dog, target, window, model and control: mean, SD, min and max over seeds."""
    rows = [dict(dog=d, **{k: r[k] for k in ('target', 'window', 'model', 'control', 'bacc')}) for fs in files for d, f in fs.items()
            for r in f['rows']]
    if not rows:
        return pd.DataFrame(columns=['dog', 'target', 'window', 'model', 'control', 'n', 'mean', 'sd', 'min', 'max'])
    g = pd.DataFrame(rows).groupby(['target', 'window', 'model', 'control', 'dog'], sort=True)['bacc']
    return g.agg(n='size', mean='mean', sd='std', min='min', max='max').reset_index()


def summarise(base, n400_file, counts, dogs):
    """(verdicts, per-dog table)"""
    t1, miss1 = read(base, 't1', dogs)
    late, miss2 = read(base, 't2_late', dogs)
    early, _ = read(base, 't2_early', dogs)
    q = qualifying(counts)
    n400 = json.loads(n400_file.read_text()) if n400_file.exists() else None
    v = dict(HD1=verdict_hd1(t1, miss1), HD3=verdict_hd3({d: late[d] for d in q if d in late}, [d for d in q if d in miss2]),
             HD5=verdict_hd5(n400), t1_possibly_movement=movement_flags(t1))
    return v, per_dog([t1, late, early])


def main():
    BL.require_lock()
    dogs = sorted(int(d) for d in FE.dog_table(FE.DOGS))
    v, table = summarise(BL.OUT, FE.OUT / 'n400' / 'n400.json', pd.read_csv(FE.OUT / 'labels' / 'class_counts.csv'), dogs)
    out = FE.OUT / 'summary'
    out.mkdir(parents=True, exist_ok=True)
    (out / 'verdicts.json').write_text(json.dumps(v, indent=1) + '\n')
    table.round(4).to_csv(out / 'per_dog.csv', index=False)
    for k in ('HD1', 'HD3', 'HD5'):
        print(k, v[k]['verdict'], {a: b for a, b in v[k].items() if a not in ('dogs', 'clusters', 'verdict')})


if __name__ == '__main__':
    main()
