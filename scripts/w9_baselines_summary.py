#!/usr/bin/env python
"""W9 T20 Day 3 summary. Unit JSONs of scripts/w9_baselines.py -> results/figures/w9/baselines/results.csv (one row per
unit) -> summary.md. Every number in summary.md comes from results.csv alone.

  python scripts/w9_baselines_summary.py              both steps
  python scripts/w9_baselines_summary.py --from-csv   summary.md from the committed results.csv

Averages: seeds first, then folds; the SD is over folds. On block folds: seeds, then the folds of a session, then sessions;
the SD is over sessions.
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
UNITS = ROOT / 'results' / 'w9' / 'baselines' / 'units'
RES = ROOT / 'results' / 'w9' / 'baselines' / 'resources.csv'
FIG = ROOT / 'results' / 'figures' / 'w9' / 'baselines'
H1_MIN, H1_TOL = 0.80, 0.03                                    # the brief's H1
H2_FLOOR, H2_CEIL = 0.05, 0.12                                 # and H2, whose bar follows from today's numbers
NAMES = {'total_activity': '(a) threshold on total 6v activity', 'trial_time': '(b) time since trial start', 'majority': '(c) majority class',
         'logistic': 'L2 logistic', 'gru_bi': 'biGRU (T9)'}
CONTROLS = {'real': '', 'shift': ', shifted labels', 'surrogate': ', surrogate recording'}
CEILINGS = ('logistic', 'gru_bi')
TITLES = [('t1', 'Target 1: preparing vs speaking'), ('t2', 'Target 2: rest vs word, diagnostic blocks, go period'),
          ('t3', 'Target 3: voiced vs silent, go period'), ('t4_go', 'Target 4: 51 cues, first 1 s after go'),
          ('t4_delay', 'Target 4: 51 cues, last 1 s before go')]
SCHEMES = {'session': 'session folds', 'block': 'block folds', 'day': 'day folds'}


def collect():
    rows = []
    for p in sorted(UNITS.glob('*.json')):
        r = json.loads(p.read_text())
        r['by_session'] = ';'.join(f'{k}:{v:.4f}' for k, v in r.get('by_session', {}).items())
        r['info'] = ';'.join(f'{k}:{v:.6g}' for k, v in r['info'].items())
        rows.append(r)
    if not rows:
        sys.exit(f'no units in {UNITS}')
    first = ['target', 'scheme', 'unit', 'fold', 'model', 'control', 'seed', 'bacc']
    df = pd.DataFrame(rows)
    return df[first + [c for c in df if c not in first]].sort_values(first[:-1])


def folds_of(df, target, scheme, model, control='real'):
    """Series of scores after averaging seeds: per fold, or per session on block folds. Empty when not run."""
    q = df[(df.target == target) & (df.scheme == scheme) & (df.model == model) & (df.control == control)]
    s = q.groupby(['unit', 'fold']).bacc.mean()
    return s.groupby('unit' if q.unit.nunique() > 1 else 'fold').mean()


def fmt(s):
    return f'{s.mean():.3f} | {s.std(ddof=1):.3f} | {s.min():.3f} to {s.max():.3f}'


def ceiling(df, target='t1', scheme='session'):
    """(model, mean) of the better ceiling."""
    got = {m: folds_of(df, target, scheme, m).mean() for m in CEILINGS if len(folds_of(df, target, scheme, m))}
    return max(got.items(), key=lambda q: q[1])


def h1(df):
    model, top = ceiling(df)
    ctrl = {m: folds_of(df, 't1', 'session', m, 'shift').mean() for m in CEILINGS}
    ok = top >= H1_MIN and all(abs(c - 0.5) <= H1_TOL for c in ctrl.values())
    return dict(model=model, ceiling=top, control=ctrl, holds=bool(ok))


def table(df, target, scheme):
    q = df[(df.target == target) & (df.scheme == scheme)]
    unit = 'sessions' if q.unit.nunique() > 1 else 'folds'
    out = [f'| model | balanced accuracy | SD over {unit} | range over {unit} | {unit} x seeds |', '|---|---|---|---|---|']
    for m in NAMES:
        for c in CONTROLS:
            s = folds_of(df, target, scheme, m, c)
            if len(s):
                k = q[(q.model == m) & (q.control == c)].seed.nunique()
                out.append(f'| {NAMES[m]}{CONTROLS[c]} | {fmt(s)} | {len(s)} x {k} |')
    return out


def per_fold(df):
    out = ['| model | ' + ' | '.join(f'fold {f}' for f in range(5)) + ' |', '|---|' + '---|' * 5]
    for m in NAMES:
        for c in CONTROLS:
            s = folds_of(df, 't1', 'session', m, c)
            if len(s):
                out.append(f'| {NAMES[m]}{CONTROLS[c]} | ' + ' | '.join(f'{v:.3f}' for v in s) + ' |')
    return out


def by_session(df):
    """Target 1 per test session: the same session scored by a model from other sessions and from its own other blocks."""
    def across(model):
        q = df[(df.target == 't1') & (df.scheme == 'session') & (df.model == model) & (df.control == 'real')]
        v = [t.split(':') for r in q.by_session for t in r.split(';')]
        return pd.DataFrame(v, columns=['s', 'v']).astype({'v': float}).groupby('s').v.mean()
    col = {'(a), session folds': across('total_activity'), '(b), session folds': across('trial_time')}
    for m in CEILINGS:
        col[f'{NAMES[m]}, session folds'], col[f'{NAMES[m]}, block folds'] = across(m), folds_of(df, 't1', 'block', m)
    t = pd.DataFrame(col)
    out = ['| session | ' + ' | '.join(t) + ' |', '|---|' + '---|' * t.shape[1]]
    return out + [f'| {s[4:]} | ' + ' | '.join(f'{v:.3f}' for v in r) + ' |' for s, r in zip(t.index, t.values)]


def mb(v):
    return 'not recorded' if v != v else f'{v:.0f}'


def summary(df, res):
    h = h1(df)
    a = folds_of(df, 't1', 'session', 'total_activity').mean()
    out = ['# W9 Day 3: baselines, supervised ceilings and controls on the Willett recordings', '',
           'Written by `scripts/w9_baselines_summary.py` from `results.csv`. Specification: `progress/week9/T20_willett_brief.md` with its '
           'amendments. No label-free unit has been run. Scores are balanced accuracy on held-out bins.', '', '## H1', '',
           '| | statement | threshold | measured | verdict |', '|---|---|---|---|---|',
           f'| H1 | Supervised ceiling on target 1, session folds, is high; circular-shift control is at chance | bacc >= {H1_MIN:.2f}; control '
           f'within {H1_TOL} of 0.50 | {NAMES[h["model"]]} {h["ceiling"]:.3f}; control '
           + ', '.join(f'{NAMES[m]} {v:.3f}' for m, v in h['control'].items()) + f' | **{"holds" if h["holds"] else "fails"}** |', '',
           'The ceiling is the better of the two supervised models, a rule fixed in `scripts/w9_baselines.py` before the first run.', '',
           '## What H2 needs on session folds', '',
           f'H2 needs (a) + {H2_FLOOR} and the ceiling - {H2_CEIL}. The brief does not say which supervised model is the ceiling.', '',
           '| ceiling | its score | ceiling - 0.12 | (a) + 0.05 | H2 bar |', '|---|---|---|---|---|']
    for m in CEILINGS:
        c = folds_of(df, 't1', 'session', m).mean()
        out.append(f'| {NAMES[m]}{" (the rule above)" if m == h["model"] else ""} | {c:.3f} | {c - H2_CEIL:.3f} | {a + H2_FLOOR:.3f} | '
                   f'{max(a + H2_FLOOR, c - H2_CEIL):.3f} |')
    out.append('')
    for t, title in TITLES:
        out += [f'## {title}', '']
        if t.startswith('t4'):
            out += ['Chance is 1/51 = 0.020. One session, so block folds only.', '']
        for s in SCHEMES:
            if ((df.target == t) & (df.scheme == s)).any():
                out += [f'### {SCHEMES[s].capitalize()}', '', *table(df, t, s), '']
        if t == 't1':
            out += ['### Per session fold (mean over seeds)', '', *per_fold(df), '', '### Per test session', '', *by_session(df), '']
    if res is not None:
        out += ['## Resources', '', '| part | units | wall, min | GPU reserved, MB | CPU peak, MB |', '|---|---|---|---|---|']
        out += [f'| {r.part} | {r.units} | {r.wall_s / 60:.1f} | {mb(r.gpu_reserved_mb)} | {mb(r.cpu_maxrss_mb)} |' for r in res.itertuples()]
        out += [f'| **sum of processes** | {res.units.sum()} | {res.wall_s.sum() / 60:.1f} | | |', '',
                'Parts named `_0of3` and so on ran at the same time, so the elapsed time is shorter than the sum.', '']
    return '\n'.join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--from-csv', action='store_true')
    a = ap.parse_args()
    FIG.mkdir(parents=True, exist_ok=True)
    if not a.from_csv:
        collect().to_csv(FIG / 'results.csv', index=False, float_format='%.6g')
    df = pd.read_csv(FIG / 'results.csv', keep_default_na=False, na_values={'bacc': ['']})
    (FIG / 'summary.md').write_text(summary(df, pd.read_csv(RES) if RES.exists() else None))
    print(FIG / 'summary.md')


if __name__ == '__main__':
    main()
