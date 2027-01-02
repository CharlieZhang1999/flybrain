#!/usr/bin/env python
"""W9 T20 Day 4 summary. Unit JSONs of scripts/w9_labelfree_score.py -> results.csv (one row per unit), reliability.csv and
risk_coverage.csv -> summary.md in results/figures/w9/labelfree/. Every number in summary.md comes from these files, the
Day 3 results.csv and resources.csv.

  python scripts/w9_labelfree_summary.py              both steps
  python scripts/w9_labelfree_summary.py --from-csv   summary.md from the committed csv files

Rules fixed before the first label-free run:
  averages   seeds first, then folds (SD over folds); on block folds seeds, folds of a session, sessions (SD over sessions).
  H2         verdict against max((a) + 0.05, biGRU - 0.12), the Day 3 means, on session folds. The same on block folds tells
             drift from non-transfer (brief). The logistic bar is secondary.
  H3         128-channel rung, session folds: mean real - mean surrogate > the larger of the two SDs over folds.
  H6         verdict at 0.60; secondary bar (a) + 0.05 of Day 3.
  sessions   cluster-follows-session check: mutual information of cluster and session below that of cluster and state, on the
             scored training bins of the session folds.
  ECE        per unit, then averaged like the scores. 0.05 is H5's bound; H5 itself is for the fresh sessions, so no verdict.
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import w9_baselines_summary as S3  # noqa: E402

UNITS = ROOT / 'results' / 'w9' / 'labelfree' / 'units'
RES = ROOT / 'results' / 'w9' / 'labelfree' / 'resources.csv'
FIG = ROOT / 'results' / 'figures' / 'w9' / 'labelfree'
LF = ('margin', 'seed', 'stab', 'meanrank')
CONF = {'prob': 'p(state), km_val', 'margin': 'margin', 'seed': 'seed agreement', 'stab': 'temporal stability', 'meanrank': 'mean rank'}
H6_MIN = 0.60
KEY = ['target', 'scheme', 'unit', 'fold', 'model', 'control', 'seed']


# ---------------------------------------------------------------- units -> csv
def collect():
    rows, rel, rc = [], [], []
    for p in sorted(UNITS.glob('*.json')):
        r = json.loads(p.read_text())
        key = dict({k: r[k] for k in KEY if k != 'model'}, model='label_free')
        row = dict(key, es_best_it=r['es_best_it'], es_stop_it=r['es_stop_it'], cebra_s=r['cebra_s'], kmeans_s=r['kmeans_s'])
        if r['target'] == 't2':
            q = r['rest_word']
            row.update(bacc=q['bacc'], bacc_pooled=q['bacc_pooled'], bacc_train=q['bacc_train'], base_rate=q['base_rate'],
                       rest_clusters=q['map'].count(0))
        else:
            h, q = r['hard'], r['prob']
            row.update(bacc=h['bacc'], recall0=h['recall'][0], recall1=h['recall'][1], acc=h['acc'], bacc_train=h['bacc_train'], n_test=h['n_test'],
                       preparing_clusters=h['map'].count(0), **{f'mi_{k}': v for k, v in r['mi'].items()},
                       **{f'prob_{k}': q[k] for k in ('T', 'ece', 'mean_conf', 'acc', 'bacc', 'brier', 'auroc', 'coverage', 'set_size')},
                       by_session=';'.join(f'{k}:{v:.4f}' for k, v in h['by_session'].items()))
            for name, c in dict(r['lf'], prob=q).items():
                row[f'{name}_auroc'] = c['auroc']
                for cov, v in c['rc']['at'].items():
                    row[f'{name}_acc{round(100 * float(cov))}'] = v['acc']
                rc += [dict(key, conf=name, cov=v['cov'], acc=v['acc']) for v in c['rc']['curve']]
            t = q['reliability']
            rel += [dict(key, bin=i, n=int(n), conf=c, correct=a) for i, (n, c, a) in enumerate(zip(t['n'], t['conf'], t['acc'])) if n]
        rows.append(row)
    if not rows:
        sys.exit(f'no units in {UNITS}')
    for name, t in (('results', pd.DataFrame(rows).sort_values(KEY)), ('reliability', pd.DataFrame(rel)), ('risk_coverage', pd.DataFrame(rc))):
        if name != 'results':                                                         # pooled over units: small files
            by = ['target', 'scheme', 'control'] + (['bin'] if name == 'reliability' else ['conf', 'cov'])
            t = t.groupby(by, as_index=False)[['n', 'conf', 'correct'] if name == 'reliability' else ['acc']].agg('sum' if name == 'reliability' else 'mean')
        else:
            t = t[KEY + ['bacc'] + [c for c in t if c not in KEY + ['bacc']]]
        t.to_csv(FIG / f'{name}.csv', index=False, float_format='%.6g')


def load():
    return pd.read_csv(FIG / 'results.csv'), pd.read_csv(S3.FIG / 'results.csv', keep_default_na=False, na_values={'bacc': ['']})


# ---------------------------------------------------------------- verdicts
def per(df, target, scheme, control='real', col='bacc', model='label_free'):
    """Scores after averaging seeds: per fold, or per session on block folds."""
    q = df[(df.target == target) & (df.scheme == scheme) & (df.control == control) & (df.model == model)]
    s = q.groupby(['unit', 'fold'])[col].mean()
    return s.groupby('unit' if q.unit.nunique() > 1 else 'fold').mean()


def h2(df, d3, scheme):
    a = per(d3, 't1', scheme, model='total_activity').mean()
    ceil = {m: per(d3, 't1', scheme, model=m).mean() for m in S3.CEILINGS}
    bar = {m: max(a + S3.H2_FLOOR, c - S3.H2_CEIL) for m, c in ceil.items()}
    got = per(df, 't1', scheme).mean()
    main = max(ceil, key=ceil.get)
    return dict(a=a, ceiling=ceil, bar=bar, main=main, got=got, holds=bool(got >= bar[main]), secondary=bool(got >= bar['logistic']))


def h3(df):
    r, s = per(df, 't1', 'session'), per(df, 't1', 'session', 'surrogate')
    sd = max(r.std(ddof=1), s.std(ddof=1))
    return dict(real=r.mean(), surrogate=s.mean(), gap=r.mean() - s.mean(), sd=sd, holds=bool(r.mean() - s.mean() > sd), min_gap=(r - s).min())


def h6(df, d3):
    got, a = per(df, 't2', 'day').mean(), per(d3, 't2', 'day', model='total_activity').mean()
    return dict(got=got, a=a, second=a + S3.H2_FLOOR, holds=bool(got >= H6_MIN), secondary=bool(got >= a + S3.H2_FLOOR))


def sessions_check(df):
    st, se = per(df, 't1', 'session', col='mi_state_train').mean(), per(df, 't1', 'session', col='mi_session_train').mean()
    return dict(state=st, session=se, holds=bool(se < st))


# ---------------------------------------------------------------- summary.md
def word(ok):
    return '**holds**' if ok else '**fails**'


def table(rows, head):
    return ['| ' + ' | '.join(head) + ' |', '|' + '---|' * len(head)] + ['| ' + ' | '.join(r) + ' |' for r in rows]


def msr(s):
    return [f'{s.mean():.3f}', f'{s.std(ddof=1):.3f}', f'{s.min():.3f} to {s.max():.3f}']


def scores(df, d3, target, scheme, unit):
    rows = [['**label-free, CEBRA + k-means 16**', *msr(per(df, target, scheme))]]
    if len(per(df, target, scheme, 'surrogate')):
        rows.append(['label-free, surrogate recording', *msr(per(df, target, scheme, 'surrogate'))])
    for m, n in S3.NAMES.items():
        s = per(d3, target, scheme, model=m)
        if len(s):
            rows.append([f'{n} (Day 3)', *msr(s)])
    return table(rows, ['model', 'balanced accuracy', f'SD over {unit}', 'range'])


def folds(df, d3, target, scheme):
    rows = [['label-free', *(f'{v:.3f}' for v in per(df, target, scheme))]]
    q = df[(df.target == target) & (df.scheme == scheme) & (df.control == 'real')]
    rows += [[f'label-free, seed {s}', *(f'{v:.3f}' for v in g.sort_values('fold').bacc)] for s, g in q.groupby('seed')]
    if len(per(df, target, scheme, 'surrogate')):
        rows.append(['label-free, surrogate', *(f'{v:.3f}' for v in per(df, target, scheme, 'surrogate'))])
    for m in ('total_activity', *S3.CEILINGS):
        s = per(d3, target, scheme, model=m)
        if len(s):
            rows.append([f'{S3.NAMES[m]} (Day 3)', *(f'{v:.3f}' for v in s)])
    return table(rows, ['model', *(f'fold {f}' for f in range(5))])


def by_session(df, d3):
    def across(t, model):
        q = t[(t.target == 't1') & (t.scheme == 'session') & (t.model == model) & (t.control == 'real')]
        v = [x.split(':') for r in q.by_session for x in r.split(';')]
        return pd.DataFrame(v, columns=['s', 'v']).astype({'v': float}).groupby('s').v.mean()
    t = pd.DataFrame({'label-free, session folds': across(df, 'label_free'), 'label-free, block folds': per(df, 't1', 'block'),
                      '(a), session folds': across(d3, 'total_activity'), 'logistic, session folds': across(d3, 'logistic'),
                      'logistic, block folds': per(d3, 't1', 'block', model='logistic')})
    return table([[s[4:], *(f'{v:.3f}' for v in r)] for s, r in zip(t.index, t.values)], ['session', *t])


def confidence(df, scheme, control='real'):
    rows = []
    for c, n in CONF.items():
        g = lambda k: per(df, 't1', scheme, control, k).mean()  # noqa: B023,E731
        rows.append([n, f'{g(f"{c}_auroc"):.3f}', *(f'{g(f"{c}_acc{p}"):.3f}' for p in (100, 80, 50))])
    return table(rows, ['confidence', 'AUROC, right vs wrong', 'accuracy, all bins', 'most confident 80 %', 'most confident 50 %'])


def calibration(df):
    rows = []
    for scheme, control in (('session', 'real'), ('session', 'surrogate'), ('block', 'real')):
        g = lambda k: per(df, 't1', scheme, control, f'prob_{k}')  # noqa: B023,E731
        if len(g('ece')):
            rows.append([f'{S3.SCHEMES[scheme]}{", surrogate" if control != "real" else ""}', f'{g("ece").mean():.3f} ± {g("ece").std(ddof=1):.3f}',
                         *(f'{g(k).mean():.3f}' for k in ('mean_conf', 'acc')), f'{(g("mean_conf") - g("acc")).mean():+.3f}',
                         *(f'{g(k).mean():.3f}' for k in ('brier', 'coverage', 'set_size'))])
    return table(rows, ['folds', 'ECE', 'mean confidence', 'accuracy', 'confidence - accuracy', 'Brier', 'conformal coverage (target 0.90)', 'set size'])


def summary(df, d3, res):
    s2, b2, g3, g6, mi = h2(df, d3, 'session'), h2(df, d3, 'block'), h3(df), h6(df, d3), sessions_check(df)
    out = ['# W9 Day 4: label-free recovery and calibration on the Willett recordings', '',
           'Written by `scripts/w9_labelfree_summary.py` from `results.csv`. Specification: `progress/week9/T20_willett_brief.md` with Amendments 1 to 3. '
           'Development sessions only; the fresh sessions are untouched. Scores are balanced accuracy on held-out bins.', '', '## Verdicts', '']
    rows = [['H2, session folds (the verdict)', f'>= {s2["bar"][s2["main"]]:.3f} (biGRU ceiling)', f'{s2["got"]:.3f}', word(s2['holds'])],
            ['H2, block folds', f'>= {b2["bar"][b2["main"]]:.3f} (biGRU ceiling)', f'{b2["got"]:.3f}', word(b2['holds'])],
            ['secondary: logistic bar, session folds', f'>= {s2["bar"]["logistic"]:.3f}', f'{s2["got"]:.3f}', 'reached' if s2['secondary'] else 'not reached'],
            ['secondary: logistic bar, block folds', f'>= {b2["bar"]["logistic"]:.3f}', f'{b2["got"]:.3f}', 'reached' if b2['secondary'] else 'not reached'],
            ['H3, 128-channel rung only', f'real - surrogate > 1 fold SD ({g3["sd"]:.3f})', f'{g3["real"]:.3f} - {g3["surrogate"]:.3f} = {g3["gap"]:.3f}', word(g3['holds'])],
            ['H6, rest vs word, day folds', f'>= {H6_MIN:.2f}', f'{g6["got"]:.3f}', word(g6['holds'])],
            ['secondary: (a) + 0.05, set after Day 3', f'>= {g6["second"]:.3f}', f'{g6["got"]:.3f}', 'reached' if g6['secondary'] else 'not reached'],
            ['check: clusters do not follow the session', 'MI(cluster, session) < MI(cluster, state)', f'{mi["session"]:.3f} vs {mi["state"]:.3f} nats', word(mi['holds'])]]
    out += table(rows, ['hypothesis', 'bar', 'measured', 'verdict'])
    out += ['', '## Target 1: preparing vs speaking', '', '### Session folds', '', *scores(df, d3, 't1', 'session', 'folds'), '', *folds(df, d3, 't1', 'session'), '',
            '### Block folds', '', *scores(df, d3, 't1', 'block', 'sessions'), '', '### Per session', '', *by_session(df, d3), '',
            '## Target 2: rest vs word, diagnostic day folds', '', *scores(df, d3, 't2', 'day', 'folds'), '', *folds(df, d3, 't2', 'day'), '',
            '## Confidence, target 1', '', 'p(state) grades its own best guess, with temperature and conformal threshold from the validation blocks (`km_val`). The other four '
            'use no label and grade the named clusters.', '', *calibration(df), '', '### Session folds', '', *confidence(df, 'session'), '', '### Block folds', '',
            *confidence(df, 'block'), '', '## Resources', '',
            *table([[r.part, str(r.units), f'{r.wall_s / 60:.1f}', S3.mb(r.gpu_reserved_mb), S3.mb(r.cpu_maxrss_mb)] for r in res.itertuples()]
                   + [['**sum of processes**', str(res.units.sum()), f'{res.wall_s.sum() / 60:.1f}', '', '']], ['part', 'units', 'wall, min', 'GPU reserved, MB', 'CPU peak, MB']), '']
    return '\n'.join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--from-csv', action='store_true')
    a = ap.parse_args()
    FIG.mkdir(parents=True, exist_ok=True)
    if not a.from_csv:
        collect()
    df, d3 = load()
    (FIG / 'summary.md').write_text(summary(df, d3, pd.read_csv(RES)))
    print(FIG / 'summary.md')


if __name__ == '__main__':
    main()
