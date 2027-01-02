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
             The adjusted mutual information beside it was added after the first numbers and decides nothing.
  ECE        per unit, then averaged like the scores. 0.05 is H5's bound; H5 itself is for the fresh sessions, so no verdict.
Added after the first label-free numbers, outside every verdict: the 10-bin logistic of scripts/w9_window_reference.py and the
trial-shuffle control (each channel from another trial at the same time within the trial).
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
REFERENCE = ROOT / 'results' / 'w9' / 'labelfree' / 'reference'
RES = ROOT / 'results' / 'w9' / 'labelfree' / 'resources.csv'
FIG = ROOT / 'results' / 'figures' / 'w9' / 'labelfree'
LF = ('margin', 'seed', 'stab', 'meanrank')
CONF = {'prob': 'p(state), km_val', 'margin': 'margin', 'seed': 'seed agreement', 'stab': 'temporal stability', 'meanrank': 'mean rank'}
H6_MIN = 0.60
K = 16
LIMIT = 10000                                                  # CEBRA's iteration limit in the fixed method
CONTROL = {'real': '', 'surrogate': ', surrogate', 'trial_shuffle': ', trial shuffle'}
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
                       preparing_clusters=h['map'].count(0), **{f'{i}_{k}': v for i in ('mi', 'ami') for k, v in r[i].items()},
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
    for p in sorted(REFERENCE.glob('f*.json')):
        r = json.loads(p.read_text())
        rows.append(dict({k: r[k] for k in KEY}, bacc=r['bacc'], recall0=r['recall0'], recall1=r['recall1'], n_test=r['n0'] + r['n1'],
                         window_C=r['info']['C'], by_session=';'.join(f'{k}:{v:.4f}' for k, v in r['by_session'].items())))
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
    if len(per(df, target, scheme, 'trial_shuffle')):
        rows.append(['label-free, trial shuffle (added after the first numbers)', *msr(per(df, target, scheme, 'trial_shuffle'))])
    for m, n in S3.NAMES.items():
        s = per(d3, target, scheme, model=m)
        if len(s):
            rows.append([f'{n} (Day 3)', *msr(s)])
    s = per(df, target, scheme, model='logistic_window')
    if len(s):
        rows.append(['L2 logistic on 10 bins, 0.6 s (added after the first numbers)', *msr(s)])
    return table(rows, ['model', 'balanced accuracy', f'SD over {unit}', 'range'])


def folds(df, d3, target, scheme):
    rows = [['label-free', *(f'{v:.3f}' for v in per(df, target, scheme))]]
    q = df[(df.target == target) & (df.scheme == scheme) & (df.control == 'real') & (df.model == 'label_free')]
    rows += [[f'label-free, seed {s}', *(f'{v:.3f}' for v in g.sort_values('fold').bacc)] for s, g in q.groupby('seed')]
    if len(per(df, target, scheme, 'surrogate')):
        rows.append(['label-free, surrogate', *(f'{v:.3f}' for v in per(df, target, scheme, 'surrogate'))])
    if len(per(df, target, scheme, 'trial_shuffle')):
        rows.append(['label-free, trial shuffle (added)', *(f'{v:.3f}' for v in per(df, target, scheme, 'trial_shuffle'))])
    for m in ('total_activity', *S3.CEILINGS):
        s = per(d3, target, scheme, model=m)
        if len(s):
            rows.append([f'{S3.NAMES[m]} (Day 3)', *(f'{v:.3f}' for v in s)])
    s = per(df, target, scheme, model='logistic_window')
    if len(s):
        rows.append(['L2 logistic on 10 bins (added)', *(f'{v:.3f}' for v in s)])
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


def follows(df):
    g = lambda k: per(df, 't1', 'session', col=k).mean()  # noqa: E731
    return table([[n, *(f'{g(f"{i}_{k}_{w}"):.3f}' for i in ('mi', 'ami') for w in ('train', 'test'))]
                  for n, k in (('cluster and session', 'session'), ('cluster and state', 'state'))],
                 ['', 'MI, training bins (the rule), nats', 'MI, test bins, nats', 'adjusted MI, training bins', 'adjusted MI, test bins'])


def iterations(df):
    q = df[df.model == 'label_free']
    out = []
    for (t, s, c), g in q.groupby(['target', 'scheme', 'control']):
        b = g.es_best_it
        out.append([f'target {t[1]}, {S3.SCHEMES[s]}{CONTROL[c]}', str(len(g)), str(int((g.es_stop_it < LIMIT).sum())),
                    f'{b.min():.0f}', f'{b.median():.0f}', f'{b.max():.0f}', str(int((b == LIMIT).sum()))])
    return table(out, ['units', 'number', 'stopped early', 'lowest best iteration', 'median', 'highest', f'best at the limit of {LIMIT:,}'])


def best_per_unit(df):
    q = df[(df.model == 'label_free') & (df.scheme != 'block')]
    return table([[f'target {t[1]}, {S3.SCHEMES[s]}{CONTROL[c]}, seed {k}', *(f'{v:.0f}' for v in g.sort_values('fold').es_best_it)]
                  for (t, s, c, k), g in q.groupby(['target', 'scheme', 'control', 'seed'])], ['best iteration', *(f'fold {f}' for f in range(5))])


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


def one_name(df):
    """Number of surrogate units in which all clusters carry the same name, and of all surrogate units."""
    q = df[(df.target == 't1') & (df.control == 'surrogate')].preparing_clusters
    return int(q.isin((0, K)).sum()), len(q)


def h3_notes(df):
    n, of = one_name(df)
    out = [f'**What H3 shows.** The surrogate breaks the cross-channel structure, but also the alignment between activity and labels. In {n} of {of} '
           f'surrogate units all {K} clusters get the same name, which forces a score of 0.500. H3 therefore rules out that the pipeline itself produces the '
           'score; it does not show that the cross-channel structure is needed.']
    s = per(df, 't1', 'session', 'trial_shuffle')
    if len(s):
        r = per(df, 't1', 'session')
        out += ['', f'**Trial-shuffle control, outside the H3 verdict** (added after the first numbers). Each channel takes its activity from a different trial of '
                'the same block at the same time within the trial, counted from the trial start during the delay and from the go cue afterwards. This keeps the '
                'trial timing and the average response of every channel, and breaks what the channels share within a single trial. Label-free score: '
                f'{s.mean():.3f} (SD {s.std(ddof=1):.3f}) against {r.mean():.3f} on the real recording; real - shuffled {(r - s).mean():+.3f} on average, '
                f'{(r - s).min():+.3f} to {(r - s).max():+.3f} over folds.']
    return out


def never_stopped(df):
    q = df[(df.model == 'label_free') & (df.scheme == 'session') & df.control.isin(('real', 'surrogate'))]
    if (q.es_stop_it < LIMIT).any():
        raise ValueError('a session-fold unit stopped early; reword the sentence')
    return (f'No session-fold unit stopped early: all {len(q)} (real and surrogate) ran to {LIMIT:,} iterations, with the best iteration at '
            f'{q.es_best_it.min():,.0f} or later. This deviates from the brief\'s word "early-stopped".')


def summary(df, d3, res):
    s2, b2, g3, g6, mi = h2(df, d3, 'session'), h2(df, d3, 'block'), h3(df), h6(df, d3), sessions_check(df)
    out = ['# W9 Day 4: label-free recovery and calibration on the Willett recordings', '',
           'Written by `scripts/w9_labelfree_summary.py` from `results.csv`. Specification: `progress/week9/T20_willett_brief.md` with Amendments 1 to 3. '
           'Development sessions only; the fresh sessions are untouched. Scores are balanced accuracy on held-out bins.', '', '## Verdicts', '']
    rows = [['H2, session folds (the verdict)', f'>= {s2["bar"][s2["main"]]:.3f} (biGRU ceiling)', f'{s2["got"]:.3f}', word(s2['holds'])],
            ['H2, block folds', f'>= {b2["bar"][b2["main"]]:.3f} (biGRU ceiling)', f'{b2["got"]:.3f}', word(b2['holds'])],
            ['secondary: logistic bar, session folds', f'>= {s2["bar"]["logistic"]:.3f}', f'{s2["got"]:.3f}', 'reached' if s2['secondary'] else 'not reached'],
            ['secondary: logistic bar, block folds', f'>= {b2["bar"]["logistic"]:.3f}', f'{b2["got"]:.3f}', 'reached' if b2['secondary'] else 'not reached'],
            ['H3, 128-channel rung only', f'real - surrogate > 1 fold SD ({g3["sd"]:.3f})', f'{g3["real"]:.3f} - {g3["surrogate"]:.3f} = {g3["gap"]:.3f}', word(g3['holds']) + ' (artefact check only, see below)'],
            ['H6, rest vs word, day folds', f'>= {H6_MIN:.2f}', f'{g6["got"]:.3f}', word(g6['holds'])],
            ['secondary: (a) + 0.05, set after Day 3', f'>= {g6["second"]:.3f}', f'{g6["got"]:.3f}', 'reached' if g6['secondary'] else 'not reached'],
            ['check: clusters do not follow the session', 'MI(cluster, session) < MI(cluster, state)', f'{mi["session"]:.3f} vs {mi["state"]:.3f} nats', word(mi['holds'])]]
    out += table(rows, ['hypothesis', 'bar', 'measured', 'verdict'])
    out += ['', *h3_notes(df), '', '![recovery](recovery.png)', '', '### Cluster-follows-session check', '', 'The verdict above uses the rule as the brief words it. The adjusted values were added after the first numbers '
            'and decide nothing; whether they replace the rule is for the owner. Two states allow at most 0.69 nats; 15 or 16 training sessions allow up to 2.7.',
            '', *follows(df), '', '## Target 1: preparing vs speaking', '', '### Session folds', '', *scores(df, d3, 't1', 'session', 'folds'), '', *folds(df, d3, 't1', 'session'), '',
            '### Block folds', '', *scores(df, d3, 't1', 'block', 'sessions'), '', '### Per session', '', *by_session(df, d3), '',
            '## Target 2: rest vs word, diagnostic day folds', '', *scores(df, d3, 't2', 'day', 'folds'), '', *folds(df, d3, 't2', 'day'), '',
            '## Confidence, target 1', '', '![confidence](confidence.png)', '', 'p(state) grades its own best guess, with temperature and conformal threshold from the validation blocks (`km_val`). The other four '
            'use no label and grade the named clusters.', '', *calibration(df), '', '### Session folds', '', *confidence(df, 'session'), '', '### Block folds', '',
            *confidence(df, 'block'), '', '## Early stopping', '', 'The brief says "early-stopped". The fixed method checks the validation loss every 250 iterations, stops after '
            f'2,000 without improvement, and ends at {LIMIT:,} in any case. The network with the best validation loss is used. Best iterations of the block-fold units are in '
            '`results.csv` (`es_best_it`).', '', never_stopped(df), '', *iterations(df), '', *best_per_unit(df), '', '## Resources', '',
            *table([[r.part, str(r.units), f'{r.wall_s / 60:.1f}', S3.mb(r.gpu_reserved_mb), S3.mb(r.cpu_maxrss_mb)] for r in res.itertuples()]
                   + [['**sum of processes**', '', f'{res.wall_s.sum() / 60:.1f}', '', '']], ['part', 'units', 'wall, min', 'GPU reserved, MB', 'CPU peak, MB']), '']
    return '\n'.join(out)


# ---------------------------------------------------------------- figures
INK, INK2, GRID = '#191919', '#666666', '#e4e4e4'
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = '#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac'


def _axes(ax):
    for s in ('top', 'right', 'left'):
        ax.spines[s].set_visible(False)
    ax.spines['bottom'].set_color(GRID)
    ax.tick_params(length=0, colors=INK2, labelsize=9)
    ax.set_axisbelow(True)


def figure_recovery(df, d3):
    """One dot per fold (per session on block folds), the mean as a bar and number; the bars of H2 and H6 as dashed lines."""
    import matplotlib.pyplot as plt
    panels = [('t1', 'session', 'Preparing vs speaking, session folds', 'H2 bar', h2(df, d3, 'session')['bar']['gru_bi'], 'fold'),
              ('t1', 'block', 'Preparing vs speaking, block folds', 'H2 bar', h2(df, d3, 'block')['bar']['gru_bi'], 'session'),
              ('t2', 'day', 'Rest vs word, diagnostic day folds', 'H6 bar', H6_MIN, 'fold')]
    want = [(df, 'label_free', 'real', 'label-free', BLUE), (df, 'label_free', 'surrogate', 'label-free, surrogate', ORANGE),
            (df, 'label_free', 'trial_shuffle', 'label-free, trial shuffle*', AQUA),
            (d3, 'total_activity', 'real', '(a) total activity', '#8a8a8a'), (d3, 'logistic', 'real', 'logistic, 1 bin', '#8a8a8a'),
            (df, 'logistic_window', 'real', 'logistic, 10 bins*', '#8a8a8a'), (d3, 'gru_bi', 'real', 'biGRU', '#8a8a8a')]
    rows = [[(n, c, s) for t, m, k, n, c in want if len(s := per(t, a, b, k, model=m))] for a, b, *_ in panels]
    fig, axs = plt.subplots(3, 1, figsize=(8, 7.6), sharex=True, gridspec_kw=dict(height_ratios=[len(r) + 1 for r in rows], hspace=0.42))
    for ax, (_, _, title, bar, at, dot), r in zip(axs, panels, rows):
        _axes(ax)
        ax.grid(axis='x', color=GRID, lw=1)
        for i, (n, c, s) in enumerate(r):
            ax.scatter(s, [i] * len(s), s=46, color=c, alpha=0.55, edgecolor='white', lw=1.2, zorder=3)
            ax.plot([s.mean()] * 2, [i - 0.3, i + 0.3], color=INK, lw=2, zorder=4)
            ax.text(1.03, i, f'{s.mean():.3f}', va='center', fontsize=9.5, color=INK, fontweight='bold' if i == 0 else 'normal')
        ax.plot([at, at], [-0.5, len(r) - 0.5], color=INK2, lw=1.5, ls=(0, (6, 4)), zorder=2)
        ax.text(at, -0.62, f'{bar} {at:.3f}' if at != H6_MIN else f'{bar} {at:.2f}', ha='center', va='bottom', fontsize=8.5, color=INK2)
        ax.set_yticks(range(len(r)), [n for n, *_ in r], color=INK)
        ax.set_ylim(len(r) - 0.5, -1.15)
        ax.set_title(f'{title} (one dot per {dot})', loc='left', fontsize=10.5, color=INK, pad=6)
    axs[0].set_xlim(0.44, 1.02)
    axs[-1].set_xlabel('balanced accuracy on held-out bins (black line and number: mean; chance 0.5)', color=INK2, fontsize=9)
    fig.text(0.01, 0.005, '* added after the first label-free numbers; outside every verdict', fontsize=8, color=INK2)
    fig.savefig(FIG / 'recovery.png', dpi=160, bbox_inches='tight', facecolor='white')


def figure_confidence(rel, rc):
    import matplotlib.pyplot as plt
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.4), gridspec_kw=dict(wspace=0.25))
    for ax in (a, b):
        _axes(ax)
        ax.grid(color=GRID, lw=1)
    a.plot([0.5, 1], [0.5, 1], color=INK2, lw=1.5, ls=(0, (6, 4)))
    a.text(0.99, 0.52, 'dashed: perfect calibration', fontsize=8.5, color=INK2, ha='right')
    for scheme, control, c, n in (('session', 'real', BLUE, 'session folds'), ('block', 'real', AQUA, 'block folds'), ('session', 'surrogate', ORANGE, 'surrogate, session folds')):
        q = rel[(rel.scheme == scheme) & (rel.control == control)]
        if len(q):
            a.plot(q.conf / q.n, q.correct / q.n, '-o', color=c, lw=2, ms=7, mec='white', mew=1.2, label=n)
    a.set_xlabel('confidence p(state), bins pooled over units', color=INK2, fontsize=9)
    a.set_ylabel('share of right guesses', color=INK2, fontsize=9)
    a.set_title('Calibration', loc='left', fontsize=10.5, color=INK)
    a.legend(frameon=False, fontsize=9, loc='upper left')
    for (k, n), c in zip(CONF.items(), (BLUE, ORANGE, AQUA, YELLOW, MAGENTA)):
        q = rc[(rc.scheme == 'session') & (rc.control == 'real') & (rc.conf == k)]
        b.plot(100 * q['cov'], q.acc, color=c, lw=2, label=n)
    b.set_xlim(100, 5)
    b.set_xlabel('most confident share of bins kept, %', color=INK2, fontsize=9)
    b.set_ylabel('accuracy', color=INK2, fontsize=9)
    b.set_title('Dropping unsure bins, session folds', loc='left', fontsize=10.5, color=INK)
    b.legend(frameon=False, fontsize=9, loc='lower right')
    fig.savefig(FIG / 'confidence.png', dpi=160, bbox_inches='tight', facecolor='white')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--from-csv', action='store_true')
    a = ap.parse_args()
    FIG.mkdir(parents=True, exist_ok=True)
    if not a.from_csv:
        collect()
    df, d3 = load()
    (FIG / 'summary.md').write_text(summary(df, d3, pd.read_csv(RES)))
    figure_recovery(df, d3)
    figure_confidence(pd.read_csv(FIG / 'reliability.csv'), pd.read_csv(FIG / 'risk_coverage.csv'))
    print(FIG / 'summary.md')


if __name__ == '__main__':
    main()
