#!/usr/bin/env python
"""W9 T20 Day 5 summary: units of the ladder + the 128-channel rung of Days 3 and 4 -> results.csv -> summary.md and ladder.png
in results/figures/w9/ladder/. Every number in summary.md comes from results.csv and resources.csv.

  python scripts/w9_ladder_summary.py [--from-csv]

Rules fixed before the first run of the ladder:
  averages   seeds (= draws on the channel rungs) first, then folds; SD over the 5 folds.
  H3         every rung, 128 channels included: mean real - mean surrogate > the larger of the two SDs over folds.
  H4         label-free on 8 channels: bacc - 0.5 >= 30 % of (bacc on 128 channels - 0.5).
  H5         no verdict here; it is for the fresh sessions (Day 6). The development values are set beside its two bounds.
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import w9_baselines_summary as S3  # noqa: E402
from scripts import w9_labelfree_summary as S4  # noqa: E402

SRC = ROOT / 'results' / 'w9' / 'ladder'
FIG = ROOT / 'results' / 'figures' / 'w9' / 'ladder'
RUNGS = {'c128': '128 channels', 'c64': '64 channels', 'c16': '16 channels', 'c8': '8 channels', 'pooled': 'pooled, 2 arrays', 'eeg10': 'EEG-like, SNR 10',
         'eeg3': 'EEG-like, SNR 3', 'blood': 'blood-flow-like'}
KEY = ['rung', 'model', 'control', 'seed', 'fold']
H4_SHARE, H5_BOUND = 0.30, 0.05
PROB = ('ece', 'mean_conf', 'acc', 'auroc', 'coverage', 'set_size')
EST_MIN = dict(label_free=50, supervised=20)                   # minutes per rung, told to the coordinator before the first run
SLOW = 1.5


def collect():
    rows = []
    for p in sorted((SRC / 'units').glob('*.json')):
        r = json.loads(p.read_text())
        rows.append(dict(rung=r['unit'], model='label_free', control=r['control'], seed=r['seed'], fold=r['fold'], bacc=r['hard']['bacc'],
                         recall0=r['hard']['recall'][0], recall1=r['hard']['recall'][1], n_test=r['hard']['n_test'], preparing_clusters=r['hard']['map'].count(0),
                         **{f'prob_{k}': r['prob'][k] for k in PROB}, es_best_it=r['es_best_it'], es_stop_it=r['es_stop_it']))
    for p in sorted((SRC / 'supervised').glob('*.json')):
        r = json.loads(p.read_text())
        rows.append(dict(rung=r['unit'], **{k: r[k] for k in ('model', 'control', 'seed', 'fold', 'bacc', 'recall0', 'recall1')}, n_test=r['n0'] + r['n1']))
    d4, d3 = S4.load()
    for d, models in ((d4, ('label_free',)), (d3, S3.CEILINGS)):
        q = d[(d.target == 't1') & (d.scheme == 'session') & d.model.isin(models) & d.control.isin(('real', 'surrogate', 'shift'))]
        cols = [c for c in ('model', 'control', 'seed', 'fold', 'bacc', 'recall0', 'recall1', 'n_test', 'preparing_clusters', *(f'prob_{k}' for k in PROB),
                            'es_best_it', 'es_stop_it') if c in q]
        rows += q[cols].assign(rung='c128').to_dict('records')
    t = pd.DataFrame(rows)
    t['rung'] = pd.Categorical(t.rung, list(RUNGS))
    t.sort_values(KEY)[KEY + [c for c in t if c not in KEY]].to_csv(FIG / 'results.csv', index=False, float_format='%.6g')


def per(t, rung, model='label_free', control='real', col='bacc'):
    """One value per fold, seeds averaged."""
    return t[(t.rung == rung) & (t.model == model) & (t.control == control)].groupby('fold')[col].mean()


def h3(t):
    out = {}
    for r in RUNGS:
        a, b = per(t, r), per(t, r, control='surrogate')
        sd = max(a.std(ddof=1), b.std(ddof=1))
        out[r] = dict(real=a.mean(), surrogate=b.mean(), gap=a.mean() - b.mean(), sd=sd, holds=bool(a.mean() - b.mean() > sd))
    return out


def h4(t):
    top, low = per(t, 'c128').mean(), per(t, 'c8').mean()
    return dict(top=top, got=low, bar=0.5 + H4_SHARE * (top - 0.5), share=(low - 0.5) / (top - 0.5), holds=bool(low - 0.5 >= H4_SHARE * (top - 0.5)))


def calibration(t, rung):
    g = {k: per(t, rung, col=f'prob_{k}') for k in PROB}
    gap = (g['mean_conf'] - g['acc']).mean()
    return dict({k: v.mean() for k, v in g.items()}, gap=gap, ece_sd=g['ece'].std(ddof=1), inside=bool(g['ece'].mean() <= H5_BOUND and abs(gap) <= H5_BOUND))


def minutes(res):
    """{(rung, kind): minutes}"""
    out = {}
    for r in res.itertuples():
        rung, rest = r.part.split('_', 1)
        if rung in RUNGS:
            k = rung, 'supervised' if rest == 'supervised' else 'label_free'
            out[k] = out.get(k, 0) + r.wall_s / 60
    return out


def summary(t, res):
    g3, g4 = h3(t), h4(t)
    ms = lambda s: f'{s.mean():.3f} ± {s.std(ddof=1):.3f}' if len(s) else '-'  # noqa: E731
    bad = [RUNGS[r] for r, v in g3.items() if not v['holds']]
    top = g4['top'] - 0.5
    out = ['# W9 Day 5: the recording-quality ladder on the Willett recordings', '',
           'Written by `scripts/w9_ladder_summary.py` from `results.csv`. Specification: `progress/week9/T20_willett_brief.md`, section Ladder, with Amendment 4. '
           'Target 1 (preparing vs speaking), session folds, development sessions only; the fresh sessions are untouched. Scores are balanced accuracy on held-out '
           'samples, mean ± SD over 5 folds. The 128-channel rows are the units of Days 3 and 4.', '', '## Verdicts', '']
    out += S4.table([['H3, all rungs', 'real - surrogate > 1 fold SD on every rung', f'{sum(v["holds"] for v in g3.values())} of {len(g3)} rungs'
                      + (f'; fails on {", ".join(bad)}' if bad else ''), S4.word(not bad)],
                     ['H4, 8 channels', f'>= {g4["bar"]:.3f} (30 % of the 128-channel margin)', f'{g4["got"]:.3f} ({100 * g4["share"]:.0f} % of the margin)', S4.word(g4['holds'])],
                     ['H5, calibration', 'fresh sessions', 'development values below', 'no verdict before Day 6']], ['hypothesis', 'bar', 'measured', 'verdict'])
    n, of = S4.one_name(t.assign(target='t1'))
    out += ['', f'H3 is a check for artefacts of the pipeline: the surrogate also breaks the alignment between activity and labels, and in {n} of {of} surrogate units all '
            f'{S4.K} clusters get the same name, which forces 0.500.', '', '![ladder](ladder.png)', '', '## Scores', '']
    out += S4.table([[n, ms(per(t, r)), f'{100 * (per(t, r).mean() - 0.5) / top:.0f} %', ms(per(t, r, control='surrogate')), ms(per(t, r, 'logistic')), ms(per(t, r, 'gru_bi'))]
                     for r, n in RUNGS.items()], ['rung', 'label-free', 'share of the 128-channel margin', 'label-free, surrogate', 'logistic, 1 sample', 'biGRU'])
    out += ['', '### Label-free per fold', '', *S4.table([[n, *(f'{v:.3f}' for v in per(t, r))] for r, n in RUNGS.items()], ['rung', *(f'fold {f}' for f in range(5))]),
            '', '### Label-free per seed', '', 'On the channel rungs a seed is also a draw of channels.', '',
            *S4.table([[n, *(f'{v:.3f}' for v in t[(t.rung == r) & (t.model == 'label_free') & (t.control == 'real')].groupby('seed').bacc.mean())] for r, n in RUNGS.items()],
                      ['rung', 'seed 0', 'seed 1', 'seed 2']),
            '', '### Supervised controls', '', *S4.table([[n, *(ms(per(t, r, m, c)) for m, c in (('logistic', 'shift'), ('gru_bi', 'shift'), ('logistic', 'surrogate')))]
                                                          for r, n in RUNGS.items()], ['rung', 'logistic, shifted labels', 'biGRU, shifted labels', 'logistic, surrogate']),
            '', '### H3 per rung', '', *S4.table([[RUNGS[r], f'{v["real"]:.3f}', f'{v["surrogate"]:.3f}', f'{v["gap"]:.3f}', f'{v["sd"]:.3f}', S4.word(v['holds'])]
                                                  for r, v in g3.items()], ['rung', 'real', 'surrogate', 'gap', 'larger fold SD', '']),
            '', '## Calibration on the development sessions', '', f'p(state) with the `km_val` rule. H5 asks for ECE <= {H5_BOUND} and mean confidence within {H5_BOUND} of the accuracy, '
            'on the fresh sessions; the last column says whether the development values lie inside both bounds.', '']
    rows = []
    for r, n in RUNGS.items():
        c = calibration(t, r)
        rows.append([n, f'{c["ece"]:.3f} ± {c["ece_sd"]:.3f}', f'{c["mean_conf"]:.3f}', f'{c["acc"]:.3f}', f'{c["gap"]:+.3f}', f'{c["auroc"]:.3f}', f'{c["coverage"]:.3f}', 'yes' if c['inside'] else 'no'])
    out += S4.table(rows, ['rung', 'ECE', 'mean confidence', 'accuracy', 'confidence - accuracy', 'AUROC', 'conformal coverage (target 0.90)', 'inside both bounds'])
    rows = []
    for r, n in RUNGS.items():
        q = t[(t.rung == r) & (t.model == 'label_free') & (t.control == 'real')]
        rows.append([n, str(len(q)), str(int((q.es_stop_it < S4.LIMIT).sum())), f'{q.es_best_it.min():.0f} to {q.es_best_it.max():.0f}'])
    out += ['', '## Early stopping, real recordings', '', *S4.table(rows, ['rung', 'units', 'stopped early', 'best iteration']), '', '## Resources', '']
    m = minutes(res)
    out += S4.table([[n, *(f'{m.get((r, k), 0):.0f} (estimate {EST_MIN[k]}{", over 1.5 times" if m.get((r, k), 0) > SLOW * EST_MIN[k] else ""})' for k in EST_MIN)]
                     for r, n in RUNGS.items() if r != 'c128'], ['rung', 'label-free, min', 'supervised, min'])
    out += ['', f'Sum of all processes: {res.wall_s.sum() / 60:.0f} min. Highest GPU memory reserved {res.gpu_reserved_mb.max():.0f} MB, highest CPU memory {res.cpu_maxrss_mb.max():.0f} MB.', '']
    return '\n'.join(out)


def figure(t):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    S4._axes(ax)
    ax.grid(axis='y', color=S4.GRID, lw=1)
    lines = [('gru_bi', 'real', 'biGRU, supervised', '#8a8a8a', 'o'), ('logistic', 'real', 'logistic on 1 sample, supervised', S4.YELLOW, 's'),
             ('label_free', 'real', 'label-free', S4.BLUE, 'o'), ('label_free', 'surrogate', 'label-free, surrogate', S4.ORANGE, 'o')]
    groups = (('c128', 'c64', 'c16', 'c8'), ('pooled', 'eeg10', 'eeg3'), ('blood',))
    x = {r: i for i, r in enumerate(RUNGS)}
    for m, c, n, col, mk in lines:
        for j, g in enumerate(groups):
            v = [per(t, r, m, c) for r in g]
            if m == 'label_free' and c == 'real':
                for r, s in zip(g, v):
                    ax.scatter([x[r]] * len(s), s, s=22, color=col, alpha=0.35, lw=0, zorder=2)
            ax.plot([x[r] for r in g], [s.mean() for s in v], '-' + mk, color=col, lw=2, ms=8, mec='white', mew=1.2, label=n if j == 0 else None, zorder=3)
    bar = h4(t)['bar']
    ax.plot([x['c8'] - 0.35, x['c8'] + 0.35], [bar, bar], color=S4.INK2, lw=1.5, ls=(0, (4, 3)))
    ax.text(x['c8'] + 0.38, bar, f'H4 bar {bar:.3f}', va='center', fontsize=8.5, color=S4.INK2)
    ax.axhline(0.5, color=S4.INK2, lw=1)
    ax.text(len(RUNGS) - 0.55, 0.49, 'chance', ha='right', va='top', fontsize=8.5, color=S4.INK2)
    ax.set_xticks(range(len(RUNGS)), [n.replace(' channels', '\nchannels').replace(', ', ',\n').replace('-like', '-\nlike', 1) if 'blood' in n else
                                      n.replace(' channels', '\nchannels').replace(', ', ',\n') for n in RUNGS.values()], color=S4.INK)
    ax.set_ylim(0.44, 1.02)
    ax.set_xlim(-0.5, len(RUNGS) - 0.5)
    ax.set_ylabel('balanced accuracy, held-out sessions', color=S4.INK2, fontsize=9)
    ax.set_title('Preparing vs speaking down the recording-quality ladder (small dots: label-free folds)', loc='left', fontsize=10.5, color=S4.INK)
    ax.legend(frameon=False, fontsize=9, loc='upper center', bbox_to_anchor=(0.5, -0.17), ncol=4)
    fig.savefig(FIG / 'ladder.png', dpi=160, bbox_inches='tight', facecolor='white')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--from-csv', action='store_true')
    a = ap.parse_args()
    FIG.mkdir(parents=True, exist_ok=True)
    if not a.from_csv:
        collect()
    t = pd.read_csv(FIG / 'results.csv')
    (FIG / 'summary.md').write_text(summary(t, pd.read_csv(SRC / 'resources.csv')))
    figure(t)
    print(FIG / 'summary.md')


if __name__ == '__main__':
    main()
