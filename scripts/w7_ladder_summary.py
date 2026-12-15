#!/usr/bin/env python
"""W7 T17 summary: Part A table, the ladder table, hypotheses H1-H4, resources, the headline curve.
Reads the unit JSONs of scripts/w7_ladder.py (results/w7/ladder/units/, ceiling/, selection/), the T11
biGRU rows for rung 1 of the control (results/w5/three_arm/decode/A_<cfg>_<track>/row_gru_bi.json) and
the fresh simulation index (results/w7/fresh/index.csv). Writes results/figures/w7/ladder/ (git) and
results/w7/ladder/resources.csv, summary.md (mount).
Usage: python scripts/w7_ladder.py summary"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import w7_ladder as L  # noqa: E402

OUT, FIG = L.OUT, L.FIG
STATES = ('baseline', 'hunger', 'thirst', 'arousal')
T11 = ROOT / 'results' / 'w5' / 'three_arm' / 'decode'
METHODS = [('primary', 'CEBRA-ES + kmeans4 (primary)', 'cebra', 'kmeans4'),
           ('cebra_cp4', 'CEBRA-ES + cp4', 'cebra', 'cp4'),
           ('vae', 'VAE z4 + kmeans4', 'vae', 'kmeans4'),
           ('pca', 'PCA-PA + kmeans4', 'pca', 'kmeans4')]


def group_of(rung):
    if rung[:2] in ('r2', 'r3'):
        return rung[:2]
    return rung


GROUP_NAME = {'r1': 'all active neurons', 'r1nh': 'all active, no-hop-1 track', 'r2': '1 % of neurons (5 draws)',
              'r3': '0.1 % of neurons (5 draws)', 'r4': 'pooled, 64 regions', 'r6': 'blood flow (0.5 s)'}


def gname(g):
    if g.startswith('r5'):
        n, s = L.eeg_params(g)
        return f'EEG {n} ch, SNR {s:g}'
    return GROUP_NAME.get(g, g)


ORDER = ['r1', 'r2', 'r3', 'r4'] + [f'r5c{n}s{s}' for s in (10, 3, 1) for n in (32, 16, 8)] + ['r6', 'r1nh']


# ---------------------------------------------------------------- loading
def load_units():
    rows, fits = [], []
    for p in sorted((OUT / 'units').glob('*.json')):
        u = json.loads(p.read_text())
        base = dict(ds=u['ds'], rung=u['rung'], group=group_of(u['rung']), cfg=u['cfg'], method=u['method'],
                    seed=u['seed'], fold=u['fold'])
        for name, r in u['rows'].items():
            d = dict(base, clust=name, bacc=r['bacc'], ami_state=r['ami_state'], ami_word=r['ami_word'],
                     ami_loom=r['ami_loom'], ami_bg=r['ami_bg'], probe=u['probe']['bacc'])
            for i, s in enumerate(STATES):
                d[f'rec_{s}'] = r['recall'][i]
            rows.append(d)
        f = u['fit']
        fits.append(dict(base, fresh_fit=u['fresh_fit'], unit_wall_s=u['unit_wall_s'], fit_s=f.get('fit_s'),
                         val=f.get('val_infonce', f.get('val_nll')), es_best_it=f.get('es_best_it'),
                         es_stop_it=f.get('es_stop_it'), n_signals=f.get('n_neurons'), n_pc=f.get('n_pc'),
                         ridge_r2_test=f.get('ridge_r2_test'), rss=u.get('maxrss_mb'), source=f.get('source', 'fit')))
    return pd.DataFrame(rows), pd.DataFrame(fits)


def load_ceilings():
    rows = []
    for p in sorted((OUT / 'ceiling').glob('*.json')):
        c = json.loads(p.read_text())
        rows.append(dict(ds=c['ds'], rung=c['rung'], group=group_of(c['rung']), cfg=c['cfg'], fold=c['fold'],
                         bacc=c['bacc'], wall_s=c['wall_s'], source='W7'))
    for rung, track in (('r1', 'full'), ('r1nh', 'no_hop1')):          # control rung 1: the T11 rows
        for cfg in L.CFGS:
            p = T11 / f'A_{cfg}_{track}' / 'row_gru_bi.json'
            if p.exists():
                r = json.loads(p.read_text())
                for f, b in enumerate(r['bacc_folds']):
                    rows.append(dict(ds='control', rung=rung, group=rung, cfg=cfg, fold=f, bacc=b, wall_s=np.nan,
                                     source='T11'))
    return pd.DataFrame(rows)


def selections():
    out = {}
    for p in sorted((OUT / 'selection').glob('*.json')):
        s = json.loads(p.read_text())
        out[(s['ds'], s['rung'])] = s
    return out


def method_rows(u, sel):
    """Rows of the four brief methods (CEBRA at the selected dim of the rung)."""
    parts = []
    for key, label, m, clust in METHODS:
        if m == 'cebra':
            keep = np.zeros(len(u), bool)
            for (ds, rung), s in sel.items():
                keep |= (u.ds == ds) & (u.rung == rung) & (u.method == f'cebra_d{s["selected"]}')
            if ('control', 'r1') in sel:
                keep |= (u.ds == 'control') & (u.rung == 'r1nh') & (u.method == f'cebra_d{sel[("control", "r1")]["selected"]}')
            d = u[keep & (u.clust == clust)]
        else:
            d = u[(u.method == m) & (u.clust == clust)]
        parts.append(d.assign(mkey=key, mlabel=label))
    return pd.concat(parts, ignore_index=True)


AGG = ['bacc', 'probe', 'ami_state', 'ami_word', 'ami_loom', 'ami_bg'] + [f'rec_{s}' for s in STATES]


def agg(d, keys):
    g = d.groupby(keys)
    out = g.size().rename('n').to_frame()
    for c in AGG:
        out[c] = g[c].mean()
        out[c + '_sd'] = g[c].std()
    # fold SD: SD over the 5 fold means (averaged over seeds and draws), as T16's H2
    out['fold_sd'] = d.groupby(keys + ['fold']).bacc.mean().groupby(keys).std()
    return out.reset_index()


def pm(m, s, k=3):
    if m is None or (isinstance(m, float) and np.isnan(m)):
        return ''
    return f'{m:.{k}f} ± {s:.{k}f}' if s is not None and not np.isnan(s) else f'{m:.{k}f}'


def md(df, cols):
    head = '| ' + ' | '.join(cols) + ' |\n|' + '---|' * len(cols) + '\n'
    return head + '\n'.join('| ' + ' | '.join(str(r[c]) for c in cols) + ' |' for _, r in df.iterrows()) + '\n'


# ---------------------------------------------------------------- tables
def ladder_table(m, ceil, ds='control'):
    a = agg(m[m.ds == ds], ['group', 'mkey', 'mlabel', 'cfg'])
    c = ceil[ceil.ds == ds].groupby(['group', 'cfg']).bacc.agg(['mean', 'std', 'size']).reset_index()
    rows = []
    groups = [g for g in ORDER if g in set(a.group)]
    for g in groups:
        for key, label, _, _ in METHODS:
            for cfg in L.CFGS:
                r = a[(a.group == g) & (a.mkey == key) & (a.cfg == cfg)]
                if not len(r):
                    continue
                r = r.iloc[0]
                cc = c[(c.group == g) & (c.cfg == cfg)]
                rows.append(dict(group=g, rung=gname(g), method=label, mkey=key, wiring='real' if cfg == 'calib' else 'shuffled',
                                 n=int(r.n), bacc=r.bacc, bacc_sd=r.bacc_sd, fold_sd=r.fold_sd,
                                 recall=' / '.join(f'{r[f"rec_{s}"]:.2f}' for s in STATES),
                                 **{f'rec_{s}': r[f'rec_{s}'] for s in STATES},
                                 probe=r.probe, probe_sd=r.probe_sd, ami_state=r.ami_state, ami_word=r.ami_word,
                                 ami_loom=r.ami_loom, ami_bg=r.ami_bg,
                                 gru_bi=cc['mean'].iloc[0] if len(cc) else np.nan,
                                 gru_bi_sd=cc['std'].iloc[0] if len(cc) else np.nan))
    t = pd.DataFrame(rows)
    if len(t):
        gap = []
        for _, r in t.iterrows():
            o = t[(t.group == r.group) & (t.mkey == r.mkey) & (t.wiring != r.wiring)]
            gap.append(r.bacc - o.bacc.iloc[0] if r.wiring == 'real' and len(o) else np.nan)
        t['gap_real_minus_shuffled'] = gap
    return t


def fmt_table(t):
    d = t.copy()
    d['bacc ± SD'] = [pm(a, b) for a, b in zip(d.bacc, d.bacc_sd)]
    d['fold SD'] = d.fold_sd.map(lambda x: f'{x:.3f}')
    d['gap'] = d.gap_real_minus_shuffled.map(lambda x: '' if np.isnan(x) else f'{x:+.3f}')
    d['probe'] = [pm(a, b) for a, b in zip(d.probe, d.probe_sd)]
    d['biGRU'] = [pm(a, b) for a, b in zip(d.gru_bi, d.gru_bi_sd)]
    for c in ('ami_state', 'ami_word', 'ami_loom', 'ami_bg'):
        d[c] = d[c].map(lambda x: f'{x:.3f}')
    d['recall b / h / t / a'] = d.recall
    return md(d, ['rung', 'method', 'wiring', 'n', 'bacc ± SD', 'fold SD', 'gap', 'recall b / h / t / a', 'probe',
                  'biGRU', 'ami_state', 'ami_word', 'ami_loom', 'ami_bg'])


def get(t, g, key='primary', wiring='real', col='bacc'):
    if not len(t):
        return np.nan
    r = t[(t.group == g) & (t.mkey == key) & (t.wiring == wiring)]
    return float(r[col].iloc[0]) if len(r) else np.nan


def hypotheses(tA, tB):
    H = {}
    v = get(tA, 'r1')
    H['H1'] = dict(text='fresh episodes: locked primary >= 0.65, full track, real wiring', value=v,
                   sd=get(tA, 'r1', col='bacc_sd'), verdict=bool(v >= 0.65) if not np.isnan(v) else None)
    sub = [get(tB, g) for g in ('r1', 'r2', 'r3')]
    eeg = {s: [get(tB, f'r5c{n}s{s}') for n in (32, 16, 8)] for s in (1, 3, 10)}
    mono_sub = bool(sub[0] > sub[1] > sub[2])
    mono_eeg = {s: bool(e[0] > e[1] > e[2]) for s, e in eeg.items() if not np.isnan(e).any()}
    e32 = get(tB, 'r5c32s3')
    H['H2'] = dict(text='recovery falls monotonically r1 > r2 > r3 and EEG 32 > 16 > 8 ch; primary >= 0.40 at 32 ch, SNR 3',
                   r1_r2_r3=sub, eeg_32_16_8=eeg, mono_sub=mono_sub, mono_eeg=mono_eeg, eeg32_snr3=e32,
                   verdict=bool(mono_sub and mono_eeg.get(3, False) and all(mono_eeg.values()) and e32 >= 0.40))
    gaps = {}
    for g in ('r1', 'r2', 'r3', 'r4'):
        gr, gs = get(tB, g), get(tB, g, wiring='shuffled')
        sd = max(get(tB, g, col='fold_sd'), get(tB, g, wiring='shuffled', col='fold_sd'))
        gaps[g] = dict(gap=gr - gs, fold_sd=sd, exceeds=bool(gr - gs > sd))
    H['H3'] = dict(text='real - shuffled gap > one fold SD on rung 1 and < one fold SD by the pooled rung (4)',
                   gaps=gaps, verdict=bool(gaps['r1']['exceeds'] and not gaps['r4']['exceeds']))
    r1, r6 = get(tB, 'r1'), get(tB, 'r6')
    thr = 0.25 + (r1 - 0.25) / 2
    H['H4'] = dict(text='blood flow keeps >= half of rung 1 above chance: bacc >= 0.25 + (r1 - 0.25) / 2',
                   r1=r1, r6=r6, threshold=thr, verdict=bool(r6 >= thr))
    for k in ('H2', 'H3', 'H4'):
        vals = [get(tB, g) for g in ('r1', 'r2', 'r3', 'r4', 'r5c32s3', 'r6')]
        if np.isnan(vals).any():
            H[k]['verdict'] = None            # rungs still missing
    return H


# ---------------------------------------------------------------- resources
def resources(fits, ceil):
    f = fits.copy()
    f['part'] = np.where(f.ds == 'fresh', 'A (decoders, fresh)', 'B (ladder, control)')
    f['worker_h'] = f.unit_wall_s / 3600
    r = f.groupby(['part', 'group', 'method']).agg(units=('worker_h', 'size'), fitted=('fresh_fit', 'sum'),
                                                   worker_h=('worker_h', 'sum'), mean_unit_s=('unit_wall_s', 'mean'),
                                                   peak_rss_mb=('rss', 'max')).reset_index()
    c = ceil[ceil.source == 'W7'].copy()
    if len(c):
        c['part'] = np.where(c.ds == 'fresh', 'A (decoders, fresh)', 'B (ladder, control)')
        cr = c.groupby(['part', 'group']).agg(units=('wall_s', 'size'), worker_h=('wall_s', lambda s: s.sum() / 3600),
                                              mean_unit_s=('wall_s', 'mean')).reset_index()
        cr['method'] = 'ceiling gru_bi'
        cr['fitted'] = cr.units
        r = pd.concat([r, cr], ignore_index=True)
    ip = ROOT / 'results' / 'w7' / 'fresh' / 'index.csv'
    if ip.exists():
        ix = pd.read_csv(ip)
        for cfg, d in ix.groupby('cfg'):
            r = pd.concat([r, pd.DataFrame([dict(part='A (simulation)', group=f'fresh {cfg}', method='sim (2 threads)',
                                                 units=len(d), fitted=len(d), worker_h=d.wall_s.sum() / 3600,
                                                 mean_unit_s=d.wall_s.mean())])], ignore_index=True)
    r['wall_h_note'] = ''
    w = wall_times()
    if len(w):
        r = pd.concat([r, w], ignore_index=True)
    return r


def wall_times(logp=None):
    """Wall-clock hours of each decoder run segment from the run log ('== run <jobs>' to '== done <jobs>', or to
    the last line before a restart of the same jobs). Rows with group 'wall clock'."""
    import re
    logp = logp or OUT / 'run_log.txt'
    if not logp.exists():
        return pd.DataFrame()
    ts = lambda l: pd.Timestamp(l[:19])                                      # noqa: E731
    segs, cur, last = [], None, None
    for line in logp.read_text().splitlines():
        if not re.match(r'\d{4}-\d\d-\d\d \d\d:\d\d:\d\d', line):
            continue
        m = re.search(r'== (run|done) (\S+?):? ', line + ' ')
        if m and m.group(1) == 'run':
            if cur is not None:                                              # restarted without a 'done'
                segs.append((cur[0], cur[1], last, 'interrupted'))
            cur = (m.group(2), ts(line))
        elif m and m.group(1) == 'done' and cur is not None:
            segs.append((cur[0], cur[1], ts(line), 'done'))
            cur = None
        elif cur is not None and ' driver:' not in line and 'resume:' not in line:
            last = ts(line)
    if cur is not None:
        segs.append((cur[0], cur[1], last, 'running'))
    rows = []
    for jobs, a, b, how in segs:
        part = {'partA': 'A (decoders, fresh)', 'partB': 'B (ladder, control)', 'time1': 'B (projection)'}.get(jobs, jobs)
        rows.append(dict(part=part, group='wall clock', method='', units=np.nan, fitted=np.nan, worker_h=np.nan,
                         mean_unit_s=np.nan, wall_h_note=f'{(b - a).total_seconds() / 3600:.2f} h wall ({a:%d %b %H:%M}'
                                                         f' to {b:%d %b %H:%M} UTC, {how})'))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- figure
def fig_curve(t, plt, path):
    groups = ['r1', 'r2', 'r3', 'r4', 'r5c32s3', 'r5c16s3', 'r5c8s3', 'r6']
    labels = ['all\nneurons', '1 %', '0.1 %', 'pooled\n64 regions', 'EEG 32', 'EEG 16', 'EEG 8', 'blood\nflow']
    groups, labels = zip(*[(g, l) for g, l in zip(groups, labels) if g in set(t.group)])
    x = np.arange(len(groups))
    fig, ax = plt.subplots(figsize=(9, 4.6))
    col = {'real': '#257de0', 'shuffled': '#f47230'}
    for w, dx in (('real', -0.08), ('shuffled', 0.08)):
        m = [get(t, g, wiring=w) for g in groups]
        s = [get(t, g, wiring=w, col='bacc_sd') for g in groups]
        ax.errorbar(x + dx, m, yerr=s, color=col[w], lw=2, marker='o', ms=8, capsize=3,
                    label=f'{w} wiring: CEBRA-ES + k-means (primary)')
        c = [get(t, g, wiring=w, col='gru_bi') for g in groups]
        ax.plot(x + dx, c, ls='none', marker='^', ms=8, mfc='none', mec=col[w], mew=1.6,
                label=f'{w} wiring: supervised biGRU ceiling')
    # other SNRs of the EEG rungs as small markers
    for s, mk in ((10, 'P'), (1, 'x')):
        for w, dx in (('real', -0.08), ('shuffled', 0.08)):
            xs, ys = [], []
            for i, g in enumerate(groups):
                if g.startswith('r5'):
                    v = get(t, g.replace('s3', f's{s}'), wiring=w)
                    if not np.isnan(v):
                        xs.append(i + dx)
                        ys.append(v)
            if xs:
                ax.plot(xs, ys, ls='none', marker=mk, ms=6, color=col[w], alpha=0.6,
                        label=f'{w}: EEG at SNR {s}' if w == 'real' else None)
    ax.axhline(0.25, color='#666666', ls='--', lw=1)
    ax.text(len(groups) - 0.6, 0.255, 'chance 0.25', color='#666666', fontsize=8, ha='right', va='bottom')
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel('balanced accuracy (4 states)')
    ax.set_ylim(0.15, 1.0)
    ax.grid(axis='y', color='#e6e6e6', lw=0.8)
    ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.set_title('Label-free state recovery vs recording quality (control, full track; EEG at SNR 3)', fontsize=10)
    ax.legend(fontsize=7.5, frameon=False, loc='upper right', ncol=1)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_methods(t, plt, path):
    groups = [g for g in ['r1', 'r2', 'r3', 'r4', 'r5c32s3', 'r5c16s3', 'r5c8s3', 'r6'] if g in set(t.group)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    col = {'primary': '#257de0', 'cebra_cp4': '#00b894', 'vae': '#f2a600', 'pca': '#6a4ce2'}
    for ax, w in zip(axes, ('real', 'shuffled')):
        for key, label, _, _ in METHODS:
            m = [get(t, g, key, w) for g in groups]
            ax.plot(range(len(groups)), m, marker='o', lw=2, ms=6, color=col[key], label=label)
        ax.axhline(0.25, color='#666666', ls='--', lw=1)
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels([gname(g).replace(' of neurons (5 draws)', '').replace(', SNR 3', '') for g in groups],
                           rotation=30, ha='right', fontsize=8)
        ax.set_title(f'{w} wiring', fontsize=10)
        ax.grid(axis='y', color='#e6e6e6', lw=0.8)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel('balanced accuracy')
    axes[0].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- main
def summary():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    FIG.mkdir(parents=True, exist_ok=True)
    u, fits = load_units()
    ceil = load_ceilings()
    sel = selections()
    m = method_rows(u, sel)
    tA = ladder_table(m, ceil, 'fresh')
    tB = ladder_table(m, ceil, 'control')
    # Part A reference: the same methods on the control rung 1 (seeds 0-2)
    H = hypotheses(tA, tB)
    res = resources(fits, ceil)
    res.to_csv(OUT / 'resources.csv', index=False)
    res.to_csv(FIG / 'resources.csv', index=False)
    tA.to_csv(FIG / 'partA.csv', index=False)
    tB.to_csv(FIG / 'results.csv', index=False)
    agg(u, ['ds', 'rung', 'cfg', 'method', 'clust']).to_csv(FIG / 'results_all_units.csv', index=False)
    (FIG / 'hypotheses.json').write_text(json.dumps(H, indent=1, default=float))
    (FIG / 'selection.json').write_text(json.dumps({f'{k[0]}/{k[1]}': dict(selected=v['selected'],
                                                                            candidates=v['candidates'], stats=v['stats'])
                                                    for k, v in sel.items()}, indent=1, default=float))
    if len(tB):
        fig_curve(tB, plt, FIG / 'ladder_curve.png')
        fig_methods(tB, plt, FIG / 'ladder_methods.png')
    txt = ['# W7 T17 observation ladder: auto-generated tables', '',
           '## Part A: fresh episodes (H1), full track, 3 seeds x 5 folds', '',
           fmt_table(tA) if len(tA) else '(pending)', '',
           '## Part A reference: the same methods on the control, rung 1 (seeds 0-2)', '',
           fmt_table(tB[tB.group == 'r1']) if len(tB) else '(pending)', '',
           '## Ladder (control)', '', fmt_table(tB) if len(tB) else '(pending)', '',
           '## Selected CEBRA dims (label-free rule)', '',
           '\n'.join(f'- {k[0]}/{k[1]}: d {v["selected"]} (candidates {v["candidates"]}; consistency '
                     + ', '.join(f'd{z}: {st["consistency"]:.3f}' for z, st in v['stats'].items()) + ')'
                     for k, v in sel.items()), '',
           '## Hypotheses', '', '```', json.dumps(H, indent=1, default=float), '```', '',
           '## Resources', '', md(res.round(3).fillna(''), list(res.columns))]
    (FIG / 'summary.md').write_text('\n'.join(txt))
    (OUT / 'summary.md').write_text('\n'.join(txt))
    print('\n'.join(txt)[:6000])
    return tA, tB, H, res


if __name__ == '__main__':
    summary()
