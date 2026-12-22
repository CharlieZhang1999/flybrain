#!/usr/bin/env python
"""W8 T19 summary: K4 table, hypotheses H1-H5, per-state low-confidence profile, resources and figures, from the unit
JSONs of scripts/w8_calibration.py (results/w8/calibration/units/). Writes results/figures/w8/calibration/."""
import csv
import json
from collections import defaultdict

import numpy as np

from scripts import w8_calibration as C

DS_ORDER = [('control', 'r1'), ('fresh', 'r1'), ('control', 'r4'), ('control', 'r5c16s3'), ('control', 'r6')]
DS_NAME = {('control', 'r1'): 'control (rung 1, all neurons)', ('fresh', 'r1'): 'fresh (rung 1)',
           ('control', 'r4'): 'rung 4 (64 pooled regions)', ('control', 'r5c16s3'): 'rung 5 (EEG 16 ch, SNR 3)',
           ('control', 'r6'): 'rung 6 (blood flow)'}
SHORT = {('control', 'r1'): 'control', ('fresh', 'r1'): 'fresh', ('control', 'r4'): 'r4 pooled',
         ('control', 'r5c16s3'): 'r5 EEG', ('control', 'r6'): 'r6 blood flow'}
PROB = ('km', 'gmm', 'km_val')
CONF_NAME = {'km': 'p(state), k-means softmax', 'gmm': 'p(state), GMM', 'km_val': 'p(state), k-means, calibrated on CEBRA-val episodes (post hoc)', 'margin': 'margin', 'seed': 'seed agreement',
             'stab': 'temporal stability', 'meanrank': 'mean rank'}
WIRING = {'calib': 'real', 'shuffle': 'shuffled'}
STATES = ('baseline', 'hunger', 'thirst', 'arousal')
SERIES = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17']     # default validated slots 1-6
INK, INK2, GRID = '#191919', '#666666', '#e7e7e7'


def load():
    U = defaultdict(list)
    for p in sorted((C.OUT / 'units').glob('*.json')):
        r = json.loads(p.read_text())
        U[(r['ds'], r['rung'], r['cfg'])].append(r)
    return U


def ms(v):
    v = np.asarray([x for x in v if x is not None and np.isfinite(x)], float)
    if len(v) == 0:
        return float('nan'), float('nan'), 0
    return float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0, len(v)


def f3(m, s=None):
    if not np.isfinite(m):
        return ''
    return f'{m:.3f}' if s is None else f'{m:.3f} ± {s:.3f}'


def entry(u, conf):
    return u['scores']['prob'][conf] if conf in PROB else u['scores']['lf'][conf]


def stats(units, conf):
    """Mean ± SD over the units of every K4 quantity of one confidence."""
    E = [entry(u, conf) for u in units if conf in PROB or conf in u['scores']['lf']]
    E = [e for e in E if e is not None]
    if not E:
        return None
    out = dict(n=len(E))
    out['auroc'] = ms([e['auroc'] for e in E])
    out['aurc'] = ms([e['rc']['aurc'] for e in E])
    for c in ('1', '0.8', '0.5'):
        out[f'acc{c}'] = ms([e['rc']['at'][c]['acc'] for e in E])
        out[f'bacc{c}'] = ms([e['rc']['at'][c]['bacc'] for e in E])
    out['gain80_acc'] = ms([e['rc']['at']['0.8']['acc'] - e['rc']['at']['1']['acc'] for e in E])
    out['gain80_bacc'] = ms([e['rc']['at']['0.8']['bacc'] - e['rc']['at']['1']['bacc'] for e in E])
    if conf in PROB:
        out['ece'] = ms([e['ece'] for e in E])
        out['brier'] = ms([e['brier'] for e in E])
        out['nll'] = ms([e['nll'] for e in E])
        out['mean_conf'] = ms([e['mean_conf'] for e in E])
        out['cov'] = ms([e['conformal']['coverage'] for e in E])
        out['size'] = ms([e['conformal']['size'] for e in E])
        out['T'] = ms([e['T'] for e in E])
        out['ece_cal'] = ms([e['ece_cal'] for e in E])
        rel = np.zeros((3, 10))
        for e in E:
            rel += np.array([e['reliability']['n'], e['reliability']['conf'], e['reliability']['acc']])
        out['rel'] = rel
        out['ece_pooled'] = float(np.abs(rel[2] - rel[1]).sum() / rel[0].sum())
        out['cov_state'] = [ms([e['conformal']['coverage_state'][s] for e in E])[0] for s in range(4)]
        out['size_state'] = [ms([e['conformal']['size_state'][s] for e in E])[0] for s in range(4)]
        out['cov_pooled'] = float(sum(e['conformal']['coverage'] * u['n_te_bins'] for e, u in zip(E, units))
                                  / sum(u['n_te_bins'] for u in units))
    else:
        out['mean'] = ms([e['mean'] for e in E])
    out['curve'] = np.mean([[c['acc'] for c in e['rc']['curve']] for e in E], 0)
    out['curve_bacc'] = np.mean([[c['bacc'] for c in e['rc']['curve']] for e in E], 0)
    out['cov_grid'] = [c['cov'] for c in E[0]['rc']['curve']]
    out['state_low'] = np.mean([e['low']['state_low'] for e in E], 0)
    out['state_base'] = np.mean([e['low']['state_base'] for e in E], 0)
    out['pos_low'] = {k: float(np.mean([e['low']['pos_low'][k] for e in E])) for k in E[0]['low']['pos_low']}
    out['pos_base'] = {k: float(np.mean([e['low']['pos_base'][k] for e in E])) for k in E[0]['low']['pos_base']}
    return out


def hard_stats(units):
    return ms([u['scores']['hard']['bacc'] for u in units]), ms([u['scores']['hard']['acc'] for u in units])


def summary():
    import matplotlib
    matplotlib.use('Agg')
    U = load()
    C.FIG.mkdir(parents=True, exist_ok=True)
    S = {}
    for (ds, rung) in DS_ORDER:
        for cfg in C.CFGS:
            us = U.get((ds, rung, cfg), [])
            if not us:
                continue
            for conf in PROB + C.LF_CONFS:
                S[(ds, rung, cfg, conf)] = stats(us, conf)
    md = ['# W8 T19 calibration: auto-generated tables', '',
          'Mean ± SD over units (3 seeds × 5 folds). acc = share of bins right, bacc = balanced accuracy (mean recall '
          'over states) of the kept bins. p(state) rows use their own argmax as the guess; the label-free rows grade '
          'the adopted T18 decoder (k-means K 16, majority naming). AURC = area under the risk (error rate) - coverage '
          'curve. Coverage / size = split conformal (target 90 %).', '']
    # ---------------------------------------------------------------- K4 table
    head = ['dataset', 'wiring', 'confidence', 'n', 'ECE', 'ECE pooled', 'Brier', 'AUROC', 'AURC', 'acc 100', 'acc 80',
            'acc 50', 'bacc 100', 'bacc 80', 'bacc 50', 'mean conf', 'conformal cov', 'set size']
    rows = []
    for (ds, rung) in DS_ORDER:
        for cfg in C.CFGS:
            for conf in PROB + C.LF_CONFS:
                s = S.get((ds, rung, cfg, conf))
                if s is None:
                    continue
                isP = conf in PROB
                rows.append([SHORT[(ds, rung)], WIRING[cfg], CONF_NAME[conf], s['n'],
                             f3(*s['ece'][:2]) if isP else '', f3(s['ece_pooled']) if isP else '',
                             f3(*s['brier'][:2]) if isP else '', f3(*s['auroc'][:2]), f3(*s['aurc'][:2]),
                             f3(*s['acc1'][:2]), f3(*s['acc0.8'][:2]), f3(*s['acc0.5'][:2]),
                             f3(*s['bacc1'][:2]), f3(*s['bacc0.8'][:2]), f3(*s['bacc0.5'][:2]),
                             f3(*s['mean_conf'][:2]) if isP else '',
                             f3(*s['cov'][:2]) if isP else '', f3(*s['size'][:2]) if isP else ''])
    with open(C.FIG / 'results.csv', 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(head)
        w.writerows(rows)
    md += ['## K4 results table', '', '| ' + ' | '.join(head) + ' |', '|' + '---|' * len(head)]
    md += ['| ' + ' | '.join(str(x) for x in r) + ' |' for r in rows]
    md += ['']
    # hard decoder reference and fitted temperature
    md += ['## Hard decoder (T18 adopted method) and fitted quantities', '',
           '| dataset | wiring | hard bacc | hard acc | T (km) | T (gmm) | ECE on the inner held training bins (km) |',
           '|---|---|---|---|---|---|---|']
    for (ds, rung) in DS_ORDER:
        for cfg in C.CFGS:
            us = U.get((ds, rung, cfg), [])
            if not us:
                continue
            hb, ha = hard_stats(us)
            sk, sg = S[(ds, rung, cfg, 'km')], S[(ds, rung, cfg, 'gmm')]
            md.append(f'| {SHORT[(ds, rung)]} | {WIRING[cfg]} | {f3(*hb[:2])} | {f3(*ha[:2])} | {f3(*sk["T"][:2])} | '
                      f'{f3(*sg["T"][:2])} | {f3(*sk["ece_cal"][:2])} |')
    md += ['']
    # reproduction checks
    chk = []
    for (ds, rung) in DS_ORDER:
        for cfg in C.CFGS:
            for u in U.get((ds, rung, cfg), []):
                c = u['check']
                if 't18_kmeans16_bacc' in c:
                    chk.append((SHORT[(ds, rung)], WIRING[cfg], abs(u['scores']['hard']['bacc'] - c['t18_kmeans16_bacc'])))
    md += ['## Reproduction checks', '']
    by = defaultdict(list)
    for a, b, d in chk:
        by[(a, b)].append(d)
    for k, v in by.items():
        md.append(f'- {k[0]} {k[1]}: |hard K16 bacc − T18 kmeans16 bacc| max {max(v):.4f} over {len(v)} units')
    vd = defaultdict(list)
    for (ds, rung) in DS_ORDER:
        for cfg in C.CFGS:
            for u in U.get((ds, rung, cfg), []):
                x = u['check'].get('t17_val_maxdiff')
                if x is not None:
                    vd[(SHORT[(ds, rung)], WIRING[cfg])].append(x)
    for k, v in vd.items():
        md.append(f'- {k[0]} {k[1]}: max |refitted − T17 validation latents| {max(v):.4f} (median {np.median(v):.4f}, '
                  f'{len(v)} units)')
    src = defaultdict(lambda: defaultdict(int))
    for k, us in U.items():
        for u in us:
            src[k][u['check']['source']] += 1
    md += [''] + [f'- latents {k[0]} {k[1]} {k[2]}: ' + ', '.join(f'{a} {b}' for a, b in v.items())
                  for k, v in sorted(src.items())] + ['']
    # conformal per state
    md += ['## Conformal sets per state (mean over units)', '',
           'km = threshold from the cross-fitted inner held training bins (pre-specified); km_val = threshold from '
           "CEBRA's own validation episodes (post hoc).", '',
           '| dataset | wiring | decoder | coverage | coverage pooled | cov b / h / t / a | size | size b / h / t / a |',
           '|---|---|---|---|---|---|---|---|']
    for (ds, rung) in DS_ORDER:
        for cfg in C.CFGS:
          for dk in ('km', 'km_val'):
            s = S.get((ds, rung, cfg, dk))
            if s is None:
                continue
            md.append(f'| {SHORT[(ds, rung)]} | {WIRING[cfg]} | {dk} | {f3(*s["cov"][:2])} | {f3(s["cov_pooled"])} | '
                      + ' / '.join(f'{x:.2f}' for x in s['cov_state']) + f' | {f3(*s["size"][:2])} | '
                      + ' / '.join(f'{x:.2f}' for x in s['size_state']) + ' |')
    md += ['']
    # per-state low-confidence profile
    md += ['## Where the least confident 20 % of bins fall (real wiring)', '',
           'Share of the low-confidence bins per true state and per position (start = first 0.25 s, switch = within '
           '0.25 s of the 2 s segment boundary in an episode whose state changes, no-switch boundary, end = last '
           '0.25 s), against the base share of all held-out bins.', '',
           '| dataset | confidence | b / h / t / a (low) | b / h / t / a (base) | start | switch | boundary no switch | '
           'end | interior |', '|---|---|---|---|---|---|---|---|---|']
    for (ds, rung) in DS_ORDER:
        for conf in PROB + C.LF_CONFS:
            s = S.get((ds, rung, 'calib', conf))
            if s is None:
                continue
            pl, pb = s['pos_low'], s['pos_base']
            md.append(f'| {SHORT[(ds, rung)]} | {CONF_NAME[conf]} | ' + ' / '.join(f'{x:.2f}' for x in s['state_low'])
                      + ' | ' + ' / '.join(f'{x:.2f}' for x in s['state_base']) + ' | '
                      + ' | '.join(f'{pl[k]:.3f} ({pb[k]:.3f})' for k in ('start', 'switch', 'boundary_noswitch', 'end',
                                                                          'interior')) + ' |')
    md += ['']
    # ---------------------------------------------------------------- hypotheses
    H = hypotheses(S)
    md += ['## Hypotheses (written before any T19 run)', '', '| | statement | verdict | numbers |', '|---|---|---|---|']
    md += [f'| {k} | {v["statement"]} | **{v["verdict"]}** | {v["numbers"]} |' for k, v in H.items()]
    (C.FIG / 'hypotheses.json').write_text(json.dumps(H, indent=1))
    # ---------------------------------------------------------------- resources
    res = resources(U)
    md += ['', '## Resources', '', '| part | units | latents fitted | worker-h |', '|---|---|---|---|']
    md += [f'| {r["part"]} | {r["units"]} | {r["fitted"]} | {r["worker_h"]:.2f} |' for r in res]
    with open(C.FIG / 'resources.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(res[0].keys()))
        w.writeheader()
        w.writerows(res)
    (C.OUT / 'resources.csv').write_text((C.FIG / 'resources.csv').read_text())
    (C.FIG / 'summary.md').write_text('\n'.join(md) + '\n')
    (C.OUT / 'summary.md').write_text('\n'.join(md) + '\n')
    figures(S)
    print('\n'.join(md))


def hypotheses(S):
    H = {}

    def g(ds, rung, cfg, conf):
        return S.get((ds, rung, cfg, conf))
    c, f = g('control', 'r1', 'calib', 'km'), g('fresh', 'r1', 'calib', 'km')
    cg, fg = g('control', 'r1', 'calib', 'gmm'), g('fresh', 'r1', 'calib', 'gmm')
    if c and f:
        ok = [c['ece'][0] <= 0.05, f['ece'][0] <= 0.05]
        H['H1'] = dict(statement='label-assisted p(state) calibrated: ECE ≤ 0.05 on control held-out folds and fresh '
                                 'episodes, real wiring',
                       verdict='holds' if all(ok) else ('partly' if any(ok) else 'does not hold'),
                       numbers=f'k-means softmax: control {f3(*c["ece"][:2])} (pooled {c["ece_pooled"]:.3f}), fresh '
                               f'{f3(*f["ece"][:2])} (pooled {f["ece_pooled"]:.3f}); GMM: control {f3(*cg["ece"][:2])}, '
                               f'fresh {f3(*fg["ece"][:2])}')
    lf = {k: g('control', 'r1', 'calib', k) for k in C.LF_CONFS}
    if all(lf.values()):
        best2 = max(C.LF_CONFS, key=lambda k: lf[k]['gain80_acc'][0])
        ga, gb = lf[best2]['gain80_acc'][0], lf[best2]['gain80_bacc'][0]
        ok = [ga >= 0.05, gb >= 0.05]
        H['H2'] = dict(statement='abstaining on the least confident 20 % raises accuracy by ≥ 0.05 (control, real, best '
                                 'label-free confidence)',
                       verdict='holds' if all(ok) else ('partly' if any(ok) else 'does not hold'),
                       numbers=f'best = {CONF_NAME[best2]}: acc {lf[best2]["acc1"][0]:.3f} → {lf[best2]["acc0.8"][0]:.3f} '
                               f'(+{ga:.3f}), bacc {lf[best2]["bacc1"][0]:.3f} → {lf[best2]["bacc0.8"][0]:.3f} '
                               f'(+{gb:.3f}); others (acc gain): ' + ', '.join(
                                   f'{CONF_NAME[k]} +{lf[k]["gain80_acc"][0]:.3f}' for k in C.LF_CONFS if k != best2)
                               + f'; p(state) k-means +{c["gain80_acc"][0]:.3f}')
        best3 = max(C.LF_CONFS, key=lambda k: lf[k]['auroc'][0])
        a = lf[best3]['auroc'][0]
        H['H3'] = dict(statement='best label-free confidence separates right from wrong bins with AUROC ≥ 0.70',
                       verdict='holds' if a >= 0.70 else ('partly' if a >= 0.65 else 'does not hold'),
                       numbers=f'best = {CONF_NAME[best3]} {f3(*lf[best3]["auroc"][:2])}; ' + ', '.join(
                           f'{CONF_NAME[k]} {lf[k]["auroc"][0]:.3f}' for k in C.LF_CONFS if k != best3)
                       + f'; fresh: ' + ', '.join(f'{CONF_NAME[k]} {g("fresh", "r1", "calib", k)["auroc"][0]:.3f}'
                                                  for k in C.LF_CONFS if g('fresh', 'r1', 'calib', k)))
    e5, e6 = g('control', 'r5c16s3', 'calib', 'km'), g('control', 'r6', 'calib', 'km')
    if c and e5 and e6:
        parts = [e5['ece'][0] <= 0.08, e6['ece'][0] <= 0.08, e5['mean_conf'][0] < c['mean_conf'][0],
                 e6['mean_conf'][0] < c['mean_conf'][0]]
        H['H4'] = dict(statement='EEG and blood-flow rungs: ECE ≤ 0.08 and mean confidence below rung 1',
                       verdict='holds' if all(parts) else ('partly' if any(parts) else 'does not hold'),
                       numbers=f'ECE EEG {f3(*e5["ece"][:2])}, blood flow {f3(*e6["ece"][:2])}; mean confidence rung 1 '
                               f'{c["mean_conf"][0]:.3f}, EEG {e5["mean_conf"][0]:.3f}, blood flow '
                               f'{e6["mean_conf"][0]:.3f}; pooled ECE EEG {e5["ece_pooled"]:.3f}, blood flow '
                               f'{e6["ece_pooled"]:.3f}; accuracy (argmax p) rung 1 {c["acc1"][0]:.3f}, EEG '
                               f'{e5["acc1"][0]:.3f}, blood flow {e6["acc1"][0]:.3f}')
    if f:
        cv = f['cov'][0]
        H['H5'] = dict(statement='conformal sets reach 90 % ± 2 % coverage on the fresh episodes',
                       verdict='holds' if abs(cv - 0.9) <= 0.02 else 'does not hold',
                       numbers=f'fresh real {f3(*f["cov"][:2])} (pooled {f["cov_pooled"]:.3f}), set size '
                               f'{f["size"][0]:.2f}; per state ' + ' / '.join(f'{x:.2f}' for x in f['cov_state'])
                               + f'; control real {c["cov"][0]:.3f}. Post hoc (threshold from CEBRA-validation '
                               f'episodes): fresh {f3(*g("fresh", "r1", "calib", "km_val")["cov"][:2])}, set size '
                               f'{g("fresh", "r1", "calib", "km_val")["size"][0]:.2f}; control '
                               f'{g("control", "r1", "calib", "km_val")["cov"][0]:.3f}')
    return H


def resources(U):
    rows = []
    tot = 0.0
    for (ds, rung) in DS_ORDER:
        us = [u for cfg in C.CFGS for u in U.get((ds, rung, cfg), [])]
        if not us:
            continue
        fitted = [u for u in us if u['check']['source'] == 'fitted' or u['check']['source'] == 'T19 cache']
        fit_s = sum(u['fit'].get('fit_wall_s', 0.0) for u in fitted)
        rest = sum(u['cluster_s'] + u['score_s'] for u in us)
        wh = (fit_s + rest) / 3600
        tot += wh
        rows.append(dict(part=DS_NAME[(ds, rung)], units=len(us), fitted=len(fitted), fit_worker_h=round(fit_s / 3600, 3),
                         score_worker_h=round(rest / 3600, 3), worker_h=round(wh, 3),
                         peak_rss_mb=round(max(u['maxrss_mb'] for u in us), 1)))
    rows.append(dict(part='total', units=sum(r['units'] for r in rows), fitted=sum(r['fitted'] for r in rows),
                     fit_worker_h=round(sum(r['fit_worker_h'] for r in rows), 3),
                     score_worker_h=round(sum(r['score_worker_h'] for r in rows), 3), worker_h=round(tot, 3),
                     peak_rss_mb=max(r['peak_rss_mb'] for r in rows)))
    wp = C.OUT / 'wall.csv'
    if wp.exists():
        for line in wp.read_text().splitlines():
            j, n, w, s, t = line.rsplit(',', 4)
            rows.append(dict(part=f'wall: run {j} ({n} fold jobs, {w} workers, ended {t})', units='', fitted='',
                             fit_worker_h='', score_worker_h='', worker_h=round(float(s) / 3600 * int(w), 3),
                             peak_rss_mb=''))
    return rows


def _ax(ax):
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    for sp in ('left', 'bottom'):
        ax.spines[sp].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def figures(S):
    import matplotlib.pyplot as plt
    # reliability diagrams
    panels = [('control', 'r1'), ('fresh', 'r1'), ('control', 'r5c16s3'), ('control', 'r6')]
    fig, axs = plt.subplots(1, 4, figsize=(13, 3.6), sharey=True)
    for ax, key in zip(axs, panels):
        _ax(ax)
        ax.plot([0, 1], [0, 1], color=INK2, lw=1, ls='--', label='perfect calibration')
        for cfg, col in (('calib', SERIES[0]), ('shuffle', SERIES[1])):
            s = S.get((*key, cfg, 'km'))
            if s is None:
                continue
            n, cs, ac = s['rel']
            m = n >= 20
            ax.plot(cs[m] / n[m], ac[m] / n[m], '-o', color=col, lw=2, ms=6, mec='white', mew=1.5,
                    label=f'{WIRING[cfg]} wiring (ECE {s["ece"][0]:.3f})')
        ax.set_title(DS_NAME[key], fontsize=9, color=INK)
        ax.set_xlabel('confidence (max p, bin mean)', fontsize=8, color=INK2)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.legend(fontsize=7, frameon=False, loc='upper left')
    axs[0].set_ylabel('share right', fontsize=8, color=INK2)
    fig.suptitle('Reliability of p(state) (k-means softmax × training-fold state mix), pooled over 15 units; '
                 'bins with < 20 samples hidden', fontsize=9, color=INK)
    fig.tight_layout()
    fig.savefig(C.FIG / 'reliability.png', dpi=150)
    plt.close(fig)
    # risk-coverage curves
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, key in zip(axs, [('control', 'r1'), ('fresh', 'r1')]):
        _ax(ax)
        for j, conf in enumerate(('km', 'gmm') + C.LF_CONFS):
            s = S.get((*key, 'calib', conf))
            if s is None:
                continue
            ax.plot(s['cov_grid'], s['curve'], color=SERIES[j], lw=2,
                    label=f'{CONF_NAME[conf]} (AURC {s["aurc"][0]:.3f})')
        ax.set_title(f'{DS_NAME[key]}, real wiring', fontsize=9, color=INK)
        ax.set_xlabel('coverage (share of bins kept, most confident first)', fontsize=8, color=INK2)
        ax.invert_xaxis()
        ax.legend(fontsize=7, frameon=False, loc='lower left')
    axs[0].set_ylabel('accuracy of kept bins', fontsize=8, color=INK2)
    fig.suptitle('Accuracy vs coverage (mean over 15 units). p(state) rows grade their own argmax; the others grade '
                 'the K 16 hard decoder', fontsize=9, color=INK)
    fig.tight_layout()
    fig.savefig(C.FIG / 'risk_coverage.png', dpi=150)
    plt.close(fig)
    # confidence vs rung
    keys = [('control', 'r1'), ('control', 'r4'), ('control', 'r5c16s3'), ('control', 'r6')]
    lab = ['1 all neurons', '4 pooled', '5 EEG 16 ch', '6 blood flow']
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.6))
    x = np.arange(len(keys))
    for cfg, col, mk in (('calib', SERIES[0], 'o'), ('shuffle', SERIES[1], 's')):
        ss = [S.get((*k, cfg, 'km')) for k in keys]
        if any(s is None for s in ss):
            continue
        for ax, (q, title) in zip(axs, (('mean_conf', 'mean confidence (max p)'), ('acc1', 'accuracy (argmax p)'),
                                        ('ece', 'ECE'))):
            m = np.array([s[q][0] for s in ss])
            sd = np.array([s[q][1] for s in ss])
            ax.errorbar(x, m, sd, color=col, marker=mk, lw=2, ms=7, capsize=3, mec='white', label=f'{WIRING[cfg]} wiring')
            ax.set_title(title, fontsize=9, color=INK)
    for ax in axs:
        _ax(ax)
        ax.set_xticks(x)
        ax.set_xticklabels(lab, fontsize=8)
        ax.set_xlabel('rung', fontsize=8, color=INK2)
    axs[0].plot(x, [0.25] * len(x), color=INK2, ls=':', lw=1)
    axs[1].plot(x, [0.25] * len(x), color=INK2, ls=':', lw=1, label='chance')
    axs[2].axhline(0.08, color=INK2, ls='--', lw=1, label='H4 bound 0.08')
    axs[2].axhline(0.05, color=INK2, ls=':', lw=1, label='H1 bound 0.05')
    for ax in axs:
        ax.legend(fontsize=7, frameon=False)
    fig.suptitle('Confidence follows accuracy down the ladder (p(state), k-means softmax; mean ± SD over 15 units)',
                 fontsize=9, color=INK)
    fig.tight_layout()
    fig.savefig(C.FIG / 'confidence_vs_rung.png', dpi=150)
    plt.close(fig)


if __name__ == '__main__':
    summary()
