#!/usr/bin/env python
"""W7 T18 summary: G4 table (every variant x wiring, mean +- SD, per-state recall, AMI state / words, delta vs
baseline), few-label curve, hypotheses H1-H5, resources, figures. Reads only the unit JSONs written by
scripts/w7_close_gap.py (scores already computed by the scorer); no labels are read here."""
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import w7_close_gap as G  # noqa: E402

OUT, FIG = G.OUT, G.FIG
# supervised biGRU ceilings, full track (T11 rows for the control, T17 Part A for the fresh set)
CEILING = {('control', 'calib'): 0.887, ('control', 'shuffle'): 0.811, ('fresh', 'calib'): 0.886,
           ('fresh', 'shuffle'): 0.739}
WIRING = {'calib': 'real', 'shuffle': 'shuffled'}
T17_UNITS = ROOT / 'results' / 'w7' / 'ladder' / 'units'


def load():
    U = {}
    for p in sorted((OUT / 'units').glob('*.json')):
        r = json.loads(p.read_text())
        U[(r['ds'], r['src'], r['cfg'], r['seed'], r['fold'])] = r
    R = {}
    for p in sorted((OUT / 'units_rslds').glob('*.json')) if (OUT / 'units_rslds').exists() else []:
        r = json.loads(p.read_text())
        R[(r['ds'], r['src'], r['cfg'], r['seed'], r['fold'])] = r
    return U, R


def t17_fresh_baseline(cfg):
    out = []
    for s in G.SEEDS:
        for f in G.FOLDS:
            p = T17_UNITS / f'fresh_r1_{cfg}_cebra_d32_s{s}_f{f}.json'
            if p.exists():
                r = json.loads(p.read_text())
                out.append(dict(fold=f, seed=s, **{k: r['rows']['kmeans4'][k] for k in
                                                   ('bacc', 'recall', 'ami_state', 'ami_word')}))
    return out


def cells(U, R, ds, src, cfg, clust):
    """Per-unit score dicts of one variant."""
    out = []
    for s in G.SEEDS:
        for f in G.FOLDS:
            key = (ds, src, cfg, s, f)
            src_d = R if clust == 'rslds4' else U
            if key not in src_d or clust not in src_d[key]['rows']:
                continue
            r = src_d[key]
            row = r['rows'][clust]
            d = dict(seed=s, fold=f, bacc=row['bacc'], recall=row['recall'], ami_state=row['ami_state'],
                     ami_word=row['ami_word'], K=row['K'])
            if clust != 'rslds4':
                d['probe'] = r['probe']['bacc']
            out.append(d)
    return out


def stats(c):
    if not c:
        return None
    b = np.array([x['bacc'] for x in c])
    fm = [np.mean([x['bacc'] for x in c if x['fold'] == f]) for f in G.FOLDS if any(x['fold'] == f for x in c)]
    return dict(n=len(c), mean=float(b.mean()), sd=float(b.std(ddof=1)) if len(b) > 1 else 0.0,
                fold_sd=float(np.std(fm, ddof=1)) if len(fm) > 1 else 0.0,
                recall=np.mean([x['recall'] for x in c], 0).tolist(),
                ami_state=float(np.mean([x['ami_state'] for x in c])),
                ami_word=float(np.mean([x['ami_word'] for x in c])),
                probe=float(np.mean([x['probe'] for x in c])) if 'probe' in c[0] else None,
                K_mean=float(np.mean([x['K'] for x in c])))


def variants(sel_off, sel_nd, comb):
    """(part, label, ds, src, clustering, used-for-a-hypothesis)."""
    V = [('base', 'baseline: CEBRA o10 + kmeans K 4 (T17 primary)', 'control', 'cebra_o10', 'kmeans4', True)]
    for K in (8, 12, 16):
        V.append(('A', f'kmeans K {K}, many-to-one', 'control', 'cebra_o10', f'kmeans{K}', True))
    V.append(('A', 'kmeans K by silhouette (label-free pick)', 'control', 'cebra_o10', 'kmeans_sil', True))
    for o in (20, 40):
        V.append(('B', f'CEBRA offset {o} ({o * 0.05:g} s) + kmeans4', 'control', f'cebra_o{o}', 'kmeans4', True))
    if sel_off is not None:
        V.append(('B', f'offset by consistency (label-free pick = {sel_off})', 'control', f'cebra_o{sel_off}',
                  'kmeans4', True))
    V.append(('C1', 'sticky HMM K 4 (full cov, per episode)', 'control', 'cebra_o10', 'shmm4', True))
    V.append(('C2', 'rSLDS K 4 (ssm, per episode)', 'control', 'cebra_o10', 'rslds4', True))
    for d in G.NDT_DIMS:
        tag = ' (label-free pick)' if d == sel_nd else ' (not selected)'
        V.append(('D', f'NDT z {d}{tag} + kmeans4', 'control', f'ndt_z{d}', 'kmeans4', d == sel_nd))
    if comb is not None:
        V.append(('E', f'combined: {comb["src"]} + sticky HMM K 8, many-to-one', 'control', comb['src'], 'shmm8', True))
        V.append(('E', f'combined on FRESH: {comb["src"]} + sticky HMM K 8', 'fresh', comb['src'], 'shmm8', True))
        V.append(('E', 'fresh reference: baseline (CEBRA o10 + kmeans4)', 'fresh', comb['src'] if comb['src'] ==
                  'cebra_o10' else 'T17', 'kmeans4', False))
    # extra rows (not in any hypothesis): sticky HMM K 8 on the baseline and on NDT, kmeans K 8 on NDT
    V.append(('extra', 'baseline latents + sticky HMM K 8', 'control', 'cebra_o10', 'shmm8', False))
    if sel_nd is not None:
        V.append(('extra', f'NDT z {sel_nd} + kmeans K 8', 'control', f'ndt_z{sel_nd}', 'kmeans8', False))
        V.append(('extra', f'NDT z {sel_nd} + sticky HMM K 8', 'control', f'ndt_z{sel_nd}', 'shmm8', False))
        V.append(('extra', f'NDT small (2 layers, d 64) z {sel_nd} + kmeans4', 'control', f'ndts_z{sel_nd}',
                  'kmeans4', False))
        V.append(('extra', f'NDT small (2 layers, d 64) z {sel_nd} + kmeans K 16', 'control', f'ndts_z{sel_nd}',
                  'kmeans16', False))
    if comb is not None:
        for cl in ('kmeans8', 'kmeans12', 'kmeans16', 'shmm4'):
            V.append(('extra', f'fresh, post hoc: {comb["src"]} + {cl}', 'fresh', comb['src'], cl, False))
    if sel_off is not None:
        V.append(('extra', f'CEBRA o{sel_off} + sticky HMM K 8', 'control', f'cebra_o{sel_off}', 'shmm8', False))
    return V


def fmt(x, p=3):
    return '' if x is None else f'{x:.{p}f}'


def few_table(U, srcs):
    rows = []
    for src in srcs:
        for n in ('5', '20', '50'):
            v = [d['bacc'] for k, r in U.items() if k[0] == 'control' and k[1] == src and k[2] == 'calib' and r.get('few')
                 for d in r['few'][n]]
            if v:
                rows.append(dict(src=src, n_eps=int(n), mean=float(np.mean(v)), sd=float(np.std(v, ddof=1)), n=len(v)))
    return rows


def summary():
    FIG.mkdir(parents=True, exist_ok=True)
    U, R = load()
    rd = lambda p: json.loads(p.read_text()) if p.exists() else None   # noqa: E731
    so, sn, comb = rd(OUT / 'selection_offset.json'), rd(OUT / 'selection_ndt.json'), rd(OUT / 'combined.json')
    sel_off = so['selected'] if so else None
    sel_nd = sn['selected'] if sn else None
    V = variants(sel_off, sel_nd, comb)
    table, S = [], {}
    for part, label, ds, src, cl, used in V:
        for cfg in G.CFGS:
            c = t17_fresh_baseline(cfg) if src == 'T17' else cells(U, R, ds, src, cfg, cl)
            st = stats(c)
            S[(part, label, cfg)] = st
            if st is None:
                continue
            base = S.get(('base', V[0][1], cfg)) if ds == 'control' else None
            if ds == 'fresh':
                fb = t17_fresh_baseline(cfg) if comb and comb['src'] != 'cebra_o10' else cells(U, R, 'fresh',
                                                                                                 'cebra_o10', cfg, 'kmeans4')
                base = stats(fb)
            table.append(dict(part=part, variant=label, ds=ds, src=src, clustering=cl, wiring=WIRING[cfg],
                              used=used, **st, delta=(st['mean'] - base['mean']) if base else None,
                              ceiling=CEILING[(ds, cfg)]))
    with open(FIG / 'results.csv', 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['part', 'variant', 'dataset', 'latents', 'clustering', 'wiring', 'n', 'bacc_mean', 'bacc_sd',
                    'fold_sd', 'delta_vs_baseline', 'recall_b', 'recall_h', 'recall_t', 'recall_a', 'ami_state',
                    'ami_word', 'probe', 'K_mean', 'used_for_hypothesis', 'supervised_ceiling'])
        for t in table:
            w.writerow([t['part'], t['variant'], t['ds'], t['src'], t['clustering'], t['wiring'], t['n'],
                        fmt(t['mean'], 4), fmt(t['sd'], 4), fmt(t['fold_sd'], 4), fmt(t['delta'], 4),
                        *[f'{x:.3f}' for x in t['recall']], fmt(t['ami_state']), fmt(t['ami_word']), fmt(t['probe']),
                        f'{t["K_mean"]:.1f}', t['used'], t['ceiling']])
    # all units x clusterings
    with open(FIG / 'results_all_units.csv', 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['dataset', 'latents', 'wiring', 'seed', 'fold', 'clustering', 'K', 'bacc', 'recall_b', 'recall_h',
                    'recall_t', 'recall_a', 'ami_state', 'ami_word', 'probe'])
        for k, r in sorted(U.items()):
            for cl, row in r['rows'].items():
                w.writerow([k[0], k[1], WIRING[k[2]], k[3], k[4], cl, row['K'], f'{row["bacc"]:.4f}',
                            *[f'{x:.3f}' for x in row['recall']], f'{row["ami_state"]:.4f}', f'{row["ami_word"]:.4f}',
                            f'{r["probe"]["bacc"]:.4f}'])
        for k, r in sorted(R.items()):
            row = r['rows']['rslds4']
            w.writerow([k[0], k[1], WIRING[k[2]], k[3], k[4], 'rslds4', row['K'], f'{row["bacc"]:.4f}',
                        *[f'{x:.3f}' for x in row['recall']], f'{row["ami_state"]:.4f}', f'{row["ami_word"]:.4f}', ''])
    few = few_table(U, ['cebra_o10'] + ([f'ndt_z{sel_nd}'] if sel_nd else []))
    hyp = hypotheses(S, V, sel_off, sel_nd, comb)
    (FIG / 'hypotheses.json').write_text(json.dumps(hyp, indent=1))
    res = resources(U, R)
    md = render(table, few, hyp, res, so, sn, comb, U)
    (FIG / 'summary.md').write_text(md)
    (OUT / 'summary.md').write_text(md)
    figures(table, few, S, V)
    print(md)


def get(S, V, part, cl=None, src=None, cfg='calib', ds='control'):
    for p, label, d, s, c, _ in V:
        if p == part and (cl is None or c == cl) and (src is None or s == src) and d == ds:
            return S.get((p, label, cfg))
    return None


def verdict(conds):
    if all(conds):
        return 'holds'
    return 'partly' if any(conds) else 'does not hold'


def hypotheses(S, V, sel_off, sel_nd, comb):
    H = {}
    b = get(S, V, 'base')
    bs = get(S, V, 'base', cfg='shuffle')
    if b:
        ks = {K: get(S, V, 'A', f'kmeans{K}') for K in (8, 12, 16)}
        d = {K: v['mean'] - b['mean'] for K, v in ks.items() if v}
        sil = get(S, V, 'A', 'kmeans_sil')
        best = max(d.values()) if d else None
        H['H1'] = dict(statement='K = 8-16 many-to-one beats K = 4 by >= 0.03 (control, real)',
                       baseline=b['mean'], deltas={str(k): v for k, v in d.items()},
                       silhouette_pick_delta=sil['mean'] - b['mean'] if sil else None, silhouette_K_mean=sil and sil['K_mean'],
                       verdict='holds' if best is not None and best >= 0.03 else ('partly' if best and best > 0 else
                                                                                   'does not hold'))
        od = {}
        rec = {}
        for o in (20, 40):
            v = get(S, V, 'B', src=f'cebra_o{o}')
            if v:
                od[o] = v['mean'] - b['mean']
                rec[o] = v['recall'][0]
        c1 = bool(od) and max(od.values()) >= 0.03
        c2 = bool(rec) and max(rec.values()) > b['recall'][0]
        H['H2'] = dict(statement='offset 20 or 40 beats offset 10 by >= 0.03, and baseline-state recall rises',
                       deltas={str(k): v for k, v in od.items()}, baseline_recall={'10': b['recall'][0],
                                                                                  **{str(k): v for k, v in rec.items()}},
                       label_free_pick=sel_off, verdict=verdict([c1, c2]) if od else 'not run')
        hm = get(S, V, 'C1', 'shmm4')
        rs = get(S, V, 'C2', 'rslds4')
        dd = {k: v['mean'] - b['mean'] for k, v in (('shmm4', hm), ('rslds4', rs)) if v}
        bestc = max(dd.values()) if dd else None
        H['H3'] = dict(statement='sticky HMM or rSLDS beats k-means by >= 0.03 (control, real)', deltas=dd,
                       verdict='holds' if bestc is not None and bestc >= 0.03 else ('partly' if bestc and bestc > 0
                                                                                    else 'does not hold'))
        if sel_nd:
            nd = get(S, V, 'D', src=f'ndt_z{sel_nd}')
            if nd:
                H['H4'] = dict(statement='NDT + kmeans4 >= 0.72 and its latent probe >= 0.80', ndt_dim=sel_nd,
                               kmeans4=nd['mean'], sd=nd['sd'], probe=nd['probe'], baseline_probe=b['probe'],
                               verdict=verdict([nd['mean'] >= 0.72, nd['probe'] >= 0.80]))
    if comb:
        fr = get(S, V, 'E', 'shmm8', ds='fresh')
        fs = get(S, V, 'E', 'shmm8', ds='fresh', cfg='shuffle')
        if fr and fs:
            gap = fr['mean'] - fs['mean']
            fsd = max(fr['fold_sd'], fs['fold_sd'])
            H['H5'] = dict(statement='combined >= 0.78 on fresh (real) and above shuffled by > one fold SD',
                           combined=comb, fresh_real=fr['mean'], fresh_real_sd=fr['sd'], fresh_shuffled=fs['mean'],
                           gap=gap, fold_sd=fsd, verdict=verdict([fr['mean'] >= 0.78, gap > fsd]))
    return H


def resources(U, R):
    parts = {}

    def part_of(k):
        ds, src = k[0], k[1]
        if ds == 'fresh':
            return 'E fresh'
        if src == 'cebra_o10':
            return 'A + C1 (+ few-label) on baseline latents'
        if src.startswith('cebra'):
            return 'B offsets'
        if src.startswith('ndts'):
            return 'D extra: small NDT (outside the brief)'
        return 'D NDT (incl. the one-fold projection)'
    for k, r in U.items():
        p = part_of(k)
        q = parts.setdefault(p, dict(units=0, fitted=0, s=0.0, rss=0.0))
        q['units'] += 1
        q['fitted'] += int(r['fresh_fit'])
        q['s'] += r['unit_wall_s']                   # includes the latent fit of a fitted unit
        q['rss'] = max(q['rss'], r['maxrss_mb'])
    for k, r in R.items():
        q = parts.setdefault('C2 rSLDS', dict(units=0, fitted=0, s=0.0, rss=0.0))
        q['units'] += 1
        q['fitted'] += 1
        q['s'] += r['unit_wall_s']
    rows = [dict(part=p, units=q['units'], fitted_units=q['fitted'], worker_h=q['s'] / 3600,
                 mean_unit_s=q['s'] / max(q['units'], 1), peak_rss_mb=q['rss']) for p, q in parts.items()]
    walls = []
    if (OUT / 'wall.csv').exists():
        for line in (OUT / 'wall.csv').read_text().splitlines():
            j, n, w, s, t = line.split(',')
            walls.append(dict(jobs=j, n_jobs=int(n), workers=int(w), wall_h=float(s) / 3600, finished=t))
    with open(FIG / 'resources.csv', 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['kind', 'part / jobs', 'units', 'fitted_units', 'worker_h', 'mean_unit_s', 'peak_rss_mb',
                    'workers', 'wall_h', 'finished'])
        for r in rows:
            w.writerow(['part', r['part'], r['units'], r['fitted_units'], f'{r["worker_h"]:.2f}',
                        f'{r["mean_unit_s"]:.0f}', f'{r["peak_rss_mb"]:.0f}', '', '', ''])
        for r in walls:
            w.writerow(['run', r['jobs'], r['n_jobs'], '', '', '', '', r['workers'], f'{r["wall_h"]:.2f}', r['finished']])
    (OUT / 'resources.csv').write_text((FIG / 'resources.csv').read_text())
    return dict(parts=rows, walls=walls, total_worker_h=sum(r['worker_h'] for r in rows))


def render(table, few, hyp, res, so, sn, comb, U):
    L = ['# W7 T18 close the gap: auto-generated tables', '',
         'mean +- SD over seeds x folds (3 x 5); fold SD = SD of the 5 seed-averaged fold means; delta = vs the '
         'baseline of the same wiring (control: CEBRA o10 + kmeans4; fresh: the same on the fresh episodes); recall '
         'b / h / t / a; probe = latent linear probe (inner-CV C) of the latents of that row.', '',
         '| part | variant | data | wiring | n | bacc | fold SD | delta | recall b / h / t / a | AMI state | AMI word | '
         'probe | K |', '|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for t in table:
        dl = '' if t['delta'] is None else f"{t['delta']:+.3f}"
        rc = ' / '.join(f'{x:.2f}' for x in t['recall'])
        L.append(f"| {t['part']} | {t['variant']} | {t['ds']} | {t['wiring']} | {t['n']} | {t['mean']:.3f} +- "
                 f"{t['sd']:.3f} | {t['fold_sd']:.3f} | {dl} | {rc} | {t['ami_state']:.3f} | {t['ami_word']:.3f} | "
                 f"{fmt(t['probe'])} | {t['K_mean']:.1f} |")
    L += ['', '## Label-free picks', '']
    if so:
        L.append('Offset (run-to-run consistency, real wiring): ' + ', '.join(
            f'{k}: {v["consistency"]:.3f}' for k, v in so['stats'].items()) + f' -> **{so["selected"]}**')
    if sn:
        L.append('NDT dim (validation masked Poisson loss, real wiring): ' + ', '.join(
            f'{k}: {v["val_masked"]:.5f} +- {v["sd"]:.5f}' for k, v in sn['stats'].items()) + f' -> **{sn["selected"]}**')
    ks = [r['cluster']['k_sil'] for k, r in U.items() if k[0] == 'control' and k[1] == 'cebra_o10']
    if ks:
        L.append(f'Silhouette K on the baseline latents (per unit): ' + ', '.join(
            f'K {k}: {ks.count(k)}' for k in G.KS))
    dw = [(r['cluster'][f'shmm{K}']['strength'], r['cluster'][f'shmm{K}']['fitted_dwell'],
           r['cluster'][f'shmm{K}']['viterbi_mean_run_bins']) for k, r in U.items() for K in (4, 8)
          if k[0] == 'control' and k[1] == 'cebra_o10']
    if dw:
        a = np.array(dw)
        L.append(f'Sticky HMM on the baseline latents: prior strength median {np.median(a[:, 0]):.0f}, fitted expected '
                 f'dwell {a[:, 1].mean():.1f} bins, mean Viterbi run {a[:, 2].mean():.1f} bins')
    if comb:
        L.append(f'Combined method (rule fixed in the brief): {json.dumps(comb)}')
    L += ['', '## Few-label curve (L2 logistic, C = 1, on n labelled training episodes; 3 draws x 3 seeds x 5 folds)',
          '', '| latents | n episodes | bacc | n |', '|---|---|---|---|']
    for r in few:
        L.append(f'| {r["src"]} | {r["n_eps"]} | {r["mean"]:.3f} +- {r["sd"]:.3f} | {r["n"]} |')
    L += ['', '## Hypotheses', '', '| | statement | verdict | numbers |', '|---|---|---|---|']
    for k, v in hyp.items():
        nums = {a: b for a, b in v.items() if a not in ('statement', 'verdict', 'combined')}
        L.append(f'| {k} | {v["statement"]} | **{v["verdict"]}** | {json.dumps(nums, default=lambda x: round(x, 3))} |')
    L += ['', '## Resources', '', '| part | units | fitted | worker-h | mean unit s | peak RSS MB |', '|---|---|---|---|---|---|']
    for r in res['parts']:
        L.append(f'| {r["part"]} | {r["units"]} | {r["fitted_units"]} | {r["worker_h"]:.2f} | {r["mean_unit_s"]:.0f} | '
                 f'{r["peak_rss_mb"]:.0f} |')
    L.append(f'| **total** | | | **{res["total_worker_h"]:.1f}** | | |')
    L += ['', '| run | jobs | workers | wall h | finished |', '|---|---|---|---|---|']
    for r in res['walls']:
        L.append(f'| {r["jobs"]} | {r["n_jobs"]} | {r["workers"]} | {r["wall_h"]:.2f} | {r["finished"]} |')
    return '\n'.join(L) + '\n'


def figures(table, few, S, V):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows = [t for t in table if t['ds'] == 'control' and t['part'] in ('A', 'B', 'C1', 'C2', 'D', 'E') and t['used']]
    labels = list(dict.fromkeys(t['variant'] for t in rows))
    fig, ax = plt.subplots(figsize=(11, 0.45 * len(labels) + 2))
    y = np.arange(len(labels))
    for j, (cfg, col) in enumerate((('real', '#2a6fdb'), ('shuffled', '#e07b39'))):
        d = [next((t for t in rows if t['variant'] == l and t['wiring'] == cfg), None) for l in labels]
        ax.barh(y + (j - 0.5) * 0.38, [t['delta'] if t else 0 for t in d], 0.38, color=col, label=f'{cfg} wiring',
                xerr=[t['sd'] if t else 0 for t in d], error_kw=dict(lw=0.8, alpha=0.6))
    b = S.get(('base', V[0][1], 'calib'))
    if b:
        ax.axvline(CEILING[('control', 'calib')] - b['mean'], color='k', ls='--', lw=1)
        ax.text(CEILING[('control', 'calib')] - b['mean'], -0.6, 'supervised\nceiling (real) ', fontsize=8, ha='right')
    ax.axvline(0, color='grey', lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel('balanced accuracy minus baseline (same wiring), control, full track; bars +- SD over seeds x folds')
    ax.legend(loc='lower left', fontsize=8)
    ax.set_title('T18: how much each idea closes the gap (baseline CEBRA o10 + k-means 4)')
    fig.tight_layout()
    fig.savefig(FIG / 'deltas.png', dpi=130)
    plt.close(fig)
    if few:
        fig, ax = plt.subplots(figsize=(6, 4))
        for src, col in (('cebra_o10', '#2a6fdb'), (next((r['src'] for r in few if r['src'].startswith('ndt')), None),
                                                    '#3a9d5d')):
            r = [x for x in few if x['src'] == src]
            if not r:
                continue
            ax.errorbar([x['n_eps'] for x in r], [x['mean'] for x in r], [x['sd'] for x in r], marker='o', color=col,
                        capsize=3, label=f'{src}: logistic on n labelled episodes')
            lf = next((t for t in table if t['src'] == src and t['clustering'] == 'kmeans4' and t['ds'] == 'control'
                       and t['wiring'] == 'real'), None)
            if lf:
                ax.axhline(lf['mean'], color=col, ls=':', lw=1)
                ax.plot([96], [lf['probe']], marker='s', color=col, ls='none')
        ax.axhline(CEILING[('control', 'calib')], color='k', ls='--', lw=1, label='supervised biGRU (all labels)')
        ax.axhline(0.25, color='grey', ls='-', lw=0.6)
        ax.set_xscale('log')
        ax.set_xticks([5, 20, 50, 96])
        ax.set_xticklabels(['5', '20', '50', '96\n(probe)'])
        ax.set_xlabel('labelled training episodes')
        ax.set_ylabel('balanced accuracy, held-out fold')
        ax.set_title('Few-label curve (control, real wiring); dotted = label-free k-means 4', fontsize=9)
        ax.legend(fontsize=7, loc='lower right')
        fig.tight_layout()
        fig.savefig(FIG / 'few_label.png', dpi=130)
        plt.close(fig)


if __name__ == '__main__':
    summary()
