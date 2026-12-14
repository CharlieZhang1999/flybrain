#!/usr/bin/env python
"""W6 T16 summary: ablation table v0 -> final, full results table, size sweep, hypotheses, resources,
figures. Reads the unit JSONs of scripts/w6_decoder_fixes.py (results/w6/decoder_fixes/units/) and the
T15 units (results/w6/label_free/units/ + the T15 latent cache for the v0 recall / nuisance AMIs).
Per-state recall and AMIs of the v0 units come from the scorer (scripts/w6_label_free_score.py), the
only module that reads labels/.
Usage: python scripts/w6_decoder_fixes.py summary"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import w5_hidden_state_baseline as bl  # noqa: E402
from scripts import w6_label_free as lf  # noqa: E402
from scripts import w6_decoder_fixes as df  # noqa: E402

OUT, FIG = df.OUT, df.FIG
METH = {'pca': 'M1 PCA', 'cebra': 'M2 CEBRA', 'vae': 'M3 VAE'}
T15_METH = {'m1_pca': 'pca', 'm2_cebra': 'cebra', 'm3_vae': 'vae'}
STATES = ('baseline', 'hunger', 'thirst', 'arousal')
K4_KINDS = ('kmeans4', 'hmm4', 'gmm4', 'cp4', 'tkm4', 'shmm4')


# ---------------------------------------------------------------- loading
def _flat(base, rows, probe=None, nuis=None):
    out = []
    for name, r in rows.items():
        d = dict(base, clust=name, K=r.get('K'), bacc=r['bacc'], ami_state=r['ami_state'], ami_word=r.get('ami_word'),
                 ami_loom=r.get('ami_loom'), ami_bg=r.get('ami_bg'))
        for i, s in enumerate(STATES):
            d[f'rec_{s}'] = r['recall'][i] if r.get('recall') else np.nan
        if probe is not None:
            d.update(probe=probe.get('bacc'), probe_c1=probe.get('bacc_c1', probe.get('bacc')))
            for i, s in enumerate(STATES):
                d[f'probe_rec_{s}'] = probe['recall'][i] if probe.get('recall') else np.nan
        if nuis is not None:
            d['r2_bg'] = nuis.get('r2_bg')
        out.append(d)
    return out


def _val_min_it(curve):
    v = [(c['val'], c['it']) for c in (curve or []) if c.get('val') is not None]
    return min(v)[1] if v else None


def load_units():
    recs, fits = [], []
    for p in sorted((OUT / 'units').glob('*.json')):
        u = json.loads(p.read_text())
        if u.get('suite') == 'consensus':
            base = dict(spec=u['spec'], suite='consensus', cfg=u['cfg'], track=u['track'], seed=-1, fold=u['fold'],
                        nseed=len(u['seeds']))
            recs += _flat(base, u['rows'])
            continue
        base = dict(spec=u['spec'], suite=u['suite'], cfg=u['cfg'], track=u['track'], seed=u['seed'], fold=u['fold'])
        recs += _flat(base, u['rows'], u['probe'], u['nuisance'])
        f, c = u['fit'], u['cluster']
        fits.append(dict(base, method=df.LATENT_SPECS[u['spec']]['method'], fit_s=f.get('fit_s'),
                         front_s=f.get('front_s'), fit_wall_s=f.get('fit_wall_s'), fit_rss=f.get('fit_maxrss_mb'),
                         cluster_s=c.get('cluster_wall_s'), unit_rss=u.get('maxrss_mb'), threads=f.get('threads'),
                         val=f.get('val_infonce', f.get('val_nll')), size=f.get('dim', f.get('z', f.get('n_pc'))),
                         plateau_train=f.get('plateau_delta_train'), plateau_val=f.get('plateau_delta_val'),
                         n_pc=f.get('n_pc'), pa_n=f.get('pa_n'), n90=f.get('n90'), var_kept=f.get('var_kept'),
                         ridge_r2_train=f.get('ridge_r2_train'), ridge_r2_test=f.get('ridge_r2_test'),
                         ridge_alpha_median=f.get('ridge_alpha_median'),
                         k_star=(c.get('ksel') or {}).get('k_star'), k_bic=(c.get('ksel') or {}).get('k_bic'),
                         kappa=(c.get('shmm') or {}).get('kappa'), dwell=(c.get('shmm') or {}).get('dwell_bins'),
                         cp_switch=c.get('cp4_frac_switch_test'), es_best_it=f.get('es_best_it'),
                         es_stop_it=f.get('es_stop_it'),
                         val_min_it=_val_min_it(f.get('curve'))))
    return pd.DataFrame(recs), pd.DataFrame(fits)


def load_v0():
    """T15 units (3 seeds x 5 folds) as the v0 rows, with recall / nuisance AMIs from the T15 cache."""
    from scripts import w6_label_free_score as sc
    specs = df.load_specs()
    folds = bl.folds(np.arange(bl.N_EP), bl.N_FOLD, bl.SEED)
    recs = []
    units = sorted((lf.OUT / 'units').glob('m*_*.json'))
    for p in units:
        u = json.loads(p.read_text())
        te = folds[u['fold']]
        cache = df.LF_CACHE / f'{u["method"]}_{u["cfg"]}_{u["track"]}_s{u["seed"]}_f{u["fold"]}.npz'
        rows = {}
        z = np.load(cache) if cache.exists() else None
        for r in u['rows']:
            name = f'{r["clust"]}{r["K"]}'
            d = dict(r, K=r['K'])
            if z is not None:
                d.update(sc.score_fixed(z[f'c_{name}'].astype(np.int64), te, r['map'], specs))
            rows[name] = d
        base = dict(spec=f'v0_{T15_METH[u["method"]]}', suite='t15', cfg=u['cfg'], track=u['track'], seed=u['seed'],
                    fold=u['fold'])
        recs += _flat(base, rows, dict(bacc=u['probe'], bacc_c1=u['probe']))
    df0 = pd.DataFrame(recs)
    for p in sorted((lf.OUT / 'units').glob('alias_*.json')):
        al = json.loads(p.read_text())
        src = df0[(df0.cfg == al['cfg']) & (df0.track == al['same_as'])].copy()
        src['track'] = al['track']
        df0 = pd.concat([df0, src], ignore_index=True)
    return df0


def add_aliases(d):
    """calib no_direct = calib no_hop1 (same active neurons), as in T11 / T15."""
    src = d[(d.cfg == 'calib') & (d.track == 'no_hop1')].copy()
    if len(src) and not len(d[(d.cfg == 'calib') & (d.track == 'no_direct')]):
        src['track'] = 'no_direct'
        d = pd.concat([d, src], ignore_index=True)
    return d


# ---------------------------------------------------------------- aggregation
AGG_COLS = ['bacc', 'ami_state', 'ami_word', 'ami_loom', 'ami_bg', 'probe', 'probe_c1', 'r2_bg'] + \
           [f'rec_{s}' for s in STATES]


def agg(d, keys):
    g = d.groupby(keys, dropna=False)
    out = g.size().rename('n').to_frame()
    for c in AGG_COLS:
        if c in d:
            out[c] = g[c].mean()
            out[c + '_sd'] = g[c].std()
    # SD over the fold means (seed-averaged), for H2
    fm = d.groupby(keys + ['fold'], dropna=False).bacc.mean().groupby(keys, dropna=False).std()
    out['bacc_fold_sd'] = fm
    return out.reset_index()


def step_frame(units, v0, sel):
    """Rows for each ablation step: (step, method, spec, clust) on calib/shuffle x tracks."""
    parts = []
    v0 = v0.copy()
    v0['method'] = v0.spec.str.replace('v0_', '')
    v0['step'] = 'v0'
    parts.append(v0)
    u = units.copy()
    u['method'] = u.spec.map(lambda s: df.LATENT_SPECS[s]['method'])
    t15k = ('kmeans4', 'hmm4', 'kmeans8', 'hmm8')

    def take(step, specs, kinds=None, suite=None, cfg=None):
        d = u[u.spec.isin(specs)]
        if suite is not None:
            d = d[d.suite.isin(suite)]
        if kinds is not None:
            d = d[d.clust.isin(kinds)]
        if cfg is not None:
            d = d[d.cfg == cfg]
        d = d.copy()
        d['step'] = step
        return d
    parts.append(take('v1', ['pca_v1', 'cebra_v1', 'vae_v1'], suite=['t15']))
    v2 = ['pca_v1', 'cebra_v2', 'vae_v2_z8']
    parts.append(take('v2', v2, t15k, suite=['full'], cfg='calib'))
    parts.append(take('v3', v2, suite=['full', 'consensus'], cfg='calib'))
    v4 = ['pca_v1', 'cebra_v4_d8', 'vae_v2_z8']
    parts.append(take('v4', v4, suite=['full', 'consensus'], cfg='calib'))
    fin = [sel['pca'], sel['cebra'], sel['vae']]
    d = take('final', fin, suite=['full', 'consensus'])
    parts.append(d)
    parts.append(take('final_es', ['cebra_v4_d32_es'], suite=['full', 'consensus']))
    a = pd.concat(parts, ignore_index=True)
    a = add_aliases(a[a.step != 'v0']).pipe(lambda x: pd.concat([a[a.step == 'v0'], x], ignore_index=True))
    return a


# ---------------------------------------------------------------- size selection (label-free)
def sizes(units, fits):
    """Size-sweep records and the label-free choice; accuracy shown next to it but not used."""
    out = {}
    # CEBRA: dims on seeds 0-2 (cut 2), the v4 sampler; consistency on the validation episodes
    folds = bl.folds(np.arange(bl.N_EP), bl.N_FOLD, bl.SEED)
    recs = []
    for d in df.CEBRA_DIMS_SWEEP:
        spec = f'cebra_v4_d{d}'
        for f in range(5):
            tr = np.setdiff1d(np.arange(bl.N_EP), folds[f])
            _, va = df.val_split(len(tr), f)
            Zs = []
            for s in range(3):
                p = df.latent_path(spec, 'calib', 'full', s, f)
                if not p.exists():
                    continue
                with np.load(p) as z:
                    Zs.append(z['Ztr'].astype(np.float64)[va])
            cons = df.consistency(Zs) if len(Zs) > 1 else None
            for s in range(3):
                r = fits[(fits.spec == spec) & (fits.seed == s) & (fits.fold == f) & (fits.cfg == 'calib')
                         & (fits.track == 'full')]
                if len(r):
                    recs.append(dict(size=d, seed=s, fold=f, val=float(r.val.iloc[0]), consistency=cons))
    out['cebra'] = (df.select_size(recs, 'cebra') if recs else None, recs)
    recs = []
    for z in df.VAE_DIMS_SWEEP:
        r = fits[(fits.spec == f'vae_v2_z{z}') & (fits.seed < 3) & (fits.cfg == 'calib') & (fits.track == 'full')]
        recs += [dict(size=z, seed=int(x.seed), fold=int(x.fold), val=float(x.val)) for x in r.itertuples()]
    out['vae'] = (df.select_size(recs, 'vae') if recs else None, recs)
    return out


def size_table(units, fits, sel_info):
    rows = []
    u = units[(units.cfg == 'calib') & (units.track == 'full') & (units.seed < 3) & (units.seed >= 0)]
    for meth, spec_of, grid in (('cebra', lambda d: f'cebra_v4_d{d}', df.CEBRA_DIMS_SWEEP),
                                ('vae', lambda z: f'vae_v2_z{z}', df.VAE_DIMS_SWEEP)):
        sel, _ = sel_info[meth]
        for z in grid:
            d = u[u.spec == spec_of(z)]
            st = sel['stats'].get(z, {}) if sel else {}
            rows.append(dict(method=meth, size=z, n=int(d[d.clust == 'cp4'].shape[0]),
                             criterion=('val InfoNCE' if meth == 'cebra' else 'val Poisson NLL / bin'),
                             val=st.get('val'), val_sd=st.get('val_sd'), consistency=st.get('consistency'),
                             selected=bool(sel and sel['selected'] == z),
                             bacc_cp4_NOT_USED=d[d.clust == 'cp4'].bacc.mean(),
                             bacc_hmm4_NOT_USED=d[d.clust == 'hmm4'].bacc.mean(),
                             probe_NOT_USED=d[d.clust == 'cp4'].probe.mean()))
    # PCA: parallel analysis (per fold) vs the T15 cap
    f = fits[(fits.spec == 'pca_pa') & (fits.cfg == 'calib') & (fits.track == 'full')]
    for spec, lab in (('pca_v1', 'T15: 90 % var, cap 50'), ('pca_pa', 'parallel analysis')):
        d = u[u.spec == spec]
        ff = fits[(fits.spec == spec) & (fits.cfg == 'calib') & (fits.track == 'full')]
        rows.append(dict(method='pca', size=f'{lab}: {ff.n_pc.mean():.0f} PCs (range {ff.n_pc.min():.0f}-{ff.n_pc.max():.0f})'
                         if len(ff) else lab, n=int(d[d.clust == 'cp4'].shape[0]),
                         criterion='parallel analysis (Horn, 95th pct)' if spec == 'pca_pa' else 'T15 rule',
                         val=None, val_sd=None,
                         consistency=(f'90 % var needs {f.n90.mean():.0f} PCs' if len(f) and f.n90.notna().all()
                                      else ('90 % var not reached in 300 PCs' if len(f) else None)),
                         selected=spec == 'pca_pa', bacc_cp4_NOT_USED=d[d.clust == 'cp4'].bacc.mean(),
                         bacc_hmm4_NOT_USED=d[d.clust == 'hmm4'].bacc.mean(),
                         probe_NOT_USED=d[d.clust == 'cp4'].probe.mean()))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- tables
def pm(m, s, k=3):
    if m is None or (isinstance(m, float) and np.isnan(m)):
        return ''
    return f'{m:.{k}f}' if s is None or (isinstance(s, float) and np.isnan(s)) else f'{m:.{k}f} ± {s:.{k}f}'


PRIMARY_OF_STEP = {'v0': 'hmm4', 'v1': 'hmm4', 'v2': 'hmm4', 'v3': 'cp4', 'v4': 'cp4', 'final': 'cp4', 'final_es': 'cp4'}
STEPS_ORDER = ('v0', 'v1', 'v2', 'v3', 'v4', 'final', 'final_es')


def ablation(a):
    """One row per step x method on full / calib (+ shuffled for v0 and final)."""
    t = agg(a, ['step', 'method', 'cfg', 'track', 'clust'])
    rows = []
    for step in STEPS_ORDER:
        for m in ('pca', 'cebra', 'vae'):
            for cfg in ('calib', 'shuffle'):
                d = t[(t.step == step) & (t.method == m) & (t.cfg == cfg) & (t.track == 'full')]
                if not len(d):
                    continue
                prim = d[d.clust == PRIMARY_OF_STEP[step]]
                k4 = d[d.clust.isin(K4_KINDS + tuple(f'cons_{k}' for k in df.CONSENSUS_OF))]
                best = k4.loc[k4.bacc.idxmax()] if len(k4) else None
                cons = d[d.clust == 'cons_cp4']
                hm, km = d[d.clust == 'hmm4'], d[d.clust == 'kmeans4']
                p = prim.iloc[0] if len(prim) else None
                rows.append(dict(step=step, method=METH[m], wiring='real' if cfg == 'calib' else 'shuffled',
                                 primary=PRIMARY_OF_STEP[step], n=int(p.n) if p is not None else 0,
                                 bacc=pm(p.bacc, p.bacc_sd) if p is not None else '',
                                 best_K4_posthoc=f'{pm(best.bacc, best.bacc_sd)} ({best.clust})' if best is not None else '',
                                 consensus_cp4=pm(cons.bacc.iloc[0], cons.bacc_sd.iloc[0]) if len(cons) else '',
                                 hmm4_T15kind=pm(hm.bacc.iloc[0], hm.bacc_sd.iloc[0]) if len(hm) else '',
                                 kmeans4_T15kind=pm(km.bacc.iloc[0], km.bacc_sd.iloc[0]) if len(km) else '',
                                 probe=pm(p.probe, p.probe_sd) if p is not None else '',
                                 probe_C1=pm(p.probe_c1, p.probe_c1_sd) if p is not None else '',
                                 ami_state=pm(p.ami_state, None) if p is not None else '',
                                 ami_bg=pm(p.ami_bg, None) if p is not None else '',
                                 ami_word=pm(p.ami_word, None) if p is not None else '',
                                 ami_loom=pm(p.ami_loom, None) if p is not None else '',
                                 r2_bg=pm(p.get('r2_bg'), None) if p is not None else '',
                                 _bacc=p.bacc if p is not None else np.nan))
    return pd.DataFrame(rows)


def results_table(a):
    t = agg(a, ['step', 'method', 'cfg', 'track', 'clust'])
    t = t[t.step.isin(['v0', 'final', 'final_es'])]
    t['wiring'] = t.cfg.map({'calib': 'real', 'shuffle': 'shuffled'})
    return t


def md_table(d, cols):
    lines = ['| ' + ' | '.join(cols) + ' |', '|' + '---|' * len(cols)]
    for _, r in d.iterrows():
        lines.append('| ' + ' | '.join('' if pd.isna(r[c]) else (f'{r[c]:.3f}' if isinstance(r[c], float) else str(r[c]))
                                       for c in cols) + ' |')
    return '\n'.join(lines)


def results_md(t):
    lines = ['| step | method | clust | track | wiring | n | bacc | recall b / h / t / a | AMI state | AMI bg | AMI word | '
             'AMI loom | probe (inner-CV C) |', '|' + '---|' * 13]
    order = {'pca': 0, 'cebra': 1, 'vae': 2}
    t = t.sort_values(['step', 'track', 'cfg', 'method', 'clust'],
                      key=lambda c: c.map(order) if c.name == 'method' else
                      (c.map({x: i for i, x in enumerate(lf.TRACKS)}) if c.name == 'track' else c))
    for _, r in t.iterrows():
        rec = ' / '.join(f'{r[f"rec_{s}"]:.2f}' for s in STATES) if not pd.isna(r['rec_baseline']) else ''
        lines.append(f'| {r.step} | {METH[r.method]} | {r.clust} | {r.track} | {r.wiring} | {int(r.n)} | '
                     f'{pm(r.bacc, r.bacc_sd)} | {rec} | {pm(r.ami_state, None)} | {pm(r.ami_bg, None)} | '
                     f'{pm(r.ami_word, None)} | {pm(r.ami_loom, None)} | {pm(r.probe, r.probe_sd)} |')
    return '\n'.join(lines)


# ---------------------------------------------------------------- hypotheses
def hypotheses(a, t):
    H = {}
    fin = t[(t.step == 'final') & (t.track == 'full')]
    prim = fin[fin.clust == 'cp4']
    cr, cs = prim[prim.cfg == 'calib'], prim[prim.cfg == 'shuffle']
    k4 = fin[fin.clust.isin(K4_KINDS + tuple(f'cons_{k}' for k in df.CONSENSUS_OF)) & (fin.cfg == 'calib')]
    if len(cr):
        b = cr.loc[cr.bacc.idxmax()]
        bb = k4.loc[k4.bacc.idxmax()]
        H['H1'] = dict(rule='final, primary cp4 clustering, best method, full / real, mean over seeds x folds >= 0.60',
                       best=METH[b.method], bacc=b.bacc, sd=b.bacc_sd, holds=bool(b.bacc >= 0.60),
                       posthoc_best=f'{METH[bb.method]} {bb.clust}', posthoc_bacc=bb.bacc, posthoc_sd=bb.bacc_sd)
    if len(cr) and len(cs):
        h2 = {}
        for m in ('pca', 'cebra', 'vae'):
            r, s = cr[cr.method == m], cs[cs.method == m]
            if len(r) and len(s):
                r, s = r.iloc[0], s.iloc[0]
                sd = max(r.bacc_fold_sd, s.bacc_fold_sd)
                h2[METH[m]] = dict(real=r.bacc, shuffled=s.bacc, gap=r.bacc - s.bacc, fold_sd=sd,
                                   seedfold_sd=max(r.bacc_sd, s.bacc_sd), holds=bool(r.bacc - s.bacc > sd))
        H['H2'] = dict(rule='final cp4: real - shuffled > one fold SD (SD of the 5 seed-averaged fold means, larger of '
                            'the two) for at least one method', per_method=h2,
                       holds=any(v['holds'] for v in h2.values()))
    v = t[(t.method == 'cebra') & (t.track == 'full') & (t.cfg == 'calib') & (t.clust == 'hmm4')]
    v0, v1 = v[v.step == 'v0'], v[v.step == 'v1']
    if len(v0) and len(v1):
        d1 = v1.probe_c1.iloc[0] - v0.probe_c1.iloc[0]
        H['H3'] = dict(rule='v1 - v0 CEBRA latent probe >= 0.10 (same probe: C = 1, as T15)', v0=v0.probe_c1.iloc[0],
                       v1=v1.probe_c1.iloc[0], gain=d1, v1_inner_cv_probe=v1.probe.iloc[0], holds=bool(d1 >= 0.10))
    v4 = t[(t.step == 'v4') & (t.method == 'cebra') & (t.track == 'full') & (t.cfg == 'calib')]
    v3 = t[(t.step == 'v3') & (t.method == 'cebra') & (t.track == 'full') & (t.cfg == 'calib')]
    if len(v4):
        pv4 = v4[v4.clust == 'cp4'].iloc[0]
        H['H4'] = dict(rule='v4 CEBRA AMI(clusters, bg tercile) < 0.15 on real wiring (primary cp4)',
                       v4_cp4=pv4.ami_bg, v4_hmm4=v4[v4.clust == 'hmm4'].ami_bg.iloc[0],
                       v3_cp4=v3[v3.clust == 'cp4'].ami_bg.iloc[0] if len(v3) else None,
                       v0_hmm4=v[v.step == 'v0'].ami_bg.iloc[0] if len(v0) else None,
                       r2_bg_v3=v3.r2_bg.mean() if len(v3) else None, r2_bg_v4=v4.r2_bg.mean(),
                       holds=bool(pv4.ami_bg < 0.15))
    nh = t[(t.step == 'final') & (t.track == 'no_hop1') & (t.cfg == 'calib') & (t.clust == 'cp4')]
    if len(nh):
        b = nh.loc[nh.bacc.idxmax()]
        nk = t[(t.step == 'final') & (t.track == 'no_hop1') & (t.cfg == 'calib')
               & t.clust.isin(K4_KINDS + tuple(f'cons_{k}' for k in df.CONSENSUS_OF))]
        bb = nk.loc[nk.bacc.idxmax()]
        H['H5'] = dict(rule='final cp4 best method on no-hop-1 / real >= 0.45', best=METH[b.method], bacc=b.bacc,
                       sd=b.bacc_sd, holds=bool(b.bacc >= 0.45), posthoc_best=f'{METH[bb.method]} {bb.clust}',
                       posthoc_bacc=bb.bacc)
    es = t[(t.step == 'final_es') & (t.method == 'cebra')]
    if len(es):
        x = {}
        for (cfg, track), d in es.groupby(['cfg', 'track']):
            p = d[d.clust == 'cp4']
            sfx = f'{cfg}_{track}'
            if len(p):
                x[sfx] = dict(cp4=p.bacc.iloc[0], cp4_sd=p.bacc_sd.iloc[0], cp4_fold_sd=p.bacc_fold_sd.iloc[0],
                              ami_bg_cp4=p.ami_bg.iloc[0],
                              **{f'{k}_posthoc': d[d.clust == k].bacc.iloc[0] for k in ('hmm4', 'kmeans4', 'tkm4',
                                                                                         'cons_cp4') if (d.clust == k).any()})
        H['extra_final_es'] = dict(rule='not a brief hypothesis: final CEBRA with early stopping on validation InfoNCE',
                                   **x)
    return H


# ---------------------------------------------------------------- iterations diagnostic
def iterations_table(units, fits):
    """CEBRA own loop at 3k vs 10k iterations (seeds 0-2, calib / full) and the early-stopped final:
    validation InfoNCE (label-free) next to the accuracy (not used for any choice)."""
    rows = []
    pairs = [('cebra_v2_3k', 'concat, d 8, 3k'), ('cebra_v2', 'concat, d 8, 10k'),
             ('cebra_v4_d8_3k', 'episode + bg, d 8, 3k'), ('cebra_v4_d8', 'episode + bg, d 8, 10k'),
             ('cebra_v4_d32', 'episode + bg, d 32, 10k (final)'),
             ('cebra_v4_d32_es', 'episode + bg, d 32, early stop (extra)')]
    for spec, lab in pairs:
        for cfg in ('calib', 'shuffle'):
            f = fits[(fits.spec == spec) & (fits.cfg == cfg) & (fits.track == 'full')]
            if not len(f):
                continue
            seeds = sorted(f.seed.unique())
            u = units[(units.spec == spec) & (units.cfg == cfg) & (units.track == 'full') & units.seed.isin(seeds)]
            row = dict(spec=spec, variant=lab, wiring='real' if cfg == 'calib' else 'shuffled', n=len(f),
                       val_infonce=f.val.mean(), val_sd=f.val.std(),
                       val_min_at_it_median=f.val_min_it.median() if f.val_min_it.notna().any() else None,
                       es_best_it_median=f.es_best_it.median() if 'es_best_it' in f and f.es_best_it.notna().any() else None,
                       es_stop_it_median=f.es_stop_it.median() if 'es_stop_it' in f and f.es_stop_it.notna().any() else None,
                       plateau_delta_train=f.plateau_train.mean())
            for k in ('cp4', 'hmm4', 'kmeans4'):
                row[f'bacc_{k}_NOT_USED'] = pm(u[u.clust == k].bacc.mean(), u[u.clust == k].bacc.std())
            row['probe_NOT_USED'] = u[u.clust == 'cp4'].probe.mean()
            row['ami_bg_cp4'] = u[u.clust == 'cp4'].ami_bg.mean()
            rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- confusion of the selected configuration
def confusions(sel):
    """Mean row-normalised confusion (rows true, columns mapped cluster) over seeds x folds, final
    specs, calib / full, primary cp4 and the T15-kind hmm4."""
    out = {}
    for m in ('pca', 'cebra', 'vae'):
        for spec in ([sel[m]] + (['cebra_v4_d32_es'] if m == 'cebra' else [])):
            for k in ('cp4', 'hmm4'):
                Ms = []
                for q in sorted((OUT / 'units').glob(f'{spec}_full_calib_full_s*_f*.json')):
                    r = json.loads(q.read_text())['rows'].get(k)
                    if r and r.get('confusion'):
                        Ms.append(np.array(r['confusion']))
                if Ms:
                    out[f'{spec}/{k}'] = dict(n=len(Ms), confusion=np.mean(Ms, 0).round(3).tolist())
    return out


def conf_md(C):
    lines = []
    for name, d in C.items():
        lines += [f'**{name}** (n = {d["n"]}; rows true, columns predicted: ' + ', '.join(STATES) + ')', '',
                  '| true \\ pred | ' + ' | '.join(STATES) + ' |', '|' + '---|' * 5]
        for s, row in zip(STATES, d['confusion']):
            lines.append(f'| {s} | ' + ' | '.join(f'{x:.2f}' for x in row) + ' |')
        lines.append('')
    return '\n'.join(lines)


# ---------------------------------------------------------------- resources
def resources(fits):
    r = fits.groupby(['spec', 'cfg', 'track']).agg(units=('fit_s', 'size'), front_s=('front_s', 'mean'),
                                                   fit_s=('fit_s', 'mean'), cluster_s=('cluster_s', 'mean'),
                                                   unit_cpu_h=('fit_wall_s', lambda s: s.sum() / 3600),
                                                   cluster_h=('cluster_s', lambda s: s.sum() / 3600),
                                                   peak_rss_mb=('unit_rss', 'max'), threads=('threads', 'max')).reset_index()
    r['worker_h_total'] = r.unit_cpu_h + r.cluster_h
    r['wall_h_4workers'] = r.worker_h_total / 4
    return r


# ---------------------------------------------------------------- figures
def fig_ablation(ab, plt):
    fig, ax = plt.subplots(figsize=(10, 4.2))
    steps = list(STEPS_ORDER)
    cols = {'M1 PCA': '#718096', 'M2 CEBRA': '#2b6cb0', 'M3 VAE': '#dd6b20'}
    for j, m in enumerate(cols):
        d = ab[(ab.method == m) & (ab.wiring == 'real')].set_index('step').reindex(steps)
        ys = d._bacc.values
        sds = [float(s.split('±')[1]) if isinstance(s, str) and '±' in s else 0 for s in d.bacc.values]
        ax.errorbar(np.arange(len(steps)) + (j - 1) * 0.08, ys, yerr=sds, marker='o', color=cols[m], label=m, capsize=3)
    for m, c in cols.items():
        d = ab[(ab.method == m) & (ab.wiring == 'shuffled')].set_index('step').reindex(steps)
        ax.plot(np.arange(len(steps)), d._bacc.values, marker='x', ls='none', color=c, ms=8)
    ax.axhline(0.25, color='k', ls=':', lw=1, label='chance')
    ax.axhline(0.60, color='#c53030', ls='--', lw=1, label='H1 target 0.60')
    ax.set_xticks(range(len(steps)), ['v0 T15', 'v1 +removal', 'v2 +10 seeds/10k', 'v3 +robust/cp', 'v4 +ep/bg CEBRA',
                                      'final sizes', 'final + early stop\n(extra, CEBRA)'], fontsize=8)
    ax.set_ylabel('balanced accuracy (primary clustering, K = 4)')
    ax.set_title('Ablation, full track (o real wiring; x shuffled, v0 and final); mean ± SD over seeds x folds',
                 fontsize=9)
    ax.set_ylim(0.15, 0.9)
    ax.legend(fontsize=7, ncol=5, loc='upper left')
    fig.tight_layout()
    fig.savefig(FIG / 'ablation.png', dpi=130)
    plt.close(fig)


def fig_sweep(st, plt):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, m in zip(axes, ('cebra', 'vae')):
        d = st[st.method == m]
        x = d['size'].astype(int).values
        ax.errorbar(x, d.val.astype(float), yerr=d.val_sd.astype(float), marker='o', color='#2b6cb0')
        ax.set_xscale('log', base=2)
        ax.set_xticks(x, [str(v) for v in x])
        ax.set_xlabel('latent size')
        ax.set_ylabel('validation ' + ('InfoNCE' if m == 'cebra' else 'Poisson NLL / bin'), color='#2b6cb0')
        a2 = ax.twinx()
        a2.plot(x, d.bacc_cp4_NOT_USED.astype(float), marker='s', color='#a0aec0', ls='--')
        a2.set_ylabel('bacc cp4 (NOT used for selection)', color='#718096')
        s = d[d.selected]
        if len(s):
            ax.axvline(int(s['size'].iloc[0]), color='#c53030', lw=1, ls=':')
        ax.set_title(f'{METH[m]}: size chosen label-free (red line)')
    fig.tight_layout()
    fig.savefig(FIG / 'size_sweep.png', dpi=130)
    plt.close(fig)


def fig_view(spec, fits, plt):
    """Held-out latents of fold 0, seed with the lowest validation loss (never test accuracy)."""
    from scripts import w6_label_free_score as sc
    f = fits[(fits.spec == spec) & (fits.fold == 0) & (fits.cfg == 'calib') & (fits.track == 'full')]
    if not len(f):
        return None
    seed = df.best_seed([dict(seed=int(r.seed), val=float(r.val)) for r in f.itertuples()])
    with np.load(df.latent_path(spec, 'calib', 'full', seed, 0)) as z:
        Z, te = z['Zte'].astype(np.float32), z['te']
    y = sc.state_labels()[te].ravel()
    bgt = np.repeat(sc.bg_tercile(df.load_specs())[te], bl.NB)
    Z = Z.reshape(-1, Z.shape[-1])
    from sklearn.decomposition import PCA
    P = PCA(2).fit_transform(Z)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    cols = ['#718096', '#dd6b20', '#3182ce', '#c53030']
    for c, s in enumerate(STATES):
        axes[0].scatter(P[y == c, 0], P[y == c, 1], s=4, alpha=0.6, color=cols[c], label=s)
    for t, c in zip(range(3), ['#9ae6b4', '#38a169', '#22543d']):
        axes[1].scatter(P[bgt == t, 0], P[bgt == t, 1], s=4, alpha=0.6, color=c, label=f'bg tercile {t}')
    axes[0].set_title(f'{spec}, seed {seed} (lowest val loss), fold 0 held-out: by state', fontsize=9)
    axes[1].set_title('by bg_hz tercile', fontsize=9)
    for ax in axes:
        ax.legend(fontsize=7, markerscale=3)
        ax.set_xlabel('latent PC 1')
        ax.set_ylabel('latent PC 2')
    fig.tight_layout()
    fig.savefig(FIG / 'latent_view.png', dpi=130)
    plt.close(fig)
    return seed


# ---------------------------------------------------------------- main
def selected_specs(sel_info):
    c = sel_info['cebra'][0]
    v = sel_info['vae'][0]
    return dict(pca='pca_pa', cebra=f'cebra_v4_d{c["selected"] if c else 8}', vae=f'vae_v2_z{v["selected"] if v else 8}')


def summary():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    FIG.mkdir(parents=True, exist_ok=True)
    units, fits = load_units()
    v0 = load_v0()
    sel_info = sizes(units, fits)
    sel = selected_specs(sel_info)
    a = step_frame(units, v0, sel)
    ab = ablation(a)
    t = results_table(a)
    tall = agg(a, ['step', 'method', 'cfg', 'track', 'clust'])
    st = size_table(units, fits, sel_info)
    H = hypotheses(a, tall)
    rs = resources(fits)
    C = confusions(sel)
    (FIG / 'confusion.json').write_text(json.dumps(C, indent=1))
    it = iterations_table(units, fits)
    it.to_csv(FIG / 'iterations.csv', index=False, float_format='%.4f')
    tall.to_csv(FIG / 'results_all_steps.csv', index=False, float_format='%.4f')
    t.to_csv(FIG / 'results.csv', index=False, float_format='%.4f')
    ab.drop(columns=['_bacc']).to_csv(FIG / 'ablation.csv', index=False)
    st.to_csv(FIG / 'size_sweep.csv', index=False, float_format='%.4f')
    rs.to_csv(FIG / 'resources.csv', index=False, float_format='%.3f')
    rs.to_csv(OUT / 'resources.csv', index=False, float_format='%.3f')
    fits.to_csv(OUT / 'fits.csv', index=False, float_format='%.4f')
    (FIG / 'hypotheses.json').write_text(json.dumps(H, indent=1, default=float))
    (FIG / 'selection.json').write_text(json.dumps(dict(selected=sel, cebra=sel_info['cebra'][0], vae=sel_info['vae'][0]),
                                                   indent=1, default=float))
    fig_ablation(ab, plt)
    fig_sweep(st, plt)
    seed = fig_view(sel['cebra'], fits, plt)
    md = ['# W6 T16 decoder fixes: results (auto-generated by scripts/w6_decoder_fixes.py summary)', '',
          f'Selected sizes (label-free): {sel}. Latent figure seed (lowest validation InfoNCE): {seed}.', '',
          '## Ablation (full track)', '', md_table(ab, [c for c in ab.columns if c != '_bacc']), '',
          '## Size sweep (accuracy columns NOT used for selection)', '', md_table(st, list(st.columns)), '',
          '## CEBRA iterations: validation InfoNCE vs iterations (accuracy NOT used)', '',
          md_table(it, list(it.columns)), '',
          '## Confusion, final specs, full track, real wiring', '', conf_md(C), '',
          '## Hypotheses', '', '```', json.dumps(H, indent=1, default=float), '```', '',
          '## Resources', '', md_table(rs, list(rs.columns)), '',
          '## Results, v0 and final, all tracks and wirings', '', results_md(t)]
    (FIG / 'summary.md').write_text('\n'.join(md) + '\n')
    print('\n'.join(md[:12]))
