#!/usr/bin/env python
"""W5 T13 report: N3 stability, N4 reach table + figure, N6 decoder table, N7 hypotheses.

Inputs  results/w5/noise/ (scripts/w5_noise.py: n1/, pilot/, reach/, v1/, sigma_star.json;
        scripts/w5_noise_decode.py: decode/summary.csv). Control decoder rows: T11 arm A
        (results/w5/three_arm/decode/summary.csv). Linear dr: T12 results/w5/gain_sweep/linear/.
N3      per sigma x wiring: max over episodes and 50 ms bins of the % of brain neurons (brain_mask minus
        decoder mask) above 200 Hz (pilot, reach, v1 listed apart); rest = brain neurons in the baseline
        segments of the reach episodes (words-free, background only): mean rate, % of neurons with >= 1
        spike, their mean rate, % with >= 1 Hz; pilot rest = v1 ep 92 [1.04, 3.31) s. Excluded sigmas from
        the pilot rule (>= 1 % above 200 Hz or rest > 5 Hz).
N4      nz.reach() for every sigma x wiring x state; figure reach vs sigma.
H4      (supplementary at every stable sigma when there is no sigma*) Spearman between the LIF rate change at sigma* (mean over the 12 hunger reach pairs, calib, active
        neurons) and T12's linear dr (calib, hunger, alpha = 0.9) at hop 2.
Output  results/w5/noise/report/ and results/figures/w5/noise/.
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import w5_noise as nz  # noqa: E402
from scripts import w5_gain_sweep as gs  # noqa: E402
from scripts import w5_hidden_state as h  # noqa: E402

OUT = nz.OUT / 'report'
FIG = ROOT / 'results' / 'figures' / 'w5' / 'noise'
T11_DEC = ROOT / 'results' / 'w5' / 'three_arm' / 'decode' / 'summary.csv'
LIN = ROOT / 'results' / 'w5' / 'gain_sweep' / 'linear'
CONTROL_NOHOP1 = 0.51


def stability():
    bm, n = gs.brain_set()
    pt = {r['sigma_mv']: r for r in nz.pilot_table()}
    rows = []
    for s in nz.SIGMAS:
        for cfg in nz.CFGS:
            r = dict(sigma_mv=s, cfg=cfg)
            for kind, eps in (('pilot', nz.PILOT_EPS), ('reach', range(nz.N_REACH)), ('v1', range(h.N_EP))):
                v = [nz.load_valid(kind, s, e, cfg) for e in eps]
                v = [x for x in v if x is not None]
                r[f'n_{kind}'] = len(v)
                r[f'frac200_max_{kind}_pct'] = 100 * max(x['frac200_bin_max'] for x in v) if v else np.nan
                r[f'wall_s_mean_{kind}'] = float(np.mean([x['wall_s'] for x in v])) if v else np.nan
            C, nseg = np.zeros(n), 0
            for e in range(nz.N_REACH):
                if nz.load_valid('reach', s, e, cfg) is None:
                    continue
                S = gs.seg_counts(nz.paths('reach', s, e, cfg)[0], n)
                C += S[1 - nz.state_seg(e)]; nseg += 1
            if nseg:
                c = C[bm]; dur = nseg * h.T_SEG
                a = c > 0
                r.update(rest_hz=float(c.mean() / dur), rest_pct_active=float(100 * a.mean()),
                         rest_active_mean_hz=float(c[a].mean() / dur) if a.any() else 0.0,
                         rest_pct_ge1hz=float(100 * (c / dur >= 1.0).mean()))
            r['n_rest_segments'] = nseg
            if cfg == 'calib' and pt[s]['complete']:
                for k in ('rest_hz', 'pct_active', 'active_mean_hz'):
                    r[f'pilot_{k}'] = pt[s][k]
                r['pilot_stable'] = pt[s]['stable']
                r['pilot_reason'] = pt[s]['reason']
            if r['n_pilot'] + r['n_reach'] + r['n_v1']:
                rows.append(r)
    df = pd.DataFrame(rows)
    fr = [c for c in df.columns if c.startswith('frac200_max_')]
    df['frac200_max_all_pct'] = df[fr].max(axis=1)
    return df


def reach_table():
    rows = []
    for s in nz.SIGMAS:
        for cfg in nz.CFGS:
            for st in nz.REACH_STATES:
                r = nz.reach(s, cfg, st)
                if r is not None:
                    rows.append(r)
    return pd.DataFrame(rows)


def figure(rt, stab):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    hops = [('1', 'hop 1'), ('2', 'hop 2'), ('3', 'hop 3'), ('>=4', 'hop ≥ 4')]
    col = dict(zip([x for x, _ in hops], ['#4d4d4d', '#2166ac', '#b2182b', '#e08214']))
    fig, axs = plt.subplots(1, 4, figsize=(16, 3.9))
    for ax, s in zip(axs, nz.REACH_STATES):
        for cfg, ls in (('calib', '-'), ('shuffle', '--')):
            g = rt[(rt.state == s) & (rt.cfg == cfg)].sort_values('sigma_mv')
            for x, lab in hops:
                ax.plot(g.sigma_mv, g[f'pct_hop{x}'], ls, marker='o', color=col[x], label=f'{lab} {cfg}')
        ax.axhline(nz.SELECT_PCT, color='k', lw=0.6, ls=':')
        ax.set_title(f'{s} (12 pairs per point)'); ax.set_xlabel('membrane noise σ (mV)'); ax.grid(alpha=0.3)
        ax.set_xticks(nz.SIGMAS)
    axs[0].set_ylabel('% of active neurons changed (BH q < 0.05)')
    axs[0].legend(fontsize=6, ncol=2)
    ax = axs[3]
    for cfg, ls in (('calib', '-'), ('shuffle', '--')):
        g = stab[stab.cfg == cfg].sort_values('sigma_mv')
        ax.plot(g.sigma_mv, g.frac200_max_all_pct, ls, marker='o', color='#762a83', label=f'max % > 200 Hz, {cfg}')
    ax.axhline(1.0, color='k', lw=0.6, ls=':')
    ax.set_xlabel('membrane noise σ (mV)'); ax.set_ylabel('max % brain neurons > 200 Hz (50 ms bin)')
    ax2 = ax.twinx()
    for cfg, ls in (('calib', '-'), ('shuffle', '--')):
        g = stab[stab.cfg == cfg].sort_values('sigma_mv')
        if 'rest_hz' in g:
            ax2.plot(g.sigma_mv, g.rest_hz, ls, marker='s', color='#1b7837', label=f'rest rate, {cfg}')
    ax2.set_ylabel('rest rate (Hz)', color='#1b7837')
    ax.set_title('stability'); ax.legend(fontsize=6, loc='upper left'); ax2.legend(fontsize=6, loc='center left')
    ax.set_xticks(nz.SIGMAS)
    fig.tight_layout(); fig.savefig(FIG / 'reach_vs_sigma.png', dpi=150); plt.close(fig)


def decoders(sstar):
    rows = []
    if T11_DEC.exists():
        a = pd.read_csv(T11_DEC)
        a = a[a.arm == 'A'].copy()
        a['arm'] = 'control (T11 arm A)'
        rows.append(a)
    f = nz.OUT / 'decode' / 'summary.csv'
    if sstar is not None and f.exists():
        b = pd.read_csv(f)
        b['arm'] = f'sigma*={sstar:g} mV'
        rows.append(b)
    if not rows:
        return pd.DataFrame()
    df = pd.concat(rows, ignore_index=True)
    return df[['arm', 'cfg', 'track', 'model', 'labels', 'bacc_pooled', 'bacc_fold_mean', 'bacc_fold_sd',
               'n_inputs', 'n_active']]


def best(dec, arm, cfg, track):
    d = dec[(dec.arm == arm) & (dec.cfg == cfg) & (dec.track == track) & (dec.labels == 'real')]
    if not len(d):
        return None
    r = d.loc[d.bacc_pooled.idxmax()]
    return dict(model=r.model, bacc_pooled=float(r.bacc_pooled), fold_mean=float(r.bacc_fold_mean),
                fold_sd=float(r.bacc_fold_sd))


def best_table(dec):
    rows = []
    for arm in dec.arm.unique():
        for track in ('full', 'no_hop1', 'no_direct'):
            r = dict(arm=arm, track=track)
            for cfg in nz.CFGS:
                b = best(dec, arm, cfg, track)
                if b:
                    r.update({f'{cfg}_{k}': v for k, v in b.items()})
            rows.append(r)
    return pd.DataFrame(rows)


def lif_vs_linear(sstar):
    """H4 (+ hop 1 and the other states, for context)."""
    from scipy.stats import spearmanr
    bm, n = gs.brain_set()
    rows = []
    for cfg in nz.CFGS:
        hops = np.load(nz.HOPS / f'hops_{cfg}.npz')
        for st in nz.REACH_STATES:
            D, tot = [], np.zeros(n)
            for e in nz.reach_eps(st):
                if nz.load_valid('reach', sstar, e, cfg) is None:
                    continue
                S = gs.seg_counts(nz.paths('reach', sstar, e, cfg)[0], n)
                a = nz.state_seg(e)
                D.append((S[a] - S[1 - a]) / h.T_SEG); tot += S.sum(0)
            if not D:
                continue
            d = np.mean(D, 0)
            act = bm & (tot >= nz.N_MIN)
            row = gs.hop_row(hops[f'hop_any_{st}'])
            x = np.load(LIN / f'dr_{cfg}_{st}_a0.9.npy').astype(np.float64)
            for j, name in ((0, '1'), (1, '2')):
                mk = act & (row == j)
                rs, p = spearmanr(x[mk], d[mk]) if mk.sum() >= 3 else (np.nan, np.nan)
                rows.append(dict(sigma_mv=sstar, cfg=cfg, state=st, alpha=0.9, hop=name, n_pairs=len(D),
                                 n_neurons=int(mk.sum()), spearman=float(rs), p=float(p)))
    return pd.DataFrame(rows)


def _r(rt, s, cfg, st):
    d = rt[(rt.sigma_mv == s) & (rt.cfg == cfg) & (rt.state == st)]
    return d.iloc[0] if len(d) else None


def hypotheses(rt, sstar, rec, dec, lvl):
    H = {}
    c = rec['candidates'] if rec else []
    H['H1'] = dict(claim='some stable sigma <= 4 mV gives hunger >= 1 % at hop >= 3 on real wiring',
                   stable_sigmas=rec['stable_sigmas'] if rec else None, candidates=c, sigma_star=sstar,
                   verdict=('holds' if sstar is not None else
                            ('partly' if any(r['hunger_pct_hop3plus'] > 0 for r in c) else 'does not hold')))
    if sstar is not None:
        a, b = _r(rt, sstar, 'calib', 'hunger'), _r(rt, sstar, 'shuffle', 'hunger')
        if a is not None and b is not None:
            H['H2'] = dict(claim="at sigma*, hunger's hop >= 2 reach is larger on real than on shuffled wiring",
                           real=dict(pct=float(a['pct_hop>=2']), nsig=int(a['nsig_hop>=2']), n=int(a['n_hop>=2'])),
                           shuffle=dict(pct=float(b['pct_hop>=2']), nsig=int(b['nsig_hop>=2']), n=int(b['n_hop>=2'])),
                           verdict='holds' if a['pct_hop>=2'] > b['pct_hop>=2'] else 'does not hold')
        else:
            H['H2'] = dict(verdict='not tested (reach shuffle at sigma* missing)')
    else:
        H['H2'] = dict(verdict='not tested (no sigma*)')
    arm = f'sigma*={sstar:g} mV' if sstar is not None else None
    if arm and len(dec) and (dec.arm == arm).any():
        perm = dec[(dec.arm == arm) & (dec.labels == 'permuted')].bacc_pooled
        r_, s_ = best(dec, arm, 'calib', 'no_hop1'), best(dec, arm, 'shuffle', 'no_hop1')
        gap = r_['bacc_pooled'] - s_['bacc_pooled'] if r_ and s_ else None
        ok1 = r_ is not None and r_['bacc_pooled'] > CONTROL_NOHOP1
        ok2 = gap is not None and gap > r_['fold_sd']
        H['H3'] = dict(claim="at sigma*, best no-hop-1 balanced accuracy beats the control's 0.51 and the real - "
                             'shuffle gap exceeds one fold SD', real=r_, shuffle=s_, gap=gap,
                       perm_max=float(perm.max()) if len(perm) else None,
                       verdict='holds' if ok1 and ok2 else ('partly' if ok1 or ok2 else 'does not hold'))
    else:
        H['H3'] = dict(verdict='not tested (no sigma* or decoders not run)')
    if sstar is not None and len(lvl):
        d = lvl[(lvl.cfg == 'calib') & (lvl.state == 'hunger') & (lvl.hop == '2')]
        if len(d):
            v = float(d.spearman.iloc[0])
            H['H4'] = dict(claim="at sigma*, LIF rate changes correlate with T12's linear dr (alpha 0.9) at hop 2 "
                                 '(Spearman > 0.3) for hunger', spearman=v, n_neurons=int(d.n_neurons.iloc[0]),
                           p=float(d.p.iloc[0]), verdict='holds' if v > 0.3 else 'does not hold')
    H.setdefault('H4', dict(verdict='not tested (no sigma*)'))
    return H


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    sstar, done = nz.logged_sigma()
    rec = json.loads((nz.OUT / 'sigma_star.json').read_text()) if done else None
    stab = stability()
    rt = reach_table()
    dec = decoders(sstar)
    bt = best_table(dec) if len(dec) else pd.DataFrame()
    lvl = lif_vs_linear(sstar) if sstar is not None else pd.DataFrame()
    # supplementary, not a criterion: with no sigma*, the H4 correlation at every stable sigma
    supp = pd.concat([lif_vs_linear(x) for x in (rec['stable_sigmas'] if rec else [])], ignore_index=True) \
        if sstar is None and rec else pd.DataFrame()
    if len(supp):
        supp.to_csv(OUT / 'lif_vs_linear_supp.csv', index=False)
        shutil.copy(OUT / 'lif_vs_linear_supp.csv', FIG / 'lif_vs_linear_supp.csv')
        print(supp.round(3).to_string(index=False))
    H = hypotheses(rt, sstar, rec, dec, lvl)
    for name, df in (('stability.csv', stab), ('reach_table.csv', rt), ('decoders.csv', dec),
                     ('decoders_best.csv', bt), ('lif_vs_linear.csv', lvl)):
        df.to_csv(OUT / name, index=False)
        shutil.copy(OUT / name, FIG / name)
    (OUT / 'hypotheses.json').write_text(json.dumps(H, indent=1, default=float))
    shutil.copy(OUT / 'hypotheses.json', FIG / 'hypotheses.json')
    for f in ('sigma_star.json', 'n1_episode.json', 'n1_reach_check.json', 'pilot_checks.json'):
        if (nz.OUT / f).exists():
            shutil.copy(nz.OUT / f, FIG / f)
    if len(rt):
        figure(rt, stab)
    pd.set_option('display.width', 250)
    print(stab.round(4).to_string(index=False))
    cols = ['sigma_mv', 'cfg', 'state', 'n_pairs', 'n_active'] + [f'pct_hop{x}' for x in nz.HOP_ROWS] + \
        ['pct_hop>=3', 'nsig_hop>=3', 'n_hop>=3', 'pct_hop>=2']
    print(rt[cols].round(3).to_string(index=False) if len(rt) else 'no reach rows')
    print(bt.round(3).to_string(index=False) if len(bt) else 'no decoder rows')
    print(lvl.round(3).to_string(index=False) if len(lvl) else 'no lif-vs-linear rows')
    print(json.dumps({k: v['verdict'] for k, v in H.items()}))


if __name__ == '__main__':
    main()
