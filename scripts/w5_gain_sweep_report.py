#!/usr/bin/env python
"""W5 T12 report: G2 stability table, G3 reach table + figure, G5 decoder table, G7 hypotheses.

Inputs  results/w5/gain_sweep/ (scripts/w5_gain_sweep.py: pilot/, reach/, v1/, gstar.json;
        scripts/w5_gain_sweep_decode.py: decode/summary.csv; scripts/w5_gain_linear.py: linear/).
        Arm A decoder rows: results/w5/three_arm/decode/summary.csv (T11).
G2      per gain x wiring: max over episodes and 50 ms bins of the fraction of brain neurons (brain_mask
        minus the decoder mask) above 200 Hz (pilot, reach and v1 episodes, each listed), and the mean
        rest rate: brain neurons, baseline segments of the reach episodes (no words in them).
        Excluded = pilot max >= 1 % (brief).
G3      gs.reach() for every gain x wiring x state with reach episodes; figure reach vs gain.
Output  results/w5/gain_sweep/report/ and results/figures/w5/gain_sweep/ (stability.csv, reach_table.csv,
        reach_vs_gain.png, decoders.csv, hypotheses.json).
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import w5_gain_sweep as gs  # noqa: E402
from scripts import w5_hidden_state as h  # noqa: E402

OUT = gs.OUT / 'report'
FIG = ROOT / 'results' / 'figures' / 'w5' / 'gain_sweep'
T11_DEC = ROOT / 'results' / 'w5' / 'three_arm' / 'decode' / 'summary.csv'
A_NOHOP1 = 0.51          # brief H4: arm A best no-hop-1 balanced accuracy


def stability():
    bm, n = gs.brain_set()
    nbm = bm.sum()
    pt = {r['gain']: r for r in gs.pilot_table()}
    rows = []
    for g in gs.GAINS:
        for cfg in gs.CFGS:
            r = dict(gain=g, cfg=cfg)
            for kind, eps in (('pilot', gs.PILOT_EPS), ('reach', range(gs.N_REACH)), ('v1', range(h.N_EP))):
                v = [gs.load_valid(kind, g, e, cfg) for e in eps]
                v = [x for x in v if x is not None]
                r[f'n_{kind}'] = len(v)
                r[f'frac200_max_{kind}_pct'] = 100 * max(x['frac200_bin_max'] for x in v) if v else np.nan
                r[f'wall_s_mean_{kind}'] = float(np.mean([x['wall_s'] for x in v])) if v else np.nan
            sp = bins = 0
            for e in range(gs.N_REACH):
                if gs.load_valid('reach', g, e, cfg) is None:
                    continue
                S = gs.seg_counts(gs.paths('reach', g, e, cfg)[0], n)
                sp += S[1 - gs.state_seg(e)][bm].sum(); bins += 1
            r['rest_hz'] = sp / (bins * h.T_SEG * nbm) if bins else np.nan
            r['n_rest_segments'] = bins
            if cfg == 'calib' and pt[g]['complete']:
                r['pilot_stable'] = pt[g]['stable']
            if r['n_pilot'] + r['n_reach'] + r['n_v1']:
                rows.append(r)
    df = pd.DataFrame(rows)
    fr = [c for c in df.columns if c.startswith('frac200_max_')]
    df['frac200_max_all_pct'] = df[fr].max(axis=1)
    return df


def reach_table():
    rows = []
    for g in gs.GAINS:
        for cfg in gs.CFGS:
            for s in gs.REACH_STATES:
                r = gs.reach(g, cfg, s)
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
    for ax, s in zip(axs, gs.REACH_STATES):
        for cfg, ls in (('calib', '-'), ('shuffle', '--')):
            g = rt[(rt.state == s) & (rt.cfg == cfg)].sort_values('gain')
            for x, lab in hops:
                ax.plot(g.gain, g[f'pct_hop{x}'], ls, marker='o', color=col[x], label=f'{lab} {cfg}')
        ax.axhline(gs.SELECT_PCT, color='k', lw=0.6, ls=':')
        ax.set_title(f'{s} (8 pairs per point)'); ax.set_xlabel('global synaptic gain g'); ax.grid(alpha=0.3)
        ax.set_xticks(gs.GAINS)
    axs[0].set_ylabel('% of active neurons changed (BH q < 0.05)')
    axs[0].legend(fontsize=6, ncol=2)
    ax = axs[3]
    for cfg, ls in (('calib', '-'), ('shuffle', '--')):
        g = stab[stab.cfg == cfg].sort_values('gain')
        ax.plot(g.gain, g.frac200_max_all_pct, ls, marker='o', color='#762a83', label=f'max % > 200 Hz, {cfg}')
    ax.axhline(1.0, color='k', lw=0.6, ls=':')
    ax.set_xlabel('global synaptic gain g'); ax.set_ylabel('max % brain neurons > 200 Hz (50 ms bin)')
    ax2 = ax.twinx()
    for cfg, ls in (('calib', '-'), ('shuffle', '--')):
        g = stab[stab.cfg == cfg].sort_values('gain')
        ax2.plot(g.gain, g.rest_hz, ls, marker='s', color='#1b7837', label=f'rest rate, {cfg}')
    ax2.set_ylabel('rest rate (Hz)', color='#1b7837')
    ax.set_title('stability'); ax.legend(fontsize=6, loc='upper left'); ax2.legend(fontsize=6, loc='center left')
    ax.set_xticks(gs.GAINS)
    fig.tight_layout(); fig.savefig(FIG / 'reach_vs_gain.png', dpi=150); plt.close(fig)


def decoders(gstar):
    rows = []
    if T11_DEC.exists():
        a = pd.read_csv(T11_DEC)
        a = a[a.arm == 'A'].copy()
        a['arm'] = 'A (g=1, T11)'
        rows.append(a)
    f = gs.OUT / 'decode' / 'summary.csv'
    if gstar is not None and f.exists():
        b = pd.read_csv(f)
        b['arm'] = f'g*={gstar:g}'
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


def hypotheses(rt, stab, gstar, rec, dec):
    H = {}
    sg = rec['stable_gains'] if rec else None
    c = rec['candidates'] if rec else []
    H['H1'] = dict(claim='some stable g <= 2.0 gives hop >= 3 reach >= 1 % for hunger and thirst',
                   stable_gains=sg, candidates=c, gstar=gstar,
                   verdict=('holds' if gstar is not None else
                            ('partly' if any(max(r['hunger_pct_hop>=3'], r['thirst_pct_hop>=3']) >= 1 for r in c)
                             else 'does not hold')))
    if gstar is not None:
        cmp = {}
        for s in gs.REACH_STATES:
            a = rt[(rt.gain == gstar) & (rt.state == s) & (rt.cfg == 'calib')]
            b = rt[(rt.gain == gstar) & (rt.state == s) & (rt.cfg == 'shuffle')]
            if len(a) and len(b):
                cmp[s] = dict(real_pct_hop_ge2=float(a['pct_hop>=2'].iloc[0]),
                              shuffle_pct_hop_ge2=float(b['pct_hop>=2'].iloc[0]))
        win = [cmp[s]['real_pct_hop_ge2'] > cmp[s]['shuffle_pct_hop_ge2'] for s in ('hunger', 'thirst') if s in cmp]
        H['H2'] = dict(claim='at g*, reach at hop >= 2 is larger on real than on shuffled wiring', per_state=cmp,
                       verdict=('holds' if win and all(win) and len(win) == 2 else ('partly' if any(win) else 'does not hold')))
    else:
        H['H2'] = dict(claim='at g*, reach at hop >= 2 larger on real than shuffled', verdict='not tested (no g*)')
    lr = pd.read_csv(gs.OUT / 'linear' / 'linear_reach.csv')
    l9 = lr[lr.alpha == 0.9]
    prof = {f'{r.cfg}/{r.state}': {k: (None if pd.isna(r[f'pct_hop{k}']) else float(r[f'pct_hop{k}']))
                                   for k in ('1', '2', '3', '>=4', '>=3')} for _, r in l9.iterrows()}
    reach3 = {f'{r.cfg}/{r.state}': bool(r['pct_hop>=3'] >= 1.0) if not pd.isna(r['pct_hop>=3']) else None
              for _, r in l9.iterrows()}
    both = [reach3.get(f'{c}/{s}') for c in gs.CFGS for s in ('hunger', 'thirst')]
    diff = {s: {k: (None if prof[f'calib/{s}'][k] is None or prof[f'shuffle/{s}'][k] is None
                    else prof[f'calib/{s}'][k] - prof[f'shuffle/{s}'][k]) for k in ('1', '2', '3', '>=4')}
            for s in gs.REACH_STATES}
    H['H3'] = dict(claim='linear model reaches hop >= 3 in both wirings at alpha = 0.9 (>= 1 % of active hop >= 3 '
                         'neurons, hunger and thirst), and the real and shuffled per-hop profiles differ',
                   profiles=prof, reach_hop_ge3=reach3, real_minus_shuffle_pp=diff,
                   verdict=('holds' if all(both) else ('partly' if any(both) else 'does not hold')))
    if gstar is not None and len(dec) and (dec.arm == f'g*={gstar:g}').any():
        arm = f'g*={gstar:g}'
        perm = dec[(dec.arm == arm) & (dec.labels == 'permuted')].bacc_pooled
        r_ = best(dec, arm, 'calib', 'no_hop1')
        s_ = best(dec, arm, 'shuffle', 'no_hop1')
        gap = r_['bacc_pooled'] - s_['bacc_pooled'] if r_ and s_ else None
        ok1 = r_ is not None and r_['bacc_pooled'] > A_NOHOP1
        ok2 = gap is not None and gap > r_['fold_sd']
        H['H4'] = dict(claim='at g*, best balanced accuracy on no-hop-1 > 0.51 with real - shuffle gap > one fold SD',
                       real=r_, shuffle=s_, gap=gap, perm_max=float(perm.max()) if len(perm) else None,
                       verdict='holds' if ok1 and ok2 else ('partly' if ok1 or ok2 else 'does not hold'))
    else:
        H['H4'] = dict(claim='no-hop-1 decoding at g*', verdict='not tested (no g* or decoders not run)')
    return H


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    gstar, done = gs.logged_gstar()
    rec = json.loads((gs.OUT / 'gstar.json').read_text()) if done else None
    stab = stability()
    rt = reach_table()
    dec = decoders(gstar)
    H = hypotheses(rt, stab, gstar, rec, dec)
    for name, df in (('stability.csv', stab), ('reach_table.csv', rt), ('decoders.csv', dec)):
        df.to_csv(OUT / name, index=False)
        shutil.copy(OUT / name, FIG / name)
    (OUT / 'hypotheses.json').write_text(json.dumps(H, indent=1, default=float))
    shutil.copy(OUT / 'hypotheses.json', FIG / 'hypotheses.json')
    if done:
        shutil.copy(gs.OUT / 'gstar.json', FIG / 'gstar.json')
    for f in ('g1_episode.json', 'g1_weights.json'):
        if (gs.OUT / f).exists():
            shutil.copy(gs.OUT / f, FIG / f)
    figure(rt, stab)
    pd.set_option('display.width', 250)
    print(stab.round(5).to_string(index=False))
    cols = ['gain', 'cfg', 'state', 'n_pairs', 'n_active'] + [f'pct_hop{x}' for x in gs.HOP_ROWS] + ['pct_hop>=3', 'pct_hop>=2']
    print(rt[cols].round(3).to_string(index=False) if len(rt) else 'no reach rows')
    print(dec.round(3).to_string(index=False) if len(dec) else 'no decoder rows')
    print(json.dumps({k: v['verdict'] for k, v in H.items()}))


if __name__ == '__main__':
    main()
