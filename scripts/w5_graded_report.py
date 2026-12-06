#!/usr/bin/env python
"""W5 T14 report: R3 stability, R4 reach, R5 decoders, R6 linear-bound correlations, R7 hypotheses.

Reach   (as T13, scripts/w5_noise.reach) per neuron and reach pair episode: state-segment minus baseline-segment
        Poisson spike rate (Hz); one-sample t-test over the 12 pairs; BH-FDR q < 0.05 over the active neurons
        (>= 5 spikes summed over the pairs; brain_mask minus the decoder mask); % changed per hop (any-edge hops
        hops_<cfg>.npz: 1, 2, 3, >= 4; hop >= 3 = rows 3 and >= 4). Every arm x wiring x state.
Linear  Spearman correlation between the graded rate change (per neuron, mean over the 12 pairs of the state-segment
        minus baseline-segment mean rate r, from rates/ seg_mean, no Poisson noise) and T12's linear dr
        (results/w5/gain_sweep/linear/dr_<cfg>_<state>_a<alpha>.npy) over the active hop-1 and hop-2 neurons
        (graded active set), hunger and thirst (arousal reported too). Pairings: graded a0.90 calib vs linear
        calib alpha 0.9 (the brief's check); also a0.50 vs linear 0.5, graded a0.90 shuffle vs linear
        'shuffle-rhocalib' 0.9 (same g), graded a0.90own vs linear shuffle 0.9 (own rho).
Stability  per arm x wiring x kind: max over episodes and 50 ms bins of the fraction of brain neurons (and of all
        neurons) at r_max; brain mean rate in the reach baseline segments.
Decoders  results/w5/graded/decode/summary.csv (scripts/w5_graded_decode.py) next to T11 arm A
        (results/w5/three_arm/decode/summary.csv).
Output  results/w5/graded/report/ and results/figures/w5/graded/ (stability.csv, reach.csv, reach.png,
        linear_vs_graded.csv, decoders.csv, hypotheses.json).
Usage   python scripts/w5_graded_report.py [stability|reach|linear|decoders|all]
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import w5_hidden_state as h  # noqa: E402
from scripts import w5_gain_sweep as gs  # noqa: E402
from scripts import w5_noise as nz  # noqa: E402
from scripts import w5_graded as gd  # noqa: E402

REP = gd.OUT / 'report'
FIG = ROOT / 'results' / 'figures' / 'w5' / 'graded'
LIN = ROOT / 'results' / 'w5' / 'gain_sweep' / 'linear'
CTRL_DEC = ROOT / 'results' / 'w5' / 'three_arm' / 'decode' / 'summary.csv'
HOP_ROWS = gs.HOP_ROWS
CONTROL_BACC = {('full', 'calib'): 0.88, ('full', 'shuffle'): 0.81, ('no_hop1', 'calib'): 0.51,
                ('no_hop1', 'shuffle'): 0.50, ('no_direct', 'calib'): 0.51, ('no_direct', 'shuffle'): 0.46}


def save(df, name):
    REP.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    df.to_csv(REP / name, index=False)
    shutil.copy(REP / name, FIG / name)


def arm_cfgs():
    for arm, (_, _, cfgs) in gd.ARMS.items():
        for cfg in cfgs:
            yield arm, cfg


# ------------------------------------------------------------------ R3
def stability():
    rows = []
    bm, n = gs.brain_set()
    for kind in gd.KINDS:
        for arm, cfg in arm_cfgs():
            v = [(e, gd.load_valid(kind, arm, e, cfg)) for e in range(gd.n_eps(kind))]
            v = [(e, r) for e, r in v if r]
            if not v:
                continue
            rest = []
            if kind == 'reach':
                for e, _ in v:
                    with np.load(gd.paths(kind, arm, e, cfg)[2]) as d:
                        rest.append(float(d['seg_mean'][1 - nz.state_seg(e)][bm].mean()))
            rows.append(dict(kind=kind, arm=arm, alpha=gd.ARMS[arm][0], cfg=cfg, g=gd.arm_gain(arm, cfg),
                             n_episodes=len(v), of=gd.n_eps(kind),
                             at_max_bin_max_brain_pct=100 * max(r['at_max_bin_max'] for _, r in v),
                             at_max_bin_max_all_pct=100 * max(r['at_max_bin_max_all'] for _, r in v),
                             stable=bool(max(r['at_max_bin_max'] for _, r in v) < gd.RUNAWAY_FRAC),
                             rest_brain_mean_hz=float(np.mean(rest)) if rest else float('nan'),
                             wall_s_mean=float(np.mean([r['wall_s'] for _, r in v])),
                             spikes_mean=float(np.mean([r['n_spikes'] for _, r in v]))))
    df = pd.DataFrame(rows)
    save(df, 'stability.csv')
    return df


# ------------------------------------------------------------------ R4
def reach_one(arm, cfg, state):
    from scipy import stats
    bm, n = gs.brain_set()
    D, tot = [], np.zeros(n)
    for e in nz.reach_eps(state):
        if gd.load_valid('reach', arm, e, cfg) is None:
            continue
        S = gs.seg_counts(gd.paths('reach', arm, e, cfg)[0], n)
        a = nz.state_seg(e)
        D.append((S[a] - S[1 - a]) / h.T_SEG)
        tot += S.sum(0)
    if not D:
        return None
    D = np.array(D)
    act = bm & (tot >= gs.N_MIN)
    idx = np.flatnonzero(act)
    with np.errstate(all='ignore'):
        p = stats.ttest_1samp(D[:, idx], 0, axis=0)[1] if len(D) >= 2 else np.ones(len(idx))
    sig = gs.bh(np.nan_to_num(p, nan=1.0)) < gs.Q
    row = gs.hop_row(np.load(gs.HOPS / f'hops_{cfg}.npz')[f'hop_any_{state}'][idx])
    out = dict(arm=arm, alpha=gd.ARMS[arm][0], cfg=cfg, state=state, n_pairs=len(D), n_active=int(len(idx)),
               n_sig=int(sig.sum()))
    for r, name in enumerate(HOP_ROWS):
        mk = row == r
        out[f'n_hop{name}'] = int(mk.sum())
        out[f'nsig_hop{name}'] = int(sig[mk].sum())
        out[f'pct_hop{name}'] = float(100 * sig[mk].mean()) if mk.any() else float('nan')
    mk = (row == 2) | (row == 3)
    out['n_hop>=3'], out['nsig_hop>=3'] = int(mk.sum()), int(sig[mk].sum())
    out['pct_hop>=3'] = float(100 * sig[mk].mean()) if mk.any() else float('nan')
    return out


def reach():
    rows = [r for arm, cfg in arm_cfgs() for s in gd.REACH_STATES for r in [reach_one(arm, cfg, s)] if r]
    df = pd.DataFrame(rows)
    save(df, 'reach.csv')
    if len(df):
        figure(df)
    return df


def figure(df):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    col = {'hunger': '#1b7837', 'thirst': '#2166ac', 'arousal': '#b2182b'}
    arms = [a for a in gd.ARMS if (df.arm == a).any()]
    fig, axs = plt.subplots(1, len(arms), figsize=(3.6 * len(arms), 3.8), sharey=True, squeeze=False)
    for ax, arm in zip(axs[0], arms):
        for _, r in df[df.arm == arm].iterrows():
            ax.plot(range(4), [r[f'pct_hop{x}'] for x in HOP_ROWS[:4]], '-' if r.cfg == 'calib' else '--',
                    marker='o', color=col[r.state], label=f'{r.state} {r.cfg} (n={r.n_pairs})')
        ax.set_xticks(range(4)); ax.set_xticklabels(['1', '2', '3', '≥4'])
        ax.set_yscale('symlog', linthresh=1); ax.axhline(1, color='0.6', lw=0.8, ls=':')
        ax.set_title({'a0.90own': 'α 0.9, shuffle own ρ'}.get(arm, f'α = {gd.ARMS[arm][0]:g}'))
        ax.set_xlabel('hops from the driven set'); ax.grid(alpha=0.3)
        ax.legend(fontsize=6)
    axs[0][0].set_ylabel('% active neurons changed (BH q < 0.05)')
    fig.suptitle('Graded model: reach per hop (12 pairs per state)', fontsize=10)
    fig.tight_layout(); fig.savefig(FIG / 'reach.png', dpi=150); plt.close(fig)


# ------------------------------------------------------------------ R6
PAIRINGS = (('a0.90', 'calib', 'calib', 0.9), ('a0.50', 'calib', 'calib', 0.5),
            ('a0.90', 'shuffle', 'shuffle-rhocalib', 0.9), ('a0.90own', 'shuffle', 'shuffle', 0.9))


def graded_dr(arm, cfg, state):
    bm, n = gs.brain_set()
    D, tot = [], np.zeros(n)
    for e in nz.reach_eps(state):
        if gd.load_valid('reach', arm, e, cfg) is None:
            continue
        with np.load(gd.paths('reach', arm, e, cfg)[2]) as d:
            sm = d['seg_mean']
        a = nz.state_seg(e)
        D.append(sm[a] - sm[1 - a])
        tot += gs.seg_counts(gd.paths('reach', arm, e, cfg)[0], n).sum(0)
    if not D:
        return None, None, 0
    return np.mean(D, 0), bm & (tot >= gs.N_MIN), len(D)


def linear():
    from scipy.stats import spearmanr
    rows = []
    for arm, cfg, lcfg, la in PAIRINGS:
        hp = np.load(gs.HOPS / f'hops_{cfg}.npz')
        for s in gd.REACH_STATES:
            dr, act, npairs = graded_dr(arm, cfg, s)
            if dr is None:
                continue
            x = np.load(LIN / f'dr_{lcfg}_{s}_a{la:g}.npy').astype(np.float64)
            row = gs.hop_row(hp[f'hop_any_{s}'])
            for j, name in ((0, '1'), (1, '2'), (2, '3')):
                mk = act & (row == j)
                rs, p = spearmanr(x[mk], dr[mk]) if mk.sum() >= 3 else (np.nan, np.nan)
                rows.append(dict(graded_arm=arm, cfg=cfg, linear=f'{lcfg} alpha {la:g}', state=s, hop=name,
                                 n_pairs=npairs, n_neurons=int(mk.sum()), spearman=float(rs), p=float(p),
                                 graded_median_abs_dr=float(np.median(np.abs(dr[mk]))) if mk.any() else np.nan))
    df = pd.DataFrame(rows)
    save(df, 'linear_vs_graded.csv')
    return df


def noisefree():
    """Supplementary (not a brief criterion): reach of the noise-free rate change with T12's linear rule, i.e. % of active
    neurons per hop with |dr| > 1e-3 x the mean |dr| of the active hop-1 neurons (dr from rates/ seg_mean, mean over the
    12 pairs), and the share above 0.1 Hz. Shows how much of the null Poisson-readout reach is a readout limit."""
    rows = []
    for arm, cfg in arm_cfgs():
        hp = np.load(gs.HOPS / f'hops_{cfg}.npz')
        for s in gd.REACH_STATES:
            dr, act, npairs = graded_dr(arm, cfg, s)
            if dr is None:
                continue
            row = gs.hop_row(hp[f'hop_any_{s}'])
            ax = np.abs(dr)
            ref = ax[act & (row == 0)].mean()
            r = dict(arm=arm, cfg=cfg, state=s, n_pairs=npairs, ref_mean_abs_dr_hop1_hz=float(ref))
            for j, name in enumerate(HOP_ROWS[:4]):
                mk = act & (row == j)
                r[f'pct_rel_hop{name}'] = float(100 * (ax[mk] > 1e-3 * ref).mean()) if mk.any() else np.nan
                r[f'pct_0.1Hz_hop{name}'] = float(100 * (ax[mk] > 0.1).mean()) if mk.any() else np.nan
                r[f'max_abs_dr_hop{name}'] = float(ax[mk].max()) if mk.any() else np.nan
            rows.append(r)
    df = pd.DataFrame(rows)
    save(df, 'reach_noisefree_supp.csv')
    return df


# ------------------------------------------------------------------ R5
def decoders():
    f = gd.OUT / 'decode' / 'summary.csv'
    if not f.exists():
        return None
    g = pd.read_csv(f)
    c = pd.read_csv(CTRL_DEC)
    c = c[c.arm == 'A'].copy()
    c['arm'] = 'control (T11 arm A)'
    df = pd.concat([c, g], ignore_index=True)
    df = df.sort_values(['labels', 'track', 'model', 'cfg', 'arm'])
    save(df, 'decoders.csv')
    return df


# ------------------------------------------------------------------ R7
def hypotheses(rt, lt, dt):
    H = {}

    def r(arm, cfg, s):
        x = rt[(rt.arm == arm) & (rt.cfg == cfg) & (rt.state == s)]
        return x.iloc[0] if len(x) else None
    hu = r(gd.MAIN, 'calib', 'hunger')
    if hu is not None:
        v = hu['pct_hop>=3']
        H['H1'] = dict(claim='hunger changes >= 1 % of active neurons at hop >= 3, real wiring (alpha 0.9)',
                       value_pct=v, nsig=int(hu['nsig_hop>=3']), n=int(hu['n_hop>=3']),
                       verdict='holds' if v >= 1 else ('partly' if hu['nsig_hop>=3'] > 0 else 'does not hold'))
    th = r(gd.MAIN, 'calib', 'thirst')
    if th is not None:
        v = th['pct_hop>=3']
        H['H2'] = dict(claim='thirst stays at hop <= 2 (< 1 % of active neurons changed at hop >= 3), real wiring',
                       value_pct=v, nsig=int(th['nsig_hop>=3']), n=int(th['n_hop>=3']),
                       pct_hop=[th[f'pct_hop{x}'] for x in HOP_ROWS[:4]],
                       verdict='holds' if v < 1 and th['nsig_hop>=3'] == 0 else ('partly' if v < 1 else 'does not hold'))
    if dt is not None:
        g = dt[(dt.arm == 'graded') & (dt.labels == 'real') & (dt.track == 'no_hop1')]
        if len(g):
            cal, shu = g[g.cfg == 'calib'], g[g.cfg == 'shuffle']
            best = cal.loc[cal.bacc_pooled.idxmax()]
            sh = shu[shu.model == best.model]
            gap = float(best.bacc_pooled - sh.bacc_pooled.iloc[0]) if len(sh) else np.nan
            sd = float(best.bacc_fold_sd)
            beats = bool(best.bacc_pooled > 0.51)
            big = bool(gap > sd)
            H['H3'] = dict(claim='best no-hop-1 balanced accuracy > 0.51 on real wiring and real - shuffle gap > one fold SD',
                           best_model=best.model, bacc=float(best.bacc_pooled), shuffle_same_model=float(sh.bacc_pooled.iloc[0]) if len(sh) else None,
                           gap=gap, fold_sd_real=sd, beats_control=beats, gap_exceeds_sd=big,
                           verdict='holds' if beats and big else ('partly' if beats or big else 'does not hold'))
    if lt is not None and len(lt):
        x = lt[(lt.graded_arm == gd.MAIN) & (lt.cfg == 'calib') & (lt.state == 'hunger') & (lt.hop == '2')]
        if len(x):
            v = float(x.spearman.iloc[0])
            H['H4'] = dict(claim='graded rate changes correlate with linear dr at hop 2, hunger (Spearman > 0.5)',
                           spearman=v, n=int(x.n_neurons.iloc[0]), p=float(x.p.iloc[0]),
                           verdict='holds' if v > 0.5 else ('partly' if v > 0 and x.p.iloc[0] < 0.05 else 'does not hold'))
    REP.mkdir(parents=True, exist_ok=True)
    (REP / 'hypotheses.json').write_text(json.dumps(H, indent=1, default=float))
    shutil.copy(REP / 'hypotheses.json', FIG / 'hypotheses.json')
    return H


def main(what='all'):
    pd.set_option('display.width', 250)
    if what in ('stability', 'all'):
        print(stability().round(4).to_string(index=False))
    rt = lt = dt = None
    if what in ('reach', 'all'):
        rt = reach()
        cols = ['arm', 'cfg', 'state', 'n_pairs', 'n_active'] + [f'pct_hop{x}' for x in HOP_ROWS[:4]] + ['pct_hop>=3', 'nsig_hop>=3']
        print(rt[cols].round(2).to_string(index=False))
    if what in ('noisefree', 'all'):
        print(noisefree().round(3).to_string(index=False))
    if what in ('linear', 'all'):
        lt = linear()
        print(lt.round(3).to_string(index=False))
    if what in ('decoders', 'all'):
        dt = decoders()
        if dt is not None:
            print(dt[['arm', 'cfg', 'track', 'model', 'labels', 'bacc_pooled', 'bacc_fold_sd', 'n_active']].round(3).to_string(index=False))
    if what == 'all':
        print(json.dumps(hypotheses(rt, lt, dt), indent=1, default=float))


if __name__ == '__main__':
    main(*sys.argv[1:2])
