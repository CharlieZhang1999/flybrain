#!/usr/bin/env python
"""W5 T11 A4 (stability) and A5 (reach table) for the three arms, decoder-free.

Data: arm A = the v1 dataset (results/w5/hidden_state/dataset/activity), arms B150 / B200 / C =
results/w5/three_arm/<arm>/activity (scripts/w5_three_arm.py). Activity files have the 153
decoder-mask neurons removed, as in v1.

A4 stability (per arm x wiring)
  frac200   max over episodes and 50 ms bins of the fraction of brain neurons (sim.cns.brain_mask
            minus the decoder mask) firing > 200 Hz in the bin (> 10 spikes in 50 ms). Pass: < 1 %.
  rest rate mean rate (Hz) of the same neurons over the 50 ms bins that are in a baseline-state
            segment and have no word on (any part of the bin inside a word window = word on).
            Pass: within +-10 % of arm A on the same wiring.
            Two diagnostics (reported, not the pass rule): rest_nontarget_hz (the same, without the
            277 modulator targets in the brain mask) and rest_c0_hz (only rest bins before the
            episode's first state segment, where every c_s = 0, all brain neurons).
A5 reach (per arm x wiring x state; method of results/w5/hidden_state/hop_heatmap/propagation_check.py)
  pairs     episodes whose two segments are {state, baseline}; per neuron, rate in the state segment
            minus rate in the baseline segment (Hz, 2 s each) -> one difference per episode.
  test      one-sample t-test of the differences against 0 (= paired test, episode level), BH-FDR
            over the active neurons of that arm x wiring x state, q < 0.05.
  active    brain neurons (as above) with >= N_MIN spikes summed over the pair episodes.
  hops      any-edge hop distance from the state's driven set in the simulated wiring
            (results/w5/hidden_state/hop_heatmap/hops/hops_<cfg>.npz, hop_any_<state>): rows 1, 2, 3,
            >= 4 (reachable) and unreachable. For C also without the modulator targets (every applied
            target of any state removed from numerator and denominator).
Usage: python scripts/w5_three_arm_reach.py   -> results/w5/three_arm/reach/ (reach.csv,
       stability.csv, reach.json) and results/figures/w5/three_arm/reach_<arm>.png
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import w5_hidden_state as h  # noqa: E402
from scripts import w5_three_arm as ta  # noqa: E402
from stimuli import modulators as mod  # noqa: E402

OUT = ta.OUT / 'reach'
FIG = ROOT / 'results' / 'figures' / 'w5' / 'three_arm'
HOPS = ROOT / 'results' / 'w5' / 'hidden_state' / 'hop_heatmap' / 'hops'
N_MIN = 5
Q = 0.05
BIN_S = 0.05
NB = int(round(h.T / BIN_S))
STEPS_BIN = int(round(BIN_S / 1e-4))
STEPS_SEG = int(round(h.T_SEG / 1e-4))
HOP_ROWS = ('1', '2', '3', '>=4', 'unreachable')
ARMS = (('A', 'calib'), ('A', 'shuffle'), ('B150', 'calib'), ('B150', 'shuffle'), ('B200', 'calib'),
        ('C', 'calib'), ('C', 'shuffle'))


def act_file(arm, k, cfg):
    return h.act_path(k, cfg) if arm == 'A' else ta.paths(arm, k, cfg)[0]


def episodes(arm, cfg):
    eps = ta.PILOT_EPS if arm == 'B200' else range(h.N_EP)
    return [k for k in eps if act_file(arm, k, cfg).exists()]


def word_on_bins(spec):
    on = np.zeros(NB, bool)
    for w in spec['words']:
        a = int(np.floor(w['onset'] / BIN_S + 1e-9))
        b = int(np.ceil(w['offset'] / BIN_S - 1e-9))
        on[a:b] = True
    return on


def load(arm, cfg, bm, n, tall=()):
    """Per episode: seg counts (2, n) float32, frac200 max over bins, rest spikes and rest bins."""
    eps = episodes(arm, cfg)
    S = np.zeros((len(eps), 2, n), np.float32)
    f200, rest_sp, rest_bins = [], 0, 0
    nbm = int(bm.sum())
    bmn = bm.copy()
    bmn[np.asarray(tall, np.int64)] = False
    nt_sp, c0_sp, c0_bins = 0, 0, 0
    for j, k in enumerate(eps):
        with np.load(act_file(arm, k, cfg)) as d:
            t, i = d['t'].astype(np.int64), d['i'].astype(np.int64)
        seg = np.minimum(t // STEPS_SEG, 1)
        S[j] = np.bincount(seg * n + i, minlength=2 * n).reshape(2, n)
        keep = bm[i]
        b = np.minimum(t[keep] // STEPS_BIN, NB - 1)
        cnt = np.bincount(b * n + i[keep], minlength=NB * n).reshape(NB, n)
        f200.append(float((cnt > 200.0 * BIN_S).sum(1).max() / nbm))
        segs = h.segments_for(k)
        cb = (np.arange(NB) + 0.5) * BIN_S
        base = np.zeros(NB, bool)
        for s in segs:
            if s['state'] == 'baseline':
                base |= (cb >= s['t_on']) & (cb < s['t_off'])
        rb = base & ~word_on_bins(h.spec_for(k))
        per_bin = cnt.sum(1)
        rest_sp += int(per_bin[rb].sum()); rest_bins += int(rb.sum())
        nt_sp += int(cnt[:, bmn].sum(1)[rb].sum())
        first = min([s['t_on'] for s in segs if s['state'] != 'baseline'], default=1e9)
        r0 = rb & (cb < first)
        c0_sp += int(per_bin[r0].sum()); c0_bins += int(r0.sum())
    rest = rest_sp / (rest_bins * BIN_S * nbm) if rest_bins else float('nan')
    return eps, S, dict(n_ep=len(eps), frac200_max=max(f200) if f200 else float('nan'), rest_hz=rest,
                        rest_bins=rest_bins,
                        rest_nontarget_hz=nt_sp / (rest_bins * BIN_S * int(bmn.sum())) if rest_bins else float('nan'),
                        rest_c0_hz=c0_sp / (c0_bins * BIN_S * nbm) if c0_bins else float('nan'), rest_c0_bins=c0_bins)


def bh(p):
    m = len(p)
    o = np.argsort(p)
    q = np.empty(m)
    q[o] = np.minimum.accumulate((p[o] * m / np.arange(1, m + 1))[::-1])[::-1]
    return np.minimum(q, 1.0)


def hop_row(hp):
    return np.where(hp >= 10 ** 5, 4, np.where(hp >= 4, 3, hp - 1))      # 0..4 -> HOP_ROWS; hop 0 -> -1


def reach(eps, S, cfg, state, bm, exclude=None):
    from scipy import stats
    pairs = []
    for j, k in enumerate(eps):
        segs = h.segments_for(k)
        st_ = [s['state'] for s in segs]
        if sorted(st_) == sorted(['baseline', state]):
            a = st_.index(state)
            pairs.append((S[j, a] - S[j, 1 - a]) / h.T_SEG)
    if not pairs:
        return None
    D = np.array(pairs)
    tot = np.abs(np.array([S[j].sum(0) for j, k in enumerate(eps)
                           if sorted(s['state'] for s in h.segments_for(k)) == sorted(['baseline', state])])).sum(0)
    act = bm & (tot >= N_MIN)
    if exclude is not None:
        act[exclude] = False
    idx = np.flatnonzero(act)
    with np.errstate(all='ignore'):
        if len(D) >= 2:
            _, p = stats.ttest_1samp(D[:, idx], 0, axis=0)
        else:
            p = np.ones(len(idx))
    p = np.nan_to_num(p, nan=1.0)
    sig = bh(p) < Q
    hp = np.load(HOPS / f'hops_{cfg}.npz')[f'hop_any_{state}'][idx]
    row = hop_row(hp)
    out = dict(n_pairs=len(D), n_active=int(len(idx)), n_sig=int(sig.sum()))
    for r, name in enumerate(HOP_ROWS):
        mk = row == r
        out[f'n_hop{name}'] = int(mk.sum())
        out[f'pct_hop{name}'] = float(100 * sig[mk].mean()) if mk.any() else float('nan')
    return out


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from sim.cns import brain_mask
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    meta = pd.read_parquet(ROOT / 'data' / 'malecns' / 'malecns_traced_meta.parquet')
    n = len(meta)
    midx = h.mask_idx(meta)
    bm = brain_mask(meta).copy()
    bm[midx] = False
    tg, _ = mod.target_indices(meta, exclude=midx)
    tall = mod.all_targets(tg)
    stab, rows = [], []
    for arm, cfg in ARMS:
        t0 = time.time()
        eps, S, info = load(arm, cfg, bm, n, tall)
        if not eps:
            print(f'{arm}/{cfg}: no episodes'); continue
        stab.append(dict(arm=arm, cfg=cfg, **info))
        for s in ta.DRIVEN_STATES:
            for excl in ((False, True) if arm == 'C' else (False,)):
                r = reach(eps, S, cfg, s, bm, tall if excl else None)
                if r is None:
                    continue
                rows.append(dict(arm=arm, cfg=cfg, state=s, targets=('excluded' if excl else 'included'), **r))
        print(f'{arm}/{cfg}: {len(eps)} episodes, {time.time() - t0:.0f} s; {stab[-1]}', flush=True)
    st = pd.DataFrame(stab)
    for cfg in ('calib', 'shuffle'):
        ref = st[(st.arm == 'A') & (st.cfg == cfg)].rest_hz
        if len(ref):
            for c in ('rest_hz', 'rest_nontarget_hz', 'rest_c0_hz'):
                ref = st[(st.arm == 'A') & (st.cfg == cfg)][c]
                st.loc[st.cfg == cfg, c.replace('_hz', '') + '_vs_A_pct'] = \
                    100 * (st.loc[st.cfg == cfg, c] / float(ref.iloc[0]) - 1)
    st['A4_frac200_pass'] = st.frac200_max < 0.01
    st['A4_rest_pass'] = st.rest_vs_A_pct.abs() <= 10
    st.to_csv(OUT / 'stability.csv', index=False)
    rt = pd.DataFrame(rows)
    rt.to_csv(OUT / 'reach.csv', index=False)
    (OUT / 'reach.json').write_text(json.dumps(dict(stability=stab, reach=rows, n_min=N_MIN, q=Q,
                                                    n_targets_excluded=int(len(tall))), indent=1, default=float))
    print(st.to_string(index=False))
    print(rt.to_string(index=False))
    # figure: per arm, % significant by hop row, one line per state, real (solid) vs shuffle (dashed)
    cols = {'hunger': '#1b7837', 'thirst': '#2166ac', 'arousal': '#b2182b'}
    for arm in sorted(set(rt.arm)):
        fig, ax = plt.subplots(figsize=(5.5, 4))
        for (cfg, tgt), g in rt[rt.arm == arm].groupby(['cfg', 'targets']):
            for _, r in g.iterrows():
                ys = [r[f'pct_hop{x}'] for x in HOP_ROWS[:4]]
                ax.plot(range(4), ys, ('-' if cfg == 'calib' else '--'), marker='o' if tgt == 'included' else 'x',
                        color=cols[r.state], alpha=1 if tgt == 'included' else 0.6,
                        label=f'{r.state} {cfg}' + (' (no targets)' if tgt == 'excluded' else ''))
        ax.set_xticks(range(4)); ax.set_xticklabels(['1', '2', '3', '≥4'])
        ax.set_xlabel('hops from the driven set'); ax.set_ylabel('% of active neurons changed (BH q<0.05)')
        ax.set_title(f'T11 reach, arm {arm}'); ax.legend(fontsize=7); ax.grid(alpha=0.3)
        fig.tight_layout(); fig.savefig(FIG / f'reach_{arm}.png', dpi=150); plt.close(fig)


if __name__ == '__main__':
    main()
