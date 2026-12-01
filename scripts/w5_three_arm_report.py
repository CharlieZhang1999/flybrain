#!/usr/bin/env python
"""W5 T11 A7 / A8: comparison table, accuracy figure and the hypotheses H1-H4.

Inputs: results/w5/three_arm/decode/summary.csv (scripts/w5_three_arm_decode.py) and
results/w5/three_arm/reach/reach.csv (scripts/w5_three_arm_reach.py).
Outputs: results/figures/w5/three_arm/ (git): comparison.csv, accuracy.png, reach_table.csv,
hypotheses.json; and the same tables under results/w5/three_arm/.

Rules (fixed before the runs, from the brief)
  best decoder  per arm x wiring x track: the higher pooled balanced accuracy of linear / gru_bi
                (real labels).
  H1  B150 vs A on real wiring, hunger and thirst: % of active neurons changed (all hops) is higher
      in B150 for both states, and the hop >= 3 share (hop 3 and >= 4 pooled) stays < 1 % in B150.
      holds: both parts for both states; partly: some; does not hold: no increase for either state.
  H2  C on real wiring, modulator targets excluded: hop >= 3 share >= 1 % for hunger and thirst.
  H3  no_direct track, real wiring, best decoder: C > B150 > A.
  H4  gap = real minus shuffle (best decoder, full track) is smaller in C than in A.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import w5_three_arm as ta  # noqa: E402

FIG = ROOT / 'results' / 'figures' / 'w5' / 'three_arm'
DEC = ta.OUT / 'decode' / 'summary.csv'
REACH = ta.OUT / 'reach' / 'reach.csv'
ARMS = ('A', 'B150', 'C')
TRACKS = ('full', 'no_hop1', 'no_direct')


def hop3plus(r):
    n3, n4 = r['n_hop3'], r['n_hop>=4']
    s3 = 0 if np.isnan(r['pct_hop3']) else r['pct_hop3'] * n3
    s4 = 0 if np.isnan(r['pct_hop>=4']) else r['pct_hop>=4'] * n4
    return (s3 + s4) / (n3 + n4) if n3 + n4 else float('nan')


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    FIG.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(DEC)
    rt = pd.read_csv(REACH)
    rt['pct_all'] = 100 * rt.n_sig / rt.n_active
    rt['pct_hop>=3'] = rt.apply(hop3plus, axis=1)
    cols = ['arm', 'cfg', 'state', 'targets', 'n_pairs', 'n_active', 'pct_all', 'pct_hop1', 'pct_hop2', 'pct_hop3',
            'pct_hop>=4', 'pct_hop>=3', 'n_hop1', 'n_hop2', 'n_hop3', 'n_hop>=4']
    rt[cols].to_csv(FIG / 'reach_table.csv', index=False, float_format='%.3f')
    comp = d[['arm', 'cfg', 'track', 'model', 'labels', 'bacc_pooled', 'bacc_fold_mean', 'bacc_fold_sd',
              'n_active']].copy()
    comp.to_csv(FIG / 'comparison.csv', index=False, float_format='%.4f')
    real = d[d.labels == 'real']
    best = real.loc[real.groupby(['arm', 'cfg', 'track']).bacc_pooled.idxmax()]
    best.to_csv(FIG / 'best_decoder.csv', index=False, float_format='%.4f')
    perm = d[d.labels == 'permuted']

    def B(arm, cfg, track):
        x = best[(best.arm == arm) & (best.cfg == cfg) & (best.track == track)]
        return float(x.bacc_pooled.iloc[0]) if len(x) else float('nan')

    def R(arm, state, col, cfg='calib', targets='included'):
        x = rt[(rt.arm == arm) & (rt.cfg == cfg) & (rt.state == state) & (rt.targets == targets)]
        return float(x[col].iloc[0]) if len(x) else float('nan')

    hyp = {}
    inc = {s: (R('B150', s, 'pct_all'), R('A', s, 'pct_all')) for s in ('hunger', 'thirst')}
    h3 = {s: R('B150', s, 'pct_hop>=3') for s in ('hunger', 'thirst')}
    parts = [inc[s][0] > inc[s][1] for s in inc] + [h3[s] < 1 for s in h3]
    hyp['H1'] = dict(numbers=dict(pct_all_B150_vs_A=inc, pct_hop3plus_B150=h3),
                     mark='holds' if all(parts) else ('does not hold' if not any(inc[s][0] > inc[s][1] for s in inc)
                                                      else 'partly'))
    h2 = {s: R('C', s, 'pct_hop>=3', targets='excluded') for s in ('hunger', 'thirst')}
    ok2 = [v >= 1 for v in h2.values()]
    hyp['H2'] = dict(numbers=dict(pct_hop3plus_C_non_targets=h2),
                     mark='holds' if all(ok2) else ('partly' if any(ok2) else 'does not hold'))
    a, b, c = (B(x, 'calib', 'no_direct') for x in ARMS)
    hyp['H3'] = dict(numbers=dict(A=a, B150=b, C=c),
                     mark='holds' if c > b > a else ('partly' if (c > a or b > a or c > b) else 'does not hold'))
    gap = {x: B(x, 'calib', 'full') - B(x, 'shuffle', 'full') for x in ARMS}
    gap_tracks = {t: {x: B(x, 'calib', t) - B(x, 'shuffle', t) for x in ARMS} for t in TRACKS}
    hyp['H4'] = dict(numbers=dict(gap_full=gap, gap_by_track=gap_tracks),
                     mark='holds' if gap['C'] < gap['A'] else 'does not hold',
                     note='rule = full track; on the no_direct track (targets removed) the gap is '
                          + ('smaller' if gap_tracks['no_direct']['C'] < gap_tracks['no_direct']['A'] else 'larger')
                          + ' in C than in A')
    hyp['permuted_max'] = float(perm.bacc_pooled.max()) if len(perm) else float('nan')
    hyp['permuted_pass'] = bool(len(perm) and perm.bacc_pooled.max() <= 0.30)
    (FIG / 'hypotheses.json').write_text(json.dumps(hyp, indent=1, default=float))
    for f in ('reach_table.csv', 'comparison.csv', 'best_decoder.csv', 'hypotheses.json'):
        (ta.OUT / f).write_text((FIG / f).read_text())
    print(json.dumps(hyp, indent=1, default=float))

    # accuracy figure: per track a panel; per arm bars for real / shuffle wiring (best decoder),
    # linear shown as a dot; permuted-label max as a line
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.8), sharey=True)
    colr = {'calib': '#2166ac', 'shuffle': '#bdbdbd'}
    for ax, t in zip(axs, TRACKS):
        for j, arm in enumerate(ARMS):
            for o, cfg in ((-0.18, 'calib'), (0.18, 'shuffle')):
                x = real[(real.arm == arm) & (real.cfg == cfg) & (real.track == t)]
                if not len(x):
                    continue
                bb = x.loc[x.bacc_pooled.idxmax()]
                ax.bar(j + o, bb.bacc_fold_mean, 0.34, yerr=bb.bacc_fold_sd, color=colr[cfg],
                       label=('real wiring' if cfg == 'calib' else 'shuffled') if j == 0 else None, capsize=2)
                lin = x[x.model == 'linear']
                if len(lin):
                    ax.plot(j + o, lin.bacc_fold_mean.iloc[0], 'k_', ms=12, label='linear' if (j == 0 and cfg == 'calib') else None)
        pm = perm[perm.track == t].bacc_pooled.max() if len(perm) else np.nan
        ax.axhline(0.25, color='k', lw=0.6, ls=':')
        if not np.isnan(pm):
            ax.axhline(pm, color='r', lw=0.8, ls='--', label='max permuted-label')
        ax.set_xticks(range(3)); ax.set_xticklabels(['A control', 'B 150 Hz', 'C modulator'])
        ax.set_title(t.replace('_', '-')); ax.grid(axis='y', alpha=0.3)
    axs[0].set_ylabel('balanced accuracy\n(best decoder, fold mean ± SD)')
    axs[0].legend(fontsize=7, loc='lower left')
    fig.suptitle('T11: state decoding per arm and input track')
    fig.tight_layout(); fig.savefig(FIG / 'accuracy.png', dpi=150); plt.close(fig)


if __name__ == '__main__':
    main()
