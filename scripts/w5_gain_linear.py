#!/usr/bin/env python
"""W5 T12 Part 2: linear upper bound for the hop-1 fade (brief
progress/week5/team/T12_gain_sweep_linear_brief.md). No simulation.

Model   steady-state linear rate model on the simulated W (sim.cns.cns_model('cns', cfg, **W4_CALIB),
        post x pre, signs as in W), real ('calib') and shuffled ('shuffle', fixed order, seed 12345):
            dr = (I - alpha W / rho)^-1 u
        rho = spectral radius of W (ARPACK, largest-magnitude eigenvalues), u = 1 on the state's
        driven set (state_sets.json: hunger ISN, thirst BiT, arousal pC1/P1), 0 elsewhere;
        alpha in {0.5, 0.9, 0.99}. Solved with GMRES (sparse, no dense inverse); the relative
        residual of every solve is logged and must be < 1e-8.
Reach   per hop (any-edge hops from the driven set in the simulated wiring, hops_<cfg>.npz, rows
        1, 2, 3, >=4; unreachable reported apart): % of active neurons with
        |dr| > 1e-3 x mean |dr| of the active hop-1 neurons (threshold fixed in the brief).
        active = the T11 A5 set for arm A: brain neurons (sim.cns.brain_mask minus the 153-neuron
        decoder mask) with >= 5 spikes summed over the v1 {state, baseline} pair episodes of that
        wiring and state. Columns *_all repeat the count over all brain neurons of the hop.
Valid.  Spearman correlation between dr and the measured LIF rate change (mean over pair episodes
        of state-segment minus baseline-segment rate, Hz) for active hop-1 and hop-2 neurons:
        arm A (v1 data) and, with --gstar G, the T12 reach episodes at gain G
        (results/w5/gain_sweep/reach/g<G>/activity, scripts/w5_gain_sweep.py).
Output  results/w5/gain_sweep/linear/ (dr_<cfg>_<state>_a<alpha>.npy float32, rho.json,
        linear_reach.csv, linear_vs_lif.csv, log.txt); copies of the CSVs and the figure in
        results/figures/w5/gain_sweep/.
Usage   python scripts/w5_gain_linear.py [solve] [--gstar 1.5]
        python scripts/w5_gain_linear.py validate --gstar 1.5     # reuses the saved dr
        python scripts/w5_gain_linear.py supp-validate 2.0   # supplementary: LIF-vs-linear at a gain (no g*)
        python scripts/w5_gain_linear.py supp      # supplementary: eigenvector localisation, shuffle / rho_calib
"""
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import w5_hidden_state as h  # noqa: E402

OUT = ROOT / 'results' / 'w5' / 'gain_sweep' / 'linear'
FIG = ROOT / 'results' / 'figures' / 'w5' / 'gain_sweep'
HOPS = ROOT / 'results' / 'w5' / 'hidden_state' / 'hop_heatmap' / 'hops'
CFGS = ('calib', 'shuffle')
STATES = ('hunger', 'thirst', 'arousal')
ALPHAS = (0.5, 0.9, 0.99)
REL_THR = 1e-3
N_MIN = 5
HOP_ROWS = ('1', '2', '3', '>=4', 'unreachable')
RES_MAX = 1e-8


def log(m):
    print(m, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / 'log.txt', 'a') as f:
        f.write(f'{time.strftime("%Y-%m-%d %H:%M:%S")} {m}\n')


def hop_row(hp):
    """0..4 -> HOP_ROWS (1, 2, 3, >=4, unreachable); hop 0 (driven) -> -1."""
    return np.where(hp >= 10 ** 5, 4, np.where(hp >= 4, 3, hp - 1))


def spectral_radius(W):
    from scipy.sparse.linalg import eigs
    vals = eigs(W.astype(np.float64), k=4, which='LM', return_eigenvectors=False, tol=1e-8, maxiter=20000)
    return float(np.abs(vals).max()), [complex(v) for v in vals]


def solve(W, rho, alpha, u):
    """x = (I - alpha W / rho)^-1 u by GMRES; returns (x, relative residual, iterations)."""
    from scipy.sparse.linalg import LinearOperator, gmres
    a = alpha / rho
    n = W.shape[0]
    Wr = W.tocsr().astype(np.float64)
    A = LinearOperator((n, n), matvec=lambda x: x - a * (Wr @ x), dtype=np.float64)
    it = [0]

    def cb(_):
        it[0] += 1
    x, info = gmres(A, u, x0=u.copy(), rtol=1e-11, atol=0.0, restart=100, maxiter=2000,
                    callback=cb, callback_type='pr_norm')
    res = float(np.linalg.norm(u - A.matvec(x)) / np.linalg.norm(u))
    if info != 0 and res > RES_MAX:
        raise RuntimeError(f'GMRES did not converge (info {info}, residual {res:.2e})')
    return x, res, it[0]


def brain_set(meta):
    from sim.cns import brain_mask
    bm = brain_mask(meta).copy()
    bm[h.mask_idx(meta)] = False
    return bm


def pair_diffs(files_segs, n):
    """Per neuron: (mean state-minus-baseline rate difference over pairs [Hz], summed spike counts
    over the pair episodes, n_pairs). files_segs: list of (activity file, state segment index)."""
    D, tot = [], np.zeros(n)
    steps = int(round(h.T_SEG / 1e-4))
    for f, a in files_segs:
        with np.load(f) as d:
            t, i = d['t'].astype(np.int64), d['i'].astype(np.int64)
        seg = np.minimum(t // steps, 1)
        S = np.bincount(seg * n + i, minlength=2 * n).reshape(2, n).astype(np.float64)
        D.append((S[a] - S[1 - a]) / h.T_SEG)
        tot += S.sum(0)
    return np.mean(D, 0), tot, len(D)


def v1_pairs(cfg, state):
    out = []
    for k in range(h.N_EP):
        st = [s['state'] for s in h.segments_for(k)]
        if sorted(st) == sorted(['baseline', state]):
            out.append((h.act_path(k, cfg), st.index(state)))
    return out


def gstar_pairs(cfg, state, g):
    from scripts import w5_gain_sweep as gs
    out = []
    for e in gs.reach_eps(state):
        f = gs.paths('reach', g, e, cfg)[0]
        if gs.load_valid('reach', g, e, cfg) is not None:
            out.append((f, gs.state_seg(e)))
    return out


def run_solve():
    from sim.cns import cns_model, W4_CALIB
    meta = pd.read_parquet(ROOT / 'data' / 'malecns' / 'malecns_traced_meta.parquet')
    pos = {int(b): i for i, b in enumerate(meta.bodyId)}
    sets, _ = h.load_sets()
    rhos = {}
    for cfg in CFGS:
        t0 = time.time()
        m = cns_model('cns', cfg, **W4_CALIB)
        W = m['W']
        log(f'[{cfg}] model built in {time.time() - t0:.0f} s, nnz {W.nnz:,}')
        t0 = time.time()
        rho, vals = spectral_radius(W)
        rhos[cfg] = dict(rho=rho, top_eigs=[[v.real, v.imag] for v in vals], nnz=int(W.nnz))
        log(f'[{cfg}] spectral radius {rho:.6g} ({time.time() - t0:.0f} s); top eigenvalues '
            + ', '.join(f'{v.real:.4g}{v.imag:+.4g}j' for v in vals))
        for s in STATES:
            u = np.zeros(W.shape[0])
            u[sorted(pos[b] for b in sets[s])] = 1.0
            for a in ALPHAS:
                f = OUT / f'dr_{cfg}_{s}_a{a:g}.npy'
                t0 = time.time()
                x, res, it = solve(W, rho, a, u)
                np.save(f, x.astype(np.float32))
                log(f'[{cfg}/{s}/alpha {a:g}] GMRES {it} it, residual {res:.2e}, {time.time() - t0:.0f} s, '
                    f'|dr| max {np.abs(x).max():.3g}, n(|dr|>0) {(x != 0).sum():,}')
                rhos[cfg].setdefault('solves', []).append(dict(state=s, alpha=a, residual=res, iterations=it))
        del m, W
    (OUT / 'rho.json').write_text(json.dumps(rhos, indent=1))


def supp_validate(g):
    """Supplementary (no g*): the LIF-vs-linear correlation of the brief, with the reach episodes at gain g
    -> linear_vs_lif_supp_g<g>.csv. Not a brief criterion."""
    meta = pd.read_parquet(ROOT / 'data' / 'malecns' / 'malecns_traced_meta.parquet')
    n = len(meta)
    bm = brain_set(meta)
    from scipy.stats import spearmanr
    rows = []
    for cfg in CFGS:
        hops = np.load(HOPS / f'hops_{cfg}.npz')
        for s in STATES:
            row = hop_row(hops[f'hop_any_{s}'])
            pg = gstar_pairs(cfg, s, g)
            if not pg:
                continue
            dG, totG, npG = pair_diffs(pg, n)
            act = bm & (totG >= N_MIN)
            for a in ALPHAS:
                x = np.load(OUT / f'dr_{cfg}_{s}_a{a:g}.npy').astype(np.float64)
                for j, name in ((0, '1'), (1, '2')):
                    mk = act & (row == j)
                    rho_s, p = spearmanr(x[mk], dG[mk]) if mk.sum() >= 3 else (float('nan'), float('nan'))
                    rows.append(dict(cfg=cfg, state=s, alpha=a, lif=f'reach g={g:g}', n_pairs=npG, hop=name,
                                     n_neurons=int(mk.sum()), spearman=float(rho_s), p=float(p)))
    df = pd.DataFrame(rows)
    f = f'linear_vs_lif_supp_g{g:g}.csv'
    df.to_csv(OUT / f, index=False)
    shutil.copy(OUT / f, FIG / f)
    print(df.round(3).to_string(index=False))


def reach_tables(gstar=None):
    meta = pd.read_parquet(ROOT / 'data' / 'malecns' / 'malecns_traced_meta.parquet')
    n = len(meta)
    bm = brain_set(meta)
    rows, vrows = [], []
    for cfg in CFGS:
        hops = np.load(HOPS / f'hops_{cfg}.npz')
        for s in STATES:
            hp = hops[f'hop_any_{s}']
            row = hop_row(hp)
            dA, totA, npA = pair_diffs(v1_pairs(cfg, s), n)
            act = bm & (totA >= N_MIN)
            lif = [('A', dA, act, npA)]
            if gstar is not None:
                pg = gstar_pairs(cfg, s, gstar)
                if pg:
                    dG, totG, npG = pair_diffs(pg, n)
                    lif.append((f'g{gstar:g}', dG, bm & (totG >= N_MIN), npG))
            for a in ALPHAS:
                x = np.load(OUT / f'dr_{cfg}_{s}_a{a:g}.npy').astype(np.float64)
                ax = np.abs(x)
                ref = ax[act & (row == 0)].mean()
                sig = ax > REL_THR * ref
                r = dict(cfg=cfg, state=s, alpha=a, ref_mean_abs_dr_hop1=float(ref), threshold=float(REL_THR * ref),
                         n_active=int(act.sum()))
                for j, name in enumerate(HOP_ROWS):
                    mk = act & (row == j)
                    ma = bm & (row == j)
                    r[f'n_hop{name}'] = int(mk.sum())
                    r[f'pct_hop{name}'] = float(100 * sig[mk].mean()) if mk.any() else float('nan')
                    r[f'median_rel_dr_hop{name}'] = float(np.median(ax[mk]) / ref) if mk.any() else float('nan')
                    r[f'n_all_hop{name}'] = int(ma.sum())
                    r[f'pct_all_hop{name}'] = float(100 * sig[ma].mean()) if ma.any() else float('nan')
                mk3 = act & ((row == 2) | (row == 3))
                r['pct_hop>=3'] = float(100 * sig[mk3].mean()) if mk3.any() else float('nan')
                rows.append(r)
                from scipy.stats import spearmanr
                for src, dL, actL, npairs in lif:
                    for j, name in ((0, '1'), (1, '2')):
                        mk = actL & (row == j)
                        rho_s, p = spearmanr(x[mk], dL[mk]) if mk.sum() >= 3 else (float('nan'), float('nan'))
                        vrows.append(dict(cfg=cfg, state=s, alpha=a, lif=src, n_pairs=npairs, hop=name,
                                          n_neurons=int(mk.sum()), spearman=float(rho_s), p=float(p)))
    rt, vt = pd.DataFrame(rows), pd.DataFrame(vrows)
    rt.to_csv(OUT / 'linear_reach.csv', index=False)
    vt.to_csv(OUT / 'linear_vs_lif.csv', index=False)
    FIG.mkdir(parents=True, exist_ok=True)
    shutil.copy(OUT / 'linear_reach.csv', FIG / 'linear_reach.csv')
    shutil.copy(OUT / 'linear_vs_lif.csv', FIG / 'linear_vs_lif.csv')
    shutil.copy(OUT / 'rho.json', FIG / 'linear_rho.json')
    cols = ['cfg', 'state', 'alpha'] + [f'pct_hop{x}' for x in HOP_ROWS] + ['pct_hop>=3']
    print(rt[cols].round(2).to_string(index=False))
    print(vt.round(3).to_string(index=False))
    figure(rt)
    return rt, vt


def figure(rt):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    col = {'hunger': '#1b7837', 'thirst': '#2166ac', 'arousal': '#b2182b'}
    fig, axs = plt.subplots(1, len(ALPHAS), figsize=(12, 3.8), sharey=True)
    for ax, a in zip(axs, ALPHAS):
        for _, r in rt[rt.alpha == a].iterrows():
            ax.plot(range(4), [r[f'pct_hop{x}'] for x in HOP_ROWS[:4]], '-' if r.cfg == 'calib' else '--',
                    marker='o', color=col[r.state], label=f'{r.state} {r.cfg}')
        ax.set_xticks(range(4)); ax.set_xticklabels(['1', '2', '3', '≥4'])
        ax.set_title(f'linear model, α = {a:g}'); ax.set_xlabel('hops from the driven set'); ax.grid(alpha=0.3)
    axs[0].set_ylabel(f'% active neurons with |Δr| > {REL_THR:g} × hop-1 mean')
    axs[-1].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(FIG / 'linear_reach.png', dpi=150); plt.close(fig)


def run_supp():
    """Supplementary (not a brief criterion): (1) where the calib top eigenvector lives (types with the
    largest |v|), (2) the shuffle W divided by the calib rho (same absolute gain as calib) instead of its
    own rho, reach table as above -> linear_reach_supp_shuffle_rho_calib.csv."""
    from scipy.sparse.linalg import eigs
    from sim.cns import cns_model, W4_CALIB
    meta = pd.read_parquet(ROOT / 'data' / 'malecns' / 'malecns_traced_meta.parquet')
    pos = {int(b): i for i, b in enumerate(meta.bodyId)}
    sets, _ = h.load_sets()
    rho = json.loads((OUT / 'rho.json').read_text())
    m = cns_model('cns', 'calib', **W4_CALIB)
    vals, vecs = eigs(m['W'].astype(np.float64), k=1, which='LM', tol=1e-8, maxiter=20000)
    v = np.abs(vecs[:, 0]) ** 2
    v /= v.sum()
    o = np.argsort(-v)[:20]
    tt = meta.type.astype(str).to_numpy()
    loc = dict(eigenvalue=[float(vals[0].real), float(vals[0].imag)],
               participation_ratio=float(1 / (v ** 2).sum()),
               top=[dict(idx=int(i), type=tt[i], weight=float(v[i])) for i in o],
               weight_top20=float(v[o].sum()))
    log(f'[supp] calib top eigenvector: participation ratio {loc["participation_ratio"]:.1f} neurons, '
        f'top-20 weight {loc["weight_top20"]:.3f}, types {sorted(set(tt[o]))}')
    del m
    m = cns_model('cns', 'shuffle', **W4_CALIB)
    for s_ in STATES:
        u = np.zeros(m['W'].shape[0])
        u[sorted(pos[b] for b in sets[s_])] = 1.0
        for a in ALPHAS:
            x, res, it = solve(m['W'], rho['calib']['rho'], a, u)
            np.save(OUT / f'dr_shuffle-rhocalib_{s_}_a{a:g}.npy', x.astype(np.float32))
            log(f'[supp shuffle/rho_calib/{s_}/alpha {a:g}] GMRES {it} it, residual {res:.2e}')
    (OUT / 'eig_localization_calib.json').write_text(json.dumps(loc, indent=1))


def supp_table():
    meta = pd.read_parquet(ROOT / 'data' / 'malecns' / 'malecns_traced_meta.parquet')
    n = len(meta)
    bm = brain_set(meta)
    hops = np.load(HOPS / 'hops_shuffle.npz')
    rows = []
    for s in STATES:
        row = hop_row(hops[f'hop_any_{s}'])
        _, totA, _ = pair_diffs(v1_pairs('shuffle', s), n)
        act = bm & (totA >= N_MIN)
        for a in ALPHAS:
            ax = np.abs(np.load(OUT / f'dr_shuffle-rhocalib_{s}_a{a:g}.npy').astype(np.float64))
            ref = ax[act & (row == 0)].mean()
            sig = ax > REL_THR * ref
            r = dict(cfg='shuffle (W / rho_calib)', state=s, alpha=a, ref_mean_abs_dr_hop1=float(ref))
            for j, name in enumerate(HOP_ROWS):
                mk = act & (row == j)
                r[f'n_hop{name}'] = int(mk.sum())
                r[f'pct_hop{name}'] = float(100 * sig[mk].mean()) if mk.any() else float('nan')
            mk3 = act & ((row == 2) | (row == 3))
            r['pct_hop>=3'] = float(100 * sig[mk3].mean()) if mk3.any() else float('nan')
            rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / 'linear_reach_supp_shuffle_rho_calib.csv', index=False)
    shutil.copy(OUT / 'linear_reach_supp_shuffle_rho_calib.csv', FIG / 'linear_reach_supp_shuffle_rho_calib.csv')
    shutil.copy(OUT / 'eig_localization_calib.json', FIG / 'linear_eig_localization_calib.json')
    print(df.round(3).to_string(index=False))


def main(*args):
    args = list(args)
    gstar = float(args[args.index('--gstar') + 1]) if '--gstar' in args else None
    if args[:1] == ['supp-validate']:
        supp_validate(float(args[1]))
        return
    if args[:1] == ['supp']:
        if not (OUT / 'eig_localization_calib.json').exists():
            run_supp()
        supp_table()
        return
    if not args or args[0] in ('solve', '--gstar'):
        run_solve()
    elif args[0] != 'validate':
        sys.exit(__doc__)
    reach_tables(gstar)


if __name__ == '__main__':
    main(*sys.argv[1:])
