#!/usr/bin/env python
"""W5 T12 Part 1: global synaptic-gain sweep on the spiking model (brief
progress/week5/team/T12_gain_sweep_linear_brief.md).

Model   sim.cns.cns_model('cns', cfg, **W4_CALIB) with weight_scale = g (sim.cns.scale_weights:
        every chemical synaptic weight x g, i.e. W, rate-APL w_kc and presyn Wp; applied last, so
        the shuffle at g is g x the gain-1 shuffle). The gain-1 model is built once per wiring and
        scaled here with the same function cns_model uses. CPU float32, rng='torch', T = 4 s, arm A
        drive (v1 levels), the 153-neuron decoder mask removed from activity files (kept in driven/).
Gains   GAINS = 1.0, 1.25, 1.5, 1.75, 2.0.
Kinds (results/w5/gain_sweep/<kind>/g<g>/{activity,driven,blocks}/ep{e:03d}_{cfg}.*)
  g1     ep000 of the v1 dataset, calib, g = 1.0 -> compared with v1 (G1).
  pilot  stability pilot: v1 episodes PILOT_EPS (2: hunger + arousal with looming; 11: arousal +
         thirst 127 Hz, 3 words), real wiring, every gain. A gain with >= 1 % of brain neurons
         (sim.cns.brain_mask minus the decoder mask) above 200 Hz in any 50 ms bin of either pilot
         episode is excluded (not retuned).
  reach  words-free reach episodes e = 0..23: state REACH_STATES[e // 8], replicate r = e % 8;
         segments [0, 2) and [2, 4) s, baseline first for even r, state first for odd r; state at
         its v1 nominal level (hunger 20, thirst 100, arousal 20 Hz); background as v1 (class_v2,
         bg_hz from sample_episode(REACH_SEED0 + e, T=4), Poisson seed from the same spec). The
         same 24 specs (and seeds) at every gain and on both wirings.
  v1     Part 1b: the 120 v1 episodes (v1 specs, segments and levels, arm A drive) at g*.
Reach   reach(): per neuron and pair episode, state-segment minus baseline-segment rate (Hz); one-sample
        t-test over episodes (= paired test), BH-FDR over the active neurons (>= 5 spikes summed over the
        pair episodes) of that gain x wiring x state, q < 0.05; % of active neurons changed per hop
        (any-edge hops, hops_<cfg>.npz: 1, 2, 3, >= 4; unreachable apart). hop >= 3 = rows 3 and >= 4.
g*      select_gstar(): the smallest stable gain at which hunger and thirst both change >= 1 % of the
        active hop >= 3 neurons on real wiring. Written to gstar.json and run_log.txt before any v1 run.
Queue   g1 -> pilot (all gains) -> reach calib (stable gains, ascending) -> g* -> reach shuffle at g* ->
        v1 calib and shuffle at g* -> reach shuffle at the other stable gains. Resumable (an episode with a
        valid activity + driven + blocks file is skipped); a queue call stops at --max-min (exit 2) and a
        driver (scripts/w5_gain_sweep_driver.sh) chains calls. Total sim wall time > 16 h -> stop (exit 4).
        One simulation process at a time. GS_THREADS sets the torch threads.
Usage   python scripts/w5_gain_sweep.py queue [--max-min 110]
        python scripts/w5_gain_sweep.py run <kind> <g> <cfg> <e0> <e1>
        python scripts/w5_gain_sweep.py g1w          # W bit-identity at weight_scale=1.0 (data needed)
        python scripts/w5_gain_sweep.py status
Log     results/w5/gain_sweep/run_log.txt
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import w5_hidden_state as h  # noqa: E402
from stimuli import states as st  # noqa: E402

OUT = ROOT / 'results' / 'w5' / 'gain_sweep'
HOPS = ROOT / 'results' / 'w5' / 'hidden_state' / 'hop_heatmap' / 'hops'
CFGS = h.CFGS
T = h.T
GAINS = (1.0, 1.25, 1.5, 1.75, 2.0)
PILOT_EPS = (2, 11)
REACH_STATES = ('hunger', 'thirst', 'arousal')
N_REP = 8
N_REACH = N_REP * len(REACH_STATES)
REACH_SEED0 = 74000
SELECT_STATES = ('hunger', 'thirst')
SELECT_PCT = 1.0
BIN_S = 0.05
RUNAWAY_HZ, RUNAWAY_FRAC = 200.0, 0.01
N_MIN, Q = 5, 0.05
HOP_ROWS = ('1', '2', '3', '>=4', 'unreachable')
BUDGET_H = 16.0
KINDS = ('g1', 'pilot', 'reach', 'v1')


def gtag(g):
    return f'g{float(g):.2f}'


def paths(kind, g, e, cfg):
    d = OUT / kind / gtag(g)
    return (d / 'activity' / f'ep{e:03d}_{cfg}.npz', d / 'driven' / f'ep{e:03d}_{cfg}.npz',
            d / 'blocks' / f'ep{e:03d}_{cfg}.json')


def log(msg):
    print(msg, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / 'run_log.txt', 'a') as f:
        f.write(f'{time.strftime("%Y-%m-%d %H:%M:%S")} {msg}\n')


# ------------------------------------------------------------------ episodes (no torch)
def reach_eps(state):
    j = REACH_STATES.index(state)
    return list(range(j * N_REP, (j + 1) * N_REP))


def state_seg(e):
    """Index of the state segment in reach episode e (0 = first 2 s)."""
    return 1 if (e % N_REP) % 2 == 0 else 0


def reach_spec(e):
    from stimuli.mixtures import sample_episode
    if not 0 <= e < N_REACH:
        raise ValueError(e)
    sp = sample_episode(REACH_SEED0 + e, T=T)
    sp['words'] = []
    return sp


def reach_segments(e):
    s = REACH_STATES[e // N_REP]
    seg = [(0.0, h.T_SEG, 'baseline', 0.0), (h.T_SEG, T, s, h.LEVEL_HZ[s])]
    if state_seg(e) == 0:
        seg = [(0.0, h.T_SEG, s, h.LEVEL_HZ[s]), (h.T_SEG, T, 'baseline', 0.0)]
    return st.check_segments(seg, T)


def spec_segs(kind, e):
    if kind == 'reach':
        return reach_spec(e), reach_segments(e)
    return h.spec_for(e), h.segments_for(e)


def episode_blocks(spec, segs, meta, pos, sets):
    from stimuli.mixtures import to_blocks
    blocks = list(to_blocks(spec, meta, pos))
    return blocks + st.state_blocks(segs, sets, pos)


# ------------------------------------------------------------------ simulation
_M = {}


def model(cfg, g):
    """Gain-g model: gain-1 cns_model built once per wiring, scaled with sim.cns.scale_weights."""
    from sim.cns import cns_model, W4_CALIB, scale_weights
    if ('base', cfg) not in _M:
        _M.clear()
        t0 = time.time()
        _M[('base', cfg)] = cns_model('cns', cfg, **W4_CALIB)
        m = _M[('base', cfg)]
        log(f'[{cfg}] gain-1 model built in {time.time() - t0:.1f} s, W nnz {m["W"].nnz:,}, '
            f'shuffle_order {m["info"].get("shuffle_order", "n/a")}')
    if (cfg, g) not in _M:
        for k in [k for k in _M if k[0] != 'base']:
            del _M[k]
        m = _M[('base', cfg)]
        W, apl, ps = scale_weights(m['W'], m['apl'], m['presyn'], g)
        _M[(cfg, g)] = dict(m, W=W, apl=apl, presyn=ps)
    return _M[(cfg, g)]


def load_valid(kind, g, e, cfg):
    fa, fd, fb = paths(kind, g, e, cfg)
    if not (fa.exists() and fd.exists() and fb.exists()):
        return None
    try:
        with np.load(fa) as d:
            n = int(d['n_spikes'])
            if len(d['t']) != n or str(d['cfg']) != cfg or str(d['kind']) != kind \
                    or float(d['gain']) != float(g) or json.loads(str(d['spec'])) != spec_segs(kind, e)[0]:
                return None
            r = dict(n_spikes=n, wall_s=float(d['wall_s']), sim_rev=str(d['sim_rev']),
                     frac200_bin_max=float(d['frac200_bin_max']))
        json.loads(fb.read_text())
        with np.load(fd) as d:
            r['n_driven'] = len(d['t'])
        return r
    except Exception:
        return None


def _save_npz(path, **kw):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f'.{path.stem}.{os.getpid()}.tmp.npz'
    with open(tmp, 'wb') as fh:
        np.savez_compressed(fh, **kw)
    os.replace(tmp, path)


def _save_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f'.{path.stem}.{os.getpid()}.tmp.json'
    tmp.write_text(json.dumps(obj, indent=1, default=float))
    os.replace(tmp, path)


def stability(ts, si, bm, n):
    """(per-segment fraction > 200 Hz, max over 50 ms bins of the fraction of bm neurons > 200 Hz)."""
    nseg = int(round(T / h.T_SEG))
    seg = np.minimum(ts // int(round(h.T_SEG / 1e-4)), nseg - 1)
    fseg = [float((np.bincount(si[seg == j], minlength=n)[bm] / h.T_SEG > RUNAWAY_HZ).mean()) for j in range(nseg)]
    nb = int(round(T / BIN_S))
    b = np.minimum(ts // int(round(BIN_S / 1e-4)), nb - 1)
    keep = bm[si]
    cnt = np.bincount(b[keep].astype(np.int64) * n + si[keep], minlength=nb * n).reshape(nb, n)
    fbin = (cnt > RUNAWAY_HZ * BIN_S).sum(1) / bm.sum()
    return fseg, float(fbin.max())


def sim_hours():
    """Total simulated wall time so far (h), summed over every valid episode file."""
    tot = 0.0
    for f in OUT.glob('*/g*/activity/ep*.npz'):
        try:
            with np.load(f) as d:
                tot += float(d['wall_s'])
        except Exception:
            pass
    return tot / 3600


def run_eps(kind, g, cfg, eps, deadline=None):
    """Simulate the not-yet-valid episodes. Returns 'done', 'time' or 'budget'."""
    import torch
    from sim.cns import brain_mask
    from sim.lif_numpy import P
    from sim import lif_torch
    todo = [e for e in eps if load_valid(kind, g, e, cfg) is None]
    log(f'[{kind}/{gtag(g)}/{cfg}] {len(todo)} of {len(eps)} episodes to run')
    if not todo:
        return 'done'
    m = model(cfg, g)
    meta = m['meta']
    pos = {int(b): i for i, b in enumerate(meta.bodyId)}
    n = len(meta)
    midx = h.mask_idx(meta)
    is_mask = np.zeros(n, bool); is_mask[midx] = True
    bm = brain_mask(meta) & ~is_mask
    sets, _ = h.load_sets()
    rev = h.git_rev(ROOT)
    hours = sim_hours()
    for e in todo:
        if deadline is not None and time.time() > deadline:
            log(f'[{kind}/{gtag(g)}/{cfg}] deadline reached before ep{e:03d}')
            return 'time'
        if hours > BUDGET_H:
            log(f'[STOP] total sim wall time {hours:.2f} h > {BUDGET_H:g} h budget')
            return 'budget'
        spec, segs = spec_segs(kind, e)
        blocks = episode_blocks(spec, segs, meta, pos, sets)
        p = dict(P); p['t_run'] = T
        t0 = time.time()
        r = lif_torch.run_trial(m['W'], [], params=p, seed=spec['seed'], apl=m['apl'], gap=m['gap'],
                                presyn=m['presyn'], blocks=blocks, record=True, device='cpu',
                                rng='torch', dtype=torch.float32)
        wall = time.time() - t0
        hours += wall / 3600
        ts, si = r['t'].astype(np.int32), r['i'].astype(np.int32)
        fseg, fbin = stability(ts, si, bm, n)
        km = is_mask[si]
        fa, fd, fb = paths(kind, g, e, cfg)
        blog = [dict(t_on=b[0], t_off=b[1], n=int(len(b[2])), rate_hz=float(b[3])) for b in blocks]
        _save_json(fb, dict(kind=kind, gain=float(g), cfg=cfg, episode=e, seed=spec['seed'], sim_rev=rev,
                            segments=segs, blocks=blog))
        _save_npz(fd, t=ts[km], i=si[km], cfg=cfg, kind=kind, gain=np.float64(g))
        _save_npz(fa, t=ts[~km], i=si[~km], spec=json.dumps(spec), cfg=cfg, kind=kind, gain=np.float64(g),
                  sim_rev=rev, n_spikes=np.int64((~km).sum()), frac200_seg=np.array(fseg),
                  frac200_bin_max=np.float64(fbin), wall_s=np.float64(wall))
        log(f'[{kind}/{gtag(g)}/{cfg}] ep{e:03d}: {len(ts):,} spikes ({km.sum():,} masked), max 50ms-bin '
            f'>200Hz {100 * fbin:.3f}%, {wall:.1f} s wall (total sim {hours:.2f} h)')
        if fbin >= RUNAWAY_FRAC:
            log(f'[runaway] {kind}/{gtag(g)}/{cfg} ep{e:03d}: {100 * fbin:.2f} % of brain neurons > 200 Hz in a 50 ms bin')
    return 'done'


# ------------------------------------------------------------------ G1
def g1_episode():
    """Regenerate v1 ep000 calib at weight_scale = 1.0 and compare with v1."""
    run_eps('g1', 1.0, 'calib', [0])
    fa, fd, _ = paths('g1', 1.0, 0, 'calib')
    same = {}
    for new, old in ((fa, h.act_path(0, 'calib')), (fd, h.drv_path(0, 'calib'))):
        with np.load(new) as a, np.load(old) as b:
            same[new.parent.name] = bool(np.array_equal(a['t'], b['t']) and np.array_equal(a['i'], b['i']))
            same[new.parent.name + '_n'] = [int(len(a['t'])), int(len(b['t']))]
    ok = same['activity'] and same['driven']
    _save_json(OUT / 'g1_episode.json', dict(ok=ok, episode='ep000_calib', weight_scale=1.0, **same,
                                             v1=str(h.act_path(0, 'calib')), git=h.git_rev(ROOT)))
    log(f'[G1] ep000 calib at weight_scale=1.0 vs v1: {same} -> bit-identical {ok}')
    return ok


def g1_weights():
    """W / apl / presyn at weight_scale=1.0 equal the default build (both wirings: calib only, to
    save time; the code path is wiring-independent), and weight_scale=1.5 gives exactly 1.5 x W."""
    from sim.cns import cns_model, W4_CALIB
    a = cns_model('cns', 'calib', **W4_CALIB)
    b = cns_model('cns', 'calib', weight_scale=1.0, **W4_CALIB)
    c = cns_model('cns', 'calib', weight_scale=1.5, **W4_CALIB)

    def eq(x, y):
        return bool(x.shape == y.shape and np.array_equal(x.indptr, y.indptr) and np.array_equal(x.indices, y.indices)
                    and np.array_equal(x.data, y.data))
    res = dict(W_identical=eq(a['W'], b['W']), apl_identical=bool(np.array_equal(a['apl']['w_kc'], b['apl']['w_kc'])),
               presyn_identical=eq(a['presyn']['Wp'], b['presyn']['Wp']), info_same_keys=bool(a['info'].keys() == b['info'].keys() and 'weight_scale' not in b['info']),
               W_dtype=str(a['W'].dtype), nnz=int(a['W'].nnz),
               scaled_1p5_exact=eq((a['W'] * 1.5).tocsc(), c['W']),
               scaled_apl_exact=bool(np.array_equal(a['apl']['w_kc'] * 1.5, c['apl']['w_kc'])),
               gap_unchanged=bool(all(np.array_equal(np.asarray(a['gap'][k]), np.asarray(c['gap'][k]))
                                      for k in a['gap'] if isinstance(a['gap'][k], np.ndarray))))
    res['ok'] = res['W_identical'] and res['apl_identical'] and res['presyn_identical'] and res['info_same_keys']
    _save_json(OUT / 'g1_weights.json', res)
    log(f'[G1] weights at weight_scale=1.0: {res}')
    return res['ok']


# ------------------------------------------------------------------ analysis
def bh(p):
    m = len(p)
    o = np.argsort(p)
    q = np.empty(m)
    q[o] = np.minimum.accumulate((p[o] * m / np.arange(1, m + 1))[::-1])[::-1]
    return np.minimum(q, 1.0)


def hop_row(hp):
    return np.where(hp >= 10 ** 5, 4, np.where(hp >= 4, 3, hp - 1))


_BM = {}


def brain_set():
    if 'bm' not in _BM:
        import pandas as pd
        from sim.cns import brain_mask
        meta = pd.read_parquet(ROOT / 'data' / 'malecns' / 'malecns_traced_meta.parquet')
        bm = brain_mask(meta).copy()
        bm[h.mask_idx(meta)] = False
        _BM['bm'], _BM['n'] = bm, len(meta)
    return _BM['bm'], _BM['n']


def seg_counts(f, n):
    with np.load(f) as d:
        t, i = d['t'].astype(np.int64), d['i'].astype(np.int64)
    seg = np.minimum(t // int(round(h.T_SEG / 1e-4)), 1)
    return np.bincount(seg * n + i, minlength=2 * n).reshape(2, n).astype(np.float64)


def reach(g, cfg, state, kind='reach'):
    """Reach of one gain x wiring x state from the reach episodes (None if no pair yet)."""
    from scipy import stats
    bm, n = brain_set()
    D, tot = [], np.zeros(n)
    for e in reach_eps(state):
        if load_valid(kind, g, e, cfg) is None:
            continue
        S = seg_counts(paths(kind, g, e, cfg)[0], n)
        a = state_seg(e)
        D.append((S[a] - S[1 - a]) / h.T_SEG)
        tot += S.sum(0)
    if not D:
        return None
    D = np.array(D)
    act = bm & (tot >= N_MIN)
    idx = np.flatnonzero(act)
    with np.errstate(all='ignore'):
        p = stats.ttest_1samp(D[:, idx], 0, axis=0)[1] if len(D) >= 2 else np.ones(len(idx))
    sig = bh(np.nan_to_num(p, nan=1.0)) < Q
    row = hop_row(np.load(HOPS / f'hops_{cfg}.npz')[f'hop_any_{state}'][idx])
    out = dict(gain=float(g), cfg=cfg, state=state, n_pairs=len(D), n_active=int(len(idx)), n_sig=int(sig.sum()))
    for r, name in enumerate(HOP_ROWS):
        mk = row == r
        out[f'n_hop{name}'] = int(mk.sum())
        out[f'nsig_hop{name}'] = int(sig[mk].sum())
        out[f'pct_hop{name}'] = float(100 * sig[mk].mean()) if mk.any() else float('nan')
    mk = (row == 2) | (row == 3)
    out['n_hop>=3'], out['nsig_hop>=3'] = int(mk.sum()), int(sig[mk].sum())
    out['pct_hop>=3'] = float(100 * sig[mk].mean()) if mk.any() else float('nan')
    mk = (row >= 1) & (row <= 3)
    out['pct_hop>=2'] = float(100 * sig[mk].mean()) if mk.any() else float('nan')
    out['mean_diff_hz_active'] = float(D[:, idx].mean())
    return out


def pilot_table():
    rows = []
    for g in GAINS:
        r = [load_valid('pilot', g, e, 'calib') for e in PILOT_EPS]
        if any(x is None for x in r):
            rows.append(dict(gain=g, complete=False))
            continue
        f = max(x['frac200_bin_max'] for x in r)
        rows.append(dict(gain=g, complete=True, frac200_bin_max=f, stable=bool(f < RUNAWAY_FRAC),
                         n_spikes=[x['n_spikes'] for x in r], wall_s=[x['wall_s'] for x in r]))
    return rows


def stable_gains():
    pt = pilot_table()
    if not all(r['complete'] for r in pt):
        return None
    return [r['gain'] for r in pt if r['stable']]


def select_gstar(write=True):
    """Selection rule (brief, fixed): smallest stable gain with hunger AND thirst >= 1 % at hop >= 3, calib.
    Returns (g* or None, record). Needs the calib reach episodes of every stable gain."""
    sg = stable_gains()
    if sg is None:
        return None, None
    rows = []
    for g in sg:
        rr = {s: reach(g, 'calib', s) for s in SELECT_STATES}
        ok = all(rr[s] is not None and rr[s]['n_pairs'] == N_REP for s in SELECT_STATES)
        if not ok:
            return None, None
        rows.append(dict(gain=g, **{f'{s}_pct_hop>=3': rr[s]['pct_hop>=3'] for s in SELECT_STATES},
                         **{f'{s}_nsig_hop>=3': rr[s]['nsig_hop>=3'] for s in SELECT_STATES},
                         **{f'{s}_n_hop>=3': rr[s]['n_hop>=3'] for s in SELECT_STATES},
                         qualifies=bool(all(rr[s]['pct_hop>=3'] >= SELECT_PCT for s in SELECT_STATES))))
    q = [r['gain'] for r in rows if r['qualifies']]
    gstar = min(q) if q else None
    rec = dict(gstar=gstar, rule='smallest stable gain at which hunger and thirst both change >= 1 % of active '
                                 'neurons at hop >= 3 on real wiring (episode-level paired t-test, BH-FDR q < 0.05)',
               stable_gains=sg, pilot=pilot_table(), candidates=rows, n_pairs_per_state=N_REP,
               decided_at=time.strftime('%Y-%m-%d %H:%M:%S'), git=h.git_rev(ROOT))
    if write and not (OUT / 'gstar.json').exists():
        _save_json(OUT / 'gstar.json', rec)
        time.sleep(10)
        json.loads((OUT / 'gstar.json').read_text())
        log('[G4] g* decision: ' + '; '.join(
            f'g={r["gain"]:g}: hunger {r["hunger_pct_hop>=3"]:.2f}% ({r["hunger_nsig_hop>=3"]}/{r["hunger_n_hop>=3"]}), '
            f'thirst {r["thirst_pct_hop>=3"]:.2f}% ({r["thirst_nsig_hop>=3"]}/{r["thirst_n_hop>=3"]})'
            f'{" QUALIFIES" if r["qualifies"] else ""}' for r in rows) + f' -> g* = {gstar}')
    return gstar, rec


def logged_gstar():
    f = OUT / 'gstar.json'
    if not f.exists():
        return None, False
    return json.loads(f.read_text())['gstar'], True


# ------------------------------------------------------------------ queue
def queue(max_min):
    deadline = time.time() + 60 * max_min

    def go(kind, g, cfg, eps):
        r = run_eps(kind, g, cfg, list(eps), deadline)
        if r == 'budget':
            sys.exit(4)
        return r == 'time'
    if not (OUT / 'g1_episode.json').exists():
        if go('g1', 1.0, 'calib', [0]):
            return 'time'
        g1_episode()
    for g in GAINS:
        if go('pilot', g, 'calib', PILOT_EPS):
            return 'time'
    sg = stable_gains()
    pt = pilot_table()
    log('[pilot] ' + '; '.join(f'g={r["gain"]:g}: max {100 * r["frac200_bin_max"]:.3f}% '
                               f'{"stable" if r["stable"] else "EXCLUDED"}' for r in pt))
    if not [g for g in sg if g > 1.0]:
        log('[STOP] no gain above 1.0 is stable: stop and report (brief)')
        sys.exit(5)
    for g in sg:
        if go('reach', g, 'calib', range(N_REACH)):
            return 'time'
    gstar, done = logged_gstar()
    if not done:
        gstar, _ = select_gstar()
    if gstar is not None:
        if go('reach', gstar, 'shuffle', range(N_REACH)):
            return 'time'
        for cfg in CFGS:
            if go('v1', gstar, cfg, range(h.N_EP)):
                return 'time'
    else:
        log('[G4] no gain qualifies: Part 1b skipped (brief)')
    for g in sg:
        if go('reach', g, 'shuffle', range(N_REACH)):
            return 'time'
    log('[queue] all done')
    return 'done'


def status():
    for kind in KINDS:
        for g in GAINS:
            for cfg in CFGS:
                eps = {'g1': [0], 'pilot': PILOT_EPS, 'reach': range(N_REACH), 'v1': range(h.N_EP)}[kind]
                nv = sum(load_valid(kind, g, e, cfg) is not None for e in eps)
                if nv:
                    print(f'{kind:6s} {gtag(g)} {cfg:8s} {nv}/{len(eps)}')
    print(f'total sim wall time {sim_hours():.2f} h')


def main(*args):
    args = list(args)
    if os.environ.get('GS_THREADS'):
        import torch
        torch.set_num_threads(int(os.environ['GS_THREADS']))
    if not args:
        sys.exit(__doc__)
    if args[0] == 'queue':
        mm = float(args[args.index('--max-min') + 1]) if '--max-min' in args else 110.0
        sys.exit(0 if queue(mm) == 'done' else 2)
    if args[0] == 'run':
        kind, g, cfg = args[1], float(args[2]), args[3]
        if kind not in KINDS or cfg not in CFGS:
            sys.exit(f'kind in {KINDS}, cfg in {CFGS}')
        run_eps(kind, g, cfg, list(range(int(args[4]), int(args[5]))))
        return
    if args[0] == 'g1w':
        sys.exit(0 if g1_weights() else 5)
    if args[0] == 'status':
        status(); return
    sys.exit(__doc__)


if __name__ == '__main__':
    main(*sys.argv[1:])
