#!/usr/bin/env python
"""W5 T14: graded (threshold-linear rate) model vs the frozen spiking control (brief
progress/week5/team/T14_graded_model_brief.md; control progress/week5/CONTROL.md).

Model   sim/graded.py on W = sim.cns.cns_model('cns', cfg, **W4_CALIB)['W'] (the control's W, defaults,
        real 'calib' and fixed-order shuffle seed 12345). tau 20 ms, theta 0, r_max 200 Hz, dt 1 ms,
        g = alpha / rho_real (rho_real = 0.516) on both wirings, b from the pilot rule (b_pilot.json).
        Inputs: the control's block list (stimuli.mixtures.to_blocks + stimuli.states.state_blocks,
        scripts/w5_gain_sweep.episode_blocks), each block's Poisson rate (Hz) added to u of its neurons.
        Start: v at the fixed point of the t = 0 input (Graded.steady_state), so no onset transient.
        Readout: mean r per neuron and 50 ms bin -> Poisson counts (numpy default_rng(spec seed), the same
        seed on both wirings) -> spike arrays t (bin start, 0.1 ms steps) / i, decoder mask removed, as v1.
Arms    (results/w5/graded/<kind>/<arm>/{activity,driven,rates}/ep{e:03d}_{cfg}.npz)
          a0.90       alpha 0.9, g = 0.9 / 0.516, calib + shuffle (main)
          a0.50       alpha 0.5, calib + shuffle (sensitivity)
          a0.95       alpha 0.95, calib + shuffle (sensitivity)
          a0.90own    alpha 0.9 with the shuffled W's own rho (T12 rho.json), shuffle only (sensitivity)
        b is the a0.90 pilot value in every arm.
Kinds   reach  T13's 36 words-free reach episodes (scripts/w5_noise.reach_spec / reach_segments: 2 s baseline +
               2 s state, 12 per state, T13 seeds), every arm.
        v1     the 120 v1 episodes (h.spec_for / h.segments_for, arm A drive), a0.90 only.
b rule  pilot_b(): bisection on b for a mean steady-state rate of 2 Hz over the brain neurons (sim.cns.brain_mask
        minus the 153-neuron decoder mask, the T11-T13 set), real wiring, alpha 0.9, no words and no state:
        the input is the v1 background only, class_v2 at bg_hz = 2 Hz (the middle of v1's U(1, 3) Hz).
        Checked by an Euler run of 2 s from v = b. Written to b_pilot.json + run_log.txt; committed before
        any episode.
Queue   timing/stability check (v1 ep002 calib a0.90: stop if > 10 min wall (exit 6) or >= 1 % of brain
        neurons at r_max in a 50 ms bin (exit 3)) -> reach a0.90 calib, shuffle -> reach a0.50, a0.95 calib,
        shuffle -> reach a0.90own shuffle -> v1 a0.90 calib, shuffle. Resumable; a call stops at --max-min
        (exit 2); scripts/w5_graded_driver.sh chains calls. One simulation process at a time.
Usage   python scripts/w5_graded.py pilot_b | queue [--max-min 110] | status
        python scripts/w5_graded.py run <kind> <arm> <cfg> <e0> <e1>
Log     results/w5/graded/run_log.txt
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
from scripts import w5_gain_sweep as gs  # noqa: E402
from scripts import w5_noise as nz  # noqa: E402
from sim import graded as gr  # noqa: E402

OUT = ROOT / 'results' / 'w5' / 'graded'
RHO_JSON = ROOT / 'results' / 'w5' / 'gain_sweep' / 'linear' / 'rho.json'
CFGS = h.CFGS
T = h.T
BIN_STEPS = int(round(gr.BIN_S / 1e-4))          # 500 control steps of 0.1 ms per 50 ms bin
ARMS = {'a0.90': (0.9, 'real', CFGS), 'a0.50': (0.5, 'real', CFGS), 'a0.95': (0.95, 'real', CFGS),
        'a0.90own': (0.9, 'own', ('shuffle',))}
MAIN = 'a0.90'
KINDS = ('reach', 'v1')
N_REACH = nz.N_REACH
REACH_STATES = nz.REACH_STATES
PILOT_BG_HZ = 2.0
B_LO, B_HI = 0.0, 10.0
TIME_MAX_S = 600.0
RUNAWAY_FRAC = 0.01
TIMING_EP = 2


def log(msg):
    print(msg, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / 'run_log.txt', 'a') as f:
        f.write(f'{time.strftime("%Y-%m-%d %H:%M:%S")} {msg}\n')


def rho_shuffle():
    return float(json.loads(RHO_JSON.read_text())['shuffle']['rho'])


def arm_gain(arm, cfg):
    alpha, src, cfgs = ARMS[arm]
    if cfg not in cfgs:
        raise ValueError(f'{arm} has no {cfg}')
    return gr.gain(alpha, gr.RHO_REAL if src == 'real' else rho_shuffle())


def load_b():
    f = OUT / 'b_pilot.json'
    if not f.exists():
        raise SystemExit('b_pilot.json missing: run `pilot_b` first (and commit it)')
    return float(json.loads(f.read_text())['b'])


# ------------------------------------------------------------------ episodes
def spec_segs(kind, e):
    if kind == 'reach':
        return nz.reach_spec(e), nz.reach_segments(e)
    if kind == 'v1':
        return h.spec_for(e), h.segments_for(e)
    raise ValueError(kind)


def n_eps(kind):
    return N_REACH if kind == 'reach' else h.N_EP


def paths(kind, arm, e, cfg):
    d = OUT / kind / arm
    return (d / 'activity' / f'ep{e:03d}_{cfg}.npz', d / 'driven' / f'ep{e:03d}_{cfg}.npz',
            d / 'rates' / f'ep{e:03d}_{cfg}.npz')


def load_valid(kind, arm, e, cfg):
    fa, fd, fr = paths(kind, arm, e, cfg)
    if not (fa.exists() and fd.exists() and fr.exists()):
        return None
    try:
        with np.load(fa) as d:
            n = int(d['n_spikes'])
            if len(d['t']) != n or str(d['cfg']) != cfg or str(d['kind']) != kind or str(d['arm']) != arm \
                    or json.loads(str(d['spec'])) != spec_segs(kind, e)[0] \
                    or not np.isclose(float(d['g']), arm_gain(arm, cfg), rtol=1e-12):
                return None
            r = dict(n_spikes=n, wall_s=float(d['wall_s']), sim_rev=str(d['sim_rev']),
                     at_max_bin_max=float(d['at_max_bin_max']), at_max_bin_max_all=float(d['at_max_bin_max_all']),
                     b=float(d['b']))
        with np.load(fd) as d:
            r['n_driven'] = len(d['t'])
        with np.load(fr) as d:
            if d['seg_mean'].shape[0] != 2:
                return None
        return r
    except Exception:
        return None


_M = {}


def model(cfg):
    from sim.cns import cns_model, W4_CALIB
    if cfg not in _M:
        _M.clear()
        t0 = time.time()
        _M[cfg] = cns_model('cns', cfg, **W4_CALIB)
        m = _M[cfg]
        log(f'[{cfg}] control model built in {time.time() - t0:.1f} s, W nnz {m["W"].nnz:,}, '
            f'shuffle_order {m["info"].get("shuffle_order", "n/a")}')
    return _M[cfg]


def masks(meta):
    from sim.cns import brain_mask
    n = len(meta)
    is_mask = np.zeros(n, bool)
    is_mask[h.mask_idx(meta)] = True
    return is_mask, brain_mask(meta) & ~is_mask


def run_eps(kind, arm, cfg, eps, deadline=None, threads=None):
    """Simulate the not-yet-valid episodes. Returns 'done' or 'time'."""
    todo = [e for e in eps if load_valid(kind, arm, e, cfg) is None]
    log(f'[{kind}/{arm}/{cfg}] {len(todo)} of {len(eps)} episodes to run')
    if not todo:
        return 'done'
    b = load_b()
    m = model(cfg)
    meta = m['meta']
    pos = {int(x): i for i, x in enumerate(meta.bodyId)}
    is_mask, bm = masks(meta)
    sets, _ = h.load_sets()
    g = arm_gain(arm, cfg)
    G = gr.Graded(m['W'], g, b, threads=threads)
    rev = h.git_rev(ROOT)
    nseg = int(round(T / h.T_SEG))
    bps = int(round(h.T_SEG / gr.BIN_S))
    for e in todo:
        if deadline is not None and time.time() > deadline:
            log(f'[{kind}/{arm}/{cfg}] deadline reached before ep{e:03d}')
            return 'time'
        spec, segs = spec_segs(kind, e)
        blocks = gs.episode_blocks(spec, segs, meta, pos, sets)
        t0 = time.time()
        out = G.run(blocks, T)
        wall = time.time() - t0
        rates = out['rates']
        counts = gr.poisson_counts(rates, gr.BIN_S, spec['seed'])
        ts, si = gr.counts_to_ti(counts, BIN_STEPS)
        km = is_mask[si]
        fmax = float(out['at_max'][:, bm].mean(1).max())
        fmax_all = float(out['at_max'].mean(1).max())
        seg_mean = np.stack([rates[j * bps:(j + 1) * bps].astype(np.float64).mean(0) for j in range(nseg)])
        rest = float(seg_mean[:, bm].mean())
        fa, fd, fr = paths(kind, arm, e, cfg)
        gs._save_npz(fr, rates=rates.astype(np.float16), seg_mean=seg_mean, bin_s=np.float64(gr.BIN_S),
                     v_end=out['v_end'].astype(np.float32), cfg=cfg, kind=kind, arm=arm)
        gs._save_npz(fd, t=ts[km], i=si[km], cfg=cfg, kind=kind, arm=arm)
        gs._save_npz(fa, t=ts[~km], i=si[~km], spec=json.dumps(spec), segments=json.dumps(segs), cfg=cfg,
                     kind=kind, arm=arm, alpha=np.float64(ARMS[arm][0]), g=np.float64(g), b=np.float64(b),
                     sim_rev=rev, n_spikes=np.int64((~km).sum()), at_max_bin_max=np.float64(fmax),
                     at_max_bin_max_all=np.float64(fmax_all), brain_mean_hz=np.float64(rest),
                     ss_iter=np.int64(out.get('ss_iter', -1)), ss_resid=np.float64(out.get('ss_resid', np.nan)),
                     wall_s=np.float64(wall))
        log(f'[{kind}/{arm}/{cfg}] ep{e:03d}: {len(ts):,} spikes ({km.sum():,} masked), brain mean {rest:.3f} Hz, '
            f'max 50ms-bin at r_max {100 * fmax:.4f}% brain / {100 * fmax_all:.4f}% all, ss {out.get("ss_iter")} it, '
            f'{wall:.1f} s wall')
        if fmax >= RUNAWAY_FRAC:
            log(f'[runaway] {kind}/{arm}/{cfg} ep{e:03d}: {100 * fmax:.2f} % of brain neurons at r_max in a 50 ms bin')
    return 'done'


# ------------------------------------------------------------------ b pilot
def pilot_b(threads=None):
    """The brief's b rule (see module docstring). Writes b_pilot.json."""
    from stimuli.mixtures import background_episode, to_blocks
    f = OUT / 'b_pilot.json'
    if f.exists():
        print(f.read_text()); return json.loads(f.read_text())['b']
    m = model('calib')
    meta = m['meta']
    pos = {int(x): i for i, x in enumerate(meta.bodyId)}
    _, bm = masks(meta)
    spec = background_episode(PILOT_BG_HZ, seed=0, T=T)
    blocks = to_blocks(spec, meta, pos)
    u = gr.block_schedule(blocks, len(meta), int(round(T / gr.DT)))[0][2]
    g = gr.gain(gr.ALPHA, gr.RHO_REAL)
    G = gr.Graded(m['W'], g, 0.0, threads=threads)
    steps, v = [], None

    def mean_rate(b):
        nonlocal v
        G.b = float(b)
        v, it, res = G.steady_state(u, v0=v)
        r = gr.rate(v)[bm]
        rec = dict(b=float(b), mean_hz=float(r.mean()), iters=int(it), resid=float(res),
                   pct_zero=float(100 * (r == 0).mean()), pct_at_max=float(100 * (r >= gr.R_MAX).mean()))
        steps.append(rec)
        log(f'[b pilot] b = {b:.6f} Hz: brain mean rate {rec["mean_hz"]:.6f} Hz ({it} it, resid {res:.1e}), '
            f'{rec["pct_zero"]:.2f} % silent, {rec["pct_at_max"]:.3f} % at r_max')
        return rec['mean_hz']
    lo, hi = B_LO, B_HI
    flo, fhi = mean_rate(lo) - gr.B_TARGET_HZ, mean_rate(hi) - gr.B_TARGET_HZ
    if not (flo < 0 < fhi):
        log(f'[STOP] b bisection cannot bracket {gr.B_TARGET_HZ} Hz on [{lo}, {hi}] (f = {flo:.4f}, {fhi:.4f})')
        sys.exit(5)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        fm = mean_rate(mid) - gr.B_TARGET_HZ
        if fm < 0:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-6 or abs(fm) < 1e-5:
            break
    b = 0.5 * (lo + hi)
    fb = mean_rate(b)
    if abs(fb - gr.B_TARGET_HZ) > 1e-3:
        log(f'[STOP] b bisection did not reach {gr.B_TARGET_HZ} Hz: {fb:.5f} Hz at b = {b}')
        sys.exit(5)
    # check with the Euler dynamics: 2 s from v = b, mean over the last 0.5 s
    G.b = b
    t0 = time.time()
    out = G.run(blocks, 2.0, v_init='rest')
    wall = time.time() - t0
    eul = float(out['rates'][-10:, bm].astype(np.float64).mean())
    rec = dict(b=b, rule='single b giving a mean steady-state rate of 2 Hz over brain neurons (brain_mask minus the '
                         'decoder mask), real wiring, alpha 0.9, no words, no state; input = v1 background only '
                         f'(class_v2, bg_hz {PILOT_BG_HZ} Hz); bisection on [{B_LO}, {B_HI}] Hz',
               target_hz=gr.B_TARGET_HZ, mean_hz_steady=fb, mean_hz_euler_last_0p5s_of_2s=eul,
               euler_2s_wall_s=wall, euler_at_max_bin_max=float(out['at_max'][:, bm].mean(1).max()),
               alpha=gr.ALPHA, rho_real=gr.RHO_REAL, g=g, tau=gr.TAU, theta=gr.THETA, r_max=gr.R_MAX, dt=gr.DT,
               n_brain=int(bm.sum()), pilot_bg_hz=PILOT_BG_HZ, bisection=steps,
               decided_at=time.strftime('%Y-%m-%d %H:%M:%S'), git=h.git_rev(ROOT))
    gs._save_json(f, rec)
    time.sleep(10)
    if json.loads(f.read_text())['b'] != b:
        raise RuntimeError('b_pilot.json re-read differs')
    log(f'[b pilot] b = {b:.6f} Hz -> steady {fb:.5f} Hz, Euler (last 0.5 s of 2 s) {eul:.5f} Hz '
        f'({wall:.0f} s for 2 s of Euler); g = {g:.6f}')
    return b


# ------------------------------------------------------------------ queue
def timing_check():
    f = OUT / 'timing_check.json'
    if f.exists():
        return json.loads(f.read_text())['rc']
    r = load_valid('v1', MAIN, TIMING_EP, 'calib')
    rc = 0
    if r['wall_s'] > TIME_MAX_S:
        log(f'[STOP] {r["wall_s"]:.0f} s per episode > {TIME_MAX_S:.0f} s (brief: stop and report)')
        rc = 6
    elif r['at_max_bin_max'] >= RUNAWAY_FRAC:
        log(f'[STOP] unstable at alpha 0.9: {100 * r["at_max_bin_max"]:.2f} % of brain neurons at r_max (brief: stop)')
        rc = 3
    n_tot = sum(len(ARMS[a][2]) for a in ARMS) * N_REACH + len(CFGS) * h.N_EP
    log(f'[timing] v1 ep{TIMING_EP:03d} calib a0.90: {r["wall_s"]:.0f} s wall, max at r_max '
        f'{100 * r["at_max_bin_max"]:.4f} %; projected {n_tot} episodes x {r["wall_s"]:.0f} s = '
        f'{n_tot * r["wall_s"] / 3600:.1f} h of simulation -> rc {rc}')
    gs._save_json(f, dict(rc=rc, **r, projected_h=n_tot * r['wall_s'] / 3600, at=time.strftime('%F %T')))
    return rc


def queue(max_min, threads=None):
    deadline = time.time() + 60 * max_min

    def go(kind, arm, cfg, eps):
        return run_eps(kind, arm, cfg, list(eps), deadline, threads) == 'time'
    if go('v1', MAIN, 'calib', [TIMING_EP]):
        return 'time'
    rc = timing_check()
    if rc:
        sys.exit(rc)
    plan = [('reach', MAIN, 'calib'), ('reach', MAIN, 'shuffle'),
            ('reach', 'a0.50', 'calib'), ('reach', 'a0.50', 'shuffle'),
            ('reach', 'a0.95', 'calib'), ('reach', 'a0.95', 'shuffle'),
            ('reach', 'a0.90own', 'shuffle'),
            ('v1', MAIN, 'calib'), ('v1', MAIN, 'shuffle')]
    for kind, arm, cfg in plan:
        if go(kind, arm, cfg, range(n_eps(kind))):
            return 'time'
    log('[queue] all episodes done')
    return 'done'


def status():
    for kind in KINDS:
        for arm, (_, _, cfgs) in ARMS.items():
            for cfg in cfgs:
                v = [load_valid(kind, arm, e, cfg) for e in range(n_eps(kind))]
                v = [x for x in v if x]
                if v:
                    print(f'{kind:6s} {arm:9s} {cfg:8s} {len(v)}/{n_eps(kind)}  mean wall {np.mean([x["wall_s"] for x in v]):.0f} s,'
                          f' max at r_max {100 * max(x["at_max_bin_max"] for x in v):.4f} %')


def main(*args):
    args = list(args)
    threads = int(os.environ['GR_THREADS']) if os.environ.get('GR_THREADS') else None
    if not args:
        sys.exit(__doc__)
    if args[0] == 'pilot_b':
        pilot_b(threads); return
    if args[0] == 'queue':
        mm = float(args[args.index('--max-min') + 1]) if '--max-min' in args else 110.0
        sys.exit(0 if queue(mm, threads) == 'done' else 2)
    if args[0] == 'run':
        kind, arm, cfg = args[1], args[2], args[3]
        run_eps(kind, arm, cfg, list(range(int(args[4]), int(args[5]))), threads=threads)
        return
    if args[0] == 'status':
        status(); return
    sys.exit(__doc__)


if __name__ == '__main__':
    main(*sys.argv[1:])
