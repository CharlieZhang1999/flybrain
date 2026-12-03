#!/usr/bin/env python
"""W5 T13: background membrane noise vs the frozen control (brief
progress/week5/team/T13_background_noise_brief.md; control progress/week5/CONTROL.md).

Model   sim.cns.cns_model('cns', cfg, **W4_CALIB) (the control model, weight_scale 1), CPU float32,
        rng='torch', T = 4 s, arm A drive (v1 levels), 153-neuron decoder mask removed from activity
        files (kept in driven/). Treatment: sim.lif_torch.run_trial(..., noise_sigma = sigma), OU
        membrane noise v += sigma sqrt(2 dt / t_mbr) xi after the exact decay, every neuron outside
        refractory, own generator seeded from the episode seed (sim.lif_torch.noise_seed), so the
        noise is the same on real and shuffled wiring and across reruns.
Sigmas  SIGMAS = 0 (control), 2.0, 3.0, 3.5, 4.0 mV.
Kinds (results/w5/noise/<kind>/s<sigma>/{activity,driven,blocks}/ep{e:03d}_{cfg}.*)
  n1     v1 ep000 calib at sigma 0 -> md5 against results/w5/hidden_state/CONTROL_dataset_md5.txt and
         array-equal to the v1 file (N1); also T12 reach ep000 calib + shuffle at sigma 0 regenerated
         and compared with results/w5/gain_sweep/reach/g1.00 (decides the reuse of the T12 episodes).
  pilot  stability pilot, real wiring, every sigma: v1 ep 2 (the most driven v1 episode, T12's pilot:
         hunger + arousal, looming) and v1 ep 92 (baseline / baseline: the longest word- and state-free
         window of v1, [REST_T0, REST_T1) s = 200 ms after the vinegar offset to the salt onset).
         Excluded: >= 1 % of brain neurons (brain_mask minus decoder mask) above 200 Hz in any 50 ms
         bin of either episode, or mean rest rate (brain neurons, ep 92 rest window) above 5 Hz.
  reach  words-free reach episodes e = 0..35: state REACH_STATES[e // 12], replicate r = e % 12;
         2 s baseline + 2 s state, baseline first for even r; state at its v1 nominal level; background
         as v1 with bg_hz and Poisson seed from sample_episode(seed_r). Replicates r < 8 use T12's seeds
         (74000 + 8 j + r, identical specs), r >= 8 new seeds 74024 + 4 j + (r - 8). Same 36 specs and
         seeds at every sigma and on both wirings. At sigma 0 the r < 8 episodes are T12's g = 1.0 reach
         files (read in place, never copied or touched) if the n1 regeneration check is bit-identical.
  v1     Part B: the 120 v1 episodes (v1 specs, segments, levels, arm A drive) at sigma*.
Reach   per neuron and pair episode, state minus baseline rate; one-sample t-test over the 12 pairs;
        BH-FDR q < 0.05 over the active neurons (>= 5 spikes summed over the pairs; brain minus decoder
        mask); % changed per hop (any-edge hops_<cfg>.npz: 1, 2, 3, >= 4). hop >= 3 = rows 3 and >= 4.
sigma*  the smallest stable sigma > 0 at which hunger changes >= 1 % of active hop >= 3 neurons on real
        wiring. Logged to sigma_star.json and run_log.txt before any v1 run.
Queue   n1 -> pilot -> [checks: stop if no sigma > 0 stable (exit 5), noise slows the pilot > 2x
        (exit 7), projected total sim time > 20 h (exit 6)] -> reach calib (sigma 0, then stable sigmas
        ascending) -> sigma* -> reach shuffle at sigma* -> v1 calib + shuffle at sigma* -> reach shuffle
        at the other sigmas. Resumable; a call stops at --max-min (exit 2); the driver chains calls.
        Total sim wall time > 20 h -> stop (exit 4). One simulation process at a time.
Usage   python scripts/w5_noise.py queue [--max-min 110] | status
        python scripts/w5_noise.py run <kind> <sigma_mV> <cfg> <e0> <e1>
Log     results/w5/noise/run_log.txt
"""
import hashlib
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
from stimuli import states as st  # noqa: E402

OUT = ROOT / 'results' / 'w5' / 'noise'
HOPS = gs.HOPS
CFGS = h.CFGS
T = h.T
SIGMAS = (0.0, 2.0, 3.0, 3.5, 4.0)          # mV
PILOT_EPS = (2, 92)
REST_T0, REST_T1 = 1.04, 3.31                # ep 92: vinegar ends 0.84 s (+200 ms), salt starts 3.31 s
REACH_STATES = ('hunger', 'thirst', 'arousal')
N_REP = 12
N_T12 = 8
N_REACH = N_REP * len(REACH_STATES)
SELECT_STATE = 'hunger'
SELECT_PCT = 1.0
RUNAWAY_FRAC = gs.RUNAWAY_FRAC
REST_MAX_HZ = 5.0
SLOW_MAX = 2.0
BUDGET_H = 20.0
N_MIN, Q = gs.N_MIN, gs.Q
HOP_ROWS = gs.HOP_ROWS
KINDS = ('n1', 'pilot', 'reach', 'v1')
CONTROL_MD5 = ROOT / 'results' / 'w5' / 'hidden_state' / 'CONTROL_dataset_md5.txt'


def stag(s):
    return f's{float(s):.2f}'


def log(msg):
    print(msg, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / 'run_log.txt', 'a') as f:
        f.write(f'{time.strftime("%Y-%m-%d %H:%M:%S")} {msg}\n')


gs.log = log          # gs.model() logs the model build: keep it in this run's log, not T12's


# ------------------------------------------------------------------ episodes
def reach_eps(state):
    j = REACH_STATES.index(state)
    return list(range(j * N_REP, (j + 1) * N_REP))


def state_seg(e):
    return 1 if (e % N_REP) % 2 == 0 else 0


def t12_index(e):
    """T12 reach episode with the same spec as replicate e (r < 8), else None."""
    j, r = divmod(e, N_REP)
    return j * N_T12 + r if r < N_T12 else None


def reach_seed(e):
    j, r = divmod(e, N_REP)
    return gs.REACH_SEED0 + (j * N_T12 + r if r < N_T12 else 3 * N_T12 + 4 * j + (r - N_T12))


def reach_spec(e):
    from stimuli.mixtures import sample_episode
    if not 0 <= e < N_REACH:
        raise ValueError(e)
    sp = sample_episode(reach_seed(e), T=T)
    sp['words'] = []
    return sp


def reach_segments(e):
    s = REACH_STATES[e // N_REP]
    seg = [(0.0, h.T_SEG, 'baseline', 0.0), (h.T_SEG, T, s, h.LEVEL_HZ[s])]
    if state_seg(e) == 0:
        seg = [(0.0, h.T_SEG, s, h.LEVEL_HZ[s]), (h.T_SEG, T, 'baseline', 0.0)]
    return st.check_segments(seg, T)


def spec_segs(kind, e):
    if kind == 'n1' and e == 100:          # T12 reach ep000 (= replicate 0) regenerated at sigma 0
        return reach_spec(0), reach_segments(0)
    if kind == 'reach':
        return reach_spec(e), reach_segments(e)
    return h.spec_for(e), h.segments_for(e)


def own_paths(kind, s, e, cfg):
    d = OUT / kind / stag(s)
    return (d / 'activity' / f'ep{e:03d}_{cfg}.npz', d / 'driven' / f'ep{e:03d}_{cfg}.npz',
            d / 'blocks' / f'ep{e:03d}_{cfg}.json')


def reuse_t12():
    f = OUT / 'n1_reach_check.json'
    return f.exists() and json.loads(f.read_text())['ok']


def paths(kind, s, e, cfg):
    """Activity / driven / blocks paths; sigma-0 reach replicates r < 8 resolve to T12's files."""
    if kind == 'reach' and float(s) == 0.0 and t12_index(e) is not None and reuse_t12():
        return gs.paths('reach', 1.0, t12_index(e), cfg)
    return own_paths(kind, s, e, cfg)


def load_valid(kind, s, e, cfg):
    if kind == 'reach' and float(s) == 0.0 and t12_index(e) is not None and reuse_t12():
        r = gs.load_valid('reach', 1.0, t12_index(e), cfg)
        if r is not None:
            with np.load(gs.paths('reach', 1.0, t12_index(e), cfg)[0]) as d:
                if json.loads(str(d['spec'])) != reach_spec(e):
                    return None
        return r
    fa, fd, fb = own_paths(kind, s, e, cfg)
    if not (fa.exists() and fd.exists() and fb.exists()):
        return None
    try:
        with np.load(fa) as d:
            n = int(d['n_spikes'])
            if len(d['t']) != n or str(d['cfg']) != cfg or str(d['kind']) != kind \
                    or float(d['sigma_mv']) != float(s) or json.loads(str(d['spec'])) != spec_segs(kind, e)[0]:
                return None
            r = dict(n_spikes=n, wall_s=float(d['wall_s']), sim_rev=str(d['sim_rev']),
                     frac200_bin_max=float(d['frac200_bin_max']))
        json.loads(fb.read_text())
        with np.load(fd) as d:
            r['n_driven'] = len(d['t'])
        return r
    except Exception:
        return None


def sim_hours():
    tot = 0.0
    for f in OUT.glob('*/s*/activity/ep*.npz'):
        try:
            with np.load(f) as d:
                tot += float(d['wall_s'])
        except Exception:
            pass
    return tot / 3600


def run_eps(kind, s, cfg, eps, deadline=None):
    """Simulate the not-yet-valid episodes. Returns 'done', 'time' or 'budget'."""
    import torch
    from sim.cns import brain_mask
    from sim.lif_numpy import P
    from sim import lif_torch
    todo = [e for e in eps if load_valid(kind, s, e, cfg) is None]
    log(f'[{kind}/{stag(s)}/{cfg}] {len(todo)} of {len(eps)} episodes to run')
    if not todo:
        return 'done'
    m = gs.model(cfg, 1.0)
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
            log(f'[{kind}/{stag(s)}/{cfg}] deadline reached before ep{e:03d}')
            return 'time'
        if hours > BUDGET_H:
            log(f'[STOP] total sim wall time {hours:.2f} h > {BUDGET_H:g} h budget')
            return 'budget'
        spec, segs = spec_segs(kind, e)
        blocks = gs.episode_blocks(spec, segs, meta, pos, sets)
        p = dict(P); p['t_run'] = T
        t0 = time.time()
        r = lif_torch.run_trial(m['W'], [], params=p, seed=spec['seed'], apl=m['apl'], gap=m['gap'],
                                presyn=m['presyn'], blocks=blocks, record=True, device='cpu',
                                rng='torch', dtype=torch.float32, noise_sigma=float(s) * 1e-3)
        wall = time.time() - t0
        hours += wall / 3600
        ts, si = r['t'].astype(np.int32), r['i'].astype(np.int32)
        fseg, fbin = gs.stability(ts, si, bm, n)
        km = is_mask[si]
        fa, fd, fb = own_paths(kind, s, e, cfg)
        blog = [dict(t_on=b[0], t_off=b[1], n=int(len(b[2])), rate_hz=float(b[3])) for b in blocks]
        gs._save_json(fb, dict(kind=kind, sigma_mv=float(s), cfg=cfg, episode=e, seed=spec['seed'],
                               noise_seed=lif_torch.noise_seed(spec['seed']) if s else None, sim_rev=rev,
                               segments=segs, blocks=blog))
        gs._save_npz(fd, t=ts[km], i=si[km], cfg=cfg, kind=kind, sigma_mv=np.float64(s))
        gs._save_npz(fa, t=ts[~km], i=si[~km], spec=json.dumps(spec), cfg=cfg, kind=kind, sigma_mv=np.float64(s),
                     sim_rev=rev, n_spikes=np.int64((~km).sum()), frac200_seg=np.array(fseg),
                     frac200_bin_max=np.float64(fbin), wall_s=np.float64(wall))
        log(f'[{kind}/{stag(s)}/{cfg}] ep{e:03d}: {len(ts):,} spikes ({km.sum():,} masked), max 50ms-bin '
            f'>200Hz {100 * fbin:.3f}%, {wall:.1f} s wall (total sim {hours:.2f} h)')
        if fbin >= RUNAWAY_FRAC:
            log(f'[runaway] {kind}/{stag(s)}/{cfg} ep{e:03d}: {100 * fbin:.2f} % of brain neurons > 200 Hz in a 50 ms bin')
    return 'done'


# ------------------------------------------------------------------ N1
def md5(f):
    return hashlib.md5(Path(f).read_bytes()).hexdigest()


def control_md5():
    out = {}
    for line in CONTROL_MD5.read_text().splitlines():
        if line.strip():
            a, b = line.split()
            out[b] = a
    return out


def _same_spikes(a, b):
    with np.load(a) as x, np.load(b) as y:
        return bool(np.array_equal(x['t'], y['t']) and np.array_equal(x['i'], y['i'])), [int(len(x['t'])), int(len(y['t']))]


def n1_episode():
    """v1 ep000 calib at sigma 0 vs the control: spikes (t, i) equal to the v1 file, and the v1 file's md5
    equal to the control checksum. (A regenerated .npz cannot have the same file md5: zip entries carry
    the write time and the file has extra metadata keys; the spike arrays are what is compared, plus an
    md5 of the t/i bytes of both.)"""
    fa, fd, _ = own_paths('n1', 0.0, 0, 'calib')
    cm = control_md5()
    res = dict(episode='ep000_calib', sigma_mv=0.0, git=h.git_rev(ROOT))
    res['activity_equal'], res['activity_n'] = _same_spikes(fa, h.act_path(0, 'calib'))
    res['driven_equal'], res['driven_n'] = _same_spikes(fd, h.drv_path(0, 'calib'))
    res['v1_activity_md5'] = md5(h.act_path(0, 'calib'))
    res['v1_driven_md5'] = md5(h.drv_path(0, 'calib'))
    res['control_md5_activity'] = cm['activity/ep000_calib.npz']
    res['control_md5_driven'] = cm['labels/driven/ep000_calib.npz']
    res['v1_matches_control_md5'] = (res['v1_activity_md5'] == res['control_md5_activity']
                                     and res['v1_driven_md5'] == res['control_md5_driven'])
    for k, f in (('regen', fa), ('v1', h.act_path(0, 'calib'))):
        with np.load(f) as d:
            res[f'{k}_ti_md5'] = hashlib.md5(np.ascontiguousarray(d['t'], np.int32).tobytes()
                                             + np.ascontiguousarray(d['i'], np.int32).tobytes()).hexdigest()
    res['ok'] = bool(res['activity_equal'] and res['driven_equal'] and res['v1_matches_control_md5'])
    gs._save_json(OUT / 'n1_episode.json', res)
    log(f'[N1] ep000 calib at sigma 0 vs control: activity {res["activity_n"]} equal {res["activity_equal"]}, '
        f'driven {res["driven_n"]} equal {res["driven_equal"]}, v1 file md5 = control md5 '
        f'{res["v1_matches_control_md5"]}, t/i md5 regen {res["regen_ti_md5"]} v1 {res["v1_ti_md5"]} -> {res["ok"]}')
    return res['ok']


def n1_reach_check():
    res = dict(sigma_mv=0.0, git=h.git_rev(ROOT))
    ok = True
    for cfg in CFGS:
        fa, fd, _ = own_paths('n1', 0.0, 100, cfg)
        ta, td, _ = gs.paths('reach', 1.0, 0, cfg)
        ea, na = _same_spikes(fa, ta)
        ed, nd = _same_spikes(fd, td)
        res[cfg] = dict(activity_equal=ea, activity_n=na, driven_equal=ed, driven_n=nd, t12=str(ta))
        ok &= ea and ed
    res['ok'] = bool(ok)
    gs._save_json(OUT / 'n1_reach_check.json', res)
    log(f'[N1] T12 reach ep000 regenerated at sigma 0: {res} -> reuse T12 r<8 files: {ok}')
    return ok


def run_n1_reach(cfg, deadline):
    """Regenerate reach replicate 0 (hunger, = T12 reach ep000) at sigma 0 into n1/ as 'episode 100'."""
    return run_eps('n1', 0.0, cfg, [100], deadline)


# ------------------------------------------------------------------ analysis
def seg_counts(f, n):
    return gs.seg_counts(f, n)


def reach(s, cfg, state):
    from scipy import stats
    bm, n = gs.brain_set()
    D, tot = [], np.zeros(n)
    for e in reach_eps(state):
        if load_valid('reach', s, e, cfg) is None:
            continue
        S = seg_counts(paths('reach', s, e, cfg)[0], n)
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
    sig = gs.bh(np.nan_to_num(p, nan=1.0)) < Q
    row = gs.hop_row(np.load(HOPS / f'hops_{cfg}.npz')[f'hop_any_{state}'][idx])
    out = dict(sigma_mv=float(s), cfg=cfg, state=state, n_pairs=len(D), n_active=int(len(idx)), n_sig=int(sig.sum()))
    for r, name in enumerate(HOP_ROWS):
        mk = row == r
        out[f'n_hop{name}'] = int(mk.sum())
        out[f'nsig_hop{name}'] = int(sig[mk].sum())
        out[f'pct_hop{name}'] = float(100 * sig[mk].mean()) if mk.any() else float('nan')
    mk = (row == 2) | (row == 3)
    out['n_hop>=3'], out['nsig_hop>=3'] = int(mk.sum()), int(sig[mk].sum())
    out['pct_hop>=3'] = float(100 * sig[mk].mean()) if mk.any() else float('nan')
    mk = (row >= 1) & (row <= 3)
    out['n_hop>=2'], out['nsig_hop>=2'] = int(mk.sum()), int(sig[mk].sum())
    out['pct_hop>=2'] = float(100 * sig[mk].mean()) if mk.any() else float('nan')
    out['mean_diff_hz_active'] = float(D[:, idx].mean())
    return out


def rest_stats(f, t0=REST_T0, t1=REST_T1):
    """Brain neurons in [t0, t1) of an activity file: mean rate (Hz), % with >= 1 spike, their mean rate."""
    bm, n = gs.brain_set()
    with np.load(f) as d:
        t, i = d['t'].astype(np.int64), d['i'].astype(np.int64)
    k = (t >= int(round(t0 / 1e-4))) & (t < int(round(t1 / 1e-4)))
    c = np.bincount(i[k], minlength=n)[bm].astype(np.float64)
    dur = t1 - t0
    a = c > 0
    return dict(rest_hz=float(c.mean() / dur), pct_active=float(100 * a.mean()),
                active_mean_hz=float(c[a].mean() / dur) if a.any() else 0.0)


def pilot_table():
    rows = []
    for s in SIGMAS:
        r = [load_valid('pilot', s, e, 'calib') for e in PILOT_EPS]
        if any(x is None for x in r):
            rows.append(dict(sigma_mv=s, complete=False))
            continue
        f = max(x['frac200_bin_max'] for x in r)
        rs = rest_stats(own_paths('pilot', s, 92, 'calib')[0])
        stable = bool(f < RUNAWAY_FRAC and rs['rest_hz'] <= REST_MAX_HZ)
        rows.append(dict(sigma_mv=s, complete=True, frac200_bin_max=f, **rs, stable=stable,
                         reason='' if stable else ('runaway' if f >= RUNAWAY_FRAC else 'rest > 5 Hz'),
                         n_spikes=[x['n_spikes'] for x in r], wall_s=[x['wall_s'] for x in r]))
    return rows


def stable_sigmas():
    pt = pilot_table()
    if not all(r['complete'] for r in pt):
        return None
    return [r['sigma_mv'] for r in pt if r['stable'] and r['sigma_mv'] > 0]


def select_sigma(write=True):
    sg = stable_sigmas()
    if sg is None:
        return None, None
    rows = []
    for s in sg:
        rr = reach(s, 'calib', SELECT_STATE)
        if rr is None or rr['n_pairs'] != N_REP:
            return None, None
        th = {x: reach(s, 'calib', x) for x in ('thirst', 'arousal')}
        rows.append(dict(sigma_mv=s, hunger_pct_hop3plus=rr['pct_hop>=3'], hunger_nsig_hop3plus=rr['nsig_hop>=3'],
                         hunger_n_hop3plus=rr['n_hop>=3'],
                         hunger_pct_hop=[rr[f'pct_hop{k}'] for k in HOP_ROWS[:4]],
                         thirst_pct_hop3plus=th['thirst']['pct_hop>=3'] if th['thirst'] else None,
                         arousal_pct_hop3plus=th['arousal']['pct_hop>=3'] if th['arousal'] else None,
                         qualifies=bool(rr['pct_hop>=3'] >= SELECT_PCT)))
    q = [r['sigma_mv'] for r in rows if r['qualifies']]
    sstar = min(q) if q else None
    rec = dict(sigma_star_mv=sstar, rule='smallest stable sigma at which hunger changes >= 1 % of active neurons '
                                         'at hop >= 3 on real wiring (12 pairs, episode-level paired t-test, BH-FDR q < 0.05)',
               stable_sigmas=sg, pilot=pilot_table(), candidates=rows, n_pairs_per_state=N_REP,
               decided_at=time.strftime('%Y-%m-%d %H:%M:%S'), git=h.git_rev(ROOT))
    if write and not (OUT / 'sigma_star.json').exists():
        gs._save_json(OUT / 'sigma_star.json', rec)
        time.sleep(10)
        json.loads((OUT / 'sigma_star.json').read_text())
        log('[N5] sigma* decision: ' + '; '.join(
            f'sigma={r["sigma_mv"]:g} mV: hunger hop>=3 {r["hunger_pct_hop3plus"]:.2f}% '
            f'({r["hunger_nsig_hop3plus"]}/{r["hunger_n_hop3plus"]}), hops 1/2/3/>=4 '
            + '/'.join(f'{x:.1f}' for x in r['hunger_pct_hop'])
            + f'{" QUALIFIES" if r["qualifies"] else ""}' for r in rows) + f' -> sigma* = {sstar}')
    return sstar, rec


def logged_sigma():
    f = OUT / 'sigma_star.json'
    if not f.exists():
        return None, False
    return json.loads(f.read_text())['sigma_star_mv'], True


def pilot_checks():
    """After the pilot: exclusions, wall-time slowdown vs sigma 0, projected total. Returns exit code or 0."""
    pt = pilot_table()
    log('[pilot] ' + '; '.join(
        f'sigma={r["sigma_mv"]:g}: max {100 * r["frac200_bin_max"]:.3f}%, rest {r["rest_hz"]:.3f} Hz, '
        f'{r["pct_active"]:.1f}% active at {r["active_mean_hz"]:.2f} Hz, wall {np.mean(r["wall_s"]):.0f} s, '
        f'{"stable" if r["stable"] else "EXCLUDED (" + r["reason"] + ")"}' for r in pt))
    sg = stable_sigmas()
    if not sg:
        log('[STOP] no sigma > 0 is stable: stop and report (brief)')
        return 5
    w0 = np.mean(pt[0]['wall_s'])
    slow = {r['sigma_mv']: float(np.mean(r['wall_s']) / w0) for r in pt if r['sigma_mv'] in sg}
    log('[pilot] wall-time ratio vs sigma 0: ' + ', '.join(f'{k:g} mV x{v:.2f}' for k, v in slow.items()))
    if max(slow.values()) > SLOW_MAX:
        log(f'[STOP] noise slows the simulation by more than {SLOW_MAX:g}x: stop and report')
        return 7
    wn = float(np.mean([np.mean(r['wall_s']) for r in pt if r['sigma_mv'] in sg]))
    n0_new = 2 * len(REACH_STATES) * ((N_REP - N_T12) if reuse_t12() else N_REP)
    rem = len(sg) * 2 * N_REACH * wn + n0_new * w0 + 2 * h.N_EP * wn
    proj = sim_hours() + rem / 3600
    log(f'[pilot] projected total sim time {proj:.1f} h (done {sim_hours():.2f} h; Part A {len(sg)} sigma x '
        f'{2 * N_REACH} + {n0_new} sigma-0 episodes, Part B {2 * h.N_EP}; {wn:.0f} s per noisy episode)')
    if proj > BUDGET_H:
        log(f'[STOP] projected total {proj:.1f} h > {BUDGET_H:g} h: stop and report (brief)')
        return 6
    return 0


# ------------------------------------------------------------------ queue
def queue(max_min):
    deadline = time.time() + 60 * max_min

    def go(kind, s, cfg, eps):
        r = run_eps(kind, s, cfg, list(eps), deadline)
        if r == 'budget':
            sys.exit(4)
        return r == 'time'
    if not (OUT / 'n1_episode.json').exists():
        if go('n1', 0.0, 'calib', [0]):
            return 'time'
        if not n1_episode():
            log('[STOP] N1 failed: noise-off run differs from the control')
            sys.exit(8)
    if not (OUT / 'n1_reach_check.json').exists():
        for cfg in CFGS:
            if run_n1_reach(cfg, deadline) == 'time':
                return 'time'
        n1_reach_check()
    for s in SIGMAS:
        if go('pilot', s, 'calib', PILOT_EPS):
            return 'time'
    if not (OUT / 'pilot_checks.json').exists():
        rc = pilot_checks()
        gs._save_json(OUT / 'pilot_checks.json', dict(rc=rc, pilot=pilot_table(), at=time.strftime('%F %T')))
    rc = json.loads((OUT / 'pilot_checks.json').read_text())['rc']
    if rc:
        sys.exit(rc)
    sg = stable_sigmas()
    for s in [0.0] + sg:
        if go('reach', s, 'calib', range(N_REACH)):
            return 'time'
    sstar, done = logged_sigma()
    if not done:
        sstar, _ = select_sigma()
    if sstar is not None:
        if go('reach', sstar, 'shuffle', range(N_REACH)):
            return 'time'
        for cfg in CFGS:
            if go('v1', sstar, cfg, range(h.N_EP)):
                return 'time'
    else:
        log('[N5] no sigma qualifies: Part B skipped (brief)')
    for s in [0.0] + sg:
        if go('reach', s, 'shuffle', range(N_REACH)):
            return 'time'
    log('[queue] all done')
    return 'done'


def status():
    for kind in KINDS:
        for s in SIGMAS:
            for cfg in CFGS:
                eps = {'n1': [0, 100], 'pilot': PILOT_EPS, 'reach': range(N_REACH), 'v1': range(h.N_EP)}[kind]
                nv = sum(load_valid(kind, s, e, cfg) is not None for e in eps)
                if nv:
                    print(f'{kind:6s} {stag(s)} {cfg:8s} {nv}/{len(eps)}')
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
        kind, s, cfg = args[1], float(args[2]), args[3]
        if kind not in KINDS or cfg not in CFGS:
            sys.exit(f'kind in {KINDS}, cfg in {CFGS}')
        run_eps(kind, s, cfg, list(range(int(args[4]), int(args[5]))))
        return
    if args[0] == 'status':
        status(); return
    sys.exit(__doc__)


if __name__ == '__main__':
    main(*sys.argv[1:])
