#!/usr/bin/env python
"""W5 T11: three-arm A/B/C test of how far internal states reach (brief
progress/week5/team/T11_three_arm_reach_brief.md).

All arms reuse the v1 episode specs (scripts/w5_hidden_state.spec_for / segments_for: words,
word timing, Poisson seed, state segments), real wiring ('calib') and the fixed-order shuffle
('shuffle', PR #14, seed 12345; sim/cns.py on main is the PR #14 version, so no --sim-root is
needed), sim.cns.W4_CALIB, CPU float32 rng='torch', T = 4 s, and the same 153-neuron decoder
mask (removed from activity files, kept in driven/).

Arms
  A      control: v1 as is (to_blocks(spec) + state_blocks(segs)). The v1 dataset is reused;
         `a1` regenerates episodes 0 and 1 per wiring into three_arm/A_regen/ and checks that
         they are bit-identical to v1 (A1).
  B150   high frequency: every word block and every state block at 150 Hz (same cells, same
         timing, same Poisson seed; background blocks unchanged).
  B200   200 Hz pilot: as B150 at 200 Hz, real wiring, 2 episodes per state (PILOT_EPS).
  C      control drive + one modulator per state (stimuli/modulators.py): extra tonic Poisson
         input magnitude_hz * c_s(t) to the state's target neurons, c_s = low-pass (tau_s) of the
         state's normalised drive schedule. Target table, tau and magnitude: stimuli.modulators.
  Cpilot magnitude pilot for C (see `cpilot`).

Per episode (three_arm/<arm>/):
  activity/ep{k:03d}_{cfg}.npz  t, i (mask neurons removed), spec (words only), cfg, arm, sim_rev,
                                n_spikes, frac200_seg (v1 check: per 2 s segment),
                                frac200_bin_max (A4: max over 50 ms bins of the fraction of brain
                                neurons above 200 Hz), wall_s
  driven/ep{k:03d}_{cfg}.npz    spikes of the decoder-mask neurons
  blocks/ep{k:03d}_{cfg}.json   every drive block (kind, name, t_on, t_off, n, rate_hz) and the
                                arm settings (A2 / A3 log; holds the state, so kept apart)
Resumable: an episode with a valid activity + driven + blocks file is skipped. One simulation
process at a time. Runaway stop (exit 3): > 1 % of brain neurons above 200 Hz in any 50 ms bin.

Usage
  python scripts/w5_three_arm.py a1                       # arm A regen + bit-identity check
  python scripts/w5_three_arm.py run <arm> <cfg> <k0> <k1> [--eps 3,7]
  python scripts/w5_three_arm.py queue [--max-min 110]    # the brief's order, resumable
  python scripts/w5_three_arm.py manifest                 # three_arm/manifest.json
Log: results/w5/three_arm/run_log.txt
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
from stimuli import modulators as mod  # noqa: E402

OUT = ROOT / 'results' / 'w5' / 'three_arm'
V1 = h.OUT
CFGS = h.CFGS
T = h.T
BIN_S = 0.05
RUNAWAY_HZ, RUNAWAY_FRAC = 200.0, 0.01
ARMS = ('A', 'B150', 'B200', 'C', 'Cpilot')
B_HZ = {'B150': 150.0, 'B200': 200.0}
A1_EPS = (0, 1)
DRIVEN_STATES = ('hunger', 'thirst', 'arousal')


def pilot_eps(n_per=2):
    """B200 pilot: per driven state, the first n_per episodes with one segment of that state and one
    baseline segment (so the reach test has state-vs-baseline pairs); union, sorted."""
    out = []
    for s in DRIVEN_STATES:
        ks = [k for k in range(h.N_EP)
              if sorted(g['state'] for g in h.segments_for(k)) == sorted(['baseline', s])][:n_per]
        out += ks
    return sorted(set(out))


PILOT_EPS = pilot_eps()


def arm_dir(arm):
    return OUT / ('A_regen' if arm == 'A' else arm)


def paths(arm, k, cfg):
    d = arm_dir(arm)
    return (d / 'activity' / f'ep{k:03d}_{cfg}.npz', d / 'driven' / f'ep{k:03d}_{cfg}.npz',
            d / 'blocks' / f'ep{k:03d}_{cfg}.json')


def log(msg):
    print(msg, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / 'run_log.txt', 'a') as f:
        f.write(f'{time.strftime("%Y-%m-%d %H:%M:%S")} {msg}\n')


# ------------------------------------------------------------------ blocks (no torch)
def high_freq(spec, segs, hz):
    """Arm B: copies of the words spec and the segments with every word and every driven
    state segment at hz (baseline segments stay at 0 Hz)."""
    sp = json.loads(json.dumps(spec))
    for w in sp['words']:
        w['rate_hz'] = float(hz)
    sg = [dict(s, level_hz=(float(hz) if s['state'] != 'baseline' else 0.0)) for s in segs]
    return sp, st.check_segments(sg, T)


def arm_blocks(arm, spec, segs, meta, pos, sets, targets=None, mod_cfg=None):
    """(blocks, log) for one episode. targets: dict state -> neuron indices (arm C);
    mod_cfg: dict state -> dict(tau_s, magnitude_hz, ref_hz)."""
    from stimuli.mixtures import bg_blocks, word_idx
    if arm in B_HZ:
        spec, segs = high_freq(spec, segs, B_HZ[arm])
    blocks, blog = [], []
    for b in bg_blocks(spec, meta):
        blocks.append(b); blog.append(dict(kind='background', name='bg', t_on=b[0], t_off=b[1], n=len(b[2]), rate_hz=b[3]))
    isC = arm in ('C', 'Cpilot')
    for w in spec['words']:
        b = (w['onset'], w['offset'], word_idx(meta, pos, w['word']), float(w['rate_hz']))
        blog.append(dict(kind='word', name=w['word'], t_on=b[0], t_off=b[1], n=len(b[2]), rate_hz=b[3]))
        if not isC:
            blocks.append(b)
            continue
        for s in DRIVEN_STATES:                    # sensory gain (hunger targets only, in practice)
            tg = targets[s]
            if len(tg['gain_exc']) or len(tg['gain_inh']):
                c = mod_cfg[s]
                parts = mod.gain_split(b, segs, s, tg['gain_exc'], tg['gain_inh'], c['ref_hz'], c['tau_s'],
                                       c['gain'], T)
                if len(parts) > 1:
                    blog.append(dict(kind='modulator_gain', name=s, word=w['word'], n_blocks=len(parts),
                                     n_exc=int(np.isin(b[2], tg['gain_exc']).sum()),
                                     n_inh=int(np.isin(b[2], tg['gain_inh']).sum()),
                                     rate_min=min(p[3] for p in parts), rate_max=max(p[3] for p in parts),
                                     gain=c['gain'], tau_s=c['tau_s']))
                b_parts = parts
                break
        else:
            b_parts = [b]
        blocks += b_parts
    for s, b in zip([g for g in segs if g['state'] != 'baseline' and g['level_hz'] > 0],
                    st.state_blocks(segs, sets, pos)):
        blocks.append(b); blog.append(dict(kind='state', name=s['state'], t_on=b[0], t_off=b[1], n=len(b[2]), rate_hz=b[3]))
    if isC:
        for s in DRIVEN_STATES:
            c = mod_cfg[s]
            mb = mod.modulator_blocks(segs, s, targets[s]['bias'], c['ref_hz'], c['tau_s'], c['magnitude_hz'], T)
            blocks += mb
            if mb:
                blog.append(dict(kind='modulator', name=s, n=len(mb[0][2]), n_blocks=len(mb),
                                 t_on=mb[0][0], t_off=mb[-1][1],
                                 rate_hz_max=max(b[3] for b in mb), rate_hz_mean=float(np.mean([b[3] for b in mb])),
                                 tau_s=c['tau_s'], magnitude_hz=c['magnitude_hz']))
    return blocks, blog


# ------------------------------------------------------------------ simulation
_M = {}


def model(cfg):
    if cfg not in _M:
        _M.clear()
        import torch
        import sim.cns
        from sim.cns import cns_model, W4_CALIB
        t0 = time.time()
        m = cns_model('cns', cfg, **W4_CALIB)
        log(f'[{cfg}] model built in {time.time() - t0:.1f} s from {sim.cns.__file__}, W nnz {m["W"].nnz:,}, '
            f'shuffle_order {m["info"].get("shuffle_order", "n/a")}, torch threads {torch.get_num_threads()}')
        _M[cfg] = m
    return _M[cfg]


def load_valid(arm, k, cfg):
    fa, fd, fb = paths(arm, k, cfg)
    if not (fa.exists() and fd.exists() and fb.exists()):
        return None
    try:
        with np.load(fa) as d:
            n = int(d['n_spikes'])
            if len(d['t']) != n or str(d['cfg']) != cfg or str(d['arm']) != arm \
                    or json.loads(str(d['spec'])) != h.spec_for(k):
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
    tmp.write_text(json.dumps(obj, indent=1))
    os.replace(tmp, path)


def stability(ts, si, bm, n):
    """(per-segment fraction > 200 Hz [v1 check], max over 50 ms bins of the fraction of the
    bm neurons with > 200 Hz in the bin)."""
    nseg = int(round(T / h.T_SEG))
    seg = np.minimum(ts // int(round(h.T_SEG / 1e-4)), nseg - 1)
    fseg = [float((np.bincount(si[seg == j], minlength=n)[bm] / h.T_SEG > RUNAWAY_HZ).mean()) for j in range(nseg)]
    nb = int(round(T / BIN_S))
    b = np.minimum(ts // int(round(BIN_S / 1e-4)), nb - 1)
    keep = bm[si]
    cnt = np.bincount(b[keep].astype(np.int64) * n + si[keep], minlength=nb * n).reshape(nb, n)
    thr = RUNAWAY_HZ * BIN_S                       # 10 spikes in 50 ms
    fbin = (cnt > thr).sum(1) / bm.sum()
    return fseg, float(fbin.max()), fbin


def run_eps(arm, cfg, eps, deadline=None):
    """Simulate the episodes `eps` of arm/cfg that are not valid yet. Returns 'done', 'time'
    (deadline reached) or exits 3 on a runaway."""
    import torch
    from sim.cns import brain_mask
    from sim.lif_numpy import P
    from sim import lif_torch
    todo = [k for k in eps if load_valid(arm, k, cfg) is None]
    log(f'[{arm}/{cfg}] {len(todo)} of {len(eps)} episodes to run')
    if not todo:
        return 'done'
    m = model(cfg)
    meta = m['meta']
    pos = {int(b): i for i, b in enumerate(meta.bodyId)}
    n = len(meta)
    midx = h.mask_idx(meta)
    is_mask = np.zeros(n, bool); is_mask[midx] = True
    bm = brain_mask(meta) & ~is_mask
    sets, _ = h.load_sets()
    targets = mod_cfg = None
    if arm in ('C', 'Cpilot'):
        targets, tinfo = mod.target_indices(meta, pos, exclude=midx)
        mod_cfg = mod.config(pilot=(arm == 'Cpilot'))
    rev = h.git_rev(ROOT)
    for k in todo:
        if deadline is not None and time.time() > deadline:
            log(f'[{arm}/{cfg}] deadline reached before ep{k:03d}')
            return 'time'
        spec, segs = h.spec_for(k), h.segments_for(k)
        blocks, blog = arm_blocks(arm, spec, segs, meta, pos, sets, targets, mod_cfg)
        p = dict(P); p['t_run'] = T
        t0 = time.time()
        r = lif_torch.run_trial(m['W'], [], params=p, seed=spec['seed'], apl=m['apl'], gap=m['gap'],
                                presyn=m['presyn'], blocks=blocks, record=True, device='cpu',
                                rng='torch', dtype=torch.float32)
        wall = time.time() - t0
        ts, si = r['t'].astype(np.int32), r['i'].astype(np.int32)
        fseg, fbin, _ = stability(ts, si, bm, n)
        km = is_mask[si]
        fa, fd, fb = paths(arm, k, cfg)
        settings = dict(arm=arm, cfg=cfg, episode=k, seed=spec['seed'], sim_rev=rev,
                        b_hz=B_HZ.get(arm), modulator=mod_cfg,
                        n_targets=({s: {kk: int(len(vv)) for kk, vv in v.items()} for s, v in targets.items()} if targets else None))
        _save_json(fb, dict(settings=settings, segments=segs, blocks=blog))
        _save_npz(fd, t=ts[km], i=si[km], cfg=cfg, arm=arm)
        _save_npz(fa, t=ts[~km], i=si[~km], spec=json.dumps(spec), cfg=cfg, arm=arm, sim_rev=rev,
                  n_spikes=np.int64((~km).sum()), frac200_seg=np.array(fseg),
                  frac200_bin_max=np.float64(fbin), wall_s=np.float64(wall))
        log(f'[{arm}/{cfg}] ep{k:03d}: {len(ts):,} spikes ({km.sum():,} masked), frac>200Hz seg '
            f'{" / ".join(f"{100 * f:.3f}%" for f in fseg)}, max 50ms-bin {100 * fbin:.3f}%, {wall:.1f} s wall')
        if fbin > RUNAWAY_FRAC and arm == 'B200':
            log(f'[B200 pilot] ep{k:03d}: > {100 * RUNAWAY_FRAC:g} % of brain neurons > {RUNAWAY_HZ:g} Hz in a 50 ms bin '
                f'(pilot: logged, not stopped)')
        elif fbin > RUNAWAY_FRAC:
            log(f'[STOP] {arm}/{cfg} ep{k:03d}: runaway (> {100 * RUNAWAY_FRAC:g} % of brain neurons > '
                f'{RUNAWAY_HZ:g} Hz in a 50 ms bin)')
            sys.exit(3)
    return 'done'


def a1():
    """Arm A: regenerate A1_EPS per wiring, compare spike arrays with v1."""
    res = {}
    for cfg in CFGS:
        run_eps('A', cfg, A1_EPS)
        for k in A1_EPS:
            fa, fd, _ = paths('A', k, cfg)
            same = {}
            for new, old in ((fa, h.act_path(k, cfg)), (fd, h.drv_path(k, cfg))):
                with np.load(new) as a, np.load(old) as b:
                    same[new.parent.name] = bool(np.array_equal(a['t'], b['t']) and np.array_equal(a['i'], b['i']))
                    same[new.parent.name + '_n'] = [int(len(a['t'])), int(len(b['t']))]
            res[f'ep{k:03d}_{cfg}'] = same
            log(f'[A1] ep{k:03d} {cfg}: {same}')
    ok = all(v['activity'] and v['driven'] for v in res.values())
    _save_json(OUT / 'a1_bit_identity.json', dict(ok=ok, episodes=res, v1=str(V1), git=h.git_rev(ROOT)))
    log(f'[A1] bit-identical: {ok}')
    return ok


QUEUE = [('B200', 'calib', PILOT_EPS), ('B150', 'calib', range(h.N_EP)),
         ('C', 'calib', PILOT_EPS),                  # C pilot: the pilot episodes first (checked before the rest)
         ('C', 'calib', range(h.N_EP)),
         ('B150', 'shuffle', range(h.N_EP)), ('C', 'shuffle', range(h.N_EP))]


def queue(max_min, skip_c=False):
    deadline = time.time() + 60 * max_min
    for arm, cfg, eps in QUEUE:
        if arm.startswith('C') and (skip_c or not mod.ready()):
            log(f'[queue] {arm}/{cfg}: arm C not ready (magnitude not fixed); skipped')
            continue
        if run_eps(arm, cfg, list(eps), deadline) == 'time':
            return 'time'
    log('[queue] all done')
    return 'done'


def manifest():
    import subprocess
    out = dict(brief='progress/week5/team/T11_three_arm_reach_brief.md', specs=str(V1 / 'specs.json'),
               git_sha=h.git_rev(ROOT), arms={})
    out['arms']['A'] = {}
    for cfg in CFGS:
        files = [h.act_path(k, cfg).name for k in range(h.N_EP) if h.act_path(k, cfg).exists()]
        import pandas as pd
        idx = pd.read_csv(V1 / 'index.csv')
        out['arms']['A'][cfg] = dict(dir=str(V1 / 'activity'), n=len(files), files=files,
                                     sim_rev=sorted(idx[idx.cfg == cfg].sim_rev.unique().tolist()),
                                     settings='v1 (scripts/w5_hidden_state.py): words 30-150 Hz from the spec, '
                                              'hunger ISN 20 Hz, thirst BiT 100 Hz, arousal pC1/P1 20 Hz, x U(0.7, 1.3)',
                                     regen=[paths('A', k, cfg)[0].name for k in A1_EPS if paths('A', k, cfg)[0].exists()])
    for arm in ('B150', 'B200', 'C', 'Cpilot'):
        for cfg in CFGS:
            rows = []
            for k in range(h.N_EP):
                r = load_valid(arm, k, cfg)
                if r is not None:
                    rows.append(dict(episode=k, file=paths(arm, k, cfg)[0].name, sim_rev=r['sim_rev'],
                                     n_spikes=r['n_spikes'], frac200_bin_max=r['frac200_bin_max'],
                                     wall_s=round(r['wall_s'], 1)))
            if not rows:
                continue
            b0 = json.loads(paths(arm, rows[0]['episode'], cfg)[2].read_text())['settings']
            out['arms'].setdefault(arm, {})[cfg] = dict(dir=str(arm_dir(arm) / 'activity'), n=len(rows),
                                                        sim_rev=sorted({r['sim_rev'] for r in rows}),
                                                        settings=dict(b_hz=b0['b_hz'], modulator=b0['modulator'],
                                                                      n_targets=b0['n_targets']),
                                                        episodes=rows)
    try:
        out['git_log'] = subprocess.check_output(['git', '-C', str(ROOT), 'log', '-1', '--format=%H %s'], text=True).strip()
    except Exception:
        pass
    _save_json(OUT / 'manifest.json', out)
    time.sleep(10)
    json.loads((OUT / 'manifest.json').read_text())
    print(f'manifest: {OUT / "manifest.json"}')


def main(*args):
    args = list(args)
    if os.environ.get('T11_THREADS'):                 # e.g. 3, to leave a core for a decoder run
        import torch
        torch.set_num_threads(int(os.environ['T11_THREADS']))
    if not args:
        sys.exit(__doc__)
    if args[0] == 'a1':
        sys.exit(0 if a1() else 5)
    if args[0] == 'run':
        arm, cfg = args[1], args[2]
        if arm not in ARMS or cfg not in CFGS:
            sys.exit(f'arm in {ARMS}, cfg in {CFGS}')
        if '--eps' in args:
            eps = [int(x) for x in args[args.index('--eps') + 1].split(',')]
        else:
            eps = range(int(args[3]), int(args[4]))
        run_eps(arm, cfg, list(eps))
        return
    if args[0] == 'queue':
        mm = float(args[args.index('--max-min') + 1]) if '--max-min' in args else 110.0
        sys.exit(0 if queue(mm, '--skip-c' in args) == 'done' else 2)
    if args[0] == 'manifest':
        manifest(); return
    sys.exit(__doc__)


if __name__ == '__main__':
    main(*sys.argv[1:])
