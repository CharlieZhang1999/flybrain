"""T11 three-arm test: arm B settings and the arm C modulator layer (no data/, CPU torch only)."""
import numpy as np
import pandas as pd
import pytest

from stimuli import modulators as mod

SEGS_H = [dict(t_on=0.0, t_off=2.0, state='hunger', level_hz=20.0),
          dict(t_on=2.0, t_off=4.0, state='baseline', level_hz=0.0)]
SEGS_LATE = [dict(t_on=0.0, t_off=2.0, state='baseline', level_hz=0.0),
             dict(t_on=2.0, t_off=4.0, state='thirst', level_hz=130.0)]
SEGS_BASE = [dict(t_on=0.0, t_off=2.0, state='baseline', level_hz=0.0),
             dict(t_on=2.0, t_off=4.0, state='arousal', level_hz=20.0)]


def euler(segs, state, ref, tau, T=4.0, dt=1e-5):
    t = np.arange(0, T, dt)
    u = np.zeros_like(t)
    for s in segs:
        if s['state'] == state:
            u[(t >= s['t_on']) & (t < s['t_off'])] = s['level_hz'] / ref
    c = np.zeros_like(t)
    for j in range(1, len(t)):
        c[j] = c[j - 1] + dt * (u[j - 1] - c[j - 1]) / tau
    return t, c


@pytest.mark.parametrize('segs,state,ref,tau', [(SEGS_H, 'hunger', 20.0, 1.0), (SEGS_LATE, 'thirst', 100.0, 1.0),
                                                (SEGS_H, 'hunger', 20.0, 0.3)])
def test_concentration_is_lowpass_of_schedule(segs, state, ref, tau):
    edges, cm, ce = mod.concentration_pieces(segs, state, ref, tau, 4.0)
    t, c = euler(segs, state, ref, tau)
    assert np.allclose(np.interp(edges, t, c), ce, atol=2e-4)
    for j in range(len(cm)):                       # piece means
        k = (t >= edges[j]) & (t < edges[j + 1])
        assert abs(c[k].mean() - cm[j]) < 2e-4
    # c rises toward u = level / ref during the segment and decays after it
    on = [s for s in segs if s['state'] == state][0]
    u = on['level_hz'] / ref
    assert 0 < ce[np.searchsorted(edges, on['t_off'])] < u


def test_no_input_when_concentration_zero():
    tg = np.arange(10, 20)
    # state absent: no block at all
    assert mod.modulator_blocks(SEGS_BASE, 'hunger', tg, 20.0, 1.0, 5.0, 4.0) == []
    # state starts at 2 s: nothing before 2 s
    b = mod.modulator_blocks(SEGS_LATE, 'thirst', tg, 100.0, 1.0, 20.0, 4.0)
    assert b and min(x[0] for x in b) >= 2.0
    assert mod.expected_rate(b, 1.99) == 0.0
    # rate = magnitude x mean c on each piece
    edges, cm, _ = mod.concentration_pieces(SEGS_LATE, 'thirst', 100.0, 1.0, 4.0)
    for t0, t1, idx, r in b:
        j = int(np.flatnonzero(np.isclose(edges, t0))[0])
        assert np.isclose(r, 20.0 * cm[j]) and np.array_equal(idx, tg)
    # zero magnitude: nothing
    assert mod.modulator_blocks(SEGS_LATE, 'thirst', tg, 100.0, 1.0, 0.0, 4.0) == []


def test_gain_split():
    idx = np.arange(0, 30)
    exc, inh = np.arange(0, 5), np.arange(5, 8)
    blk = (0.5, 1.5, idx, 100.0)
    parts = mod.gain_split(blk, SEGS_H, 'hunger', exc, inh, 20.0, 1.0, 0.2, 4.0)
    cells = np.concatenate([p[2] for p in parts])
    assert set(cells.tolist()) == set(idx.tolist())
    assert sum(len(p[2]) * (p[1] - p[0]) for p in parts) == pytest.approx(len(idx) * 1.0)
    rest = [p for p in parts if np.array_equal(p[2], idx[8:])]
    assert len(rest) == 1 and rest[0][3] == 100.0 and rest[0][:2] == (0.5, 1.5)
    for t0, t1, ix, r in parts:
        assert 0.5 <= t0 < t1 <= 1.5
        if np.array_equal(ix, exc):
            assert 100.0 < r <= 120.0
        if np.array_equal(ix, inh):
            assert 80.0 <= r < 100.0
    # the pieces of a target group tile the word window
    pe = sorted((p[0], p[1]) for p in parts if np.array_equal(p[2], exc))
    assert pe[0][0] == 0.5 and pe[-1][1] == 1.5 and all(a[1] == b[0] for a, b in zip(pe, pe[1:]))
    # no hunger: the target cells keep the word rate
    p0 = mod.gain_split(blk, SEGS_BASE, 'hunger', exc, inh, 20.0, 1.0, 0.2, 4.0)
    assert all(p[3] == 100.0 for p in p0)
    # word without targets: block unchanged
    one = mod.gain_split((0.5, 1.5, np.arange(40, 50), 80.0), SEGS_H, 'hunger', exc, inh, 20.0, 1.0, 0.2, 4.0)
    assert len(one) == 1 and one[0][:2] == (0.5, 1.5) and one[0][3] == 80.0 and np.array_equal(one[0][2], np.arange(40, 50))


def test_target_table():
    for s, modu, t, kind, sign, apply, cite in mod.TARGETS:
        assert s in mod.TAU_S and kind in ('gain', 'bias') and sign in (1, -1) and cite
        if kind == 'bias' and sign < 0:
            assert not apply                       # run_trial has no inhibitory input block
    assert mod.ready() and mod.BIAS_HZ == {'hunger': 0.0, 'thirst': 20.0, 'arousal': 4.0}
    meta = pd.DataFrame(dict(type=['ORN_DM1', 'LB1a', 'NPFL1-I', 'LC10a', 'LC10a', 'PPL103', None, 'X']))
    tg, table = mod.target_indices(meta, exclude=[4])
    assert tg['hunger']['gain_exc'].tolist() == [0] and tg['hunger']['gain_inh'].tolist() == [1]
    assert tg['thirst']['bias'].tolist() == [2]               # PPL103 (inhibitory) not applied
    assert tg['arousal']['bias'].tolist() == [3]              # index 4 excluded
    assert mod.all_targets(tg).tolist() == [0, 1, 2, 3]
    assert {r['type']: r['n'] for r in table}['PPL103'] == 1


def test_high_freq_settings():
    from scripts import w5_three_arm as ta
    from scripts import w5_hidden_state as h
    for k in (0, 5):
        sp, sg = ta.high_freq(h.spec_for(k), h.segments_for(k), 150.0)
        assert all(w['rate_hz'] == 150.0 for w in sp['words'])
        assert all(s['level_hz'] == (0.0 if s['state'] == 'baseline' else 150.0) for s in sg)
        assert [(w['onset'], w['offset'], w['word']) for w in sp['words']] == \
            [(w['onset'], w['offset'], w['word']) for w in h.spec_for(k)['words']]
        assert sp['seed'] == h.spec_for(k)['seed']
    assert len(ta.PILOT_EPS) <= 6


def test_run_trial_W_unchanged_and_isolated_target_silent():
    import torch
    from synth import make_network, params
    from sim import lif_torch
    net = make_network()
    W = net['W']
    W0 = W.copy()
    tg = np.arange(280, 290)
    W = W.tolil(); W[tg, :] = 0; W = W.tocsc()      # targets get no synaptic input
    W1 = W.copy()
    p = params(4.0)
    base = [(0.0, 4.0, net['sens'], 50.0)]
    for segs, expect_spikes in ((SEGS_BASE, False), (SEGS_H, True)):
        mb = mod.modulator_blocks(segs, 'hunger', tg, 20.0, 1.0, 20.0, 4.0)
        r = lif_torch.run_trial(W, [], params=p, seed=3, blocks=base + mb, record=True, device='cpu',
                                rng='torch', dtype=torch.float32)
        n_t = int(np.isin(r['i'], tg).sum())
        assert (n_t > 0) == expect_spikes
        assert (W != W1).nnz == 0                   # W untouched by the run
    assert (net['W'] != W0).nnz == 0


def test_reach_helpers():
    from scripts import w5_three_arm_reach as r
    p = np.array([0.001, 0.04, 0.03, 0.9])
    q = r.bh(p)
    assert np.allclose(q, [0.004, 0.16 / 3, 0.16 / 3, 0.9])
    assert (q >= p).all() and q[0] < 0.05
    hp = np.array([1, 2, 3, 4, 5, 7, 1000000])
    assert r.hop_row(hp).tolist() == [0, 1, 2, 3, 3, 3, 4]
    spec = dict(words=[dict(onset=0.12, offset=0.31)])
    on = r.word_on_bins(spec)
    assert on[2:7].all() and not on[1] and not on[7]


def test_report_hop3plus():
    from scripts import w5_three_arm_report as rep
    r = {'n_hop3': 100, 'n_hop>=4': 0, 'pct_hop3': 2.0, 'pct_hop>=4': float('nan')}
    assert rep.hop3plus(r) == 2.0
    r = {'n_hop3': 100, 'n_hop>=4': 100, 'pct_hop3': 2.0, 'pct_hop>=4': 0.0}
    assert rep.hop3plus(r) == 1.0
