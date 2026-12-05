"""W5 T14 pipeline checks that need no data: arms and gains, reach episodes = T13's, readout format, and the
lean decoder preprocessing = T11's (bit for bit)."""
import numpy as np
import pytest

from scripts import w5_graded as gd
from scripts import w5_noise as nz
from sim import graded as gr


def test_arms_and_fixed_knobs():
    assert set(gd.ARMS) == {'a0.90', 'a0.50', 'a0.95', 'a0.90own'} and gd.MAIN == 'a0.90'
    assert gd.ARMS['a0.90'][:2] == (0.9, 'real') and gd.ARMS['a0.90own'][2] == ('shuffle',)
    for arm in ('a0.90', 'a0.50', 'a0.95'):
        a = gd.ARMS[arm][0]
        assert gd.arm_gain(arm, 'calib') == gd.arm_gain(arm, 'shuffle') == pytest.approx(a / 0.516)
    assert gd.TIME_MAX_S == 600 and gd.RUNAWAY_FRAC == 0.01 and gd.PILOT_BG_HZ == 2.0
    assert gd.BIN_STEPS == 500


def test_reach_episodes_are_t13s():
    assert gd.N_REACH == 36
    for e in range(gd.N_REACH):
        sp, sg = gd.spec_segs('reach', e)
        assert sp == nz.reach_spec(e) and sg == nz.reach_segments(e) and sp['words'] == []


def test_counts_roundtrip_t11_binning():
    rng = np.random.default_rng(3)
    c = rng.poisson(0.3, (80, 50)).astype(np.int32)
    t, i = gr.counts_to_ti(c, gd.BIN_STEPS)
    back = np.zeros_like(c)
    np.add.at(back, (np.minimum(t // 500, 79), i), 1)
    np.testing.assert_array_equal(back, c)


def _orig_and_lean():
    pytest.importorskip('sklearn')
    from scripts import w5_graded_decode as gdd
    return gdd


def test_lean_preprocessing_bit_identical():
    gdd = _orig_and_lean()
    from scripts import w5_hidden_state_baseline as bl
    rng = np.random.default_rng(0)
    n_ep, nb, n = 20, 80, 300
    Xu = rng.poisson(rng.uniform(0, 0.5, n), (n_ep, nb, n)).astype(np.uint8)
    Xu[:, :, :5] = 0                                       # neurons below N_MIN
    Xf = Xu.astype(np.float32)
    tr, te = np.arange(15), np.arange(15, 20)
    a = gdd._ORIG['features'](Xf, tr, te, True)
    b = gdd.features_lean(Xu, tr, te, True)
    assert a[2] == b[2]
    np.testing.assert_array_equal(a[0], b[0]); np.testing.assert_array_equal(a[1], b[1])
    for front in ('full', 'pca'):
        old_feat = bl.features
        try:
            bl.features = gdd._ORIG['features']
            a = gdd._ORIG['prep'](Xf, tr, te, front)
            bl.features = gdd.features_lean
            b = gdd.prep_lean(Xu, tr, te, front)
        finally:
            bl.features = old_feat
        np.testing.assert_array_equal(a[0], b[0]); np.testing.assert_array_equal(a[1], b[1])
        assert a[0].dtype == b[0].dtype == np.float32 and a[0].flags['C_CONTIGUOUS'] == b[0].flags['C_CONTIGUOUS']
