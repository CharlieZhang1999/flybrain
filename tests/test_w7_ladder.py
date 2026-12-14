"""W7 T17 observation ladder: unit tests of the rung transforms, the fresh generator and label isolation (O2).
numpy tests run in CI; tests that need sklearn, hmmlearn or cebra skip there and must pass locally."""
import inspect

import numpy as np
import pytest

from scripts import w5_hidden_state as h
from scripts import w5_hidden_state_baseline as bl
from scripts import w6_decoder_fixes as df
from scripts import w6_label_free_score as sc
from scripts import w7_ladder as L


# ---------------------------------------------------------------- rung transforms: shapes and weights
def test_subsample_counts_and_determinism():
    pool = np.arange(1000, 8552)
    a = L.subsample(pool, 0.01, 0, tag=2)
    b = L.subsample(pool, 0.01, 0, tag=2)
    c = L.subsample(pool, 0.01, 1, tag=2)
    assert len(a) == round(0.01 * len(pool)) and np.array_equal(a, b) and not np.array_equal(a, c)
    assert np.isin(a, pool).all() and (np.diff(a) > 0).all()
    assert len(L.subsample(pool, 0.001, 0, tag=3)) == round(0.001 * len(pool))
    assert len(L.subsample(np.arange(10), 0.001, 0)) == 1                 # at least one neuron


def test_pool_sums_each_group_and_known_neuron():
    rng = np.random.default_rng(0)
    X = rng.poisson(1.0, (3, 80, 10)).astype(np.float32)
    g = np.array([0, 0, 1, 2, 2, 2, 1, 0, 3, 3])
    P = L.pool(X, g, 5)
    assert P.shape == (3, 80, 5)
    np.testing.assert_allclose(P[..., 2], X[..., [3, 4, 5]].sum(-1))
    assert (P[..., 4] == 0).all()                                          # empty group
    X2 = np.zeros_like(X)
    X2[1, 7, 6] = 5.0                                                       # one spike burst of neuron 6
    P2 = L.pool(X2, g, 5)
    assert P2[1, 7, 1] == 5.0 and P2.sum() == 5.0


def test_kmeans_np_recovers_blobs():
    rng = np.random.default_rng(1)
    C = np.array([[0, 0, 0], [100, 0, 0], [0, 100, 0]], float)
    P = np.concatenate([c + rng.normal(0, 3, (50, 3)) for c in C])
    lab, cen = L.kmeans_np(P, 3, 0)
    for k in range(3):
        assert len(np.unique(lab[k * 50:(k + 1) * 50])) == 1
    assert len(np.unique(lab)) == 3


def test_eeg_electrodes_on_sphere_and_inverse_square_weight():
    e = L.fibonacci_sphere(16, [10.0, 20.0, 30.0], 200.0)
    assert e.shape == (16, 3)
    np.testing.assert_allclose(np.sqrt(((e - [10, 20, 30]) ** 2).sum(1)), 200.0)
    pos = np.array([[10.0, 20.0, 30.0], e[3] + [0, 0, 1.0], e[3] + [50.0, 0, 0]])
    W = L.eeg_weights(pos, e)
    assert W.shape == (3, 16)
    np.testing.assert_allclose(W[0], 1 / 200.0 ** 2)                        # the centre neuron: r = 200 um
    assert W[1, 3] == 1 / L.EEG_RMIN ** 2                                    # 1 um away -> clipped at rmin
    np.testing.assert_allclose(W[2, 3], 1 / 50.0 ** 2)                       # a known neuron's weight
    X = np.zeros((1, 80, 3), np.float32)
    X[0, 10, 2] = 2.0
    S = X @ W
    np.testing.assert_allclose(S[0, 10, 3], 2.0 / 2500.0, rtol=1e-6)


@pytest.mark.parametrize('snr', [1, 3, 10])
def test_noise_sd_at_snr(snr):
    rng = np.random.default_rng(2)
    S = (rng.normal(0, 1, (120, 80, 4)) * np.array([1.0, 2.0, 0.5, 4.0])).astype(np.float32)
    Y, sd = L.add_noise(S, snr, 123)
    np.testing.assert_allclose(sd, S.reshape(-1, 4).std(0) / np.sqrt(snr), rtol=1e-5)
    noise = (Y - S).reshape(-1, 4)
    np.testing.assert_allclose(noise.std(0), sd, rtol=0.03)
    # SNR as a power ratio: var(signal) / var(noise) == snr
    np.testing.assert_allclose(S.reshape(-1, 4).var(0) / noise.var(0), snr, rtol=0.06)
    Y2, _ = L.add_noise(S, snr, 123)
    np.testing.assert_array_equal(Y, Y2)                                    # fixed noise seed


def test_hemodynamic_kernel_delay_and_resampling():
    k = L.hrf_kernel()
    assert abs(k.sum() - 1) < 1e-9
    assert abs(np.argmax(k) * bl.BIN_S - 1.5) < 1e-9                         # peak at 1.5 s
    S = np.zeros((2, 80, 1))
    S[0, 10, 0] = 1.0                                                       # impulse at 0.5 s
    H = L.hemo(S, k, pre_bins=1)
    assert abs((np.argmax(H[0, :, 0]) - 10) * bl.BIN_S - 1.5) < 1e-9        # response peaks 1.5 s later
    assert (H[0, :10, 0] == 0).all()                                        # causal
    S2 = np.ones((1, 80, 2)) * 3.0
    np.testing.assert_allclose(L.hemo(S2, k), 3.0)                          # steady state from the pre-mean
    R = L.resample(np.arange(80, dtype=float)[None, :, None])
    assert R.shape == (1, 8, 1)
    np.testing.assert_allclose(R[0, :, 0], np.arange(8) * 10 + 4.5)          # mean of each 0.5 s window


def test_sample_to_label_mapping_majority_of_window():
    y = np.zeros((2, 80), np.int64)
    y[0, 40:] = 3
    y[1, :] = 2
    y[1, 13:17] = 1                                                         # minority inside window 1
    m = sc.window_majority(y, 10)
    assert m.shape == (2, 8)
    assert m[0].tolist() == [0, 0, 0, 0, 3, 3, 3, 3]                        # the 2 s switch is a window edge
    assert m[1].tolist() == [2] * 8
    y2 = np.zeros((1, 80), np.int64)
    y2[0, 5:10] = 1                                                         # tie 5 / 5 -> lowest id
    assert sc.window_majority(y2, 10)[0, 0] == 0
    np.testing.assert_array_equal(sc.window_majority(y, 1), y)


def test_voxels_group_nearby_points():
    xyz = np.array([[0, 0, 0], [50, 50, 100], [150, 0, 0], [0, 0, 350]], float)
    ids, keys = L.voxel_ids(xyz, (100, 100, 300))
    assert ids[0] == ids[1] and len({ids[0], ids[2], ids[3]}) == 3 and len(keys) == 3


def test_r6_design_shape_and_delay():
    specs = [dict(bg_hz=2.0, words=[dict(word='a', modality='m', rate_hz=100.0, onset=0.5, offset=0.6)]),
             dict(bg_hz=1.0, words=[dict(word='b', modality='n', rate_hz=50.0, onset=1.0, offset=1.5)])]
    D = L.design('r6', specs)
    p = (2 + 2)                                                             # 2 words + 2 modalities
    assert D.shape == (2, 8, p * L.R6_LAGS + 1)
    assert (D[:, :, -1] == np.array([[2.0], [1.0]])).all()
    assert D[0, 0, 0] == 0 and np.argmax(D[0, :, 0]) == 4                   # 0.5 s onset + 1.5 s peak -> 2.0-2.5 s
    np.testing.assert_allclose(D[0, 1:, p], D[0, :-1, 0])                    # lag 1 = previous sample
    assert L.design('r4', specs).shape == df.known_design(specs)[0].shape


def test_rung_names():
    assert L.rung_kind('r1') == 'all' and L.rung_kind('r2d3') == 'sub' and L.rung_kind('r3d0') == 'sub'
    assert L.rung_kind('r4') == 'pool' and L.rung_kind('r5c16s3') == 'eeg' and L.rung_kind('r6') == 'bold'
    assert L.eeg_params('r5c32s10') == (32, 10.0)
    assert L.signal_type('r5c8s1') == 'cont' and L.signal_type('r4') == 'counts' and L.n_bins('r6') == 8
    assert L.cp_params(80) == ((4, 76), float(np.log(80))) and L.cp_params(8)[0] == (1, 7)
    assert len(L.ladder_rungs()) == 1 + 5 + 5 + 1 + 9 + 1
    assert len(L.ladder_rungs({'r3draws', 'snr1'})) == 1 + 5 + 3 + 1 + 6 + 1


def test_zprep_uses_training_bins_only():
    rng = np.random.default_rng(3)
    X = rng.normal(5, 2, (10, 80, 3)).astype(np.float32)
    X[8:] += 100.0                                                          # held-out episodes shifted
    Ftr, Fte, Ctr, Cte = df.zprep(X, np.arange(8), np.arange(8, 10))
    np.testing.assert_allclose(Ftr.reshape(-1, 3).mean(0), 0, atol=1e-5)
    assert Fte.mean() > 10 and Ctr is Ftr


# ---------------------------------------------------------------- fresh generator
def test_fresh_seeds_differ_from_control_and_labels_match_spec():
    try:
        h.use_profile('control')
        c_spec, c_seg = h.spec_for(5), h.segments_for(5)
        h.use_profile('fresh')
        f_spec, f_seg = h.spec_for(5), h.segments_for(5)
        assert h.SPEC_SEED0 == 82000 and h.STATE_SEED0 == 83000 and not h.KEEP_DRIVEN
        assert f_spec['spec_seed'] == 82005 and c_spec['spec_seed'] == 72005
        assert f_spec['seed'] != c_spec['seed']                              # Poisson seed differs
        assert 'results/w7/fresh' in str(h.OUT).replace('\\', '/')
        # labels follow the state spec: two 2 s segments, states from the used set, levels in range
        assert [s['t_on'] for s in f_seg] == [0.0, 2.0] and [s['t_off'] for s in f_seg] == [2.0, 4.0]
        rng = np.random.default_rng(83005)
        for s in f_seg:
            st = h.STATES_USED[int(rng.integers(len(h.STATES_USED)))]
            lv = float(rng.uniform(*h.LEVEL_SCALE)) * h.LEVEL_HZ[st]
            assert s['state'] == st and abs(s['level_hz'] - lv) < 1e-3
        fresh_seeds = {h.spec_for(k)['seed'] for k in range(h.N_EP)}
        fresh_state = [h.segments_for(k) for k in range(h.N_EP)]
        h.use_profile('control')
        ctrl_seeds = {h.spec_for(k)['seed'] for k in range(h.N_EP)}
        ctrl_state = [h.segments_for(k) for k in range(h.N_EP)]
        assert not fresh_seeds & ctrl_seeds                                  # no Poisson seed shared
        assert sum(a == b for a, b in zip(fresh_state, ctrl_state)) < 20     # state draws are new (chance ~1/16 + levels)
        # the generated label files (if present) match the spec
        h.use_profile('fresh')
        lab = h.LAB / 'ep005.npz'
        if lab.exists():
            from stimuli import states as stt
            with np.load(lab) as d:
                sid = d['state_id']
            want, _ = stt.label_bins(h.segments_for(5), h.T, h.LABEL_BIN_S)
            np.testing.assert_array_equal(sid, want)
        assert c_seg != f_seg or c_spec != f_spec
    finally:
        h.use_profile('control')


# ---------------------------------------------------------------- label isolation (constant-label test, extended)
def _code_only(fn):
    import ast
    import textwrap
    tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
    for node in ast.walk(tree):
        body = getattr(node, 'body', None)
        if isinstance(body, list) and body and isinstance(body[0], ast.Expr) \
                and isinstance(getattr(body[0], 'value', None), ast.Constant) and isinstance(body[0].value.value, str):
            node.body = body[1:] or [ast.Pass()]
    return ast.unparse(tree)


def test_ladder_code_has_no_label_access():
    for fn in (L.subsample, L.kmeans_np, L.pool, L.fibonacci_sphere, L.eeg_weights, L.add_noise, L.hrf_kernel,
               L.hemo, L.resample, L.voxel_ids, L.neuron_positions, L.geometry, L.counts, L._load_counts,
               L.sub_ids, L.rung_X, L.design, L.spec_for, L.ladder_suite, L.fit_rung_latents, L.select_dim,
               L.cp_params, df.zprep, df.cebra_transform):
        src = _code_only(fn).replace(fn.__name__, '')
        src = src.replace('labels_', '').replace('label-free', '').replace('label_free', '')
        assert 'label' not in src and 'state_labels' not in src, fn.__name__
        assert 'y' not in inspect.signature(fn).parameters, fn.__name__
    code = inspect.getsource(L)
    assert "'labels'" not in code and 'bl.labels(' not in code
    # the only label access of the module is the supervised ceiling, through the scorer
    assert code.count('sc.state_labels') == 1 and 'sc.state_labels_binned()' in _code_only(L.ceiling_fold)


@pytest.mark.parametrize('rung,method', [('r4', 'cebra_d8'), ('r4', 'vae'), ('r5c8s3', 'vae'), ('r5c8s3', 'pca'),
                                         ('r6', 'cebra_d3'), ('r6', 'pca')])
def test_constant_labels_give_identical_ladder_units(rung, method, monkeypatch):
    """With bl.labels() made to raise, the label-free part of a ladder unit (rung front end, removal,
    latents, kmeans4 / cp4) runs and is bit-identical; the scorer sees the same clusters whatever the labels."""
    pytest.importorskip('sklearn')
    torch = pytest.importorskip('torch')
    if method.startswith('cebra'):
        pytest.importorskip('cebra')
    rng = np.random.default_rng(0)
    ne, nb = 24, L.n_bins(rung)
    X = rng.poisson(0.6, (ne, 80, 12)).astype(np.float32)
    X[::2, 40:, :4] += rng.poisson(1.5, (ne // 2, 40, 4))
    if rung == 'r6':
        X = L.resample(L.hemo(X, L.hrf_kernel())).astype(np.float32)
    elif L.signal_type(rung) == 'cont':
        X, _ = L.add_noise(X, 3, 0)
    specs = [dict(bg_hz=float(b), words=[dict(word='a', modality='m', rate_hz=80.0, onset=0.5, offset=1.0)])
             for b in rng.uniform(1, 3, ne)]
    D = L.design(rung, specs)
    bg = np.array([s['bg_hz'] for s in specs])
    tr, te = np.arange(20), np.arange(20, 24)

    def boom():
        raise AssertionError('labels read by label-free code')
    monkeypatch.setattr(bl, 'labels', boom)
    monkeypatch.setattr(df, 'N_VAL', 4)
    monkeypatch.setattr(df, 'ES_EVERY', 10)
    orig = L.spec_for

    def small(m, r):
        s = dict(orig(m, r))
        if m.startswith('cebra'):
            s.update(iters=60, early_stop=20)
        if m == 'vae':
            s['hp'] = dict(df.VAE_HP2, epochs=3, d_in=8, h=8)
        return s
    monkeypatch.setattr(L, 'spec_for', small)
    out = []
    for _ in range(2):
        Ztr, Zte, info = L.fit_rung_latents(method, rung, X, D, bg, tr, te, 0, 5)
        cl, _ = L.ladder_suite(Ztr, Zte, 5, method.startswith('cebra'))
        out.append((Ztr, Zte, cl))
    a, b = out
    assert a[0].shape[:2] == (20, nb) and a[1].shape[:2] == (4, nb)
    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_array_equal(a[1], b[1])
    assert set(a[2]) == ({'kmeans4', 'gmm4', 'cp4'} if method.startswith('cebra') else {'kmeans4'})
    for k in a[2]:
        np.testing.assert_array_equal(a[2][k][0], b[2][k][0])
        np.testing.assert_array_equal(a[2][k][1], b[2][k][1])
    monkeypatch.undo()
    y = np.repeat(np.array([[0, 3]]), ne, 0).repeat(nb // 2, 1)
    sc._LAB.clear()
    sc._LAB.update(y=y, W=np.zeros_like(y), L=np.zeros_like(y), B=np.zeros(ne, int))
    r1 = sc.score_all(a[2], tr, te, specs)
    sc._LAB.update(y=np.zeros_like(y))
    r2 = sc.score_all(b[2], tr, te, specs)
    sc._LAB.clear()
    assert set(r1) == set(r2) and all(r1[k]['occupancy'] == r2[k]['occupancy'] for k in r1)
