"""W6 T16 decoder fixes: unit tests (D3) and label isolation (D2) on synthetic data.
numpy / torch tests run in CI; tests that need sklearn, hmmlearn or cebra skip there and must pass locally."""
import inspect

import numpy as np
import pytest

from scripts import w6_decoder_fixes as df
from scripts import w6_label_free_score as sc
from scripts import w5_hidden_state_baseline as bl


# ---------------------------------------------------------------- D3: ridge removal
def _planted(seed=0, ne=40, n=30):
    """Features = known stimulus response (lag 2) + a 2 s step in half the episodes + noise."""
    rng = np.random.default_rng(seed)
    p = 12
    D = np.zeros((ne, 80, p), np.float32)
    for k in range(ne):
        for _ in range(3):
            on = rng.integers(0, 70)
            D[k, on:on + 6, rng.integers(0, p - 1)] = 1.0
        D[k, :, -1] = rng.uniform(1, 3)               # an episode constant (bg_hz-like)
    resp = np.zeros((ne, 80, n), np.float32)
    W = rng.normal(0, 2, (p - 1, n)).astype(np.float32)
    resp[:, 2:] = D[:, :-2, :p - 1] @ W                # stimulus drive, causal lag 2 (lagged design below)
    step = np.zeros((ne, 80, n), np.float32)
    sw = rng.random(ne) < 0.5
    step[sw, 40:, :5] = 1.5                            # the planted "state": not in the design
    F = resp + step + rng.normal(0, 0.3, (ne, 80, n)).astype(np.float32)
    lag = np.zeros((ne, 80, (p - 1) * 4 + 1), np.float32)
    for l in range(4):
        lag[:, l:, l * (p - 1):(l + 1) * (p - 1)] = D[:, :80 - l, :p - 1]
    lag[:, :, -1] = D[:, :, -1]
    return lag, F, resp, step


def test_ridge_removes_planted_stimulus_and_keeps_planted_step():
    D, F, resp, step = _planted()
    tr, te = np.arange(30), np.arange(30, 40)
    r = df.ridge_fit(D[tr], F[tr])
    R = df.ridge_resid(r, D[te], F[te])
    # the stimulus response is gone from the held-out residual...
    left = np.corrcoef(R.reshape(-1), resp[te].reshape(-1))[0, 1]
    assert abs(left) < 0.05
    assert ((R - step[te]) ** 2).mean() < 0.2              # residual ~ step + noise (noise var 0.09)
    # ...and the step is kept: its amplitude in the residual is close to the planted 1.5
    on = step[te][:, :, :5] > 0
    amp = R[:, :, :5][on].mean() - R[:, :, :5][~on].mean()
    assert 1.3 < amp < 1.7
    assert r['alpha'].shape == (F.shape[2],)


def test_known_design_from_specs_only():
    specs = [dict(bg_hz=2.0, words=[dict(word='a', modality='m', rate_hz=100.0, onset=0.0, offset=0.1)]),
             dict(bg_hz=1.0, words=[dict(word='b', modality='m', rate_hz=50.0, onset=1.0, offset=1.05)])]
    D, names = df.known_design(specs, lags=3)
    assert D.shape == (2, 80, (2 + 1) * 3 + 1) and names[-1] == 'bg_hz'
    assert D[0, 0, 0] == 1.0 and D[0, 1, 0] == 1.0 and D[0, 2, 0] == 0.0     # word a, lag 0, bins 0-1
    assert D[0, 2, 1] == 1.0                                                  # lag 1
    assert D[1, 20, 3] == 0.5 and D[1, 20, 6] == 1.0                          # word b x rate/100; modality m
    assert (D[:, :, -1] == np.array([[2.0], [1.0]])).all()


# ---------------------------------------------------------------- D3: change-point decoder
def _ll(path, K=4, gap=3.0, seed=0):
    rng = np.random.default_rng(seed)
    LL = rng.normal(0, 1, (len(path), K))
    LL[np.arange(len(path)), path] += gap
    return LL


def test_changepoint_recovers_planted_switch():
    path = np.r_[np.full(33, 2), np.full(47, 0)]
    lab, sw = df.changepoint_decode(_ll(path)[None])
    assert sw[0] == 33
    assert (lab[0] == path).all()


def test_changepoint_recovers_no_switch():
    path = np.full(80, 1)
    lab, sw = df.changepoint_decode(_ll(path, seed=3)[None])
    assert sw[0] == -1 and (lab[0] == 1).all()
    # no evidence at all: stays one state
    lab, sw = df.changepoint_decode(np.zeros((1, 80, 4)))
    assert sw[0] == -1 and len(np.unique(lab)) == 1


def test_changepoint_switch_range_and_several_episodes():
    paths = np.stack([np.r_[np.full(10, 3), np.full(70, 1)], np.full(80, 0), np.r_[np.full(60, 2), np.full(20, 3)]])
    LL = np.stack([_ll(p, seed=i) for i, p in enumerate(paths)])
    lab, sw = df.changepoint_decode(LL)
    assert list(sw) == [10, -1, 60]
    assert (lab == paths).all()


# ---------------------------------------------------------------- D3: samplers
def _tagged(ne=30, nb=80, bg=None):
    """Channel 0 = episode id, channel 1 = time bin, channel 2 = bg tercile of the episode."""
    P = np.zeros((ne, nb, 3), np.float32)
    P[:, :, 0] = np.arange(ne)[:, None]
    P[:, :, 1] = np.arange(nb)[None]
    if bg is not None:
        P[:, :, 2] = np.digitize(bg, np.quantile(bg, [1 / 3, 2 / 3]))[:, None]
    return P


def test_episode_sampler_never_pairs_across_edges():
    torch = pytest.importorskip('torch')
    P = _tagged()
    s = df.Sampler(P, 'episode', torch.Generator().manual_seed(0))
    for _ in range(50):
        r, p, n = s.batch(512)
        for w in (r, p, n):                         # every window lies inside one episode
            assert (w[:, 0, :] == w[:, 0, :1]).all()
        assert (r[:, 0, 0] == p[:, 0, 0]).all()     # positive from the reference's episode
        # the window's centre bin (padded position 5) is t; the positive is exactly 10 bins later
        assert (p[:, 1, 5] - r[:, 1, 5] == 10).all()


def test_episode_sampler_padding_matches_transform():
    torch = pytest.importorskip('torch')
    P = _tagged(ne=4)
    s = df.Sampler(P, 'episode', torch.Generator().manual_seed(0))
    e, t = torch.tensor([0, 1, 2, 3]), torch.tensor([0, 3, 69, 79])
    w = s.windows((e, t)).numpy()
    for i in range(4):
        exp = np.clip(np.arange(int(t[i]) - 5, int(t[i]) + 5), 0, 79)     # replicate padding, 5 left / 4 right
        assert (w[i, 1] == exp).all()


def test_concat_sampler_does_cross_edges_like_cebra():
    torch = pytest.importorskip('torch')
    P = _tagged()
    s = df.Sampler(P, 'concat', torch.Generator().manual_seed(0))
    r, p, _ = s.batch(4096)
    assert (r[:, 0, 5] != p[:, 0, 5]).float().mean() > 0.05      # ~ 10 / 80 of the pairs straddle an edge


def test_bg_sampler_draws_negatives_within_tercile():
    torch = pytest.importorskip('torch')
    bg = np.random.default_rng(0).uniform(1, 3, 30)
    P = _tagged(bg=bg)
    s = df.Sampler(P, 'episode_bg', torch.Generator().manual_seed(1), bg=bg)
    seen = set()
    for _ in range(60):
        r, p, n = s.batch(256)
        t = int(r[0, 2, 0])
        assert (r[:, 2, :] == t).all() and (p[:, 2, :] == t).all() and (n[:, 2, :] == t).all()
        assert (r[:, 0, 0] == p[:, 0, 0]).all()
        seen.add(t)
    assert seen == {0, 1, 2}


# ---------------------------------------------------------------- other label-free pieces
def test_consensus_recovers_shared_partition():
    rng = np.random.default_rng(0)
    truth_tr, truth_te = rng.integers(0, 4, (20, 80)), rng.integers(0, 4, (5, 80))
    Ltr, Lte = [], []
    for s in range(6):
        perm = rng.permutation(4)
        noisy = lambda T: np.where(rng.random(T.shape) < 0.15, rng.integers(0, 4, T.shape), T)   # noqa: E731
        Ltr.append(perm[noisy(truth_tr)])
        Lte.append(perm[noisy(truth_te)])
    pytest.importorskip('sklearn')
    ctr, cte = df.consensus(Ltr, Lte, 4, 0)
    assert sc.ami(ctr, truth_tr) > 0.8 and sc.ami(cte, truth_te) > 0.8


def test_selection_rules_use_validation_only():
    recs = []
    for dim, val, cons, acc in [(3, 5.00, 0.95, 0.9), (8, 4.80, 0.90, 0.2), (16, 4.79, 0.80, 0.1), (32, 4.78, 0.7, 0.1)]:
        for s in range(3):
            for f in range(5):
                recs.append(dict(size=dim, seed=s, fold=f, val=val + 0.05 * s, consistency=cons, bacc=acc))
    sel = df.select_size(recs, 'cebra')
    assert sel['selected'] == 8                     # 3 is out (val), 8/16/32 within 1 SD -> highest consistency
    recs2 = [dict(r, bacc=1 - r['bacc']) for r in recs]
    assert df.select_size(recs2, 'cebra')['selected'] == 8           # accuracy does not change the choice
    best = df.best_seed([dict(seed=s, val=v) for s, v in [(0, 5.0), (1, 4.9), (2, 5.1)]])
    assert best == 1


def _code_only(fn):
    """Source of fn without docstrings and comments."""
    import ast
    import textwrap
    tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
    for node in ast.walk(tree):
        body = getattr(node, 'body', None)
        if isinstance(body, list) and body and isinstance(body[0], ast.Expr) \
                and isinstance(getattr(body[0], 'value', None), ast.Constant) and isinstance(body[0].value.value, str):
            node.body = body[1:] or [ast.Pass()]
    return ast.unparse(tree)


def test_label_free_code_has_no_label_access():
    for fn in (df.known_design, df.ridge_fit, df.ridge_resid, df.front, df.val_split, df.parallel_analysis,
               df.pca_latents, df.cebra_fit, df.cebra_val_loss, df.cebra_transform, df.vae_fit, df.whiten,
               df.gmm_fit, df.trimmed_kmeans, df.changepoint_decode, df.sticky_hmm, df.select_k, df.cluster_suite,
               df.consensus, df.fit_latents2, df.label_free_unit, df.select_size, df.best_seed, df.consistency):
        src = _code_only(fn).replace(fn.__name__, '')
        src = src.replace('labels_', '').replace('label-free', '').replace('label_free', '')
        assert 'label' not in src and 'state_labels' not in src, fn.__name__
        assert 'y' not in inspect.signature(fn).parameters, fn.__name__
    code = inspect.getsource(df)
    assert "'labels'" not in code and 'bl.labels(' not in code and 'state_labels(' not in code


def _synth_X(ne=24, n=40, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.poisson(0.4, (ne, 80, n)).astype(np.float32)
    X[::2, 40:, :6] += rng.poisson(1.5, (ne // 2, 40, 6))
    return X


@pytest.mark.parametrize('spec', ['pca_v1', 'pca_pa', 'cebra_loop', 'cebra_es', 'vae_v2'])
def test_constant_labels_give_identical_units(spec, monkeypatch):
    """T15's constant-label test extended to removal, every clustering variant, the change-point
    decoder, K / kappa selection and consensus: with bl.labels() made to raise, the label-free unit
    still runs (no label access), and it is bit-identical however the scorer's labels are set."""
    pytest.importorskip('sklearn')
    pytest.importorskip('hmmlearn')
    torch = pytest.importorskip('torch')
    X = _synth_X()
    specs = df.load_specs()[:24] if bl.DS.joinpath('specs.json').exists() else None
    if specs is None:
        pytest.skip('dataset specs not available')
    D, _ = df.known_design(specs)
    bg = df.bg_of(specs)
    tr, te = np.arange(20), np.arange(20, 24)
    s = {'pca_v1': 'pca_v1', 'pca_pa': 'pca_pa',
         'cebra_loop': dict(df.LATENT_SPECS['cebra_v4_d8'], iters=40),
         'cebra_es': dict(df.LATENT_SPECS['cebra_v4_d32_es'], iters=60, early_stop=20),
         'vae_v2': dict(df.LATENT_SPECS['vae_v2_z8'], hp=dict(df.VAE_HP2, epochs=3, d_in=8, h=8))}[spec]

    def boom():
        raise AssertionError('labels read by label-free code')
    monkeypatch.setattr(bl, 'labels', boom)
    monkeypatch.setattr(df, 'N_VAL', 4)
    monkeypatch.setattr(df, 'STICKY_KAPPA', (0, 100000))      # keep the test fast: two kappa steps
    monkeypatch.setattr(df, 'K_GRID', (2, 3, 4))
    monkeypatch.setattr(df, 'ES_EVERY', 10)
    a = df.label_free_unit(s, 'full', X, D, bg, tr, te, 0, 5)
    b = df.label_free_unit(s, 'full', X, D, bg, tr, te, 0, 5)
    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_array_equal(a[1], b[1])
    assert set(a[2]) >= {'kmeans4', 'hmm4', 'gmm4', 'cp4', 'gmmK', 'cpK', 'tkm4', 'shmm4'}
    for k in a[2]:
        np.testing.assert_array_equal(a[2][k][0], b[2][k][0])
        np.testing.assert_array_equal(a[2][k][1], b[2][k][1])
    ctr, cte = df.consensus([a[2]['gmm4'][0], a[2]['cp4'][0]], [a[2]['gmm4'][1], a[2]['cp4'][1]], 4, 0)
    assert ctr.shape == (20, 80) and cte.shape == (4, 80)
    # the scorer with real vs constant labels sees the same clusters
    monkeypatch.undo()
    y = np.repeat(np.array([[0, 3]]), 24, 0).repeat(40, 1)
    sc._LAB.clear()
    sc._LAB.update(y=y, W=np.zeros_like(y), L=np.zeros_like(y), B=np.zeros(24, int))
    r1 = sc.score_all(a[2], tr, te, specs)
    sc._LAB.update(y=np.zeros_like(y))
    r2 = sc.score_all(b[2], tr, te, specs)
    sc._LAB.clear()
    assert set(r1) == set(r2)
    assert all(r1[k]['occupancy'] == r2[k]['occupancy'] for k in r1)


def test_early_stopping_keeps_lowest_validation_weights():
    """Early stopping (extra row): stops after the patience runs out and returns the weights with the
    lowest validation InfoNCE (re-evaluated on the returned model)."""
    torch = pytest.importorskip('torch')
    cebra = pytest.importorskip('cebra')
    rng = np.random.default_rng(0)
    P = rng.normal(0, 1, (16, 80, 6)).astype(np.float32)
    P[:8, 40:] += 1.0
    bg = rng.uniform(1, 3, 16)
    fi, va = np.arange(12), np.arange(12, 16)
    Ztr, Zte, info = df.cebra_fit(P[fi], P[va], P, P[:2], 3, dim=3, iters=600, kind='episode_bg', bg_fit=bg[fi],
                                  bg_val=bg[va], log_every=100, early_stop=100, es_every=50)
    vals = [c['val'] for c in info['es_curve']]
    assert info['es_stop_it'] <= 600 and info['es_best_it'] == info['es_curve'][int(np.argmin(vals))]['it']
    assert info['val_infonce'] == min(vals)
    if info['es_stop_it'] < 600:
        assert info['es_stop_it'] - info['es_best_it'] >= 100
    assert Ztr.shape == (16, 80, 3) and Zte.shape == (2, 80, 3)
