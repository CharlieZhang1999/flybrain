"""W7 T18 close the gap: unit tests (G3) and label isolation (G2).
numpy / torch tests run in CI; tests that need sklearn, hmmlearn, cebra or ssm skip there and must pass locally."""
import ast
import inspect
import textwrap

import numpy as np
import pytest

from scripts import w5_hidden_state_baseline as bl
from scripts import w6_decoder_fixes as df
from scripts import w6_label_free_score as sc
from scripts import w7_close_gap as G


def _code_only(fn):
    tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
    for node in ast.walk(tree):
        body = getattr(node, 'body', None)
        if isinstance(body, list) and body and isinstance(body[0], ast.Expr) \
                and isinstance(getattr(body[0], 'value', None), ast.Constant) and isinstance(body[0].value.value, str):
            node.body = body[1:] or [ast.Pass()]
    return ast.unparse(tree)


# ---------------------------------------------------------------- many-to-one naming (training only)
def test_many_to_one_naming_uses_training_bins_only():
    rng = np.random.default_rng(0)
    K, ne, nb = 8, 10, 80
    ctr = rng.integers(0, K, (ne, nb))
    ytr = (ctr // 2) % 4                                   # clusters 2k, 2k+1 -> state k on the training bins
    cte = rng.integers(0, K, (4, nb))
    mp = sc.majority_map(ctr, ytr, K)
    assert mp.tolist() == [0, 0, 1, 1, 2, 2, 3, 3]
    # held-out labels never enter the map: two different test labelings give the same map
    for yte in (np.zeros((4, nb), int), rng.integers(0, 4, (4, nb))):
        r = sc.score_clusters(ctr, cte, ytr, yte, np.zeros_like(yte), K)
        assert r['map'] == mp.tolist()
    # K = 4 keeps the one-to-one Hungarian map
    c4 = ctr % 4
    y4 = (c4 + 1) % 4
    assert sc.hungarian_map(c4, y4, 4).tolist() == [1, 2, 3, 0]
    # a cluster with no training bin gets the overall majority training state
    mp2 = sc.majority_map(np.zeros((2, 5), int), np.full((2, 5), 2), 3)
    assert mp2.tolist() == [2, 2, 2]


# ---------------------------------------------------------------- sticky prior
@pytest.mark.parametrize('K', [4, 8])
@pytest.mark.parametrize('strength', [1e3, 3e4])
def test_sticky_prior_gives_stated_expected_dwell(K, strength):
    P = G.sticky_prior(K, dwell=40, strength=strength)
    np.testing.assert_allclose(G.prior_dwell(P), 40.0)
    M = P - 1
    np.testing.assert_allclose(M.sum(1), strength)
    off = M[~np.eye(K, dtype=bool)]
    np.testing.assert_allclose(off, off[0])                 # even spread off the diagonal
    assert G.DWELL == 40 and abs(G.DWELL * df.bl.BIN_S - 2.0) < 1e-9


# ---------------------------------------------------------------- per-episode sequences
def test_episode_lengths_one_sequence_per_episode():
    Z = np.zeros((7, 80, 3))
    assert G.episode_lengths(Z) == [80] * 7


def test_sticky_hmm_fits_each_episode_as_its_own_sequence(monkeypatch):
    hmm = pytest.importorskip('hmmlearn.hmm')
    rng = np.random.default_rng(1)
    ne, nb = 12, 80
    Z = rng.normal(0, 0.3, (ne, nb, 2))
    Z[::2, :, 0] += 3.0                                     # state A episodes
    Z[1::2, :, 1] += 3.0                                    # state B episodes: A -> B only across episode edges
    seen = []
    orig_fit, orig_pred = hmm.GaussianHMM.fit, hmm.GaussianHMM.predict

    def fit(self, X, lengths=None):
        seen.append(('fit', list(lengths)))
        return orig_fit(self, X, lengths=lengths)

    def predict(self, X, lengths=None):
        seen.append(('predict', list(lengths)))
        return orig_pred(self, X, lengths=lengths)
    monkeypatch.setattr(hmm.GaussianHMM, 'fit', fit)
    monkeypatch.setattr(hmm.GaussianHMM, 'predict', predict)
    ctr, cte, info = G.sticky_hmm_fit(Z[:10], Z[10:], 2, 0, strengths=(1e3,))
    assert ('fit', [nb] * 10) in seen and ('predict', [nb] * 10) in seen and ('predict', [nb] * 2) in seen
    assert all(l == [nb] * 10 for k, l in seen if k == 'fit')
    # every episode is one state throughout and alternating episodes differ: no transition was learnt
    # inside an episode, so the decoded paths never switch
    assert (ctr == ctr[:, :1]).all() and (ctr[0, 0] != ctr[1, 0])
    # hmmlearn semantics: with lengths the score is the sum of the per-episode scores (no edge terms)
    m = hmm.GaussianHMM(2, covariance_type='full', random_state=0, n_iter=5).fit(Z.reshape(-1, 2), [nb] * ne)
    tot = m.score(Z.reshape(-1, 2), [nb] * ne)
    np.testing.assert_allclose(tot, sum(m.score(z) for z in Z), rtol=1e-9)
    assert info['n_seq_train'] == 10 and info['prior_dwell'] == pytest.approx(40.0)


# ---------------------------------------------------------------- NDT masking and loss
def test_ndt_mask_counts_and_scored_targets_never_in_input():
    torch = pytest.importorskip('torch')
    g = torch.Generator().manual_seed(0)
    B, nb, n = 6, 80, 30
    bins, cells = G.ndt_mask(B, nb, n, g)
    assert (bins.sum(1) == 20).all()                          # 25 % of the bins of every window
    assert cells[bins].all()                                  # a masked bin masks all its neurons
    frac = cells[~bins].float().mean().item()
    assert 0.07 < frac < 0.13                                 # ~10 % of the other cells
    x = torch.randn(B, nb, n)
    xi = G.ndt_input(x, cells)
    assert (xi[cells] == 0).all() and torch.equal(xi[~cells], x[~cells])
    # the network output does not depend on the values of the masked (scored) cells
    torch.manual_seed(0)
    net = G._ndt_net(n, 5, nb, 8, dict(G.NDT_HP, d=16, layers=1, heads=2, ff=32))
    net.eval()
    d = torch.randn(B, nb, 5)
    x2 = x.clone()
    x2[cells] = torch.randn(int(cells.sum())) * 100
    with torch.no_grad():
        o1, z1 = net(G.ndt_input(x, cells), d, bins)
        o2, z2 = net(G.ndt_input(x2, cells), d, bins)
    assert torch.equal(o1, o2) and torch.equal(z1, z2)


def test_ndt_loss_only_on_masked_cells():
    torch = pytest.importorskip('torch')
    g = torch.Generator().manual_seed(1)
    B, nb, n = 3, 80, 10
    _, cells = G.ndt_mask(B, nb, n, g)
    logr = torch.randn(B, nb, n, requires_grad=True)
    C = torch.poisson(torch.full((B, nb, n), 0.7))
    l1 = G.ndt_loss(logr, C, cells)
    C2 = C.clone()
    C2[~cells] = 99.0                                        # change only the unmasked targets
    l2 = G.ndt_loss(logr, C2, cells)
    assert torch.equal(l1, l2)
    l1.backward()
    assert (logr.grad[~cells] == 0).all() and (logr.grad[cells] != 0).any()
    ref = torch.nn.functional.poisson_nll_loss(logr[cells], C[cells], log_input=True, full=False)
    assert torch.allclose(l1, ref)


# ---------------------------------------------------------------- few-label sampler
def test_few_label_sampler_uses_training_episodes_only():
    for fold in range(5):
        folds = bl.folds(np.arange(bl.N_EP), bl.N_FOLD, bl.SEED)
        te = folds[fold]
        tr = np.setdiff1d(np.arange(bl.N_EP), te)
        for n in sc.FEW_N:
            draws = [sc.few_label_draw(len(tr), n, d, fold) for d in range(sc.FEW_DRAWS)]
            for pos in draws:
                assert len(pos) == n and len(set(pos.tolist())) == n
                assert pos.min() >= 0 and pos.max() < len(tr)
                eps = tr[pos]
                assert not np.isin(eps, te).any()
            assert len({tuple(p) for p in draws}) == sc.FEW_DRAWS          # the draws differ
            np.testing.assert_array_equal(draws[0], sc.few_label_draw(len(tr), n, 0, fold))   # deterministic


# ---------------------------------------------------------------- offsets
def test_offset_specs_change_only_the_time_offset():
    torch = pytest.importorskip('torch')
    base = df.LATENT_SPECS['cebra_v4_d32_es']
    for o in G.OFFSETS:
        s = G.src_spec(f'cebra_o{o}')
        assert s['arch']['offset'] == o and s['arch']['model'] == 'offset10-model'
        assert {k: v for k, v in s.items() if k != 'arch'} == base
    P = np.random.default_rng(0).normal(size=(6, 80, 3)).astype(np.float32)
    smp = df.Sampler(P, 'episode', torch.Generator().manual_seed(0), offset=40)
    (er, tr_), (ep, tp), _ = smp.indices(256)
    assert torch.equal(er, ep) and (tp - tr_ == 40).all() and (tp < 80).all()


# ---------------------------------------------------------------- label isolation
LABEL_FREE = ('sticky_prior', 'prior_dwell', 'episode_lengths', '_hmm_one', 'sticky_hmm_fit', 'kmeans_sweep',
              'cluster_set', 'rslds_fit', '_ndt_net', 'ndt_mask', 'ndt_input', 'ndt_loss', 'ndt_fit', 'fit_latents',
              'get_latents', 'val_latents', 'select_offset', 'select_ndt', 'src_spec', 'get_X', 'use_dataset')


def test_close_gap_code_has_no_label_access():
    for name in LABEL_FREE:
        fn = getattr(G, name)
        src = _code_only(fn).replace(fn.__name__, '')
        src = src.replace('labels_', '').replace('label-free', '').replace('label_free', '')
        assert 'label' not in src and 'state_labels' not in src, name
        assert 'y' not in inspect.signature(fn).parameters, name
    code = inspect.getsource(G)
    assert "'labels'" not in code and 'bl.labels(' not in code and 'state_labels' not in code
    assert 'labels/' not in code.replace('reads labels/', '')
    # the only places that touch scores are the scorer calls of do_unit / do_rslds and the pre-registered
    # combined-method rule (which reads stored control scores, never labels)
    assert code.count('sc.score_all') == 2 and code.count('sc.probe_cv') == 1 and code.count('sc.few_label_curve') == 1


def test_constant_labels_give_identical_units(monkeypatch):
    """With bl.labels() made to raise, the label-free part of a T18 unit (removal, NDT pretraining, CEBRA at a
    longer offset, k-means sweep + silhouette K, sticky HMMs, consistency) runs and is bit-identical; the scorer
    sees the same clusters whatever the labels."""
    pytest.importorskip('sklearn')
    pytest.importorskip('hmmlearn')
    torch = pytest.importorskip('torch')
    rng = np.random.default_rng(0)
    ne, nb = 24, 80
    X = rng.poisson(0.6, (ne, nb, 12)).astype(np.float32)
    X[::2, 40:, :4] += rng.poisson(1.5, (ne // 2, 40, 4))
    specs = [dict(bg_hz=float(b), words=[dict(word='a', modality='m', rate_hz=80.0, onset=0.5, offset=1.0)])
             for b in rng.uniform(1, 3, ne)]
    D, _ = df.known_design(specs)
    bg = np.array([s['bg_hz'] for s in specs])
    tr, te = np.arange(20), np.arange(20, 24)

    def boom():
        raise AssertionError('labels read by label-free code')
    monkeypatch.setattr(bl, 'labels', boom)
    monkeypatch.setattr(df, 'N_VAL', 4)
    monkeypatch.setattr(df, 'ES_EVERY', 10)
    hp = dict(G.NDT_HP, d=16, layers=1, heads=2, ff=32, max_epochs=4, eval_every=2, patience=2, batch=4)
    srcs = ['ndt_z8']
    try:
        import cebra  # noqa: F401
        orig = G.src_spec
        monkeypatch.setattr(G, 'src_spec', lambda s: dict(orig(s), iters=40, early_stop=20)
                            if s.startswith('cebra') else orig(s))
        srcs.append('cebra_o20')
    except ImportError:
        pass
    monkeypatch.setattr(G, 'STICKY_STRENGTHS', (1e3,))
    monkeypatch.setattr(G, 'SIL_N', 500)
    for src in srcs:
        out = []
        for _ in range(2):
            Ztr, Zte, info = G.fit_latents(src, X, D, bg, tr, te, 0, 5, hp=hp)
            cl, cinfo = G.cluster_set(Ztr, Zte, 5)
            out.append((Ztr, Zte, cl, cinfo))
        a, b = out
        assert a[0].shape[:2] == (20, nb) and a[1].shape[:2] == (4, nb)
        np.testing.assert_array_equal(a[0], b[0])
        np.testing.assert_array_equal(a[1], b[1])
        assert set(a[2]) == {'kmeans4', 'kmeans8', 'kmeans12', 'kmeans16', 'kmeans_sil', 'shmm4', 'shmm8'}
        assert a[3]['k_sil'] == b[3]['k_sil']
        for k in a[2]:
            np.testing.assert_array_equal(a[2][k][0], b[2][k][0])
            np.testing.assert_array_equal(a[2][k][1], b[2][k][1])
        assert np.isfinite(df.consistency([a[0][:4], b[0][:4]]))
    monkeypatch.undo()
    y = np.repeat(np.array([[0, 3]]), ne, 0).repeat(nb // 2, 1)
    sc._LAB.clear()
    sc._LAB.update(y=y, W=np.zeros_like(y), L=np.zeros_like(y), B=np.zeros(ne, int))
    r1 = sc.score_all(a[2], tr, te, specs)
    sc._LAB.update(y=np.zeros_like(y))
    r2 = sc.score_all(b[2], tr, te, specs)
    sc._LAB.clear()
    assert set(r1) == set(r2) and all(r1[k]['occupancy'] == r2[k]['occupancy'] for k in r1)


def test_rslds_is_label_free_and_per_episode(monkeypatch):
    pytest.importorskip('ssm')
    rng = np.random.default_rng(2)
    Z = rng.normal(0, 0.3, (8, 80, 6))
    Z[::2, 40:, 0] += 3
    monkeypatch.setattr(bl, 'labels', lambda: (_ for _ in ()).throw(AssertionError('labels read')))
    hp = dict(G.RSLDS_HP, iters=3, test_iters=2)
    a = G.rslds_fit(Z[:6], Z[6:], 2, 0, hp)
    b = G.rslds_fit(Z[:6], Z[6:], 2, 0, hp)
    assert a[0].shape == (6, 80) and a[1].shape == (2, 80)
    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_array_equal(a[1], b[1])
