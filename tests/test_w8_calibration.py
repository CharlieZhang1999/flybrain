"""W8 T19 calibrated confidence: unit tests (K3) and label isolation (K2).
numpy / scipy tests run in CI; tests that need sklearn skip there and must pass locally."""
import ast
import inspect
import textwrap

import numpy as np
import pytest

from scripts import w5_hidden_state_baseline as bl
from scripts import w6_label_free_score as sc
from scripts import w8_calibration as C


def _code_only(fn):
    tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
    for node in ast.walk(tree):
        body = getattr(node, 'body', None)
        if isinstance(body, list) and body and isinstance(body[0], ast.Expr) \
                and isinstance(getattr(body[0], 'value', None), ast.Constant) and isinstance(body[0].value.value, str):
            node.body = body[1:] or [ast.Pass()]
    return ast.unparse(tree)


# ---------------------------------------------------------------- K3 metrics on toy cases with known answers
def test_ece_toy_known_answer():
    conf = np.full(10, 0.8)
    correct = np.array([1] * 7 + [0] * 3)
    e, rel = sc.ece(conf, correct)
    assert abs(e - 0.1) < 1e-12
    assert rel['n'][8] == 10 and sum(rel['n']) == 10
    # two bins: 0.95 with 10/10 right and 0.55 with 5/10 right -> (0.05 + 0.05) / 2
    conf = np.r_[np.full(10, 0.95), np.full(10, 0.55)]
    correct = np.r_[np.ones(10), np.ones(5), np.zeros(5)]
    assert abs(sc.ece(conf, correct)[0] - 0.05) < 1e-12
    # confidence 1.0 goes into the last bin; perfectly calibrated -> 0
    assert sc.ece(np.ones(4), np.ones(4))[0] == 0.0


def test_brier_and_auroc_toy():
    p = np.array([[1.0, 0, 0, 0], [0.5, 0.5, 0, 0]])
    y = np.array([0, 1])
    assert abs(sc.brier(p, y) - (0 + 0.5) / 2) < 1e-12
    assert sc.auroc([0.9, 0.8, 0.3, 0.1], [1, 1, 0, 0]) == 1.0
    assert sc.auroc([0.1, 0.3, 0.8, 0.9], [1, 1, 0, 0]) == 0.0
    assert sc.auroc([0.5, 0.5], [1, 0]) == 0.5
    assert np.isnan(sc.auroc([0.5, 0.6], [1, 1]))


def test_risk_coverage_toy():
    conf = np.array([0.9, 0.8, 0.7, 0.6])
    y = np.array([0, 1, 2, 3])
    pred = np.array([0, 1, 0, 0])                         # the two most confident are right
    r = sc.risk_coverage(conf, y, pred, covs=(1.0, 0.5), grid=(0.25, 1.0))
    assert r['at']['1']['acc'] == 0.5 and r['at']['0.5']['acc'] == 1.0
    # error after k = 1..4 kept: 0, 0, 1/3, 1/2 -> AURC = (0 + 0 + 1/3 + 1/2) / 4
    assert abs(r['aurc'] - (1 / 3 + 1 / 2) / 4) < 1e-12
    assert r['curve'][0]['acc'] == 1.0
    # ties are broken at random but reproducibly
    o1, o2 = sc.confidence_order(np.zeros(50), seed=3), sc.confidence_order(np.zeros(50), seed=3)
    assert (o1 == o2).all() and sorted(o1) == list(range(50))


# ---------------------------------------------------------------- K3 conformal coverage on synthetic data
@pytest.mark.parametrize('seed', [0, 1])
def test_conformal_coverage_synthetic(seed):
    rng = np.random.default_rng(seed)
    n_cal, n_te = 5000, 20000
    P = rng.dirichlet(np.full(4, 0.7), n_cal + n_te)
    y = np.array([rng.choice(4, p=p) for p in P])
    q = sc.conformal_threshold(P[:n_cal], y[:n_cal], 0.1)
    S = sc.conformal_sets(P[n_cal:], q)
    cov = S[np.arange(n_te), y[n_cal:]].mean()
    assert abs(cov - 0.9) <= 0.02
    # miscalibrated probabilities still give the coverage (split conformal is distribution-free)
    Pw = P ** 3
    Pw /= Pw.sum(1, keepdims=True)
    q = sc.conformal_threshold(Pw[:n_cal], y[:n_cal], 0.1)
    cov = sc.conformal_sets(Pw[n_cal:], q)[np.arange(n_te), y[n_cal:]].mean()
    assert abs(cov - 0.9) <= 0.02


def test_conformal_threshold_rank():
    p = np.tile([1.0, 0, 0, 0], (9, 1)).astype(float)
    p[:, 0] = np.linspace(0.1, 0.9, 9)
    y = np.zeros(9, int)
    # scores 1 - p = 0.9 .. 0.1; ceil(10 * 0.9) = 9th smallest = 0.9
    assert abs(sc.conformal_threshold(p, y, 0.1) - 0.9) < 1e-12
    assert sc.conformal_threshold(p[:3], y[:3], 0.1) == 1.0      # rank beyond n -> full set


# ---------------------------------------------------------------- K3 seed alignment, probability rows
def test_seed_alignment_recovers_permutation():
    rng = np.random.default_rng(0)
    c0_tr = rng.integers(0, 16, (20, 80))
    perm = rng.permutation(16)
    c1_tr = perm[c0_tr]
    mp = C.align(c0_tr, c1_tr)
    assert (mp[perm] == np.arange(16)).all()
    c0_te = rng.integers(0, 16, (4, 80))
    agree = C.seed_agreement([c0_tr, c1_tr, c1_tr], [c0_te, perm[c0_te], perm[c0_te]], 0)
    assert (agree == 1.0).all()
    noisy = perm[c0_te].copy()
    noisy[0, :10] = perm[(c0_te[0, :10] + 1) % 16]
    agree = C.seed_agreement([c0_tr, c1_tr, c1_tr], [c0_te, perm[c0_te], noisy], 0)
    assert np.allclose(agree.reshape(4, 80)[0, :10], 2 / 3) and (agree.reshape(4, 80)[1:] == 1).all()


def test_probability_rows_sum_to_one():
    rng = np.random.default_rng(1)
    L = -rng.random((500, 16)) * 50
    mix = sc.cluster_state_mix(rng.integers(0, 16, 2000), rng.integers(0, 4, 2000), 16)
    assert np.allclose(mix.sum(1), 1)
    for T in (1e-3, 0.1, 1.0, 1e3):
        p = sc.state_prob(L, T, mix)
        assert p.shape == (500, 4) and np.allclose(p.sum(1), 1) and (p >= 0).all()


def test_temperature_recovers_generating_temperature():
    rng = np.random.default_rng(2)
    K, n, T0 = 4, 20000, 0.5
    L = rng.normal(0, 1, (n, K))
    mix = np.eye(K)                                       # cluster k = state k
    p = sc.softmax_T(L, T0)
    y = np.array([rng.choice(K, p=q) for q in p])
    T, _ = sc.fit_temperature([L], [mix], [y])
    assert abs(T - T0) / T0 < 0.05


def test_label_free_confidences():
    C_ = np.array([[0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1]])
    st = C.stability(C_, w=2)
    assert st[0] == 1.0 and abs(st[2] - 2 / 4) < 1e-12 and st[-1] == 1.0
    L = -np.array([[1.0, 4.0, 9.0], [4.0, 4.0, 16.0]])
    assert np.allclose(C.margin(L), [1.0, 0.0])
    mr = C.mean_rank([np.array([1, 2, 3.0]), np.array([3, 2, 1.0])])
    assert np.allclose(mr, 2 / 3)


def test_position_classes():
    pc = sc.position_class(80)
    assert (pc[:5] == 0).all() and pc[5] == 3 and (pc[35:45] == 1).all() and pc[34] == 3 and pc[45] == 3
    assert (pc[75:] == 2).all() and (pc == 3).sum() == 60
    assert sc.position_class(8, r=10).tolist() == [0, 3, 3, 1, 1, 3, 3, 2]


# ---------------------------------------------------------------- K2 label rules
def _toy_unit(rng, ne=30, nb=80, K=16):
    """Synthetic label-free inputs of one unit (no sklearn): clusters, logits and cross-fitted inner splits."""
    tr, te = np.arange(24), np.arange(24, 30)
    c_all = rng.integers(0, K, (ne, nb))
    L_all = -rng.random((ne, nb, K)) * 4
    L_all[np.arange(ne)[:, None], np.arange(nb)[None], c_all] = 0.0
    inner = []
    for held in C.inner_splits(len(tr), 0):
        fit = np.setdiff1d(np.arange(len(tr)), held)
        inner.append((fit, held, c_all[tr][fit], L_all[tr][held]))
    return tr, te, c_all, L_all, inner


def test_changing_heldout_labels_leaves_fitted_quantities_unchanged():
    rng = np.random.default_rng(0)
    tr, te, c_all, L_all, inner = _toy_unit(rng)
    y = (c_all // 4) % 4
    y = np.where(rng.random(y.shape) < 0.3, rng.integers(0, 4, y.shape), y)
    a = sc.fit_calibration(inner, c_all[tr], 16, tr, y=y)
    y2 = y.copy()
    y2[te] = rng.integers(0, 4, (len(te), y.shape[1]))     # different held-out labels
    b = sc.fit_calibration(inner, c_all[tr], 16, tr, y=y2)
    assert a['T'] == b['T'] and a['q'] == b['q'] and np.array_equal(a['mix'], b['mix'])
    # changing a training label does change them (the test has power)
    y3 = y.copy()
    y3[tr[:6]] = (y3[tr[:6]] + 1) % 4
    c = sc.fit_calibration(inner, c_all[tr], 16, tr, y=y3)
    assert c['T'] != a['T'] or not np.array_equal(c['mix'], a['mix'])


def test_calibration_scores_fits_only_on_training_labels(monkeypatch):
    rng = np.random.default_rng(1)
    tr, te, c_all, L_all, inner = _toy_unit(rng)
    y = (c_all // 4) % 4
    specs = [dict(bg_hz=1.0 + k % 3, words=[]) for k in range(len(c_all))]
    dec = dict(km=dict(inner=inner, c_tr=c_all[tr], L_te=L_all[te].reshape(-1, 16), K=16))
    hard = (c_all[tr], c_all[te], 16)
    lf = dict(margin=rng.random(len(te) * 80))
    outs = []
    for yy in (y, np.where(np.isin(np.arange(len(y))[:, None], te), (y + 1) % 4, y)):
        monkeypatch.setattr(sc, '_LAB', {})
        monkeypatch.setattr(bl, 'labels', lambda yy=yy: yy.astype(np.int16))
        monkeypatch.setattr(bl, 'NB', 80)
        outs.append(sc.calibration_scores(dec, hard, lf, tr, te, specs))
    a, b = outs
    for k in ('T', 'q', 'mix', 'n_cal'):
        assert a['prob']['km'][k] == b['prob']['km'][k]
    assert a['hard']['map'] == b['hard']['map']
    assert a['prob']['km']['row_sum_err'] < 1e-9
    assert a['prob']['km']['bacc'] != b['prob']['km']['bacc']            # held-out labels do reach the metrics


def test_label_free_code_has_no_label_access():
    fns = [C.kmeans_logits, C.gmm_logits, C.inner_splits, C.inner_fits, C.decoder, C.margin, C.stability, C.align,
           C.seed_agreement, C.mean_rank, C.label_free_confidences, C.label_free_fold, C.get_latents, C.fit_latents]
    for fn in fns:
        src = _code_only(fn)
        for bad in ('bl.labels', 'labels()', "'labels'", 'state_labels', 'calibration_scores', 'fit_calibration', '_LAB'):
            assert bad not in src, (fn.__name__, bad)
        assert not any(p in ('y', 'labels', 'y_tr', 'y_te') for p in inspect.signature(fn).parameters)


def test_constant_labels_label_free_confidences(monkeypatch):
    """With bl.labels() made to raise, the label-free decoders and confidences of a unit run and are identical
    across two runs (they never touch a label)."""
    pytest.importorskip('sklearn')

    def boom():
        raise AssertionError('labels read by label-free code')
    monkeypatch.setattr(bl, 'labels', boom)
    rng = np.random.default_rng(0)
    ne, nb, d = 20, 80, 6
    lat = {s: (rng.normal(0, 1, (16, nb, d)).astype(np.float32), rng.normal(0, 1, (4, nb, d)).astype(np.float32),
               {}, 'toy') for s in C.SEEDS}
    monkeypatch.setattr(C, 'get_latents', lambda ds, rung, cfg, s, fold, threads=1: lat[s])
    outs = [C.label_free_fold('control', 'r1', 'calib', 0, with_gmm=True) for _ in range(2)]
    for s in C.SEEDS:
        for k in C.LF_CONFS:
            np.testing.assert_allclose(outs[0][2][s][k], outs[1][2][s][k], rtol=0, atol=1e-9)
            assert outs[0][2][s][k].shape == (4 * nb,)
        for kind in ('km', 'gmm'):
            assert np.array_equal(outs[0][1][s][kind]['c_te'], outs[1][1][s][kind]['c_te'])
            assert len(outs[0][1][s][kind]['inner']) == C.INNER
    # the inner splits partition the training episodes and each inner clustering never sees its held split
    held = np.concatenate([h for _, h, _, _ in outs[0][1][0]['km']['inner']])
    assert sorted(held) == list(range(16))
    for fit, h, cf, Lh in outs[0][1][0]['km']['inner']:
        assert not set(fit) & set(h) and cf.shape == (len(fit), nb) and Lh.shape == (len(h), nb, C.K)


def test_hard_decoder_matches_t18_kmeans16_settings():
    """The hard decoder is T18's kmeans16: sklearn KMeans(16, n_init=10, random_state=T16 rng seed) on all
    training bins, majority naming."""
    src = _code_only(C.kmeans_logits)
    assert 'KMeans(K, n_init=10, random_state=seed)' in src and C.K == 16
    assert C.rng_seed(1, 3) == bl.SEED + 1000 + 3
