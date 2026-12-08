"""W6 T15 label-free decoders: scorer (L3) and label isolation (L2) on synthetic data.
Scorer tests need numpy / scipy only; the fitting tests skip where sklearn, hmmlearn, torch or
cebra are missing (CI), and must pass locally."""
import inspect
import json
from pathlib import Path

import numpy as np
import pytest

from scripts import w6_label_free_score as sc

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------- L3 scorer
def test_hungarian_known_permutation_is_perfect():
    rng = np.random.default_rng(0)
    y_tr, y_te = rng.integers(0, 4, 800), rng.integers(0, 4, 400)
    perm = np.array([2, 0, 3, 1])                    # state s -> cluster perm[s]
    r = sc.score_clusters(perm[y_tr], perm[y_te], y_tr, y_te, np.zeros(400, int), 4)
    assert r['bacc'] == 1.0 and r['bacc_train'] == 1.0
    assert np.array_equal(np.array(r['map'])[perm], np.arange(4))
    assert r['ami_state'] == pytest.approx(1.0)


def test_random_clusters_near_chance():
    rng = np.random.default_rng(1)
    vals = []
    for k in range(20):
        y_tr, y_te = rng.integers(0, 4, 2000), rng.integers(0, 4, 2000)
        r = sc.score_clusters(rng.integers(0, 4, 2000), rng.integers(0, 4, 2000), y_tr, y_te, y_te, 4)
        vals.append(r['bacc'])
        assert abs(r['ami_state']) < 0.01
    assert abs(np.mean(vals) - 0.25) < 0.02
    r8 = sc.score_clusters(rng.integers(0, 8, 2000), rng.integers(0, 8, 2000), y_tr, y_te, y_te, 8)
    assert abs(r8['bacc'] - 0.25) < 0.05


def test_map_is_fitted_on_training_bins_only():
    # training clusters follow perm A, held-out clusters follow perm B: a map fitted on the training
    # bins applies perm A to the held-out bins and must get the held-out states wrong.
    y_tr, y_te = np.repeat(np.arange(4), 50), np.repeat(np.arange(4), 50)
    A, B = np.array([0, 1, 2, 3]), np.array([1, 2, 3, 0])
    r = sc.score_clusters(A[y_tr], B[y_te], y_tr, y_te, y_te, 4)
    assert r['bacc'] == 0.0 and r['bacc_train'] == 1.0
    assert r['ami_state'] == pytest.approx(1.0)      # AMI is map-free
    # the map does not change when the held-out labels change
    r2 = sc.score_clusters(A[y_tr], B[y_te], y_tr, np.zeros_like(y_te), y_te, 4)
    assert r2['map'] == r['map']


def test_majority_map_many_to_one():
    y_tr = np.array([0, 0, 1, 1, 1, 2, 3, 3])
    c_tr = np.array([0, 0, 1, 2, 2, 3, 4, 4])
    mp = sc.majority_map(c_tr, y_tr, 8)
    assert list(mp[:5]) == [0, 1, 1, 2, 3]
    assert (mp[5:] == 1).all()                        # empty clusters -> majority training state


def test_ami_matches_sklearn():
    skm = pytest.importorskip('sklearn.metrics')
    rng = np.random.default_rng(2)
    for _ in range(5):
        a = rng.integers(0, 6, 500)
        b = np.where(rng.random(500) < 0.5, a, rng.integers(0, 9, 500))
        assert sc.ami(a, b) == pytest.approx(skm.adjusted_mutual_info_score(a, b), abs=1e-6)


def test_word_labels():
    specs = [dict(words=[dict(word='a', onset=0.0, offset=0.1), dict(word='b', onset=0.06, offset=0.2)]),
             dict(words=[])]
    W, names = sc.word_labels(specs)
    assert W.shape == (2, 80)
    assert [names[i] for i in W[0, :5]] == ['a', 'a+b', 'b', 'b', 'none']
    assert (W[1] == 0).all() and names[0] == 'none'


# ---------------------------------------------------------------- L2 label isolation
def test_only_the_scorer_reads_labels():
    from scripts import w6_label_free as lf
    for fn in (lf.prep, lf._pca, lf._cebra, lf._vae, lf._vae_net, lf.fit_latents, lf.cluster, lf.fit_unit):
        src = inspect.getsource(fn).replace(fn.__doc__ or '\0', '')
        assert 'label' not in src.replace('labels_', '') and 'state_labels' not in src, fn.__name__
        assert 'y' not in inspect.signature(fn).parameters, fn.__name__
    code = (ROOT / 'scripts' / 'w6_label_free.py').read_text()
    assert "'labels'" not in code and 'bl.labels(' not in code


def _synth(n_ep=10, n=30, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.poisson(0.3, (n_ep, 80, n)).astype(np.float32)
    X[:, 40:, :5] += rng.poisson(1.0, (n_ep, 40, 5))
    y = np.repeat(np.array([[0, 3]]), n_ep, 0).repeat(40, 1)
    return X, y


@pytest.mark.parametrize('method,kw', [('m1_pca', {}), ('m2_cebra', dict(iters=30)),
                                       ('m3_vae', dict(hp=dict(d_in=8, h=8, z=8, epochs=3, lr=1e-3, batch=4,
                                                               kl_warm=2, in_drop=0.2)))])
def test_constant_labels_give_identical_latents(method, kw):
    pytest.importorskip('sklearn')
    pytest.importorskip('hmmlearn')
    if method != 'm1_pca':
        pytest.importorskip('torch')
    if method == 'm2_cebra':
        pytest.importorskip('cebra')
    from scripts import w6_label_free as lf
    X, y = _synth()
    W = np.zeros_like(y)
    tr, te = np.arange(8), np.arange(8, 10)
    a = lf.process_unit(method, X, tr, te, 5, y, W, **kw)
    b = lf.process_unit(method, X, tr, te, 5, np.zeros_like(y), W, **kw)
    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_array_equal(a[1], b[1])
    for key in a[2]:
        np.testing.assert_array_equal(a[2][key][0], b[2][key][0])
        np.testing.assert_array_equal(a[2][key][1], b[2][key][1])
    assert a[0].shape[:2] == (8, 80) and a[1].shape[:2] == (2, 80)
    assert set(a[2]) == {('kmeans', 4), ('kmeans', 8), ('hmm', 4), ('hmm', 8)}
    json.dumps(a[4], default=float)
