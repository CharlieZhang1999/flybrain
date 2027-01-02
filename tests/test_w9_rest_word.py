"""W9 T20 Amendment 1 A: lift-based naming of rest clusters on synthetic data with 7 word bins per rest bin."""
import inspect

import numpy as np
import pytest

from scripts import w6_label_free_score as sc

K = 16


def _fold(seed, blocks=4, trials=64, bins=30):
    """Blocks of 8 rest and 56 word trials; 10 delay bins (phase 0), then 20 go bins. In the go period rest prefers clusters
    0 to 3, but words are so many that they outnumber rest in each of them."""
    rng = np.random.default_rng(seed)
    y = np.concatenate([np.repeat(rng.permutation(np.r_[np.zeros(8, int), np.ones(56, int)]), bins) for _ in range(blocks)])
    phase = np.tile(np.r_[np.zeros(10, int), np.ones(20, int)], blocks * trials)
    p = np.where(y == 0, 0.6, 0.15)
    c = np.where(rng.random(len(y)) < p, rng.integers(0, 4, len(y)), rng.integers(4, K - 1, len(y)))       # cluster 15 stays empty
    c[phase == 0] = np.where(y[phase == 0] == 0, 9, 0)                                 # delay bins would mislead the naming
    return c, dict(y=y, phase=phase, group=np.repeat(np.arange(blocks), trials * bins))


def test_a_cluster_is_rest_only_above_the_base_rate():
    c, lab = _fold(0)
    go = lab['phase'] == 1
    c, y = c[go], lab['y'][go]
    base = (y == 0).mean()
    assert base == 1 / 8
    mp = sc.lift_map(c, y, K)
    for k in range(K):
        share = (y[c == k] == 0).mean() if (c == k).any() else 0
        assert (mp[k] == 0) == (share > base), k
    assert mp.tolist() == [0] * 4 + [1] * 12
    assert (sc.majority_map(c, y, K, 2) == 1).all()                                    # what the brief first said


def test_ties_and_empty_clusters_are_word():
    y = np.array([0, 1, 1, 1, 1, 1, 1, 1] * 3)
    c = np.repeat([0, 1, 2], 8)                                                        # every share equals the base rate
    assert sc.lift_map(c, y, 4).tolist() == [1, 1, 1, 1]
    c[0] = 3                                                                           # one rest bin on its own
    assert sc.lift_map(c, y, 4).tolist() == [1, 1, 1, 0]
    with pytest.raises(ValueError):
        sc.lift_map(c, np.where(y == 0, -1, y), 4)


def test_naming_never_reads_test_labels():
    assert list(inspect.signature(sc.lift_map).parameters) == ['c_tr', 'y_tr', 'K']
    (ctr, ltr), (cte, lte) = _fold(1), _fold(2)
    a = sc.score_rest_word(ctr, cte, ltr, lte, K)
    b = sc.score_rest_word(ctr, cte, ltr, dict(lte, y=1 - lte['y']), K)
    assert a['map'] == b['map'] and a['base_rate'] == b['base_rate'] and a['bacc_train'] == b['bacc_train']
    assert b['bacc'] == pytest.approx(1 - a['bacc'])                                   # only the score sees them
    c = sc.score_rest_word(ctr, cte, dict(ltr, y=1 - ltr['y']), lte, K)
    assert c['map'] != a['map']                                                        # training labels do matter


def test_only_go_bins_count_and_blocks_are_averaged():
    (ctr, ltr), (cte, lte) = _fold(1), _fold(2)
    a = sc.score_rest_word(ctr, cte, ltr, lte, K)
    assert a['map'] == [0] * 4 + [1] * 12 and 0.65 < a['bacc'] < 0.8
    junk = [np.where(q['phase'] == 0, 5, c) for c, q in ((ctr, ltr), (cte, lte))]
    assert sc.score_rest_word(*junk, ltr, lte, K) == a
    go, pred = lte['phase'] == 1, np.array(a['map'])[cte]
    per = [np.mean([(pred[i] == s).mean() for s in (0, 1) for i in [go & (lte['group'] == b) & (lte['y'] == s)]]) for b in range(4)]
    assert a['bacc'] == pytest.approx(np.mean(per))
