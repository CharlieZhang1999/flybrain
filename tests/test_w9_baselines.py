"""W9 Day 3: thresholds, logistic fit, controls and windows of scripts/w9_baselines.py on synthetic data."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import w9_baselines as B  # noqa: E402

torch = pytest.importorskip('torch')


def _toy(n_blocks=6, trials=12, d=8, seed=0):
    """Blocks of trials: preparing, ambiguous, speaking; speaking raises half of the channels."""
    rng = np.random.default_rng(seed)
    y, block, trial = [], [], []
    for b in range(n_blocks):
        for t in range(trials):
            k = [int(q) for q in rng.integers(15, 40, 2)]
            y += [0] * k[0] + [2] * 5 + [1] * k[1]
            block += [b] * (sum(k) + 5)
            trial += [b * trials + t] * (sum(k) + 5)
    y, block, trial = map(np.array, (y, block, trial))
    X = rng.normal(size=(len(y), d)).astype(np.float32)
    X[:, :d // 2] += (y == 1)[:, None]
    data = B.Data.__new__(B.Data)
    data.X, data.y, data.block, data.trial, data.index = X, y, block, trial, np.arange(len(y))
    data.ses, data.group, data.phase = np.zeros(len(y), int), block, np.zeros(len(y), int)
    data.names, data.stems, data.target = ['a'], ['a'], 't1'
    return data


FOLD = dict(fold=0, train=dict(fit=[0, 1, 2], val=[3]), test=[4, 5])


@pytest.mark.parametrize('sign', [1, -1])
def test_threshold_is_the_best_cut(sign):
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 300)
    x = np.round(sign * y + rng.normal(size=300), 1)            # ties
    th = B.fit_threshold(x, y)
    best = max(B.bacc(y, B.by_threshold(x, (c, s))) for c in np.unique(x) - 0.05 for s in (1, -1))
    assert th[1] == sign and B.bacc(y, B.by_threshold(x, th)) == pytest.approx(best)


@pytest.mark.parametrize('C', [0.001, 1.0])
def test_logistic_is_sklearns(C):
    lm = pytest.importorskip('sklearn.linear_model')
    d = _toy()
    i = d.y != 2
    b = B.logistic(torch.from_numpy(d.X[i]), torch.from_numpy(d.y[i]), C).numpy()
    m = lm.LogisticRegression(C=C, class_weight='balanced', tol=1e-8, max_iter=5000).fit(d.X[i].astype(float), d.y[i])
    assert np.allclose(b, np.r_[m.coef_[0], m.intercept_], atol=1e-4)


def test_logistic_gradient_is_zero():
    d = _toy()
    i = d.y != 2
    X, y = d.X[i].astype(float), d.y[i]
    b = B.logistic(torch.from_numpy(d.X[i]), torch.from_numpy(y), 0.1).numpy()
    w = np.where(y == 1, len(y) / (2 * (y == 1).sum()), len(y) / (2 * (y == 0).sum()))
    r = 0.1 * w * (1 / (1 + np.exp(-(X @ b[:-1] + b[-1]))) - y)
    assert np.abs(np.r_[X.T @ r + b[:-1], r.sum()]).max() < 1e-3


def test_rolled_labels_move_by_a_whole_trial():
    d = _toy()
    for seed in range(20):
        s = B.roll_labels(d.y, d.block, d.trial, np.random.default_rng(seed))
        for b in np.unique(d.block):
            i = d.block == b
            longest = np.bincount(d.trial[i]).max()
            near = [k for k in range(-longest + 1, longest) if np.array_equal(np.roll(d.y[i], k), s[i])]
            assert not near and np.array_equal(np.bincount(s[i]), np.bincount(d.y[i]))


def test_rolled_trials_keep_windows_and_counts():
    trial = np.repeat(np.arange(20), 7)
    block = np.repeat([0, 1], 70)
    y = np.isin(trial, [3, 14]).astype(int)
    y[::7] = -1
    s = B.roll_trials(y, block, trial, np.random.default_rng(0))
    assert np.array_equal(s == -1, y == -1) and s[block == 0].tolist().count(1) == 6
    assert not np.array_equal(s[block == 0], y[block == 0]) and not np.array_equal(s[block == 1], y[block == 1])
    assert all(len(set(s[(trial == t) & (y >= 0)])) == 1 for t in range(20))


def test_surrogate_keeps_each_channel_and_breaks_alignment():
    d = _toy()
    s = B.FE.surrogate(d.X, d.block, np.random.default_rng(0))
    for b in np.unique(d.block):
        i = d.block == b
        assert np.array_equal(np.sort(s[i], 0), np.sort(d.X[i], 0)) and not (s[i] == d.X[i]).all(1).any()


def test_windows_stay_in_their_block():
    g = np.repeat([4, 9, 2], [200, 80, 5])
    w = B.windows(g)
    assert w.shape == (5, B.WIN) and sorted(w[w >= 0]) == list(range(285))
    assert all(len(set(g[q[q >= 0]])) == 1 for q in w)


def test_since_start():
    ses, trial = np.array([0, 0, 0, 1, 1]), np.array([0, 0, 1, 0, 0])
    assert B.since_start(trial, np.array([5, 6, 9, 2, 4]), ses).tolist() == [0, 1, 0, 0, 2]


def test_ceilings_find_the_signal_and_the_controls_do_not(monkeypatch):
    monkeypatch.setattr(B.cz, 'MAX_EP', 6)
    d = _toy(trials=30)
    parts = B.split_masks(d, FOLD, 'a')
    assert not (parts[0] & parts[2]).any() and not (parts[1] & parts[2]).any() and not (parts[0] & parts[1]).any()
    got = {}
    for control in ('real', 'shift'):
        y = d.shifted(0) if control == 'shift' else d.y
        for name, f in (('log', lambda: B.run_logistic(torch.from_numpy(d.X), d, y, parts, y != 2)),
                        ('gru', lambda: B.run_gru(torch.from_numpy(d.X), d, y, parts, y != 2, 0, 0, 8))):
            pred, te, _ = f()
            assert np.array_equal(te, np.flatnonzero(parts[2] & (y != 2)))
            got[name, control] = B.score(d, y, pred, te)['bacc']
    assert min(got['log', 'real'], got['gru', 'real']) > 0.75
    assert max(abs(got['log', 'shift'] - 0.5), abs(got['gru', 'shift'] - 0.5)) < 0.15


def test_test_blocks_do_not_reach_the_fit(monkeypatch):
    """Changing the held-out blocks' activity and labels leaves the chosen settings unchanged."""
    monkeypatch.setattr(B.cz, 'MAX_EP', 2)
    d = _toy()
    parts = B.split_masks(d, FOLD, 'a')
    X2, y2 = d.X.copy(), d.y.copy()
    X2[parts[2]] = 50
    y2[parts[2]] = 1
    for f in (lambda X, y: B.run_logistic(torch.from_numpy(X), d, y, parts, y != 2),
              lambda X, y: B.run_gru(torch.from_numpy(X), d, y, parts, y != 2, 0, 0, 8)):
        assert f(d.X, d.y)[2] == f(X2, y2)[2]


# ---------------------------------------------------------------- summary
def _results(top=0.9, control=0.51):
    import pandas as pd
    rows = []
    for scheme, unit in (('session', 'all'), ('block', 'a'), ('block', 'b')):
        for model, ctl, v in (('total_activity', 'real', 0.6), ('logistic', 'real', top - 0.05), ('gru_bi', 'real', top),
                              ('logistic', 'shift', 0.5), ('gru_bi', 'shift', control)):
            for f in range(5):
                for s in range(3 if ctl == 'shift' or model == 'gru_bi' else 1):
                    rows.append(dict(target='t1', scheme=scheme, unit=unit, fold=f, model=model, control=ctl, seed=s,
                                     bacc=v + 0.01 * (f - 2) + 0.001 * (s - 1) * (s > 0 or model == 'gru_bi'), by_session=f't12.s{f}:0.5'))
    return pd.DataFrame(rows)


@pytest.mark.parametrize('top, control, holds', [(0.9, 0.51, True), (0.79, 0.51, False), (0.9, 0.54, False), (0.9, 0.46, False)])
def test_h1_needs_the_ceiling_and_both_controls(top, control, holds):
    from scripts import w9_baselines_summary as S
    h = S.h1(_results(top, control))
    assert h['holds'] is holds and h['model'] == 'gru_bi' and h['ceiling'] == pytest.approx(top, abs=2e-3)


def test_summary_regenerates_from_the_committed_csv():
    import pandas as pd
    from scripts import w9_baselines_summary as S
    if not (S.FIG / 'results.csv').exists():
        pytest.skip('Day 3 results not there yet')
    df = pd.read_csv(S.FIG / 'results.csv', keep_default_na=False, na_values={'bacc': ['']})
    assert S.summary(df, pd.read_csv(S.RES)) == (S.FIG / 'summary.md').read_text()


# ---------------------------------------------------------------- trial-shuffle control (Day 4)
def _trials(seed=0, n_trials=12, d=6):
    """Two blocks of trials with delays and go periods of different length. y: 0 delay, 2 ambiguous after the cue, 1 speaking."""
    rng = np.random.default_rng(seed)
    y, block, trial, time, phase = [], [], [], [], []
    for t in range(2 * n_trials):
        a, g = rng.integers(20, 30), rng.integers(30, 60)
        y += [np.r_[np.zeros(a), np.full(10, 2), np.ones(g - 10)]]
        block, trial = block + [np.full(a + g, t // n_trials)], trial + [np.full(a + g, t)]
        time, phase = time + [np.r_[np.arange(a), np.arange(g)]], phase + [np.r_[np.zeros(a), np.ones(g)]]
    return [np.concatenate(v).astype(int) for v in (y, block, trial, time, phase)]


def test_trial_shuffle_takes_the_same_time_of_another_trial_of_the_block():
    y, block, trial, time, phase = _trials()
    code = np.repeat((trial * 10000 + phase * 1000 + time)[:, None], 6, 1).astype(np.float32)
    s, n = B.trial_shuffle(code, y, block, trial, np.random.default_rng(1))
    s = s.astype(int)
    donor, p, t = s // 10000, s % 10000 // 1000, s % 1000
    assert (donor != trial[:, None]).all() and (donor // 12 == block[:, None]).all() and (p == phase[:, None]).all()
    moved = t != time[:, None]
    longest = [int(time[(block == b) & (phase == q) & (trial != k)].max()) for b, q, k in zip(block, phase, trial)]
    assert np.array_equal(moved.any(1), time > longest) and moved.sum() == n['repeat'] and sum(n.values()) == s.size
    assert len(np.unique(donor[trial == 3][0])) > 1                                     # channels have different donors
    one = [len(np.unique(donor[(trial == k) & (phase == 0), 0])) for k in range(24)]
    assert np.mean(one) < 2.5                                                           # one donor serves most of a period


def test_trial_shuffle_keeps_the_response_and_breaks_shared_noise():
    y, block, trial, *_ = _trials(n_trials=60)
    rng = np.random.default_rng(2)
    shared = rng.normal(size=(len(y), 1))
    x = ((y == 1)[:, None] * 2 + shared + 0.3 * rng.normal(size=(len(y), 6))).astype(np.float32)
    s, _ = B.trial_shuffle(x, y, block, trial, rng)
    late = y == 1
    assert np.corrcoef(x[late].T)[0, 1] > 0.8 and abs(np.corrcoef(s[y == 0].T)[0, 1]) < 0.1
    assert s[y == 0].mean() == pytest.approx(0, abs=0.1) and s[late].mean() == pytest.approx(2, abs=0.25)
