"""W9 Day 5: the rung transforms, samples of several bins through decoder and scorer, and the verdict rules."""
import numpy as np
import pytest

from scripts import w6_label_free_score as sc
from scripts import w9_labelfree as LF
from scripts import w9_ladder as LA
from tests.test_w9_labelfree import FOLD, NAMES, _bins, _labels


def _d(**k):
    d, y = _bins(**k)
    return d.pop('x'), d, y


def test_channel_draws():
    a = [LA.channels(8, j) for j in range(3)]
    assert all(len(np.unique(q)) == 8 and q.max() < 128 for q in a) and not np.array_equal(a[0], a[1])
    assert np.array_equal(LA.channels(8, 1), a[1])
    x, d, _ = _d(d=128)
    q = LA.transform('c16', 2, x, d)
    assert np.array_equal(q['x'], x[:, LA.channels(16, 2)]) and q['step'] == 1


def test_pooled_and_eeg():
    x, d, _ = _d(d=128)
    p = LA.transform('pooled', 0, x, d)['x']
    assert np.allclose(p, np.c_[x[:, :64].sum(1), x[:, 64:].sum(1)], atol=1e-4)
    for rung, snr in LA.SNR.items():
        e = LA.transform(rung, 0, x, d)['x']
        assert np.allclose((e - p).var(0), p.var(0) / snr, rtol=0.1)
        assert np.array_equal(e, LA.transform(rung, 1, x, d)['x'])                       # one noise draw per rung
    assert not np.array_equal(LA.transform('eeg3', 0, x, d)['x'] - p, LA.transform('eeg10', 0, x, d)['x'] - p)


def test_blood_flow_samples():
    x, d, _ = _d(d=128)
    q = LA.transform('blood', 0, np.ones_like(x), d)
    assert np.allclose(q['x'], 64, atol=1e-3) and q['x'].shape[1] == 2                    # a constant stays constant, also at run starts
    runs = LF.runs_of(d, np.arange(len(x)))
    assert len(q['x']) == sum(len(r) // 8 for r in runs)
    got = LF.runs_of(q, np.arange(len(q['x'])))
    assert len(got) == len(runs) and all((np.diff(q['index'][r]) == 8).all() for r in got)
    step = np.zeros_like(x)
    step[runs[1][80:]] = 1                                                               # causal, late and smooth
    b = LA.transform('blood', 0, step, d)['x'][got[1], 0]
    assert np.allclose(b[:10], 0) and (np.diff(b) >= -1e-3).all() and b[10] < 3 and b[13] > 20 and b[-1] == pytest.approx(64, abs=0.5)


def test_samples_get_the_majority_class(monkeypatch):
    x, d, y = _d(d=128)
    q = LA.transform('blood', 0, x, d)
    _labels(monkeypatch, d, y)
    got = sc.w9_bin_labels(NAMES, q['ses'], q['block'], q['index'], 't1', 8)['y']
    want = [np.bincount(y[i:i + 8]).argmax() for i in q['first']]
    assert got.tolist() == want
    assert np.array_equal(sc.w9_bin_labels(NAMES, d['ses'], d['block'], d['index'], 't1')['y'], y)


@pytest.mark.parametrize('rung', ['c16', 'pooled', 'blood'])
def test_a_rung_end_to_end(rung, tmp_path, monkeypatch):
    pytest.importorskip('cebra')
    import json

    from scripts import w9_labelfree_score as LS
    from scripts import w9_willett_decoder as D
    for k in ('OUT', 'CLUSTERS', 'MODELS', 'TMP'):
        monkeypatch.setattr(LF, k, tmp_path / k.lower())
    fit = D.fit_cebra
    monkeypatch.setattr(D, 'fit_cebra', lambda *a, **k: fit(*a, **k, iters=100, every=50))
    x, d, y = _d(d=128)
    y = np.arange(len(y)) % 300 // 75 % 2                                                 # slow enough for the blood-flow rung
    x[:, :] = np.random.default_rng(0).normal(size=x.shape) + 2 * y[:, None]
    source = lambda s: LA.transform(rung, s, x, d)  # noqa: E731
    assert LF.do_units(None, [FOLD], dict(target='t1', scheme='session', unit=rung), device='cpu', source=source) == 3
    _labels(monkeypatch, d, y)
    LS.score_fold([tmp_path / 'clusters' / f't1_session_{rung}_f0_real_s{s}.npz' for s in range(3)])
    r = json.loads((tmp_path / 'units' / f't1_session_{rung}_f0_real_s1.json').read_text())
    assert r['hard']['n_test'] == (74 if rung == 'blood' else 600) and r['step'] == (8 if rung == 'blood' else 1)
    assert r['hard']['bacc'] > (0.7 if rung == 'blood' else 0.95)


def test_supervised_rung_has_the_same_samples():
    pytest.importorskip('torch')
    from types import SimpleNamespace

    from scripts import w9_baselines as B
    from scripts import w9_ladder_supervised as LS
    x, d, y = _d(d=128)
    full = SimpleNamespace(y=y, block=d['block'], ses=d['ses'], group=d['ses'] * 1000 + d['block'], trial=np.arange(len(y)) // 60, names=NAMES, target='t1')
    a, b = LS.Rung(full, LA.transform('c8', 0, x, d)), LS.Rung(full, LA.transform('blood', 0, x, d))
    assert a.win == 80 and b.win == 10 and np.array_equal(a.per_sample(y), y) and len(b.per_sample(y)) == len(b.X) == len(b.group)
    assert b.mask({NAMES[1]: [0]}).sum() == 37 and B.windows(b.group, b.win).shape[1] == 10


def _table(real=0.9, surrogate=0.5, eight=0.7):
    import pandas as pd

    from scripts import w9_ladder_summary as S
    return pd.DataFrame([dict(rung=r, model='label_free', control=c, seed=s, fold=f, bacc=(eight if r == 'c8' and c == 'real' else v) + 0.01 * (f - 2))
                         for r in S.RUNGS for c, v in (('real', real), ('surrogate', surrogate)) for s in range(3) for f in range(5)])


def test_h3_needs_every_rung_and_h4_is_thirty_percent():
    from scripts import w9_ladder_summary as S
    g = S.h3(_table(eight=0.51))
    assert not g['c8']['holds'] and all(v['holds'] for r, v in g.items() if r != 'c8')
    assert S.h4(_table(eight=0.63))['holds'] and not S.h4(_table(eight=0.61))['holds'] and S.h4(_table())['bar'] == pytest.approx(0.62)


def test_ladder_summary_regenerates_from_the_committed_csv():
    import pandas as pd

    from scripts import w9_ladder_summary as S
    if not (S.FIG / 'results.csv').exists():
        pytest.skip('Day 5 results not there yet')
    assert S.summary(pd.read_csv(S.FIG / 'results.csv'), pd.read_csv(S.SRC / 'resources.csv')) == (S.FIG / 'summary.md').read_text()


def test_supervised_models_run_on_blood_flow_samples(monkeypatch):
    torch = pytest.importorskip('torch')
    from types import SimpleNamespace

    from scripts import w9_baselines as B
    from scripts import w9_ladder_supervised as LS
    monkeypatch.setattr(B.cz, 'MAX_EP', 25)
    x, d, y = _d(d=128)
    y = np.arange(len(y)) % 300 // 75 % 2
    x = (x + 2 * y[:, None]).astype(np.float32)
    full = SimpleNamespace(y=y, block=d['block'], ses=d['ses'], group=d['ses'] * 1000 + d['block'], trial=np.arange(len(y)) // 60, names=NAMES, target='t1')
    b = LS.Rung(full, LA.transform('blood', 0, x, d))
    yb, parts = b.per_sample(y), B.split_masks(b, FOLD)
    for pred, te, _ in (B.run_logistic(torch.from_numpy(b.X), b, yb, parts, yb >= 0), B.run_gru(torch.from_numpy(b.X), b, yb, parts, yb >= 0, 0, 0, 8)):
        assert len(pred) == len(te) == 74 and B.score(b, yb, pred, te)['bacc'] > 0.6
