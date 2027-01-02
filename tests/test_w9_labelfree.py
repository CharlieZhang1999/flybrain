"""W9 Day 4: label-free units on synthetic bins, confidences and the scorer's Day 4 functions."""
import json

import numpy as np
import pytest

from scripts import w6_label_free_score as sc
from scripts import w9_labelfree as LF
from scripts import w9_labelfree_score as LS
from scripts import w9_willett_decoder as D

NAMES = ['t12.2022.01.01', 't12.2022.01.02']


def _bins(n_blocks=5, n=300, d=12, seed=0):
    """Two sessions, blocks of 300 bins with a gap, a state that alternates every 30 bins and moves half of the channels."""
    rng = np.random.default_rng(seed)
    col = {k: [] for k in ('x', 'ses', 'block', 'index', 'y')}
    for s in range(2):
        idx = np.arange(n_blocks * (n + 20)).reshape(n_blocks, -1)
        for b in range(n_blocks):
            i = np.r_[idx[b, :100], idx[b, 120:]]
            y = np.arange(n) // 30 % 2
            x = rng.normal(size=(n, d))
            x[:, :d // 2] += 2 * y[:, None]
            for k, v in dict(x=x.astype(np.float32), ses=np.full(n, s), block=np.full(n, b), index=i, y=y).items():
                col[k].append(v)
    c = {k: np.concatenate(v) for k, v in col.items()}
    return dict(c, names=NAMES), c.pop('y')


def _labels(monkeypatch, d, y):
    def w9_labels(stem, target):
        s = NAMES.index(stem.split('_')[0])
        i = d['ses'] == s
        n = d['index'][i].max() + 1
        out = dict(y=np.full(n, -1), block=np.full(n, -1), phase=np.ones(n, int))
        out['y'][d['index'][i]], out['block'][d['index'][i]] = y[i], d['block'][i]
        return out
    monkeypatch.setattr(sc, 'w9_labels', w9_labels)


FOLD = dict(fold=0, train={NAMES[0]: dict(fit=[0, 1, 2], val=[3])}, test={NAMES[1]: [0, 1]})


def _unit(d, noise=0.1, seed=0):
    """A unit whose clusters 0 to 7 mean state 0 and 8 to 15 state 1, up to `noise`."""
    rng = np.random.default_rng(seed)
    u = dict(names=NAMES)
    for r, b in LF.roles(FOLD).items():
        i = LF.pick(d, b)
        u.update({f'{k}_{r}': d[k][i] for k in ('ses', 'block', 'index')})
        y = d['true'][i] ^ (rng.random(len(i)) < noise)
        c = rng.integers(0, 8, len(i)) + 8 * y
        L = -rng.uniform(1, 3, (len(i), 16))
        L[np.arange(len(i)), c] = -rng.uniform(0, 1, len(i))
        u[f'c_{r}'] = c.astype(np.uint8)
        u.update({'fit': dict(cv_fit=u[f'c_{r}']), 'val': dict(Lv_val=L), 'test': dict(L_test=L)}[r])
    return u


def test_roles_and_runs():
    d, _ = _bins()
    rows = {k: LF.pick(d, b) for k, b in LF.roles(FOLD).items()}
    assert {k: len(v) for k, v in rows.items()} == dict(fit=900, val=300, test=600)
    assert not set(rows['test']) & (set(rows['fit']) | set(rows['val']))
    runs = LF.runs_of(d, rows['fit'])
    assert [len(r) for r in runs] == [100, 200] * 3 and all((np.diff(d['index'][r]) == 1).all() for r in runs)
    one = dict(fold=0, train=dict(fit=[1], val=[2]), test=[3])
    assert LF.roles(one, NAMES[0]) == dict(fit={NAMES[0]: [1]}, val={NAMES[0]: [2]}, test={NAMES[0]: [3]})


def test_fresh_sessions_are_refused(tmp_path):
    with pytest.raises(PermissionError):
        LF.load_bins([tmp_path / 't12.2022.08.11_sentences.mat'])


def test_a_unit_end_to_end_recovers_the_state(tmp_path, monkeypatch):
    pytest.importorskip('cebra')
    for k in ('OUT', 'CLUSTERS', 'MODELS'):
        monkeypatch.setattr(LF, k, tmp_path / k.lower())
    monkeypatch.setattr(LS, 'UNITS', tmp_path / 'units')
    fit = D.fit_cebra
    monkeypatch.setattr(D, 'fit_cebra', lambda *a, **k: fit(*a, **k, iters=150, every=50))
    d, y = _bins()
    base = dict(target='t1', scheme='session', unit='all')
    assert LF.do_units(d, [FOLD], base, device='cpu') == 3 and LF.do_units(d, [FOLD], base, device='cpu') == 0
    assert LF.do_units(d, [FOLD], base, control='surrogate', seeds=(0,), device='cpu') == 1
    paths = [tmp_path / 'clusters' / f't1_session_all_f0_real_s{s}.npz' for s in range(3)]
    _labels(monkeypatch, d, y)
    LS.score_fold(paths)
    r = json.loads((tmp_path / 'units' / 't1_session_all_f0_real_s1.json').read_text())
    assert r['hard']['bacc'] > 0.9 and r['hard']['n_test'] == 600 and r['seed'] == 1
    with np.load(tmp_path / 'models' / 't1_session_all_f0_real_s0.npz') as m, np.load(paths[0]) as c:       # the kept model is the one used
        import torch
        from sklearn.metrics import pairwise_distances_argmin
        import cebra
        net = cebra.models.init(D.ARCH['model'], num_neurons=12, num_units=D.HP['units'], num_output=D.DIM)
        net.load_state_dict({k[4:]: torch.from_numpy(m[k]) for k in m.files if k.startswith('net.')})
        x = [d['x'][i] for i in LF.runs_of(d, LF.pick(d, FOLD['test']))]
        z = D.embed(net, [(((q - m['mu']) / m['sd'] - m['pca_mean']) @ m['pca_components'].T).astype(np.float32) for q in x], 'cpu')
        assert (pairwise_distances_argmin(np.concatenate(z), m['centres']) == c['c_test']).mean() > 0.999


def test_front_in_place_is_the_plain_formula():
    dec = pytest.importorskip('sklearn.decomposition')
    rng = np.random.default_rng(0)
    xs = [rng.normal(3, 2, (n, 60)).astype(np.float32) for n in (200, 300)]
    keep = [x.copy() for x in xs]
    a = np.concatenate(xs).astype(np.float64)
    mu, sd = a.mean(0), a.std(0)
    p = dec.PCA(n_components=50, svd_solver='randomized', random_state=3).fit((a - mu) / sd)
    tr, _ = D.prepare(xs, [], 3)
    assert all(np.array_equal(t, p.transform((x - mu) / sd).astype(np.float32)) for t, x in zip(tr, xs))
    assert all(np.array_equal(x, k) for x, k in zip(xs, keep))


def test_confidences_are_label_free_and_stay_in_their_run(monkeypatch):
    d, d['true'] = _bins()
    monkeypatch.setattr(sc, 'w9_labels', lambda *a: pytest.fail('labels read'))
    us = [_unit(d, seed=s) for s in range(3)]
    c = LS.confidences(us, 1)
    assert set(c) == {'margin', 'seed', 'stab', 'meanrank'} and all(len(v) == 600 for v in c.values())
    assert set(np.round(3 * c['seed']).astype(int)) <= {1, 2, 3}
    k = np.r_[np.zeros(10), np.ones(10)].astype(int)                                    # a change exactly at a gap costs nothing
    z = np.zeros(20, int)
    assert (LS.run_stability(k, z, z, np.r_[np.arange(10), np.arange(15, 25)]) == 1).all()
    assert LS.run_stability(k, z, z, np.arange(20)).min() < 1


def test_scorer_numbers_and_no_test_label_in_the_fit(monkeypatch):
    d, y = _bins()
    d['true'] = y
    u = _unit(d)
    conf = dict(margin=np.random.default_rng(0).random(600))
    _labels(monkeypatch, d, y)
    a = sc.w9_score_t1(u, conf, 16, 0)
    assert a['hard']['map'] == [0] * 8 + [1] * 8 and a['hard']['bacc'] == pytest.approx(0.9, abs=0.03)
    assert a['prob']['mean_conf'] == pytest.approx(a['prob']['acc'], abs=0.05) and a['prob']['ece'] < 0.05
    assert a['lf']['margin']['auroc'] == pytest.approx(0.5, abs=0.1) and a['prob']['coverage'] > 0.85
    assert a['mi']['state_train'] > 0.2 and a['mi']['session_train'] == pytest.approx(0, abs=1e-9)
    y2 = np.where(d['ses'] == 1, 1 - y, y)                                              # only test labels change
    _labels(monkeypatch, d, y2)
    b = sc.w9_score_t1(u, conf, 16, 0)
    assert all(a['hard'][k] == b['hard'][k] for k in ('map', 'bacc_train')) and all(a['prob'][k] == b['prob'][k] for k in ('T', 'q', 'mean_conf'))
    assert b['hard']['bacc'] == pytest.approx(1 - a['hard']['bacc'])
    y3 = y.copy()
    y3[::3] = 2                                                                         # ambiguous bins leave the score
    _labels(monkeypatch, d, y3)
    assert sc.w9_score_t1(u, conf, 16, 0)['hard']['n_test'] == 400


def test_target_2_uses_the_lift_rule(monkeypatch):
    d, y = _bins()
    d['true'] = y
    _labels(monkeypatch, d, y)
    u = _unit(d)
    assert sc.w9_score_t2(u, 16)['bacc'] == pytest.approx(0.9, abs=0.03)


def test_mutual_information():
    a = np.repeat([0, 1], 50)
    assert sc.mutual_information(a, a) == pytest.approx(np.log(2)) and sc.mutual_information(a, np.tile([0, 1], 50)) == pytest.approx(0)


# ---------------------------------------------------------------- verdicts
def _tables(session=0.86, surrogate=0.55, t2=0.63):
    import pandas as pd
    k = lambda t, s, m, c, v: [dict(target=t, scheme=s, unit='all', fold=f, model=m, control=c, seed=q, bacc=v + 0.01 * (f - 2),  # noqa: E731
                                    mi_state_train=0.3, mi_session_train=0.2) for f in range(5) for q in range(3)]
    d4 = k('t1', 'session', 'label_free', 'real', session) + k('t1', 'session', 'label_free', 'surrogate', surrogate) + k('t2', 'day', 'label_free', 'real', t2)
    d3 = [r for m, v in (('total_activity', 0.754), ('logistic', 0.854), ('gru_bi', 0.969)) for r in k('t1', 'session', m, 'real', v)]
    return pd.DataFrame(d4), pd.DataFrame(d3 + k('t2', 'day', 'total_activity', 'real', 0.606))


@pytest.mark.parametrize('got, holds, second', [(0.86, True, True), (0.84, False, True), (0.80, False, False)])
def test_h2_bars(got, holds, second):
    from scripts import w9_labelfree_summary as S
    r = S.h2(*_tables(session=got), 'session')
    assert (r['holds'], r['secondary']) == (holds, second) and r['main'] == 'gru_bi'
    assert r['bar'] == dict(logistic=pytest.approx(0.804), gru_bi=pytest.approx(0.849))


def test_h3_and_h6_bars():
    from scripts import w9_labelfree_summary as S
    assert S.h3(_tables()[0])['holds'] and not S.h3(_tables(surrogate=0.85)[0])['holds']
    for v, want in ((0.59, (False, False)), (0.63, (True, False)), (0.66, (True, True))):
        r = S.h6(*_tables(t2=v))
        assert (r['holds'], r['secondary']) == want


def test_summary_regenerates_from_the_committed_csv():
    import pandas as pd
    from scripts import w9_labelfree_summary as S
    if not (S.FIG / 'results.csv').exists():
        pytest.skip('Day 4 results not there yet')
    assert S.summary(*S.load(), pd.read_csv(S.RES)) == (S.FIG / 'summary.md').read_text()


def test_features_on_disk_give_the_same_front_and_latents(tmp_path, monkeypatch):
    """The memory-saving route of the session folds: memory-mapped features, z-score and PCA in a child process."""
    pytest.importorskip('sklearn')
    monkeypatch.setattr(LF, 'TMP', tmp_path)
    d, _ = _bins()
    q = dict(d, x=LF.on_disk(d['x'], 'x'))
    rows = {k: LF.pick(d, b) for k, b in LF.roles(FOLD).items()}
    runs = LF.runs_of(d, rows['fit']) + LF.runs_of(d, rows['val'])
    assert all(np.array_equal(s, d['x'][r]) for s, r in zip(LF.slices(q, runs), runs))
    LF.write_fronts(q['x'].filename, [(runs, 3, tmp_path / 'f.npz')])
    f, (mu, sd, pca) = LF.Front(tmp_path / 'f.npz'), D.fit_front([d['x'][r] for r in runs], 3)
    a = (d['x'][:50] - mu) / sd
    assert np.array_equal(f.mu, mu) and np.array_equal(f.sd, sd) and np.array_equal(f.transform(a), pca.transform(a))


# ---------------------------------------------------------------- the 10-bin logistic (reference)
def test_window_rows_are_cebras_windows():
    import torch
    from scripts import w9_window_reference as R
    d, _ = _bins(n_blocks=2)
    W = R.window_rows(d['ses'], d['block'], d['index'])
    x = [d['x'][i] for i in LF.runs_of(d, np.arange(len(d['x'])))]
    s = D.RunSampler(x, torch.Generator())
    pad = np.cumsum([0] + [len(r) + 9 for r in x[:-1]])
    at = torch.from_numpy(np.concatenate([p + np.arange(len(r)) for p, r in zip(pad, x)]))
    assert np.array_equal(s.windows(at).numpy().transpose(0, 2, 1), d['x'][W])


def test_window_logistic_is_sklearns():
    import torch
    lm = pytest.importorskip('sklearn.linear_model')
    from scripts import w9_window_reference as R
    d, y = _bins(n_blocks=2, d=4)
    y = y ^ (np.random.default_rng(0).random(len(y)) < 0.2)
    W, rows = R.window_rows(d['ses'], d['block'], d['index']), np.arange(0, len(y), 2)
    b = R.logistic(torch.from_numpy(d['x']), torch.from_numpy(W), torch.from_numpy(rows), torch.from_numpy(y[rows]), 0.1).numpy()
    m = lm.LogisticRegression(C=0.1, class_weight='balanced', tol=1e-9, max_iter=5000).fit(d['x'][W[rows]].reshape(len(rows), -1).astype(float), y[rows])
    assert np.allclose(b, np.r_[m.coef_[0], m.intercept_], atol=1e-3)
