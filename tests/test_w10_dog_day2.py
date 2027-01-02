"""W10 Day 2: features, labels, baselines and the N400 check of the dog EEG. Synthetic data, except the tests named real."""
import csv
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import w10_dog as G
from scripts import w10_dog_baselines as BL
from scripts import w10_dog_features as FE
from scripts import w10_dog_labels as LA
from scripts import w10_dog_n400 as N4

CH6 = ['F7', 'Fz', 'F8', 'FCz', 'A1', 'Cz']


# ---------------------------------------------------------------- features
def test_stretches_end_at_blanks_and_joins():
    blank = np.zeros(40000, bool)
    blank[10000:10500] = blank[30000:30100] = True
    assert FE.find_stretches(blank, [20000], 500) == [(0, 10000), (10500, 20000), (20000, 30000), (30100, 40000)]
    assert FE.find_stretches(blank, [33000], 500) == [(0, 10000), (10500, 30000), (33000, 40000)]        # 2900 samples: too short
    assert FE.find_stretches(np.ones(9000, bool), [], 500) == []


def test_a_join_is_put_at_the_jump():
    x = np.random.default_rng(0).normal(size=(6, 40000))
    x[:, 21234:] += 500
    assert FE.joins(x, [1000, 30000], [15000, 38000], 500) == [21234]
    assert FE.joins(x, [1000, 17000], [15000, 38000], 500) == [16000]                                    # no room: halfway


def test_real_named_joins_are_used():
    for stem, want in (('6_s1', [(0, 162550), (162550, 298950), (298950, 432450), (432450, 579550)]),
                       ('28_s1', [(0, 304100), (304100, 604700)])):
        p = G.DATA / f'{stem}.vhdr'
        if not p.exists():
            pytest.skip('dog data not downloaded')
        assert FE.clean(p).stretches == want
        x = G.load_eeg(p).x.astype(float)
        for at in FE.JOIN_AT[stem].values():                       # the mains phase breaks here and not at the largest jump
            turn = lambda s: abs(np.angle(np.sum(mains(x[:, s:s + 150], s) * np.conj(mains(x[:, s - 150:s], s - 150)))))      # noqa: E731
            assert turn(at) > 0.6 and turn({298950: 299215, 304100: 303042}[at]) < 0.15


def mains(x, start):
    """50 Hz component of each channel, phase counted from the start of the file."""
    return np.diff(x, axis=1) @ np.exp(-2j * np.pi * 50 * np.arange(start + 1, start + x.shape[1]) / 500)


def test_a_named_join_must_lie_between_its_parts(monkeypatch):
    p, _, on, _ = fake(monkeypatch)
    monkeypatch.setattr(G, '_raw_sound_on', lambda p, *a: np.where(np.arange(len(on)) < 10, on, on - 50))
    monkeypatch.setattr(FE, 'JOIN_AT', {p.stem: {1: int(on[9]) + 1700}})
    assert (int(on[9]) + 1700) in [a for a, _ in FE.clean(p).stretches]
    monkeypatch.setattr(FE, 'JOIN_AT', {p.stem: {1: int(on[10]) + 1}})
    with pytest.raises(ValueError, match='named join'):
        FE.clean(p)


def test_filter_band():
    t = np.arange(60 * 500) / 500
    g = lambda f: np.abs(FE.bandpass(np.sin(2 * np.pi * f * t)[None], 500)[0, 10000:20000]).max()        # noqa: E731
    assert g(10) == pytest.approx(1, abs=0.01) and g(70) < 0.05 and g(0.02) < 0.05
    assert np.isfinite(FE.bandpass(np.ones((1, 5000)), 500)).all()


def fake(monkeypatch, n=60000, fs=500.0, blank=(20000, 20600), dog=21):
    """A recording in memory. Returns (path, raw EEG, onsets, offsets)."""
    rng = np.random.default_rng(1)
    x = np.cumsum(rng.normal(size=(6, n)), 1).astype(np.float32)
    x[:, blank[0]:blank[1]] = 0
    on = np.arange(3000, n - 3000, 3000)
    off = on + 1000
    off[2] = G.MISSING
    monkeypatch.setattr(G, 'load_eeg', lambda p: SimpleNamespace(x=x, channels=CH6, fs=fs))
    for name, v in dict(sound_on=on, _raw_sound_on=on, sound_off=off).items():
        monkeypatch.setattr(G, name, lambda p, *a, v=v: v)
    return G.DATA / f'{dog}_s9.vhdr', x, on, off


def test_clean_filters_and_scales_each_stretch_alone(monkeypatch):
    p, x, *_ = fake(monkeypatch)
    a = FE.clean(p)
    assert a.stretches == [(0, 20000), (20600, 60000)] and a.channels == ['F7', 'Fz', 'F8', 'A1', 'Cz']
    assert np.isnan(a.z[:, 20000:20600]).all() and a.bad[20000:20600].all() and not a.bad[:20000].any()
    for s, e in a.stretches:
        assert np.allclose(a.z[:, s:e].mean(1), 0, atol=1e-3) and np.allclose(a.z[:, s:e].std(1), 1, atol=1e-3)
    x[:, 20600:] = 7 * x[:, 20600:] + 300                          # the second stretch cannot reach the first
    b = FE.clean(p)
    assert np.array_equal(a.z[:, :20000], b.z[:, :20000]) and np.array_equal(a.uv[:, :20000], b.uv[:, :20000])


def test_clip_is_in_z_and_not_in_uv(monkeypatch):
    p, x, *_ = fake(monkeypatch)
    x *= 20
    c = FE.clean(p)
    assert np.nanmax(np.abs(c.uv)) > 110 and (c.clipped > 0.1).all()
    top = (c.z[0, :20000] == c.z[0, :20000].max()).mean()
    assert top > 0.02                                              # many samples sit at the clip


def test_saturated_samples_stay_out_of_the_mean_and_sd_only(monkeypatch):
    p, x, *_ = fake(monkeypatch)
    x[1, 5000:9000] = 551000                                       # one kept channel at the limit, first stretch
    sat = np.zeros(60000, bool)
    sat[5000:9000] = True
    a, b = FE.clean(p), FE.clean(p, skip_saturated=False)
    good = np.r_[0:5000, 9000:20000]
    assert np.allclose(a.z[:, good].mean(1), 0, atol=1e-3) and np.allclose(a.z[:, good].std(1), 1, atol=1e-3)
    assert np.allclose(b.z[:, :20000].mean(1), 0, atol=1e-3) and not np.allclose(a.z[:, :20000], b.z[:, :20000], atol=1e-2)
    assert np.isfinite(a.z[:, sat]).all() and not a.bad[sat].any() and np.array_equal(a.bad, b.bad)                # nothing is dropped
    assert np.array_equal(a.z[:, 20600:], b.z[:, 20600:]) and np.array_equal(a.uv, b.uv, equal_nan=True)
    assert FE.trainable(a).all() and FE.session_features(p, a)['train60'].all()
    x[1, 1000:20000] = 551000                                      # 2 s of other samples left: all are used, none for training
    c = FE.clean(p)
    d = FE.session_features(p, c)
    assert c.unsaturated == [1000, 39400] and FE.trainable(c).tolist() == [False, True]
    assert np.array_equal(d['train60'], d['stretch60'] == 1) and FE.trainable(FE.clean(p, skip_saturated=False)).tolist() == [False, True]
    assert np.array_equal(FE.clean(p).z, FE.clean(p, skip_saturated=False).z, equal_nan=True)
    x[3, 5000:9000], x[1, 1000:20000] = 551000, 0                   # FCz is not a kept channel
    assert np.array_equal(FE.clean(p).z, FE.clean(p, skip_saturated=False).z, equal_nan=True)


def test_windows_bins_and_surrogate(monkeypatch):
    p, x, on, off = fake(monkeypatch)
    c = FE.clean(p)
    d = FE.session_features(p, c)
    assert d['x60'].shape[1] == 5 and d['uv20'].shape[1] == 6 and d['width60'] == 30
    i = 100
    assert np.allclose(d['x60'][i], c.z[:, d['start60'][i]:d['start60'][i] + 30].mean(1), atol=1e-5)
    assert not ((d['start60'] + 30 > 20000) & (d['start60'] < 20600)).any()
    late, early = d['win_late'], d['win_early']
    assert late.shape == (len(on), 10, 5) and np.isnan(late[2]).all() and np.isfinite(early[2]).all()
    assert np.allclose(late[0, -1], c.z[:, off[0] - 50:off[0]].mean(1), atol=1e-5)
    assert np.allclose(early[0, 0], c.z[:, on[0]:on[0] + 50].mean(1), atol=1e-5)
    hit = (on < 20600) & (on + 500 > 20000)
    assert np.isnan(early[hit]).all()
    z = FE.rolled(c, np.random.default_rng(0))
    for s, e in c.stretches:
        assert np.array_equal(np.sort(z[:, s:e], 1), np.sort(c.z[:, s:e], 1)) and not np.array_equal(z[:, s:e], c.z[:, s:e])


def test_fresh_dogs_are_never_built():
    for dog in (9, 10, 13, 15, 19):
        with pytest.raises(PermissionError):
            FE.clean(G.DATA / f'{dog}_s1.vhdr')
    assert not {'9', '10', '13', '15', '19'} & set(FE.dog_table(FE.DOGS))


# ---------------------------------------------------------------- labels
def test_hearing_mask():
    start = np.arange(0, 10000, 30)
    on, off = np.array([2000, 5000, 8000]), np.array([3000, 7000, G.MISSING])
    y, short = LA.hearing_mask(start, 30, on, off, np.array([0, 3500, 7500]), 500)
    at = lambda v: set(start[y == v])                              # noqa: E731
    assert at(LA.HEARING) == {s for s in start if 2050 <= s <= 2970 or 5050 <= s <= 6970}
    assert at(LA.SILENCE) == {s for s in start if 950 <= s <= 1920 or 3500 <= s <= 4920}                 # the second is cut at 3500
    assert at(LA.AMBIGUOUS) == {s for s in start if (s < 2050 and s + 30 > 1950) or (s < 5050 and s + 30 > 4950)}
    assert short.tolist() == [False, True, False] and (y[start > 7000] == LA.NONE).all()


def test_sound_seconds():
    v = LA.sound_seconds(np.array([500, 900]), np.array([1500, G.MISSING]), 500)
    assert v[0] == 2 and np.isnan(v[1])


def test_the_authors_drop_rule():
    e = np.zeros((6, 600))
    assert LA.authors_keep(e)
    one = e.copy()
    one[3, 10] = 111                                               # FCz counts too
    assert not LA.authors_keep(one)
    step = e.copy()
    step[0, 300:310], step[0, 340:345] = 70, -70
    assert not LA.authors_keep(step)                               # 140 within 51 samples
    far = e.copy()
    far[0, 300:310], far[0, 360:370] = 70, -70
    assert LA.authors_keep(far)
    late = e.copy()
    late[0, 480:485], late[0, 500:505] = 70, -70
    assert LA.authors_keep(late)                                   # their loop stops at start 400


def test_object_epochs():
    uv = np.random.default_rng(0).normal(size=(6, 5000)) + np.arange(5000)
    c = FE.Clean(uv, uv, np.zeros(5000, bool), [(0, 2000), (2000, 5000)], CH6, CH6, np.zeros(6), 500)
    e = LA.object_epochs(c, np.array([1000, 1800, G.MISSING, 2100]))
    assert np.isfinite(e).all((1, 2)).tolist() == [True, False, False, True]
    assert np.allclose(e[0][:, :101].mean(1), 0) and np.abs(e[0]).max() < 8                              # the trend is gone


def test_committed_class_counts():
    with open(G.ROOT / 'results' / 'w10' / 'labels' / 'class_counts.csv') as f:
        rows = [{k: int(v) for k, v in r.items() if k != 'session'} for r in csv.DictReader(f)]
    assert len(rows) == 61 and {str(r['dog']) for r in rows} == set(FE.dog_table(FE.DOGS))
    for r in rows:
        assert sum(r[f't2_late_word{w}'] for w in range(1, 6)) == r['t2_late'] <= r['sounds']
        assert r['t3_match_kept'] <= r['t3_match'] and r['t3_mismatch_kept'] <= r['t3_mismatch']
    assert sum(r['t2_late'] for r in rows) == 3279
    assert [sum(r[k] for r in rows) for k in ('t1_silence', 't1_hearing', 't1_ambiguous')] == [144128, 142577, 14162]
    kept = {}
    for r in rows:
        a, b = kept.get(r['dog'], (0, 0))
        kept[r['dog']] = a + r['t3_match_kept'], b + r['t3_mismatch_kept']
    enough = sorted(d for d, v in kept.items() if min(v) >= N4.MIN_TRIALS)
    assert enough == [0, 1, 2, 5, 7, 8, 12, 16, 20, 21, 22, 23, 25, 26, 27, 28]
    brief, = (G.ROOT / 'progress' / 'week10').glob('T21_dog_brief*.md')                # the draft, or the locked brief
    assert f'{len(enough)} of 22 have' in brief.read_text()


def test_committed_clipped_share():
    with open(G.ROOT / 'results' / 'w10' / 'features' / 'clipped_share.csv') as f:
        rows = {r['dog']: r for r in csv.DictReader(f)}
    table = FE.dog_table(FE.DOGS)
    assert set(rows) == set(table)
    for dog, r in rows.items():
        assert {c for c in ('F7', 'Fz', 'F8', 'A1', 'Cz') if r[c]} == set(table[dog]['channels'])
        assert all(0 <= float(r[c]) <= 1 for c in table[dog]['channels'])


# ---------------------------------------------------------------- the real pipeline on one real session
def test_real_pipeline_calls_every_step(monkeypatch):
    p = G.DATA / '0_s2.vhdr'                                       # 28 % blank
    if not p.exists():
        pytest.skip('dog data not downloaded')
    calls = {k: [] for k in ('blank_samples', 'bandpass', 'clear', 'zscore')}

    def spy(mod, name):
        real = getattr(mod, name)

        def f(*a, **k):
            r = real(*a, **k)
            calls[name].append((a, r))
            return r
        monkeypatch.setattr(mod, name, f)
    for mod, name in ((G, 'blank_samples'), (FE, 'bandpass'), (G, 'clear'), (G, 'zscore')):
        spy(mod, name)
    d = FE.session_features(p)
    (args, blank), = calls['blank_samples']
    assert args[0].shape[0] == 6 and blank.mean() > 0.2
    c_len = [a[0].shape[1] for a, _ in calls['bandpass']]
    assert len(c_len) == len(calls['zscore']) == d['stretch60'].max() + 1 > 1 and sum(c_len) <= (~blank).sum()
    assert [a[0].shape[1] for a, _ in calls['zscore']] == c_len                                          # one z-score per stretch
    assert all(np.abs(a[0]).max() <= FE.CLIP_UV for a, _ in calls['zscore'])
    assert len(calls['clear']) >= np.isfinite(d['win_late'][:, 0, 0]).sum() >= 20
    w = int(d['width60'])
    assert not blank[d['start60'][:, None] + np.arange(w)].any() and np.isfinite(d['x60']).all()
    assert np.abs(d['x60'].mean(0)).max() < 0.05


OPENED = []


def test_real_feature_build_opens_no_label_file():
    import sys
    p = G.DATA / '28_s3.vhdr'
    if not p.exists():
        pytest.skip('dog data not downloaded')
    seen = []
    if not OPENED:                                                 # an audit hook cannot be removed, so there is one and it can be off
        OPENED.append(None)
        sys.addaudithook(lambda name, a: OPENED[0].append(str(a[0])) if name == 'open' and OPENED[0] is not None else None)
    OPENED[0] = seen
    try:
        FE.session_features(p)
        files = list(seen)
        if LA.LAB.exists() and (LA.LAB / '28_s3.npz').exists():
            LA.load('28_s3')                                       # the hook does see a label file
            assert any('labels' in f for f in seen[len(files):])
    finally:
        OPENED[0] = None
    assert any('28_s3.eeg' in f for f in files) and not any('labels' in f or 'class_counts' in f for f in files)


def test_real_stretches_left_out_of_label_free_training():
    """The four named in the brief, and no other."""
    files = FE.development_files()
    if not files or not all(FE.feature_path(p.stem).exists() for p in files):
        pytest.skip('features not built')
    found, bins = {}, 0
    for p in files:
        with np.load(FE.feature_path(p.stem)) as d:
            bins += len(d['train60'])
            for k in np.unique(d['stretch60'][~d['train60']]):
                mine = d['stretch60'] == k
                assert not d['train60'][mine].any()
                found[p.stem, int(d['start60'][mine][0])] = int(mine.sum())
    assert found == {('2_s9', 801102): 16798, ('24_s3', 257750): 265, ('24_s4', 5950): 228, ('24_s4', 16360): 4895}
    assert (sum(found.values()), bins) == (22186, 896149)


def test_real_labels_line_up():
    stems = [p.stem for p in FE.development_files() if FE.feature_path(p.stem).exists() and (LA.LAB / f'{p.stem}.npz').exists()]
    if not stems:
        pytest.skip('features not built')
    for dog, e in FE.dog_table(FE.DOGS).items():
        for target in ('t1', 't2'):
            if target.upper() not in e or not all(s in stems for s in e['sessions']):
                continue
            d = BL.load_dog(dog, target)
            hit = np.zeros(len(d.y), int)
            for tr, te in BL.fold_masks(d, e[target.upper()]):
                hit += te
                assert set(d.y[tr & d.scored]) == set(range(d.k)) and (te & d.scored).any(), (dog, target)
            assert (hit[d.scored] == 1).all(), (dog, target)       # every scored row is tested exactly once
            assert np.isfinite(d.X[d.scored]).all() and np.isfinite(d.extra[d.scored]).all()
            s = BL.shifted(d, 0)
            assert not np.array_equal(s.y, d.y) and np.array_equal(np.bincount(s.y + 1), np.bincount(d.y + 1))


# ---------------------------------------------------------------- baselines, synthetic
def t1_data(gain=1.0, seed=0, sounds=24):
    """Two sessions. Each sound: 20 silent bins, 3 ambiguous, 20 hearing bins, 7 without a class."""
    rng = np.random.default_rng(seed)
    one = np.r_[np.zeros(20), np.full(3, 2), np.ones(20), np.full(7, -1)].astype(int)
    y = np.tile(one, 2 * sounds)
    pos, ses = np.tile(np.repeat(np.arange(sounds), 50), 2), np.repeat([0, 1], 50 * sounds)
    X = rng.normal(size=(len(y), 5)) + gain * (y == 1)[:, None] * np.array([1, -1, 1, 0, 0])
    return BL.Data(X, y, ses, pos, ses * 1000, np.tile(np.arange(50) * 0.06, 2 * sounds), ['21_s1', '21_s2'],
                   ['F7', 'Fz', 'F8', 'A1', 'Cz'], 't1')


def t2_data(gain=1.0, seed=0, n=60, lengths=3):
    rng = np.random.default_rng(seed)
    y = np.concatenate([rng.permutation(np.arange(n) % 5) for _ in range(2)])
    X = rng.normal(size=(2 * n, 10, 5))
    X[np.arange(2 * n), 4, y] += 4 * gain
    table = np.random.default_rng(9).uniform(1, 5, (5, lengths))
    return BL.Data(X, y, np.repeat([0, 1], n), np.tile(np.arange(n), 2), np.repeat([0, 1], n), table[y, rng.integers(lengths, size=2 * n)],
                   ['21_s1', '21_s2'], ['F7', 'Fz', 'F8', 'A1', 'Cz'], 't2')


SESSIONS = dict(scheme='leave-session-out', folds=[dict(test='21_s1'), dict(test='21_s2')])


def test_softmax_fit_has_zero_gradient_and_matches_sklearn():
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(120, 6)), rng.integers(0, 3, 120)
    X[:, 0] += y
    W, b = BL.softmax_fit(X, y, 3, 0.1)
    w = BL.weights(y, 3)[y][:, None]
    P = np.exp(X @ W.T + b)
    R = (P / P.sum(1, keepdims=True) - np.eye(3)[y]) * w
    assert np.abs(0.1 * R.T @ X + W).max() < 1e-3 and np.abs(R.sum(0)).max() < 1e-2
    sk = pytest.importorskip('sklearn.linear_model').LogisticRegression(C=0.1, class_weight='balanced', max_iter=5000, tol=1e-8).fit(X, y)
    assert np.allclose(W, sk.coef_, atol=1e-3)


def test_t1_baselines_find_a_planted_signal_and_the_controls_do_not():
    d = t1_data()
    s = {m: BL.evaluate(d, SESSIONS, m)['bacc'] for m in ('majority', 'activity', 'time', 'f7f8', 'logistic')}
    assert s['majority'] == 0.5 and s['activity'] > 0.6 and s['time'] == 1.0 and 0.7 < s['f7f8'] < s['logistic']
    assert abs(np.mean([BL.evaluate(BL.surrogate(d, i), SESSIONS, 'logistic')['bacc'] for i in range(3)]) - 0.5) < 0.06
    assert abs(np.mean([BL.evaluate(BL.shifted(t1_data(0), i), SESSIONS, 'logistic')['bacc'] for i in range(3)]) - 0.5) < 0.05
    assert BL.evaluate(t1_data(0), SESSIONS, 'logistic')['bacc'] == pytest.approx(0.5, abs=0.05)
    none = t1_data()
    none.channels = ['a', 'Fz', 'b', 'A1', 'Cz']
    assert BL.evaluate(none, SESSIONS, 'f7f8') is None


def test_t1_shift_is_at_least_a_whole_trial():
    d = t1_data()
    d.y = np.arange(len(d.y))                                      # tags that show where each label went
    d.y[:] = np.r_[np.arange(1200), np.arange(1200)]
    for seed in range(20):
        y = BL.shifted(d, seed).y
        for g in (0, 1000):
            i = np.flatnonzero(d.group == g)
            lag = (np.arange(1200) - y[i]) % 1200
            assert len(set(lag)) == 1 and 50 <= lag[0] <= 1150


def test_a_regular_trial_pace_gives_shifts_in_phase():
    """Trials at a fixed pace (50 bins), one session: most shifts stay predictable from the signal. Irregular pauses cure it."""
    def one_session(pause):
        d = t1_data(3, sounds=60)
        keep = d.ses == 0
        d = BL.Data(d.X[keep], d.y[keep], d.ses[keep], d.pos[keep], d.group[keep], d.extra[keep], ['21_s1'], d.channels, 't1')
        n = np.random.default_rng(5).integers(0, pause + 1, 60)
        i = np.concatenate([np.r_[50 * k:50 * k + 50, np.full(n[k], 50 * k + 49)] for k in range(60)])      # more bins without a class
        q = BL.replace(d, X=d.X[i], y=d.y[i], ses=d.ses[i], pos=d.pos[i], group=d.group[i], extra=d.extra[i])
        q.X[q.y == -1] = np.random.default_rng(6).normal(size=(int((q.y == -1).sum()), 5))
        return q
    plan = dict(scheme='leave-block-out', folds=[dict(test=[12 * k, 12 * k + 12]) for k in range(5)])
    d = one_session(0)
    assert BL.evaluate(d, plan, 'logistic')['bacc'] > 0.9
    s, lag = [], []
    for seed in BL.SHIFTS:
        q = BL.shifted(d, seed)
        s.append(BL.evaluate(q, plan, 'logistic')['bacc'])
        lag.append(next(k for k in range(50) if np.array_equal(np.roll(d.y, k), q.y)))
    s, off = np.array(s), np.minimum(lag, 50 - np.array(lag))      # bins away from being in phase
    assert (off <= 6).any() and s[off <= 6].min() > 0.75           # in phase: far above chance although the labels are shifted
    assert np.ptp(s) > 0.2 and abs(s.mean() - 0.5) > 0.03          # one shift, or this dog alone, would mislead
    r = np.array([BL.evaluate(BL.shifted(one_session(50), k), plan, 'logistic')['bacc'] for k in BL.SHIFTS])
    assert abs(r.mean() - 0.5) < abs(s.mean() - 0.5)


def test_hd1_uses_ten_shifts_and_the_median_over_dogs():
    def dog(real, shifts):
        return [dict(model='logistic', control='real', bacc=real), dict(model='f7f8', control='shift', bacc=0.9),
                *[dict(model='logistic', control='shift', bacc=v) for v in shifts]]
    flat, odd = [0.49, 0.51] * 5, [0.9, 0.7] * 5
    r = BL.hd1({1: dog(0.8, flat), 2: dog(0.75, flat), 3: dog(0.72, odd)})
    assert r['passed'] and r['shift'] == pytest.approx(0.5) and r['dogs'][3]['shift_max'] == 0.9 and r['dogs'][3]['shift_sd'] > 0.1
    assert not BL.hd1({1: dog(0.8, flat), 2: dog(0.75, odd), 3: dog(0.72, odd)})['control_ok']
    assert not BL.hd1({1: dog(0.6, flat)})['passed'] and BL.hd1({1: dog(0.6, flat)})['control_ok']
    with pytest.raises(ValueError, match='9 shifts'):
        BL.hd1({1: dog(0.8, flat[:9])})


def test_t2_baselines_find_a_planted_word_and_the_controls_do_not():
    d = t2_data()
    s = {m: BL.evaluate(d, SESSIONS, m)['bacc'] for m in ('majority', 'length', 'length_nn', 'logistic')}
    assert s['majority'] == pytest.approx(0.2) and s['logistic'] > 0.7 and s['length_nn'] == 1.0 > s['length']
    ctl = [BL.evaluate(BL.shifted(d, i), SESSIONS, 'logistic')['bacc'] for i in range(6)]
    assert abs(np.mean(ctl) - 0.2) < 0.06
    p, real, null = BL.permutation_p(d, SESSIONS, 19)
    assert p == 0.05 and real == s['logistic'] and len(null) == 19
    assert BL.permutation_p(t2_data(0), SESSIONS, 19)[0] > 0.05


def test_hd3_needs_both_conditions():
    assert BL.counts_for_hd3(0.01, 0.35, 0.30, 0.2) and BL.counts_for_hd3(0.01, 0.35, 0.2, 0.30)
    assert not BL.counts_for_hd3(0.01, 0.34, 0.30, 0.2) and not BL.counts_for_hd3(0.01, 0.34, 0.2, 0.30)          # the better one
    assert not BL.counts_for_hd3(0.05, 0.9, 0.2, 0.2)
    row = lambda m, v, c='real': dict(model=m, bacc=v, control=c)  # noqa: E731
    rows = [row('logistic', 0.5), row('logistic', 0.9, 'shift'), row('bigru', 0.99), row('length', 0.3), row('length_nn', 0.48)]
    r = BL.hd3(rows, 0.01)
    assert r['ceiling'] == 0.5 and r['baseline_e'] == 0.48 and not r['counts']
    rows[-1]['bacc'] = 0.45
    assert BL.hd3(rows, 0.01)['counts']


def test_folds_keep_sounds_whole_and_inner_blocks_are_contiguous():
    d = t1_data()
    plan = dict(scheme='leave-block-out', folds=[dict(test=[0, 6]), dict(test=[6, 24])])
    for tr, te in BL.fold_masks(d, plan):
        assert not set(zip(d.ses[tr], d.pos[tr])) & set(zip(d.ses[te], d.pos[te]))
    rows = np.flatnonzero(d.scored)
    b = BL.inner_blocks(d, rows)
    for s in (0, 1):
        q = b[d.ses[rows] == s]
        assert (np.diff(q) >= 0).all() and set(q) == {0, 1, 2, 3}


def test_bigru_windows_never_cross_a_gap():
    rows, group = np.r_[0:10, 15:40], np.r_[np.zeros(25), np.ones(15)]
    w = BL.sequences(rows, group, 8)
    assert sorted(w[w >= 0]) == rows.tolist()
    for q in w:
        q = q[q >= 0]
        assert (np.diff(q) == 1).all() and len(set(group[q])) == 1


@pytest.mark.parametrize('target', ['t1', 't2'])
def test_bigru_learns_a_planted_signal(monkeypatch, target):
    pytest.importorskip('torch')
    from scripts import w5_hidden_state_ceiling as cz
    monkeypatch.setattr('torch.cuda.is_available', lambda: False)
    monkeypatch.setitem(cz.GRID, 'gru_bi', [h for h in cz.GRID['gru_bi'] if h['front'] == 'full'][:1])
    monkeypatch.setattr(cz, 'MAX_EP', 12 if target == 't1' else 40)
    monkeypatch.setattr(BL, 'BATCH', 4)
    d = t1_data(2, sounds=12) if target == 't1' else t2_data(2)
    tr, te = BL.fold_masks(d, SESSIONS)[0]
    p, rows, info = BL.fit_predict(d, 'bigru', tr, te)
    assert BL.bacc(d.y[rows], p, d.k) > (0.85 if target == 't1' else 0.6) and info['epochs'] >= 1


def test_run_lists_every_model_and_control(monkeypatch):
    monkeypatch.setattr(BL, 'evaluate', lambda d, plan, m, seed=0: dict(bacc=0.5, recall=[], folds=[]))
    rows = BL.run(t1_data(), SESSIONS, log=lambda m: None)
    got = {(r['model'], r['control'], r['seed']) for r in rows}
    assert {(m, 'real', 0) for m in BL.MODELS['t1']} <= got and {('logistic', c, s) for c in ('shift', 'surrogate') for s in (0, 1, 2)} <= got
    assert sorted(s for m, c, s in got if (m, c) == ('logistic', 'shift')) == list(range(10))


# ---------------------------------------------------------------- lock
def test_no_run_before_the_lock(tmp_path, monkeypatch):
    b = tmp_path / 'T21_dog_brief.md'
    with pytest.raises(SystemExit, match='not locked'):
        BL.require_lock(b)
    b.write_text('# T21 brief, DRAFT\n\n## Question\n')
    with pytest.raises(SystemExit, match='not locked'):
        BL.require_lock(b)
    b.write_text('# T21 brief\nLocked.\n\n## Question\n')
    BL.require_lock(b)
    monkeypatch.setattr(BL, 'BRIEF', tmp_path / 'none.md')
    monkeypatch.setattr(BL, 'OUT', tmp_path / 'out')
    monkeypatch.setattr('sys.argv', ['x', '--target', 't1', '--dog', '21'])
    for main in (BL.main, N4.main):
        with pytest.raises(SystemExit, match='not locked'):
            main()
    assert not (tmp_path / 'out').exists()


# ---------------------------------------------------------------- N400 check
def test_n400_difference_needs_five_trials_of_each_kind():
    fz, match, keep = np.zeros((12, 60)), np.tile([0, 1], 6), np.ones(12, bool)
    fz[match == 0] = -2
    assert np.allclose(N4.difference(fz, match, keep), -2)
    keep[:4] = False
    assert N4.difference(fz, match, keep) is None


def test_cluster_mass():
    assert N4.clusters(np.array([0, 3, 4, -3, 0, 3.]), 2) == [(1, 3, 7.0), (3, 4, -3.0), (5, 6, 3.0)]


def test_n400_window_and_direction():
    rng = np.random.default_rng(0)
    w = {str(i): rng.normal(size=60) for i in range(12)}
    for v in w.values():
        v[25:35] -= 2                                              # 0.3 to 0.5 s
    r = N4.check(w)
    best = max(r['clusters'], key=lambda c: abs(c['mass']))
    assert r['significant'] and best['direction'] == 'mismatch more negative'
    assert best['from_s'] == pytest.approx(0.3, abs=0.03) and best['to_s'] == pytest.approx(0.5, abs=0.03)
    outside = {k: np.where(np.arange(60) < 20, 9.0, 0) + rng.normal(size=60) for k in w}
    assert abs(N4.check(outside)['mean_uv']) < 1


def test_n400_false_alarms_are_rare():
    rng = np.random.default_rng(3)
    hits = 0
    for _ in range(100):
        found, _ = N4.cluster_test(rng.normal(size=(10, 20)), n_perm=200)
        hits += any(c['p'] < 0.05 for c in found)
    assert hits <= 12
