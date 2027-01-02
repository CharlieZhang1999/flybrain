"""W9 Willett loader: shapes on synthetic files built like the deposit, and label isolation.
No recording is needed; the one test on real files skips when data/willett/ is absent."""
import ast
import hashlib
import inspect
import io
import os
import subprocess
import sys
import tarfile
import textwrap
import urllib.error

import numpy as np
import pytest
import scipy.io

from scripts import w9_willett as W
from scripts import w9_willett_fetch as F
from scripts import w9_willett_voice as V

LABEL_VARS = {*W.TIMING_KEYS, *W.TEXT_KEYS, *W.CUE_KEYS, *W.OTHER_LABEL_KEYS,
              'decoderOutput', 'ngramPartialOutput', 'ngramFinalOutput'}
LABEL_FREE = [W.session_files, W._present, W._read, W._blocks, W.load_neural, W.rebin, W.segments]


def _cells(items):
    a = np.empty((1, len(items)), object)
    for i, v in enumerate(items):
        a[0, i] = v
    return a


@pytest.fixture
def continuous(tmp_path):
    """Two blocks of 600 and 400 bins, three trials: 50-bin delay, then a go epoch."""
    rng = np.random.default_rng(0)
    n = 1000
    d = {f: rng.poisson(1, (n, 256)).astype(np.uint8) for f in ('tx1', 'tx2')}
    d['spikePow'] = rng.random((n, 256)).astype(np.float32)
    d['blockNum'] = np.r_[np.full(600, 3), np.full(400, 5)][:, None]
    d['goTrialEpochs'] = np.array([[101, 200], [351, 580], [701, 850]])        # MATLAB: first bin 1, last included
    d['delayTrialEpochs'] = np.array([[51, 100], [301, 350], [651, 700]])
    d['trialState'] = np.full((n, 1), W.AFTER, float)
    for k, code in (('delayTrialEpochs', W.DELAY), ('goTrialEpochs', W.SPEECH)):
        for a, b in d[k]:
            d['trialState'][a - 1:b] = code
    d['sentences'] = _cells(['first one', 'second one', 'third one']).T
    p = tmp_path / 't12.2022.01.01.mat'
    scipy.io.savemat(p, d)
    return p, d


@pytest.fixture
def competition(tmp_path):
    rng = np.random.default_rng(1)
    lens = (120, 90)
    d = {f: _cells([rng.poisson(1, (n, 256)).astype(np.uint8) for n in lens]) for f in ('tx1', 'tx2')}
    d['spikePow'] = _cells([rng.random((n, 256)).astype(np.float32) for n in lens])
    d['blockIdx'] = np.array([[1], [2]])
    d['sentenceText'] = np.array(['short', 'a longer sentence'])
    p = tmp_path / 't12.2022.01.02.mat'
    scipy.io.savemat(p, d)
    return p, d


# ---------------------------------------------------------------- shapes
def test_continuous_shapes_timing_and_text(continuous):
    p, d = continuous
    tr = list(W.iter_trials(p, ('tx2', 'spikePow'), post_s=1.0))
    assert [t.x.shape for t in tr] == [(200, 256), (300, 256), (250, 256)]     # 2nd is clipped at the block end
    assert [t.block for t in tr] == [3, 3, 5] and all(t.go_bin == 50 for t in tr)
    assert [t.text for t in tr] == ['first one', 'second one', 'third one']
    t = tr[2]
    assert np.array_equal(t.x[:, :128], d['tx2'][650:900, :128])
    assert np.allclose(t.x[:, 128:], d['spikePow'][650:900, :128])
    assert (t.phase[:50] == W.DELAY).all() and (t.phase[50:200] == W.SPEECH).all() and (t.phase[200:] == W.AFTER).all()
    assert t.timing == dict(go=(700, 850), delay=(650, 700))


def test_competition_shapes(competition):
    p, d = competition
    tr = list(W.iter_trials(p, ('tx1', 'spikePow'), area='all'))
    assert [t.x.shape for t in tr] == [(120, 512), (90, 512)]
    assert [t.text for t in tr] == ['short', 'a longer sentence'] and [t.block for t in tr] == [1, 2]
    assert all(t.phase is None and t.go_bin is None for t in tr)
    assert np.array_equal(tr[1].x[:, :256], d['tx1'][0, 1])


def test_withheld_sentences_are_none(competition, tmp_path):
    p, d = competition
    q = tmp_path / 'held.mat'
    scipy.io.savemat(q, {**d, 'sentenceText': np.array(['HELD OUT', 'HELD OUT'])})
    assert W.trial_labels(q) == [None, None] and [t.text for t in W.iter_trials(q)] == [None, None]


def test_area_44_is_the_last_128_columns(continuous):
    p, d = continuous
    nd = W.load_neural(p, ('tx2',), area='44')
    assert np.array_equal(np.concatenate(nd.x), d['tx2'][:, 128:])


def test_segments_stay_inside_blocks(continuous):
    p, d = continuous
    s, at = W.segments(W.load_neural(p, ('tx2',)), seconds=2.0)
    assert s.shape == (10, 100, 128) and at.tolist() == [0, 100, 200, 300, 400, 500, 600, 700, 800, 900]
    s, at = W.segments(W.load_neural(p, ('tx2',)), seconds=5.0)
    assert at.tolist() == [0, 250, 600]                                        # none crosses bin 600
    assert np.array_equal(s[2], d['tx2'][600:850, :128])


def test_rebin():
    x = np.arange(14.0).reshape(7, 2)
    assert W.rebin(x, 3).tolist() == [[6, 9], [24, 27]] and W.rebin(x, 3, 'mean').tolist() == [[2, 3], [8, 9]]


def test_word_cues_are_named_from_the_cue_list(tmp_path):
    p = tmp_path / 'w.mat'
    scipy.io.savemat(p, dict(trialCues=np.array([[2], [1], [2]]), cueList=_cells(['rest', 'bah'])))
    assert W.trial_labels(p) == ['bah', 'rest', 'bah']
    scipy.io.savemat(p, dict(trialCues=np.array([[0], [1]]), cueList=_cells(['rest', 'bah'])))
    with pytest.raises(ValueError, match='1-based'):
        W.trial_labels(p)


@pytest.mark.parametrize('value', ['', 'elsewhere'])
def test_data_folder_from_the_environment(value, tmp_path):
    want = tmp_path / value if value else W.ROOT / 'data' / 'willett'
    out = subprocess.run([sys.executable, '-c', 'from scripts import w9_willett as W, w9_willett_fetch as F\n'
                          'print(W.DATA.parent, F.DATA, sep="|")'], cwd=W.ROOT, capture_output=True, text=True, check=True,
                         env={**os.environ, 'FLYBRAIN_WILLETT_DIR': str(want) if value else ''}).stdout
    assert out.strip() == f'{want}|{want}'


def test_voice_times():
    env = np.zeros(200)
    env[100:103] = 9                                     # blip at the cue, skipped
    env[130:180] = 10                                    # sound from 0.6 s after the cue, 20 bins before the button
    assert V.voice_times(env, (0, 100), (100, 200)) == pytest.approx((0.6, 0.4))
    assert V.voice_times(np.zeros(200), (0, 100), (100, 200)) is None


# ---------------------------------------------------------------- label isolation
def _code_only(fn):
    tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
    for node in ast.walk(tree):
        body = getattr(node, 'body', None)
        if isinstance(body, list) and body and isinstance(body[0], ast.Expr) \
                and isinstance(getattr(body[0], 'value', None), ast.Constant) and isinstance(body[0].value.value, str):
            node.body = body[1:] or [ast.Pass()]
    return ast.unparse(tree)


def test_label_free_code_has_no_label_access():
    for fn in LABEL_FREE:
        src = _code_only(fn)
        for bad in ('trial_labels', 'trial_timing', 'task_state', 'audio_envelope', 'iter_trials', 'TIMING_KEYS',
                    'TEXT_KEYS', 'CUE_KEYS', 'LABEL_KEYS', *LABEL_VARS):
            assert bad not in src, (fn.__name__, bad)


@pytest.mark.parametrize('kind', ['continuous', 'competition'])
def test_label_free_path_never_reads_label_variables(kind, request, monkeypatch):
    p, _ = request.getfixturevalue(kind)
    real, read = scipy.io.loadmat, []

    def spy(path, variable_names=None, **k):
        assert variable_names is not None, 'whole file read'
        assert not LABEL_VARS & set(variable_names), f'labels read: {variable_names}'
        read.extend(variable_names)
        return real(path, variable_names=variable_names, **k)
    monkeypatch.setattr(scipy.io, 'loadmat', spy)
    W.segments(W.load_neural(p, ('tx2', 'spikePow')), seconds=1.0)
    assert {'tx2', 'spikePow'} < set(read)
    with pytest.raises(AssertionError, match='labels read'):                   # the spy does catch the label side
        W.trial_labels(p)


def test_changing_labels_and_timing_leaves_label_free_output_unchanged(continuous, tmp_path):
    p, d = continuous
    q = tmp_path / 'changed.mat'
    scipy.io.savemat(q, {**d, 'sentences': _cells(['x', 'y', 'z']).T, 'goTrialEpochs': d['goTrialEpochs'] + 7,
                         'trialState': np.roll(d['trialState'], 7)})
    (a, sa), (b, sb) = (W.segments(W.load_neural(f, ('tx2',))) for f in (p, q))
    assert np.array_equal(a, b) and np.array_equal(sa, sb)
    assert not np.array_equal(next(W.iter_trials(p)).phase, next(W.iter_trials(q)).phase)


def test_features_must_be_neural(continuous):
    with pytest.raises(ValueError, match='not neural'):
        W.load_neural(continuous[0], ('audioEnvelope',))


# ---------------------------------------------------------------- fetch: verification and extraction
def test_fetch_check_and_extract(tmp_path, monkeypatch):
    monkeypatch.setattr(F, 'DATA', tmp_path)
    (tmp_path / 'a.mat').write_bytes(b'abc')
    with tarfile.open(tmp_path / 'sentences.tar.gz', 'w:gz') as t:
        t.add(tmp_path / 'a.mat', 'sentences/a.mat')
    raw = (tmp_path / 'sentences.tar.gz').read_bytes()
    meta = dict(size=len(raw), sha256=hashlib.sha256(raw).hexdigest())
    assert F.check('sentences.tar.gz', meta) == hashlib.md5(raw).hexdigest()
    with pytest.raises(SystemExit, match='sha-256'):
        F.check('sentences.tar.gz', {**meta, 'sha256': '0'})
    with pytest.raises(SystemExit, match='incomplete'):
        F.check('sentences.tar.gz', {**meta, 'size': 1})
    F.extract('sentences.tar.gz')
    assert [p.name for p in W.session_files('sentences', tmp_path / 'extracted')] == ['a.mat']


def test_fetch_reports_dryads_own_reason(monkeypatch):
    class Refuses:
        def open(self, req, timeout):
            raise urllib.error.HTTPError(req.full_url, 429, '', {}, io.BytesIO(b'{"error":"new account"}'))
    monkeypatch.setattr(F.urllib.request, 'build_opener', lambda *a: Refuses())
    with pytest.raises(SystemExit, match='429.*new account') as e:
        F.signed_url('/x', 'SECRET')
    assert 'SECRET' not in str(e.value)


# ---------------------------------------------------------------- real files, local only
def _first(release, sub=''):
    files = [f for f in W.session_files(release) if sub in str(f)]
    if not files:
        pytest.skip('data/willett not downloaded')
    return files[0]


@pytest.mark.parametrize('release', ['sentences', 'tuningTasks', 'diagnosticBlocks'])
def test_real_epochs_agree_with_the_task_state(release):
    """Every bin of every epoch has the matching trialState, and the bins just outside do not."""
    f = _first(release)
    tm, st = W.trial_timing(f), W.task_state(f)
    for name, code in (('delay', W.DELAY), ('go', W.SPEECH)):
        assert all((st[a:b] == code).all() for a, b in tm[name])
    assert (tm['delay'][:, 1] == tm['go'][:, 0]).all()
    assert (st[tm['go'][:, 0] - 1] == W.DELAY).all()
    assert len(W.trial_labels(f)) == len(tm['go'])


def test_real_trials():
    tr = list(W.iter_trials(_first('diagnosticBlocks')))
    assert all(t.x.shape[1] == 128 and len(t.phase) == len(t.x) and t.text for t in tr)
    tr = list(W.iter_trials(_first('competitionData', 'train')))
    assert all(t.x.shape[1] == 128 and t.text for t in tr)
    assert set(W.trial_labels(_first('competitionData', 'competitionHoldOut'))) == {None}
