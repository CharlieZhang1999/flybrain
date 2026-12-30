"""W9 T20 Day 2: label builders on toy trials, features, fold manifests, label isolation. No recording needed."""
import ast
import inspect
import json
import re

import numpy as np
import pytest

from scripts import w6_label_free_score as sc
from scripts import w9_willett as W
from scripts import w9_willett_decoder as D
from scripts import w9_willett_features as FE
from scripts import w9_willett_folds as FO
from scripts import w9_willett_labels as LA
from tests.test_w9_willett import LABEL_VARS, _code_only

TM = dict(delay=np.array([[0, 90], [240, 330]]), go=np.array([[90, 240], [330, 480]]))


def _env():
    e = np.zeros(480)
    e[91:94] = 9                                                      # blip at the cue: inside the skipped 0.2 s
    e[120:150] = e[180:210] = 10                                      # trial 1: two words with a gap
    e[390:420] = 10                                                   # trial 2: one word
    return e


# ---------------------------------------------------------------- target 1
def test_preparing_speaking_from_the_microphone():
    y = LA.preparing_speaking(480, TM, _env())
    want = np.full(480, LA.AMBIGUOUS)
    want[0:90] = want[240:330] = LA.PREPARING
    want[120:210] = want[390:420] = LA.SPEAKING                        # the gap between words stays speaking
    assert np.array_equal(y, want)


def test_preparing_speaking_fixed_offsets():
    y = LA.preparing_speaking(480, TM)
    assert np.flatnonzero(y == LA.SPEAKING).tolist() == [*range(90 + 45, 240 - 30), *range(330 + 45, 480 - 30)]
    short = dict(delay=np.array([[0, 90]]), go=np.array([[90, 90 + 75]]))         # 1.5 s: nothing left between offsets
    y = LA.preparing_speaking(200, short)
    assert not (y == LA.SPEAKING).any() and (y[90:165] == LA.AMBIGUOUS).all() and (y[165:] == LA.NONE).all()


def test_grid_bins_need_agreement():
    start, blk = FE.grid(np.r_[np.full(7, 2), np.full(6, 5)])
    assert start.tolist() == [0, 3, 7, 10] and blk.tolist() == [2, 2, 5, 5]        # bin 6 is dropped, not merged over
    track = np.array([0, 0, 0, 0, 1, 1, 9, 1, 1, 1, 1, LA.NONE, 1])
    assert LA.to_grid(track, start, LA.AMBIGUOUS).tolist() == [0, LA.AMBIGUOUS, 1, LA.NONE]


# ---------------------------------------------------------------- targets 2 to 4
def test_rest_word():
    y, phase, trial = LA.rest_word(500, TM, ['DO_NOTHING', 'bah'])
    assert (y[:240] == LA.REST).all() and (y[240:480] == LA.WORD).all() and (y[480:] == LA.NONE).all()
    assert (phase[:90] == 0).all() and (phase[90:240] == 1).all() and trial[239] == 0 and trial[240] == 1


def test_voiced_silent():
    y = LA.voiced_silent(480, TM, _env())
    assert np.flatnonzero(y == LA.VOICED).tolist() == [*range(120, 150), *range(180, 210), *range(390, 420)]
    assert (y[90:100] == LA.AMBIGUOUS).all() and (y[100:120] == LA.SILENT).all() and (y[150:180] == LA.SILENT).all()
    assert (y[:90] == LA.NONE).all()


def test_word_windows():
    cue, go, delay, names = LA.word_windows(TM, ['kite', 'DO NOTHING'])
    assert names[cue].tolist() == ['kite', 'DO NOTHING']
    assert go.tolist() == [[90, 140], [330, 380]] and delay.tolist() == [[40, 90], [280, 330]]
    with pytest.raises(ValueError, match='shorter'):
        LA.word_windows(dict(TM, go=np.array([[90, 130], [330, 480]])), ['a', 'b'])


# ---------------------------------------------------------------- features
def test_runs_never_cross_a_gap_and_ignore_excluded_bins():
    rng = np.random.default_rng(0)
    x = rng.poisson(2, (1200, 4)).astype(float)
    blocks = np.r_[np.full(700, 1), np.full(500, 2)]
    keep = np.ones(1200, bool)
    keep[301:350] = False
    rs = FE.split_runs(x, blocks, keep)
    assert [(r.block, len(r.x)) for r in rs] == [(1, 100), (1, 116), (2, 166)]
    x2 = x.copy()
    x2[301:350] = 1e6                                                  # what happens in playback changes nothing
    for a, b in zip(rs, FE.split_runs(x2, blocks, keep)):
        assert np.array_equal(a.x, b.x)
    z = (x[700:] - x[700:].mean(0)) / x[700:].std(0)
    assert np.allclose(rs[2].x[5], z[15:18].mean(0), atol=1e-5)
    x3 = x.copy()
    x3[700:] = x3[700:] * 3 + 5                                        # z-scoring is per block
    assert np.allclose(FE.split_runs(x3, blocks, keep)[2].x, rs[2].x, atol=1e-5)
    start, blk = FE.grid(blocks)
    assert all((blk[r.index] == r.block).all() for r in rs)


def test_fresh_sessions_are_refused(tmp_path, monkeypatch):
    p = tmp_path / 't12.2022.08.11_sentences.mat'
    monkeypatch.setattr(W, 'load_neural', lambda *a, **k: pytest.fail('fresh recording read'))
    with pytest.raises(PermissionError, match='Day 6'):
        FE.runs(p)
    assert FE.is_fresh(p) and not FE.is_fresh('t12.2022.08.02_sentences.mat') and len(FE.FRESH) == 5
    FE.note_fresh_read(p, tmp_path)
    first = (tmp_path / 'fresh_first_read.txt').read_text()
    FE.note_fresh_read('t12.2022.08.13_sentences.mat', tmp_path)
    assert first == (tmp_path / 'fresh_first_read.txt').read_text() and '08.11' in first


# ---------------------------------------------------------------- folds
def _check_sessions(m, blocks):
    seen = []
    for f in m['folds']:
        assert not set(f['test']) & set(f['train']) and not (set(f['test']) | set(f['train'])) & set(m['fresh'])
        assert set(f['test']) | set(f['train']) | set(m['fresh']) == set(blocks)
        for s, v in f['train'].items():
            assert v['val'] and v['fit'] and not set(v['fit']) & set(v['val'])
            assert sorted(v['fit'] + v['val']) == sorted(blocks[s])
        seen += list(f['test'])
    assert sorted(seen) == seen and len(set(seen)) == len(seen) == len(blocks) - len(m['fresh'])


def _check_blocks(m, blocks):
    for f in m['folds']:
        a, b, c = set(f['test']), set(f['train']['fit']), set(f['train']['val'])
        assert a and b and c and not a & b and not a & c and not b & c and a | b | c == set(blocks)
    assert sorted(b for f in m['folds'] for b in f['test']) == sorted(blocks)


def test_fold_manifests_are_disjoint_toy():
    rng = np.random.default_rng(0)
    blocks = {f's{i:02d}': list(range(1, 1 + rng.integers(6, 25))) for i in range(24)}
    m = FO.session_folds(blocks, tuple(sorted(blocks))[-5:])
    _check_sessions(m, blocks)
    assert [len(f['test']) for f in m['folds']] == [4, 4, 4, 4, 3]
    for n in (6, 10, 24):
        _check_blocks(FO.block_folds(np.arange(n) + 3), np.arange(n) + 3)


def _check_days(m, blocks):
    for f in m['folds']:
        assert not set(f['test']) & set(f['train']) and set(f['test']) | set(f['train']) == set(blocks)
        assert all(not set(v['fit']) & set(v['val']) and sorted(v['fit'] + v['val']) == sorted(blocks[d]) for d, v in f['train'].items())
        assert any(v['val'] for v in f['train'].values())
    assert [d for f in m['folds'] for d in f['test']] == sorted(blocks)


def test_diagnostic_day_folds():
    toy = {f'd{i:02d}': [0] if i % 2 else [0, 4, 9] for i in range(16)}
    _check_days(FO.day_folds(toy), toy)
    m = json.loads((FO.DIR / 'diagnostic.json').read_text())
    blocks = {d: v['fit'] + v['val'] for f in m['folds'] for d, v in f['train'].items()}
    _check_days(m, blocks)
    assert len(blocks) == 16 and sum(map(len, blocks.values())) == 32


def test_committed_manifests_are_disjoint():
    m = json.loads((FO.DIR / 'sessions.json').read_text())
    assert m['fresh'] == list(FE.FRESH)
    blocks = {s: v['fit'] + v['val'] for f in m['folds'] for s, v in f['train'].items()}
    _check_sessions(m, {**blocks, **{s: [] for s in m['fresh']}})
    for f in m['folds']:
        assert all(sorted(v) == sorted(blocks[s]) for s, v in f['test'].items())
    files = sorted(FO.DIR.glob('blocks_*.json'))
    assert len(files) == 20 and not any(s in f.name for f in files for s in FE.FRESH)
    for f in files:
        b = json.loads(f.read_text())
        _check_blocks(b, [x for q in b['folds'] for x in q['test']])


# ---------------------------------------------------------------- label isolation
def _functions(mod):
    return [f for _, f in inspect.getmembers(mod) if (inspect.isfunction(f) or inspect.isclass(f)) and f.__module__ == mod.__name__]


@pytest.mark.parametrize('mod', [FE, D], ids=['features', 'decoder'])
def test_label_free_modules_have_no_label_access(mod):
    for fn in _functions(mod):
        src = _code_only(fn)
        for bad in ('trial_labels', 'trial_timing', 'task_state', 'audio_envelope', 'iter_trials', 'w9_labels', "'labels'",
                    'LABEL_KEYS', *LABEL_VARS - {'sentences'}):
            assert bad not in src, (fn.__name__, bad)
    names = {a.name for n in ast.walk(ast.parse(inspect.getsource(mod))) if isinstance(n, ast.ImportFrom) for a in n.names}
    assert not names & {'w9_willett_labels', 'w9_willett_voice', 'w6_label_free_score'}


def test_runs_read_only_neural_variables(tmp_path, monkeypatch):
    import scipy.io
    p = tmp_path / 't12.2022.01.01_sentences.mat'
    x = np.random.default_rng(0).poisson(1, (300, 256)).astype(np.uint8)
    scipy.io.savemat(p, dict(tx2=x, blockNum=np.ones((300, 1)), trialState=np.zeros((300, 1)), goTrialEpochs=[[1, 9]]))
    monkeypatch.setattr(FE, 'OUT', tmp_path)
    (tmp_path / 'keep').mkdir()
    np.save(FE.keep_path(p), np.ones(300, bool))
    real = scipy.io.loadmat

    def spy(path, variable_names=None, **k):
        assert set(variable_names) <= {'tx2', 'blockNum'}
        return real(path, variable_names=variable_names, **k)
    monkeypatch.setattr(scipy.io, 'loadmat', spy)
    r, = FE.runs(p)
    assert r.x.shape == (100, 128)


def test_only_the_scorer_reads_the_label_files_and_nobody_names_the_authors_decoder():
    for f in sorted((W.ROOT / 'scripts').glob('w9_*')):
        src = f.read_text()
        assert not re.search('decoderOutput|ngram', src), f.name
        if f.name != 'w9_willett_labels.py':
            assert 'w9_labels(' not in src and '/labels/' not in src.replace('results/w9/labels/', ''), f.name


def test_scorer_reads_what_the_builder_writes(tmp_path, monkeypatch):
    monkeypatch.setattr(sc, 'W9_LAB', tmp_path)
    np.savez(tmp_path / 'a.npz', t1=np.array([0, 1]), block=np.array([1, 1]), trial=np.array([0, 0]))
    assert sc.w9_labels('a', 't1')['y'].tolist() == [0, 1]
    with pytest.raises(KeyError):
        sc.w9_labels('a', 't3')


# ---------------------------------------------------------------- decoder adapter
def test_run_sampler_is_the_fly_sampler_on_equal_runs():
    """Same windows as T16's episode sampler for the same (episode, bin), and the same set of allowed references."""
    import torch
    from scripts import w6_decoder_fixes as df
    P = np.random.default_rng(0).normal(size=(3, 80, 5)).astype(np.float32)
    a = D.RunSampler(list(P), torch.Generator().manual_seed(0))
    b = df.Sampler(P, 'episode', torch.Generator().manual_seed(0))
    e, t = (torch.from_numpy(q.ravel()) for q in np.mgrid[0:3, 0:70])
    assert len(a.valid) == len(e)
    assert torch.equal(a.windows(a.valid), b.windows((e, t))) and torch.equal(a.windows(a.valid + a.off), b.windows((e, t + 10)))


def test_run_sampler_positives_stay_in_their_run():
    import torch
    xs = [np.full((n, 2), i, np.float32) for i, n in enumerate((8, 11, 200))]                 # the first is too short
    s = D.RunSampler(xs, torch.Generator().manual_seed(0))
    r, p, n = s.batch(4000)
    assert (r == r[:, :1, :1]).all() and torch.equal(r, p) and set(np.unique(r.numpy())) == {1, 2} and n.shape == (4000, 2, 10)


def test_embed_matches_the_fly_transform():
    pytest.importorskip('cebra')
    import cebra
    import torch
    from scripts import w6_decoder_fixes as df
    torch.manual_seed(0)
    m = cebra.models.init('offset10-model', num_neurons=5, num_units=32, num_output=D.DIM)
    P = np.random.default_rng(0).normal(size=(3, 80, 5)).astype(np.float32)
    assert np.allclose(np.stack(D.embed(m, list(P), 'cpu')), df.cebra_transform(m, P), atol=1e-5)


def test_adapter_equals_the_fly_fit_when_the_draws_are_the_same(monkeypatch):
    """Parity with df.cebra_fit on equal-length toy episodes. The two samplers call the random generator differently, so
    the adapter is made to draw (episode, bin) in T16's order; everything else is the code that Willett uses."""
    pytest.importorskip('cebra')
    import torch
    from scripts import w6_decoder_fixes as df
    torch.set_num_threads(2)
    rng = np.random.default_rng(0)
    P = (rng.normal(size=(20, 80, 12)) + np.repeat(rng.normal(size=(20, 4, 12)), 20, 1)).astype(np.float32)

    def starts(self, B):
        draw = lambda: torch.randint(0, len(self.valid) // 70, (B,), generator=self.g) * 70 \
            + torch.randint(0, 70, (B,), generator=self.g)  # noqa: E731
        ref, neg = self.valid[draw()], self.valid[draw()]
        return ref, ref + self.off, neg
    monkeypatch.setattr(D.RunSampler, 'starts', starts)
    Ztr, Zte, a = df.cebra_fit(P[:14], P[14:17], P[:17], P[17:], 7500, dim=D.DIM, iters=1000, kind='episode', early_stop=2000)
    m, b = D.fit_cebra(list(P[:14]), list(P[14:17]), 7500, device='cpu', iters=1000)
    val = np.abs(np.stack(D.embed(m, list(P[14:17]), 'cpu')) - Ztr[14:]).max()
    test = np.abs(np.stack(D.embed(m, list(P[17:]), 'cpu')) - Zte).max()
    print(f'parity: max latent difference, validation {val:.2e}, test {test:.2e}; best iteration {a["es_best_it"]}, {b["es_best_it"]}')
    assert max(val, test) < 1e-4 and a['es_best_it'] == b['es_best_it']
    assert np.allclose([c['val'] for c in a['es_curve']], [c['val'] for c in b['es_curve']], atol=1e-5)
