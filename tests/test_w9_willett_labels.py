"""W9 T20 Day 2: label builders on toy trials, features, fold manifests, label isolation. No recording needed."""
import ast
import inspect
import json
import re

import numpy as np
import pytest

from scripts import w5_hidden_state_baseline as bl
from scripts import w6_label_free_score as sc
from scripts import w9_labelfree as LF
from scripts import w9_ladder as LD
from scripts import w9_willett as W
from scripts import w9_willett_decoder as D
from scripts import w9_willett_features as FE
from scripts import w9_willett_folds as FO
from scripts import w9_willett_labels as LA
from scripts import w9_willett_voice as V
from tests.test_w9_willett import LABEL_VARS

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
    odd = np.array([1, 0, 0, 0, 1, 0, 0, 0, 1])                        # one odd bin, in each of the three places
    assert LA.to_grid(odd, np.array([0, 3, 6]), LA.AMBIGUOUS).tolist() == [LA.AMBIGUOUS] * 3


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
LABEL_CODE = {'trial_labels', 'trial_timing', 'task_state', 'audio_envelope', 'iter_trials', 'w9_labels', 'W9_LAB', 'LAB'}
LABEL_MODULES = {'w9_willett_labels', 'w9_willett_voice', 'w6_label_free_score'}


def _label_access(src, label_free):
    """What in a script's code (docstrings and comments apart) reaches labels. Every W9 script but the builder: the label
    files, the builder module, the scorer's reader. Label-free modules: also trial timing, task state and label variables."""
    tree = ast.parse(src)
    for n in ast.walk(tree):
        if isinstance(getattr(n, 'body', None), list) and n.body and isinstance(n.body[0], ast.Expr) \
                and isinstance(n.body[0].value, ast.Constant):
            n.body[0].value.value = ''
    names, text = set(), []
    for n in ast.walk(tree):
        if isinstance(n, ast.Import | ast.ImportFrom):
            names |= {q for a in n.names for q in a.name.split('.')} | set((getattr(n, 'module', None) or '').split('.'))
        elif isinstance(n, ast.Name):
            names.add(n.id)
        elif isinstance(n, ast.Attribute):
            names.add(n.attr)
        elif isinstance(n, ast.Constant) and isinstance(n.value, str):
            text.append(n.value)
    parts = {q for t in text for q in re.split(r'[/\\.]', t)}                      # path pieces, module names in strings
    bad = (names | parts) & ({'labels', 'w9_willett_labels', 'w9_labels', 'W9_LAB'})
    if label_free:
        bad |= (names | parts) & (LABEL_CODE | LABEL_MODULES | {n for n in names if n.endswith('_KEYS') and n != 'BLOCK_KEYS'})
        bad |= {v for v in LABEL_VARS - {'sentences'} if any(v in t for t in text)}   # 'sentences' is also the folder
    return bad


@pytest.mark.parametrize('mod', [FE, D, FO, LF, LD], ids=['features', 'decoder', 'folds', 'labelfree', 'ladder'])
def test_label_free_modules_have_no_label_access(mod):
    assert not _label_access(inspect.getsource(mod), label_free=True)


@pytest.mark.parametrize('mod, line, label_free', [
    (D, 'import scripts.w9_willett_labels', True),
    (D, 'import scripts.w9_willett_labels as q', True),
    (D, 'from scripts import w6_label_free_score as sc', True),
    (D, 'from scripts.w9_willett_labels import LAB', True),
    (D, "importlib.import_module('scripts.w9_willett_labels')", True),
    (LF, 'from scripts import w6_label_free_score as sc', True),
    (FO, 'def f(p):\n    return W.task_state(p)', True),
    (FE, 'def f(p):\n    return W.task_state(p)', True),
    (FE, "y = np.load(OUT / 'labels' / 'a.npz')", True),
    (FO, "y = W._read(p, ['trialState'])", True),
    (V, "y = np.load(FE.OUT / 'labels' / 'a.npz')", False),
    (V, "y = np.load('results/w9/labels/a.npz')", False),
    (V, "y = np.load(f'{FE.OUT}/labels/{s}.npz')", False),
    (V, 'import scripts.w9_willett_labels', False)])
def test_planted_label_access_is_caught(mod, line, label_free):
    src = inspect.getsource(mod)
    assert not _label_access(src, label_free) and _label_access(f'{src}\n\n{line}\n', label_free)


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
    files = sorted((W.ROOT / 'scripts').glob('w9_*'))
    assert len(files) >= 9
    for f in files:
        src = f.read_text()
        assert not re.search('decoderOutput|ngram', src), f.name
        if f.name != 'w9_willett_labels.py':
            # the supervised baselines are fitted on labels, which they ask from the scorer; nothing else may
            allowed = {'w9_labels'} if f.name == 'w9_baselines.py' else set()
            assert _label_access(src, label_free=False) <= allowed, f.name


def _two_label_versions(folder):
    """The same recording twice: random label fields, then constant ones. 4 blocks of 900 bins, 128 + 128 channels."""
    import scipy.io
    rng, n = np.random.default_rng(0), 3600
    x = rng.poisson(1, (n, 256))
    x[:, :40] += rng.poisson(2, (n, 40)) * (np.arange(n) // 75 % 2)[:, None]
    neural = dict(tx2=x.astype(np.uint8), blockNum=np.repeat([1, 2, 3, 4], 900)[:, None])
    real = dict(trialState=rng.integers(0, 3, (n, 1)), audioEnvelope=rng.random((n, 1)), sentences=np.array(['some words', 'others']),
                goTrialEpochs=np.sort(rng.integers(1, n, (20, 2)), 1), delayTrialEpochs=np.sort(rng.integers(1, n, (20, 2)), 1))
    constant = dict(trialState=np.zeros((n, 1)), audioEnvelope=np.zeros((n, 1)), sentences=np.array(['a', 'a']),
                    goTrialEpochs=np.ones((20, 2)), delayTrialEpochs=np.ones((20, 2)))
    out = []
    for name, lab in (('real', real), ('constant', constant)):
        p = folder / name / 't12.2022.01.01_sentences.mat'
        p.parent.mkdir()
        scipy.io.savemat(p, {**neural, **lab})
        out.append(p)
    (folder / 'keep').mkdir()
    keep = np.ones(n, bool)
    keep[400:460] = False
    np.save(folder / 'keep' / f'{p.stem}.npy', keep)
    return out


def _no_labels(monkeypatch, folder):
    def boom(*a, **k):
        raise AssertionError('labels read by label-free code')
    monkeypatch.setattr(FE, 'OUT', folder)
    monkeypatch.setattr(bl, 'labels', boom)
    monkeypatch.setattr(sc, 'w9_labels', boom)
    for f in ('trial_labels', 'trial_timing', 'task_state', 'audio_envelope', 'iter_trials'):
        monkeypatch.setattr(W, f, boom)


def test_constant_labels_give_identical_features(tmp_path, monkeypatch):
    """The part of the constant-label test that needs neither cebra nor sklearn, so it also runs in CI."""
    files = _two_label_versions(tmp_path)
    _no_labels(monkeypatch, tmp_path)
    a, b = (FE.runs(p) for p in files)
    assert len(a) == len(b) == 5
    for p, q in zip(a, b):
        assert p.block == q.block and np.array_equal(p.index, q.index) and np.array_equal(p.x, q.x)
    assert FO.blocks_of(files[0]).tolist() == FO.blocks_of(files[1]).tolist() == [1, 2, 3, 4]


def test_constant_labels_give_identical_latents_and_clusters(tmp_path, monkeypatch):
    """T18's constant-label test for Willett: with bl.labels() and every W9 label reader made to raise, the whole label-free
    path (features, z-score and PCA, CEBRA with early stopping, k-means 16) runs on a recording with real and with constant
    label fields and gives bit-identical latents, clusters and logits. A changed recording does change them."""
    pytest.importorskip('cebra')
    pytest.importorskip('sklearn')
    import torch
    from threadpoolctl import threadpool_limits
    files = _two_label_versions(tmp_path)
    _no_labels(monkeypatch, tmp_path)

    @threadpool_limits.wrap(limits=1)                                  # with threads, k-means sums differ by 1e-15 between any two runs
    def unit(runs):
        torch.set_num_threads(1)
        part = [[r.x for r in runs if r.block in b] for b in ((1, 2), (3,), (4,))]
        tr, te = D.prepare(part[0] + part[1], part[2], 7500)
        m, info = D.fit_cebra(tr[:len(part[0])], tr[len(part[0]):], 7500, device='cpu', iters=60, patience=20, every=10)
        Ztr, Zte = D.embed(m, tr, 'cpu'), D.embed(m, te, 'cpu')
        c_tr, c_te, logit = D.cluster(Ztr, Zte, 7500)
        return dict(latents=np.concatenate(Ztr + Zte), clusters=np.concatenate(c_tr + c_te), logits=np.concatenate(logit)), info
    (a, ia), (b, ib) = (unit(FE.runs(p)) for p in files)
    for k in a:
        np.testing.assert_array_equal(a[k], b[k], err_msg=k)
    assert ia == ib and a['latents'].shape[1] == D.DIM and len(np.unique(a['clusters'])) == D.K
    changed = FE.runs(files[0])
    for r in changed:
        r.x = r.x[::-1].copy()
    assert not np.array_equal(unit(changed)[0]['latents'], a['latents'])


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
