"""W10 dog EEG: fetch manifest, loader, marker parsing and shift, folds, label isolation. Small synthetic BrainVision
sessions are written like the deposit; tests on real files skip when data/dog_boros2024/ is absent."""
import ast
import hashlib
import inspect
import json
import textwrap

import numpy as np
import pytest

from scripts import w10_dog as G
from scripts import w10_dog_fetch as F
from scripts import w10_dog_folds as FO

CH = ['F7', 'Fz', 'F8', 'FCz', 'A1', 'Cz', 'Trigger']
LABEL_FREE = [G.load_eeg, G.sound_on, G.sound_off, G.count_sound_on, G.onset_shifts, G._raw_sound_on, G._sound_pulses]


def trial(t, code, sound=1300):
    """Marker (code, 0-based sample) list of one normal trial that starts at t."""
    on = t + 770
    return [(1, t), (2, on), (3, on + sound), (4, on + sound + 12), (code, on + sound + 520), (5, on + sound + 1560)]


def write(folder, stem, marks, n=40000, moved=(), types=('trigger', 'stimtype'), fs_us=2000, vmrk=None):
    """A session. `marks` are true samples; `moved` = (first index, error) makes the marker file wrong from there on."""
    rng = np.random.default_rng(0)
    x = rng.normal(0, 20, (n, 7)).astype('<f4')
    x[:, 6] = 0
    for c, s in marks:
        if c != 255:
            x[s:s + 3, 6] = c
    x.tofile(folder / f'{stem}.eeg')
    vmrk = vmrk or f'{stem}.vmrk'
    (folder / f'{stem}.vhdr').write_text(
        'Brain Vision Data Exchange Header File Version 1.0\n; comment\n\n[Common Infos]\nDataFile=other.eeg\n'
        f'MarkerFile={vmrk}\nDataFormat=BINARY\nDataOrientation=MULTIPLEXED\nNumberOfChannels=7\nSamplingInterval={fs_us}\n\n'
        '[Binary Infos]\nBinaryFormat=IEEE_FLOAT_32\n\n[Channel Infos]\n' + ''.join(f'Ch{i}={c},,1\n' for i, c in enumerate(CH, 1)))
    lines, k = [], 1
    for i, (c, s) in enumerate(marks):
        s = s - (moved[1] if moved and i >= moved[0] else 0)
        for t in types:
            lines.append(f'Mk{k}={t},{c},{s + 1},0,0')
            k += 1
    (folder / vmrk).write_text('Brain Vision Data Exchange Marker File, Version 1.0\n[Marker Infos]\n' + '\n'.join(lines) + '\n')
    return folder / f'{stem}.vhdr', x


CODES = [112, 133, 155, 121, 144, 152]


def marks():
    return [m for i, c in enumerate(CODES) for m in trial(1000 + 5000 * i, c, 1000 + 100 * i)]


@pytest.fixture
def session(tmp_path):
    return write(tmp_path, '3_s1', marks())


# ---------------------------------------------------------------- loader
def test_load_eeg_shape_and_no_trigger_channel(session):
    p, x = session
    e = G.load_eeg(p)
    assert e.x.shape == (6, 40000) and e.channels == CH[:6] and e.fs == 500 and (e.dog, e.session) == (3, '3_s1')
    assert np.array_equal(e.x, x[:, :6].T)


def test_sampling_rate_comes_from_the_header(tmp_path):
    p, _ = write(tmp_path, '3_s1', marks(), fs_us=10000)
    assert G.load_eeg(p).fs == 100


def test_events(session):
    e = G.events(session[0])
    assert e['word'].tolist() == [1, 3, 5, 2, 4, 5] and e['object'].tolist() == [2, 3, 5, 1, 4, 2]
    assert e['match'].tolist() == [0, 1, 1, 0, 1, 0] and e['complete'].all()
    assert e['sound_on_sample'].tolist() == [1770 + 5000 * i for i in range(6)]
    assert (e['sound_off_sample'] - e['sound_on_sample']).tolist() == [1000 + 100 * i for i in range(6)]
    assert np.array_equal(G.sound_on(session[0]), e['sound_on_sample'])


def test_lost_and_foreign_markers(tmp_path):
    m = marks()
    del m[0]                                            # the first start marker is often lost: still a complete trial
    del m[5 + 4]                                        # trial 2 loses its object marker
    m = [(255, 50)] + m + [(6, 39000)]
    p, _ = write(tmp_path, '3_s1', m)
    e = G.events(p)
    assert len(e) == 6 and e['complete'].tolist() == [True, False, True, True, True, True]
    assert e['start_sample'][0] == G.MISSING and e['word'][1] == e['match'][1] == G.MISSING


def test_file_with_trigger_lines_only(tmp_path):
    p, _ = write(tmp_path, '3_s1', marks(), types=('trigger',))
    assert len(G.events(p)) == 6 and G.events(p)['complete'].all()


def test_marker_file_named_in_the_header(tmp_path):
    p, _ = write(tmp_path, '5_s1', marks(), vmrk='5_29.02.2020_s1-3_concatenated.vmrk')
    assert G.count_sound_on(p) == 6


def test_shifted_second_part_is_moved_back(tmp_path):
    p, _ = write(tmp_path, '3_s1', marks(), moved=(18, 2500))
    true = [1770 + 5000 * i for i in range(6)]
    assert G._raw_sound_on(p).tolist() == true[:3] + [t - 2500 for t in true[3:]]
    assert G.sound_on(p).tolist() == true
    e = G.events(p)
    assert e['sound_on_sample'].tolist() == true and e['part'].tolist() == [0, 0, 0, 1, 1, 1]
    assert (e['end_sample'] - e['object_on_sample'] == 1040).all() and e['complete'].all()


def test_sound_off_follows_its_onset(tmp_path):
    m = marks()
    del m[6 + 2]                                        # trial 2 loses its offset: not borrowed from trial 3
    p, _ = write(tmp_path, '3_s1', m, moved=(17, 2500))
    want = [1770 + 5000 * i + 1000 + 100 * i for i in range(6)]
    want[1] = G.MISSING
    assert G.sound_off(p).tolist() == want == G.events(p)['sound_off_sample'].tolist()


def test_one_missing_pulse_does_not_move_the_rest():
    at = 1000 * np.arange(1, 30)
    assert not G.onset_shifts(at, np.delete(at, 7)).any()
    assert not G.onset_shifts(at, []).any()


def test_corrupt_codes_give_onsets_but_no_labels(tmp_path):
    p, _ = write(tmp_path, '11_s1', marks())
    e = G.events(p)
    assert len(e) == 6 and (e['word'] == G.MISSING).all() and (e['match'] == G.MISSING).all() and not e['complete'].any()


def test_fresh_dogs_are_refused(tmp_path):
    d = min(G.fresh_dogs())
    p, _ = write(tmp_path, f'{d}_s1', marks())
    for f in (G.load_eeg, G.sound_on, G.sound_off, G.events):
        with pytest.raises(PermissionError, match='last day'):
            f(p)
        f(p, allow_fresh=True)
    assert G.count_sound_on(p) == 6 and len(G.events(p, aligned=False)) == 6


# ---------------------------------------------------------------- label isolation
def _code_only(fn):
    tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
    f = tree.body[0]
    if ast.get_docstring(f):
        f.body = f.body[1:]
    return ast.unparse(tree)


def test_label_free_code_has_no_label_access():
    for fn in LABEL_FREE:
        for bad in ('events', 'markers', 'is_object', 'word', 'object', 'match(w', 'stimtype', 'FIELDS', 'ORDER'):
            assert bad not in _code_only(fn).replace('marker_file', ''), (fn.__name__, bad)


def test_load_eeg_never_opens_the_marker_file(session):
    G.marker_file(session[0]).unlink()
    assert G.load_eeg(session[0]).x.shape == (6, 40000)
    with pytest.raises(FileNotFoundError):
        G.events(session[0])


def test_changing_labels_leaves_the_label_free_side_unchanged(tmp_path):
    (tmp_path / 'a').mkdir()
    (tmp_path / 'b').mkdir()
    p, _ = write(tmp_path / 'a', '3_s1', marks())
    other = [m for i, c in enumerate(CODES[::-1]) for m in trial(1000 + 5000 * i, c, 1000 + 100 * i)]
    q, _ = write(tmp_path / 'b', '3_s1', other)
    assert np.array_equal(G.sound_on(p), G.sound_on(q)) and np.array_equal(G.load_eeg(p).x, G.load_eeg(q).x)
    assert np.array_equal(G.sound_off(p), G.sound_off(q))
    assert G.events(p)['word'].tolist() != G.events(q)['word'].tolist()


# ---------------------------------------------------------------- fetch
def test_wanted_skips_videos_and_refuses_paths():
    f = lambda n: dict(name=n)
    assert [x['name'] for x in F.wanted([f('a.eeg'), f('b.avi')])] == ['a.eeg']
    for bad in ('../x', 'a/b', '..'):
        with pytest.raises(SystemExit, match='unsafe'):
            F.wanted([f(bad)])


def test_check_and_manifest(tmp_path):
    p = tmp_path / 'a.eeg'
    p.write_bytes(b'abc')
    meta = dict(size=3, computed_md5=hashlib.md5(b'abc').hexdigest())
    F.check(p, meta)
    with pytest.raises(SystemExit, match='md5'):
        F.check(p, {**meta, 'computed_md5': '0'})
    with pytest.raises(SystemExit, match='lists 4'):
        F.check(p, {**meta, 'size': 4})
    sums = {'b c.txt': '1' * 64, 'a.eeg': F.digest(p, 'sha256')}
    F.write_manifest(tmp_path / 'm' / 'x.sha256', sums)
    assert F.read_manifest(tmp_path / 'm' / 'x.sha256') == sums and F.compare(sums, sums) == []
    assert F.compare({'a.eeg': 'x', 'n': 'y'}, sums) == ['missing: b c.txt', 'not in the manifest: n', 'changed: a.eeg']


def test_committed_manifest():
    m = F.read_manifest(F.MANIFEST)
    assert len(m) == 233 and all(len(s) == 64 for s in m.values()) and not any(n.endswith('.avi') for n in m)
    assert sum(n.endswith('.eeg') for n in m) == sum(n.endswith('.vhdr') for n in m) == 76


# ---------------------------------------------------------------- folds
def test_plan_by_case():
    s = FO.plan(['a', 'b'], dict(a=[30], b=[30, 30]))
    assert s['scheme'] == 'leave-session-out' and s['folds'][0] == dict(test='a', train=['b'])
    p = FO.plan(['a'], dict(a=[30, 30, 3]))
    assert p['scheme'] == 'leave-part-out' and [f['test'] for f in p['folds']] == [[0, 30], [30, 63]] and 'joined' in p['rule']
    b = FO.plan(['a'], dict(a=[30]))
    assert b['scheme'] == 'leave-block-out' and len(b['folds']) == 5 and b['n_trials'] == 30


def test_distinct_lengths():
    assert FO.n_lengths(np.array([2000., 2004, 2500, 2498, 3000])) == 3 and FO.n_lengths(np.array([])) == 0


def test_committed_folds():
    f = json.loads((FO.OUT / 'fresh.json').read_text())
    onsets = {int(k): v for k, v in f['onsets_per_dog'].items()}
    assert sum(onsets.values()) == 4232 and len(onsets) == 27
    pool, fresh = FO.draw(onsets)
    assert (pool, fresh) == (f['pool'], f['fresh']) and len(fresh) == 5 and not {0, 21} & set(pool)
    assert all(onsets[d] >= 100 for d in pool)
    dogs = json.loads((FO.OUT / 'dogs.json').read_text())['dogs']
    assert set(map(int, dogs)) == set(onsets) - set(fresh)
    for d in dogs.values():
        assert 'FCz' not in d['channels'] and len(d['channels']) == d['n_channels'] >= 1
        assert all(d['saturated_trials'][c] <= 0.05 for c in d['channels'])
        for plan, n in ((d['T1'], d['onsets']), (d['T2'], d['labelled_trials'])):
            if plan['scheme'] == 'leave-session-out':
                assert len(plan['folds']) >= 2 and all(k['test'] not in k['train'] for k in plan['folds'])
            else:
                e = [k['test'] for k in plan['folds']]
                assert len(e) == 5 if plan['scheme'] == 'leave-block-out' else len(e) >= 2
                assert e[0][0] == 0 and e[-1][1] == n[plan['session']] == plan['n_trials']
                assert all(a[1] == b[0] and a[1] > a[0] for a, b in zip(e, e[1:]))


# ---------------------------------------------------------------- real files, local only
@pytest.fixture
def real():
    files = [p for p in G.session_files() if G.session_key(p)[0] not in G.fresh_dogs()]
    return files or pytest.skip('data/dog_boros2024 not downloaded')


def test_real_small_session(real):
    p = next(q for q in real if q.stem == '3_s1')
    e, rec = G.events(p), G.load_eeg(p)
    assert len(e) == 30 and e['complete'].all() and e['match'].sum() == 15 and np.bincount(e['word'])[1:].tolist() == [6] * 5
    assert rec.x.shape == (6, 417451) and e['end_sample'].max() < rec.x.shape[1]


def test_every_real_onset_lands_on_a_recorded_pulse(real):
    for p in real:
        on, pulses = G.sound_on(p), G._sound_pulses(p)
        assert all(abs(pulses - i).min() <= 4 for i in on), p.stem
        assert (np.diff(on) > 0).all()
