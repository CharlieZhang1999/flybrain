"""W10 dog EEG: fetch manifest, loader, marker parsing and shift, folds, label isolation. Small synthetic BrainVision
sessions are written like the deposit; tests on real files skip when data/dog_boros2024/ is absent."""
import ast
import hashlib
import inspect
import json
import re
import textwrap

import numpy as np
import pytest

from scripts import w10_dog as G
from scripts import w10_dog_fetch as F
from scripts import w10_dog_features as FE
from scripts import w10_dog_folds as FO
from sound_length_scan import Scan

CH = ['F7', 'Fz', 'F8', 'FCz', 'A1', 'Cz', 'Trigger']
LABEL_FREE = [G.load_eeg, G.sound_on, G.sound_off, G.count_sound_on, G.onset_shifts, G._raw_sound_on, G._sound_pulses,
              G.blank_samples, G.clear, G.zscore, G.read_header, G.marker_file, G._check_fresh,
              *[f for f in vars(FE).values() if inspect.isfunction(f) and f.__module__ == FE.__name__]]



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


# ---------------------------------------------------------------- blank stretches
def test_blank_needs_every_channel():
    x = np.random.default_rng(0).normal(0, 20, (6, 50)).astype(np.float32)
    x[:, 5:10], x[:, 10:15] = 0, 99.99988                                      # 100 as the files store it
    x[:5, 20] = 0                                                              # one channel still records
    x[:3, 30], x[3:, 30] = 0, 100
    assert np.flatnonzero(G.blank_samples(x)).tolist() == list(range(5, 15))


def test_blank_samples_change_no_zscore_and_enter_no_window():
    rng = np.random.default_rng(0)
    a, b = rng.normal(-40000, 20, (2, 6, 300)).astype(np.float32)
    x = np.concatenate([a, np.zeros((6, 200), np.float32), np.full((6, 200), 99.99988, np.float32), b], 1)
    blank = G.blank_samples(x)
    z, want = G.zscore(x, blank), G.zscore(np.concatenate([a, b], 1), np.zeros(600, bool))
    assert np.array_equal(z[:, ~blank], want) and np.isnan(z[:, 300:700]).all()
    assert abs(want.mean()) < 1e-3 and abs(want.std() - 1) < 1e-3              # not so if the blank were counted
    assert G.clear(blank, 0, 300) and G.clear(blank, 700, 1000)
    assert not any(G.clear(blank, *w) for w in ((0, 301), (699, 800), (350, 360), (-1, 10), (900, 1001), (5, 5)))
    assert np.isnan(G.zscore(x[:, 300:400], blank[300:400])).all()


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
            code = re.sub('marker_file|[HL]P_ORDER', '', _code_only(fn))      # the filter orders are not the marker ORDER
            assert bad not in code, (fn.__name__, bad)


# Where onset and offset may meet, with the reason. Everything else in scripts/w10_*.py is reported.
LENGTH_ALLOWED = {
    ('w10_dog', 'sound_off'): 'orders the onset and offset pulses to pair them; returns the offset alone',
    ('w10_dog', 'events'): 'label side',
    ('w10_dog_labels', 'hearing_mask'): 'label side: the T1 hearing-against-silence mask',
    ('w10_dog_labels', 'sound_seconds'): 'label side: input of baseline (e)',
}
DESCRIPTIVE = {'w10_dog_folds', 'w10_dog_page', 'w10_dog_survey'}                    # no features, no scores
LABEL_SIDE = DESCRIPTIVE | {'w10_dog_labels', 'w10_dog_baselines', 'w10_dog_n400', 'w10_dog_summary'}


def w10_sources():
    return {p.stem: p.read_text() for p in sorted((G.ROOT / 'scripts').glob('w10_*.py'))}


def test_no_label_free_path_derives_the_sound_length():
    src = w10_sources()
    assert len(src) >= 9
    found = Scan(src).uses()
    assert not {k: v for k, v in found.items() if k not in LENGTH_ALLOWED and k[0] not in DESCRIPTIVE}
    assert set(LENGTH_ALLOWED) <= set(found)                       # each exception is still needed
    assert ('w10_dog_folds', 'stimuli') in found


def test_length_names_stay_on_the_label_side():
    for stem, text in w10_sources().items():
        names = {getattr(n, 'attr', getattr(n, 'id', getattr(n, 'name', getattr(n, 'value', None)))) for n in ast.walk(ast.parse(text))}
        if stem not in LABEL_SIDE:
            bad = {n for n in names if isinstance(n, str)} & {'hearing_mask', 'sound_seconds', 'sound_s', 'w10_dog_labels'}
            assert not bad, (stem, bad)


ON_OFF = 'on, off = G.sound_on(p), G.sound_off(p)\n    '
LEAKS = {
    'minus': 'return G.sound_off(p) - G.sound_on(p)',
    'scaled': 'a, b = G.sound_on(p), G.sound_off(p)\n    c = b / 500\n    return c - a / 500',
    'np.diff': 'return np.diff(np.stack([G.sound_on(p), G.sound_off(p)]), axis=0)',
    'np.ediff1d': ON_OFF + 'return [np.ediff1d(np.array([i, j])) for i, j in zip(on, off)]',
    'colon slice': 'return [x[:, i:j] for i, j in zip(G.sound_on(p), G.sound_off(p))]',
    'slice()': ON_OFF + 'return [x[:, slice(i, j)] for i, j in zip(on, off)]',
    'np.arange': ON_OFF + 'return [x[:, np.arange(i, j)].mean() for i, j in zip(on, off)]',
    'range': ON_OFF + 'return [len(range(i, j)) for i, j in zip(on, off)]',
    'mask': ON_OFF + 't = np.arange(x.shape[1])\n    return [x[:, (t >= i) & (t < j)] for i, j in zip(on, off)]',
    'mask in steps': ON_OFF + 't = np.arange(9)\n    a = t >= on[0]\n    b = t < off[0]\n    a &= b\n    return a',
    'chained mask': ON_OFF + 't = np.arange(9)\n    return on[0] <= t < off[0]',
    'plus minus': ON_OFF + 'return off + (-on)',
    'append': 'v = []\n    v.append(G.sound_on(p))\n    v.append(G.sound_off(p))\n    return np.diff(v, axis=0)',
    'append, two lists': ON_OFF + 'a, b = [], []\n    a.append(on[0])\n    b.append(off[0])\n    return b[0] - a[0]',
    'in place': 'off = G.sound_off(p)\n    off -= G.sound_on(p)\n    return off',
    'events fields': "e = G.events(p)\n    return e['sound_off_sample'] - e['sound_on_sample']",
    'helper arguments': 'return gap(G.sound_on(p), G.sound_off(p))',
    'helper keywords': 'return gap(b=G.sound_on(p), a=G.sound_off(p))',
    'helper results': 'return last(p) - first(p)',
    'lambda': 'h = lambda u, v: v - u\n    return h(G.sound_on(p), G.sound_off(p))',
    'functions as f and g': 'f, g = G.sound_on, G.sound_off\n    return g(p) - f(p)',
    'one at a time': 'f = G.sound_on\n    g = G.sound_off\n    i = f(p)\n    return g(p) - i',
    'alias of an alias': 'u = G.sound_on\n    f = u\n    g = G.sound_off\n    return g(p) - f(p)',
    'diff as f': ON_OFF + 'f = np.diff\n    return f([on, off])',
    'helper as g': 'g = gap\n    return g(G.sound_off(p), G.sound_on(p))',
    'function as argument': 'return call(G.sound_off, p) - call(G.sound_on, p)',
    'attribute': ON_OFF + 'x.a, x.b = on, off\n    return x.b - x.a',
}
FINE = {
    'before offset': 'return [x[:, j - 500:j] for j in G.sound_off(p)]',
    'both windows': 'return [(x[:, i - 800:i], x[:, j - 500:j]) for i, j in zip(G.sound_on(p), G.sound_off(p))]',
    'same helper twice': 'return gap(G.sound_on(p), 500), gap(G.sound_off(p), 500)',
    'next onset': 'on = G.sound_on(p)\n    return np.diff(on)',
}
HELPERS = 'def call(f, p):\n    return f(p)\ndef g(x):\n    return 0\ndef gap(a, b):\n    return a - b\ndef first(p):\n    return G.sound_on(p)\ndef last(p):\n    return G.sound_off(p)\n'


@pytest.mark.parametrize('name', [*LEAKS, *FINE])
def test_the_sound_length_scan(name):
    body = {**LEAKS, **FINE}[name]
    assert bool(Scan({'m': f'{HELPERS}def f(p, x):\n    {body}\n'}).uses()) == (name in LEAKS)


def test_the_scan_sees_module_code_and_other_files():
    assert ('m', '<module>') in Scan({'m': 'on = G.sound_on(p)\noff = G.sound_off(p)\nlength = off - on\n'}).uses()
    two = {'m': 'def gap(a, b):\n    return a - b\n', 'n': 'from m import gap\nv = gap(G.sound_off(p), G.sound_on(p))\n'}
    assert ('m', 'gap') in Scan(two).uses()


def test_the_scan_follows_default_arguments():
    for head in ('def h(p, f=G.sound_on, g=G.sound_off)', 'def h(p, *, f=G.sound_on, g=G.sound_off)'):
        assert ('m', 'h') in Scan({'m': f'{head}:\n    return g(p) - f(p)\n'}).uses()
        assert ('m', 'h') in Scan({'m': f'{head}:\n    return g(p) - f(p)\nv = h(3)\n'}).uses()
    assert ('m', 'h') in Scan({'m': 'A, B = G.sound_on, G.sound_off\ndef h(p, f=A, g=B):\n    return g(p) - f(p)\n'}).uses()
    assert Scan({'m': 'h = lambda p, f=G.sound_on, g=G.sound_off: g(p) - f(p)\n'}).uses()
    assert ('m', 'h') in Scan({'m': 'def h(a, b, d=np.diff):\n    return d([a, b])\nv = h(G.sound_on(p), G.sound_off(p))\n'}).uses()
    assert not Scan({'m': 'def h(p, f=G.sound_off, n=500):\n    return f(p) - n\n'}).uses()


def test_the_scan_follows_module_and_import_aliases():
    minus = "['sound_off_sample'] - {0}(p)['sound_on_sample']\n"
    for head, name in (('LEAK = G.events\n', 'LEAK'), ('from scripts.w10_dog import events as ev\n', 'ev')):
        assert ('m', 'h') in Scan({'m': f'{head}def h(p):\n    return {name}(p)' + minus.format(name)}).uses()
    for head in ('A, B = G.sound_on, G.sound_off\n', 'from scripts.w10_dog import sound_on as A, sound_off as B\n'):
        assert ('m', 'h') in Scan({'m': f'{head}def h(p):\n    return B(p) - A(p)\n'}).uses()


# Every way into the labels. `events`, `markers` and `is_object` may be named in their own bodies in w10_dog.py and nowhere else there.
LABEL_NAMES = {'events', 'markers', 'is_object', 'Trigger'} | LABEL_SIDE
RUN_TIME = {'eval', 'exec', 'globals', 'locals', 'vars', '__dict__', 'import_module', '__import__', '*'}


def label_access(text, own=()):
    """Lines of a label-free file that name a label function or module, or a path under results/w10/labels/, anywhere: module level,
    import, alias, string, or a name built at run time. `own`: functions whose bodies are label side."""
    tree = ast.parse(text)
    skip = {id(n) for f in tree.body if isinstance(f, ast.FunctionDef) and f.name in own for n in ast.walk(f)}
    docs = {id(f.body[0].value) for f in ast.walk(tree) if isinstance(f, (ast.Module, ast.FunctionDef, ast.ClassDef))
            and ast.get_docstring(f) is not None}
    hit = []
    for n in (n for n in ast.walk(tree) if id(n) not in skip | docs):
        names = {getattr(n, a, None) for a in ('id', 'attr', 'value')} if not isinstance(n, ast.alias) else set(n.name.split('.'))
        names |= set((getattr(n, 'module', None) or '').split('.')) if isinstance(n, ast.ImportFrom) else set()
        names = {v for v in names if isinstance(v, str)}
        text = n.value if isinstance(n, ast.Constant) and isinstance(n.value, str) else ''
        path = 'labels' in text or 'class_counts' in text or '**' in text or getattr(n, 'attr', '') in ('rglob', 'walk', 'LAB')
        computed = isinstance(n, ast.Call) and getattr(n.func, 'id', '') == 'getattr' and not isinstance(n.args[1], ast.Constant)
        if names & (LABEL_NAMES | RUN_TIME) or computed or path:
            hit.append(n.lineno)
    return hit


def test_label_free_files_never_name_a_label_function():
    src = w10_sources()
    assert set(src) - LABEL_SIDE == {'w10_dog', 'w10_dog_fetch', 'w10_dog_features'}                        # a new file must be sorted
    assert label_access(src['w10_dog_features']) == [] and label_access(src['w10_dog_fetch']) == []
    trigger = [i for i, t in enumerate(src['w10_dog'].split('\n'), 1) if "'Trigger'" in t]
    assert set(label_access(src['w10_dog'], ('events', 'markers', 'is_object'))) <= set(trigger)            # load_eeg drops the channel


@pytest.mark.parametrize('plant', ['LEAK = G.events', 'from scripts.w10_dog import events as ev', 'from scripts.w10_dog import *',
                                   "LEAK = getattr(G, 'events')", "LEAK = getattr(G, 'eve' + 'nts')", "LEAK = vars(G)['events']",
                                   'from scripts import w10_dog_labels as q', 'from scripts.w10_dog_labels import load as q',
                                   'import scripts.w10_dog_labels as q', 'from scripts.w10_dog_labels import LAB',
                                   "q = np.load(OUT / 'labels' / '21_s1.npz')", "q = np.load('results/w10/labels/21_s1.npz')",
                                   "def h(s):\n    return np.load(f'{OUT}/labels/{s}.npz')", "q = open(OUT / 'labels/class_counts.csv').read()",
                                   "q = list(OUT.rglob('*.npz'))", "q = list(OUT.glob('**/*.npz'))", 'def h(p, f=G.events):\n    return f(p)',
                                   'def h(p):\n    return G.markers(p)'])
def test_label_plants_are_seen(plant):
    text = w10_sources()['w10_dog_features'] + '\n\n' + plant + '\n'
    assert label_access(text)
    if 'G.events' in plant:
        assert label_access(w10_sources()['w10_dog'] + '\n\nLEAK = events\n', ('events', 'markers', 'is_object'))


def test_the_scan_finds_a_plant_in_every_real_file():
    src = w10_sources()
    for stem in set(src) - DESCRIPTIVE:
        planted = {**src, stem: src[stem] + '\n\ndef planted(p):\n    return G.sound_off(p) + (-G.sound_on(p))\n'}
        assert (stem, 'planted') in Scan(planted).uses(), stem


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


def test_real_blank_stretches(real):
    share = {p.stem: G.blank_samples(G.load_eeg(p).x).mean() for p in real if p.stem in ('0_s2', '24_s4', '3_s1', '1_s1')}
    assert share['0_s2'] == pytest.approx(0.281, abs=0.002) and share['24_s4'] == pytest.approx(0.813, abs=0.01)
    assert 0 < share['3_s1'] < 0.01 and share['1_s1'] == 0


def test_every_real_onset_lands_on_a_recorded_pulse(real):
    for p in real:
        on, pulses = G.sound_on(p), G._sound_pulses(p)
        assert all(abs(pulses - i).min() <= 4 for i in on), p.stem
        assert (np.diff(on) > 0).all()
