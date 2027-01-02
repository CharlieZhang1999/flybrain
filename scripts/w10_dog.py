"""W10 dog EEG loader (Boros, Magyari et al. 2024, Figshare 24499297).

Two sides, kept apart:
  label-free     load_eeg(path), blank_samples(x), clear(blank, a, b), zscore(x, blank), sound_on(path), sound_off(path),
                 count_sound_on(path); they use read_header, marker_file and _check_fresh
  labels         events(path): word, object, match, and the other trial times
                 markers(path): every marker code, so the word codes too

Label-free code may import only the first group. Three things would leak the word without looking like a label:
  - the seventh recorded channel, `Trigger`, holds the marker codes, so load_eeg never returns it (sound_on looks only for code 2 in it);
  - offset minus onset is the length of the recording that was played, and in some dogs that length names the word. The
    onset and the offset are used only to cut windows of fixed length, never as features, and label-free code never
    computes offset minus onset or cuts from onset to offset (tests/test_w10_dog.py checks every scripts/w10_*.py);
  - the code of the object marker holds both word and object.
So object times come only from events(), and sound_on() and sound_off() skip every line that is not code 2 or 3.

Do not take positions from a .vmrk yourself: in concatenated sessions they are wrong by seconds (see onset_shifts).

`path` is the .vhdr of a session, e.g. data/dog_boros2024/21_s3.vhdr. Samples are 0-based array indices.
"""
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get('FLYBRAIN_DOG_DIR') or ROOT / 'data' / 'dog_boros2024').expanduser()
FRESH = ROOT / 'results' / 'w10' / 'folds' / 'fresh.json'
TRIGGER = 'Trigger'
DTYPES = {'IEEE_FLOAT_32': '<f4', 'INT_16': '<i2'}
MISSING = -1
MAX_STEP_S = 5.2                # longest step inside a complete trial: 4.98 s, the sound itself


@dataclass
class Eeg:
    x: np.ndarray           # channels x samples, float32, as stored (no filter, no re-reference)
    channels: list
    fs: float               # Hz
    dog: int
    session: str            # '21_s3'


def session_key(path):
    dog, s = re.fullmatch(r'(\d+)_s(\d+)', Path(path).stem).groups()
    return int(dog), int(s)


def session_files(root=None):
    return sorted(Path(root or DATA).glob('*_s*.vhdr'), key=session_key)


def read_header(path):
    """dict of channels, fs, dtype, resolution per channel, n_samples and the files. Reads the .vhdr and the .eeg size."""
    path, sec, kv = Path(path), None, {}
    for line in path.read_text(encoding='utf-8', errors='replace').splitlines():
        line = line.strip()
        if line.startswith('['):
            sec = line.strip('[]')
        elif '=' in line and not line.startswith(';'):
            k, v = line.split('=', 1)
            kv[sec, k] = v
    c = lambda k: kv['Common Infos', k]
    if c('DataOrientation') != 'MULTIPLEXED' or c('DataFormat') != 'BINARY':
        raise ValueError(f'{path.name}: only binary multiplexed files are supported')
    n = int(c('NumberOfChannels'))
    ch = [(kv['Channel Infos', f'Ch{i}'].split(',') + ['', ''])[:3] for i in range(1, n + 1)]
    dtype = np.dtype(DTYPES[kv['Binary Infos', 'BinaryFormat']])
    eeg = path.with_suffix('.eeg')                      # the DataFile entry holds the authors' original name
    size = eeg.stat().st_size
    if size % (n * dtype.itemsize):
        raise ValueError(f'{eeg.name}: size is not a whole number of samples')
    return dict(channels=[a[0] for a in ch], resolution=[float(a[2] or 1) for a in ch], fs=1e6 / float(c('SamplingInterval')),
                dtype=dtype, n_samples=size // (n * dtype.itemsize), eeg=eeg, marker_name=Path(c('MarkerFile')).name)


def fresh_dogs():
    """Dogs held out until the last day. Fixed in results/w10/folds/fresh.json before any analysis."""
    return set(json.loads(FRESH.read_text())['fresh'])


def load_eeg(path, allow_fresh=False):
    """The EEG channels of a session. Opens the .vhdr and the .eeg, never the marker file; the Trigger channel is left out.
    A dog of the fresh set is refused unless allow_fresh is set, which only the last-day run may do."""
    _check_fresh(path, allow_fresh)
    h = read_header(path)
    keep = [i for i, c in enumerate(h['channels']) if c != TRIGGER]
    raw = np.memmap(h['eeg'], h['dtype'], 'r', shape=(h['n_samples'], len(h['channels'])))
    x = (raw[:, keep] * np.array(h['resolution'], np.float32)[keep]).T.astype(np.float32)
    return Eeg(np.ascontiguousarray(x), [h['channels'][i] for i in keep], h['fs'], session_key(path)[0], Path(path).stem)


def blank_samples(x):
    """(samples,) True where the amplifier wrote its test signal instead of EEG: every channel at 0 or every channel at
    100 uV. The 100 is stored as 99.99988, hence the tolerance. `x` must hold all channels load_eeg returned."""
    return (np.abs(x) < 0.01).all(0) | (np.abs(x - 100) < 0.01).all(0)


def clear(blank, start, stop):
    """True if the window [start, stop) lies inside the recording and holds no blank sample."""
    return 0 <= start < stop <= len(blank) and not blank[start:stop].any()


def zscore(x, blank, leave_out=None):
    """channels x samples, z-scored per channel with the mean and SD of the samples that are not blank; blank samples
    become NaN. Samples in `leave_out` do not enter the mean and SD either, but keep a value. Call it on one recording part at
    a time."""
    good = x[:, ~blank if leave_out is None else ~(blank | leave_out)].astype(np.float64)
    if not good.shape[1]:
        return np.full(x.shape, np.nan, np.float32)
    sd = good.std(1, keepdims=True)
    z = ((x - good.mean(1, keepdims=True)) / np.where(sd > 0, sd, 1)).astype(np.float32)
    z[:, blank] = np.nan
    return z


def marker_file(path):
    """<stem>.vmrk, or the file the header names (dog 5 keeps the authors' original name)."""
    p = Path(path).with_suffix('.vmrk')
    return p if p.exists() else p.with_name(read_header(path)['marker_name'])


def _check_fresh(path, allow_fresh):
    if not allow_fresh and session_key(path)[0] in fresh_dogs():
        raise PermissionError(f'{Path(path).stem}: fresh dog, held out until the last day')


def _sound_pulses(path):
    """Samples at which the recorded Trigger channel turns to code 2. No other code is returned."""
    h = read_header(path)
    raw = np.memmap(h['eeg'], h['dtype'], 'r', shape=(h['n_samples'], len(h['channels'])))
    on = (np.rint(raw[:, h['channels'].index(TRIGGER)]).astype(np.int64) & 255) == 2    # 11_s1 has junk in the high byte
    return np.flatnonzero(on & ~np.r_[False, on[:-1]])


def onset_shifts(at, pulses, tol=4, look=10):
    """Samples to add to each marker position in `at` so that it lands on a recorded pulse.

    The marker files of concatenated sessions are wrong from the second part on: their positions are too early by a
    constant per part (thousands of samples), while the Trigger channel is stored in the same samples as the EEG. The
    shift starts at 0 and changes only where the following onsets stop matching; then the smallest new value that fits
    them is taken. An onset without a pulse keeps the shift of the onset before it."""
    at, pulses = np.asarray(at, np.int64), np.asarray(pulses, np.int64)

    def fit(x):                                         # share of onsets x that have a pulse within tol
        if not len(pulses):
            return 0.0
        k = np.clip(np.searchsorted(pulses, x), 1, len(pulses) - 1) if len(pulses) > 1 else np.zeros(len(x), int)
        return float((np.minimum(abs(pulses[k] - x), abs(pulses[k - 1] - x)) <= tol).mean())
    out, cur = np.zeros(len(at), np.int64), 0
    for i in range(len(at)):
        nxt = at[i:i + look]
        if fit(at[i:i + 1] + cur) < 1 and fit(nxt + cur) < 0.5:
            for c in pulses[pulses > at[i] + cur] - at[i]:
                if fit(at[i:i + look] + c) >= 0.8 or fit(at[i:i + 3] + c) == 1 and len(nxt) >= 3:
                    cur = int(c)
                    break
        out[i] = cur
    return out


def _raw_sound_on(path, code=2):
    """Positions of the code-2 lines (code 3 for sound off) as the marker file gives them, 0-based. Other lines are
    skipped unparsed."""
    with open(marker_file(path), encoding='utf-8', errors='replace') as f:
        hit = (re.match(rf'Mk\d+=trigger,{code},(\d+),', line) for line in f)
        return np.array([int(m[1]) - 1 for m in hit if m], np.int64)


def count_sound_on(path):
    """Number of sound onsets. Reads the marker file only, so it is allowed for fresh dogs."""
    return len(_raw_sound_on(path))


def sound_on(path, allow_fresh=False):
    """(n,) samples at which a sound starts: the state boundary, corrected with onset_shifts."""
    _check_fresh(path, allow_fresh)
    at = _raw_sound_on(path)
    return at + onset_shifts(at, _sound_pulses(path))


def sound_off(path, allow_fresh=False):
    """(n,) samples at which each sound of sound_on() ends, MISSING where that marker was lost. For cutting windows of
    fixed length only: see the top of this file."""
    _check_fresh(path, allow_fresh)
    on, off = _raw_sound_on(path), _raw_sound_on(path, 3)
    shift = onset_shifts(on, _sound_pulses(path))
    if not len(on) or not len(off):
        return np.full(len(on), MISSING, np.int64)
    k = np.searchsorted(off, on, 'right')
    hit = off[np.minimum(k, len(off) - 1)]
    limit = np.minimum(on + MAX_STEP_S * read_header(path)['fs'], np.r_[on[1:], np.iinfo(np.int64).max])
    return np.where((k < len(off)) & (hit < limit), hit + shift, MISSING)


# ---------------------------------------------------------------- labels (scorer and supervised baselines only)
ORDER = {1: 0, 2: 1, 3: 2, 4: 3, 5: 5}                  # place in a trial; an object marker has place 4
FIELDS = ('start', 'sound_on', 'sound_off', 'window_close', 'object_on', 'end')
CORRUPT = {'11_s1'}                                     # marker codes damaged: only the sound onsets are usable
TRIAL_DTYPE = [('trial', 'i8'), *[(f + '_sample', 'i8') for f in FIELDS],
               ('word', 'i8'), ('object', 'i8'), ('match', 'i8'), ('complete', '?'), ('part', 'i8')]


def markers(path):
    """LABEL SIDE: the codes hold word and object. (codes, samples) of the `trigger` lines. Each marker is normally written twice, as `trigger` and as `stimtype`;
    11_s2 has only the `trigger` lines, so those are the ones to read."""
    text = marker_file(path).read_text(encoding='utf-8', errors='replace')
    m = re.findall(r'^Mk\d+=trigger,(\d+),(\d+),', text, re.M)
    a = np.array(m, np.int64).reshape(-1, 2)
    return a[:, 0], a[:, 1] - 1


def is_object(code):
    return 111 <= code <= 155 and 1 <= code // 10 % 10 <= 5 and 1 <= code % 10 <= 5


def events(path, aligned=True, allow_fresh=False):
    """Structured array, one row per trial that has a sound onset or an object marker.

    Times are samples, MISSING where the marker is absent. word and object are 1-5 within a dog, match is 1, 0 or MISSING.
    `complete` means sound on, sound off, window close, object and end are all there. The start marker is not
    required: it is often lost at the beginning of a file. `part` counts the recordings inside a concatenated file.

    aligned=False leaves the sample positions as the marker file has them, wrong in concatenated files. It reads no .eeg
    data, so it is the only form allowed for fresh dogs: use it for counts, never to cut out EEG."""
    if aligned:
        _check_fresh(path, allow_fresh)
    codes, at = markers(path)
    step = MAX_STEP_S * read_header(path)['fs']
    if Path(path).stem in CORRUPT:
        codes, at = codes[codes == 2], at[codes == 2]
    rows, cur, last = [], {}, (9, 0)
    for c, s in zip(codes.tolist(), at.tolist()):
        place = 4 if is_object(c) else ORDER.get(c)
        if place is None:                               # 255 (recording start or splice), 6 (older sessions), 220, ...
            continue
        if place <= last[0] or s - last[1] > step:      # a marker that cannot follow the last one opens a new trial
            cur = {}
            rows.append(cur)
        cur[FIELDS[place]] = s
        if place == 4:
            cur['word'], cur['object'] = c // 10 % 10, c % 10
        last = place, s
    rows = [r for r in rows if 'sound_on' in r or 'object_on' in r]
    out = np.zeros(len(rows), TRIAL_DTYPE)
    for i, r in enumerate(rows):
        times = [r.get(f, MISSING) for f in FIELDS]
        w, o = r.get('word', MISSING), r.get('object', MISSING)
        out[i] = (i, *times, w, o, int(w == o) if w > 0 else MISSING, MISSING not in times[1:], 0)
    if aligned:
        raw = _raw_sound_on(path)
        shift = onset_shifts(raw, _sound_pulses(path))
        first = np.array([r.get('sound_on', r.get('object_on')) for r in rows], np.int64)
        if len(raw) and len(rows):
            add = shift[np.clip(np.searchsorted(raw, first, 'right') - 1, 0, None)]
            for f in FIELDS:
                col = out[f + '_sample']
                col[col != MISSING] += add[col != MISSING]
            out['part'] = np.searchsorted(np.unique(shift), add)
    return out
