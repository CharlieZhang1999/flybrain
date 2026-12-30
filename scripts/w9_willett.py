#!/usr/bin/env python
"""W9 Day 1 loader for Willett's speech-BCI recordings (participant T12, Dryad doi:10.5061/dryad.x69p8czpq).

Two layouts live in the deposit, both .mat with 20 ms bins:
  continuous   sentences/, tuningTasks/, diagnosticBlocks/: one (time x channels) array per feature for the session,
               with goTrialEpochs / delayTrialEpochs (trials x 2) and a task state per bin (trialState).
  competition  competitionData/{train,test,competitionHoldOut}/: one array per trial, go period only, no timing.

Label-free side (may be used for fitting):    load_neural, segments, rebin
Label side (scorer and figures only):         trial_timing, task_state, audio_envelope, trial_labels, iter_trials
The timing of delay / go is on the label side on purpose: if the hidden state is defined from trial timing, the
timing IS the label. Label-free functions read only neural variables and the block number from the file, so sentence
text and epochs never reach them. `segments` cuts fixed-length windows that ignore trial boundaries.
In the competition layout the trial cut itself carries timing (every bin is a go-period bin).

Epochs are stored as MATLAB indices (first bin 1, last bin included). They are converted here to Python half-open
[start, stop); on the real files the result agrees with trialState bin for bin.
"""
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import scipy.io

ROOT = Path(__file__).resolve().parents[1]
# FLYBRAIN_WILLETT_DIR points at a data folder elsewhere, e.g. another worktree's data/willett.
DATA_DIR = Path(os.environ.get('FLYBRAIN_WILLETT_DIR') or ROOT / 'data' / 'willett').expanduser()
DATA = DATA_DIR / 'extracted'
RELEASES = ('sentences', 'tuningTasks', 'diagnosticBlocks', 'competitionData')
BIN_S = 0.02
FEATURES = ('tx1', 'tx2', 'tx3', 'tx4', 'spikePow')
BLOCK_KEYS = ('blockNum', 'blockIdx')
TIMING_KEYS = ('goTrialEpochs', 'delayTrialEpochs')
# Everything else that reveals the text or the timing. Never read on the label-free side.
OTHER_LABEL_KEYS = ('trialState', 'audioEnvelope', 'audio', 'audioFeatures', 'trialDelayTimes', 'sentenceDurations',
                    'sentencesFeatures', 'decoderOutput', 'ngramPartialOutput', 'ngramFinalOutput', 'blockTypes',
                    'speakingMode')
# Per-trial text, or integer cues with the text in cueList. First key present wins.
TEXT_KEYS = ('sentenceText', 'sentences')
CUE_KEYS = ('trialCues', 'cueList')
HELD_OUT = 'HELD OUT'                # what the competition files store instead of a withheld sentence
# trialState codes. 0-2 are documented. 3 is not in the readme; it follows the go period in real-time blocks.
DELAY, SPEECH, RETURN, AFTER = 0, 1, 2, 3
PHASES = ('delay', 'go', 'return', 'after go')
# First 128 columns are area 6v, last 128 area 44 (electrode map in the readmes).
AREAS = {'6v': slice(0, 128), '44': slice(128, 256), 'all': slice(0, 256)}


@dataclass
class Neural:
    """Label-free content of one session file. `blocks[i]` is the recording block of `x[i]`."""
    session: str
    layout: str                      # 'continuous' or 'competition'
    x: list                          # list of (bins, channels) arrays: one per block, or one per stored trial
    blocks: np.ndarray
    starts: np.ndarray               # first bin of x[i] in the session array (0 for the competition layout)
    bin_s: float = BIN_S


@dataclass
class Trial:
    session: str
    index: int
    block: int
    x: np.ndarray                    # (bins, channels)
    phase: np.ndarray | None         # (bins,) trialState codes; None when the file has no timing
    go_bin: int | None               # go cue, in bins from the start of x
    text: str | None
    timing: dict = field(default_factory=dict)
    bin_s: float = BIN_S


# ---------------------------------------------------------------- label-free
def session_files(release, root=DATA):
    if release not in RELEASES:
        raise ValueError(f'release must be one of {RELEASES}')
    return sorted(Path(root, release).rglob('*.mat'))


def _present(path):
    return {name: shape for name, shape, _ in scipy.io.whosmat(str(path))}


def _read(path, keys):
    """Only the named variables are parsed, which also keeps a 256-channel session within a few GB."""
    return scipy.io.loadmat(str(path), variable_names=list(keys))


def _blocks(path, present):
    key = next((k for k in BLOCK_KEYS if k in present), None)
    if key is None:
        raise KeyError(f'{path}: no block variable {BLOCK_KEYS}; file has {sorted(present)}')
    return np.asarray(_read(path, [key])[key]).ravel().astype(np.int64)


def load_neural(path, features=('tx2',), area='6v'):
    """Neural activity of a session, features side by side, without reading any label or trial timing."""
    path, sl = Path(path), AREAS[area]
    bad = [f for f in features if f not in FEATURES]
    if bad:
        raise ValueError(f'not neural features: {bad}')
    present = _present(path)
    missing = [f for f in features if f not in present]
    if missing:
        raise KeyError(f'{path}: {missing} not in file, which has {sorted(present)}')
    blocks = _blocks(path, present)
    per_trial = present[features[0]][0] == 1
    parts = []
    for f in features:                # one feature at a time: the full array is freed before the next is read
        a = _read(path, [f])[f]
        parts.append([t[:, sl].astype(np.float32) for t in a[0]] if per_trial else a[:, sl].astype(np.float32))
        del a
    if per_trial:
        x = [np.concatenate(t, axis=1) for t in zip(*parts)]
        if len(blocks) != len(x):
            raise ValueError(f'{path}: {len(blocks)} block entries for {len(x)} trials')
        return Neural(path.stem, 'competition', x, blocks, np.zeros(len(x), np.int64))
    full = np.concatenate(parts, axis=1)
    if len(blocks) != len(full):
        raise ValueError(f'{path}: {len(blocks)} block entries for {len(full)} bins')
    edges = np.r_[0, np.flatnonzero(np.diff(blocks)) + 1, len(blocks)]
    return Neural(path.stem, 'continuous', [full[a:b] for a, b in zip(edges[:-1], edges[1:])],
                  blocks[edges[:-1]], edges[:-1])


def rebin(x, k, how='sum'):
    """Merge k consecutive bins, dropping an incomplete tail. 'sum' for threshold crossings, 'mean' for power."""
    n = len(x) // k
    y = x[:n * k].reshape(n, k, *x.shape[1:])
    return y.sum(1) if how == 'sum' else y.mean(1)


def segments(neural, seconds=2.0):
    """(n, bins, channels) back-to-back windows within each block, and the session bin each one starts at."""
    w = int(round(seconds / neural.bin_s))
    out, at = [], []
    for x, s in zip(neural.x, neural.starts):
        n = len(x) // w
        out.append(x[:n * w].reshape(n, w, x.shape[1]))
        at.append(s + w * np.arange(n))
    return np.concatenate(out), np.concatenate(at)


# ---------------------------------------------------------------- labels and timing (scorer and figures only)
def trial_timing(path):
    """dict(go=(n, 2), delay=(n, 2)) of session bins, Python half-open [start, stop), or None without epochs."""
    present = _present(path)
    if 'goTrialEpochs' not in present:
        return None
    d = _read(path, [k for k in TIMING_KEYS if k in present])
    return {short: d[k].astype(np.int64) - [1, 0] for short, k in (('go', 'goTrialEpochs'), ('delay', 'delayTrialEpochs'))
            if k in d}


def _strings(a):
    out = []
    for v in np.asarray(a).ravel():
        while isinstance(v, np.ndarray):
            v = v.ravel()[0] if v.size else ''
        out.append(str(v).strip())
    return out


def trial_labels(path):
    """Prompted text of every trial (sentence, word, phoneme or movement); None where it is withheld."""
    present = _present(path)
    key = next((k for k in TEXT_KEYS if k in present), None)
    if key is not None:
        return [None if t == HELD_OUT else t for t in _strings(_read(path, [key])[key])]
    if all(k in present for k in CUE_KEYS):
        d = _read(path, CUE_KEYS)
        names, cue = _strings(d['cueList']), d['trialCues'].ravel().astype(np.int64)
        if cue.min() < 1 or cue.max() > len(names):
            raise ValueError(f'{path}: trialCues are not 1-based indices into cueList')
        return [names[c - 1] for c in cue]
    raise KeyError(f'{path}: no text variable {TEXT_KEYS + CUE_KEYS}; file has {sorted(present)}')


def task_state(path):
    """(bins,) trialState code per bin. SPEECH is the go period: attempted speech plus the reaction time before it
    and the pause before the button press, not measured voicing."""
    return _read(path, ['trialState'])['trialState'].ravel().astype(np.int8)


def audio_envelope(path):
    """(bins,) microphone loudness, or None where no audio was recorded."""
    if 'audioEnvelope' not in _present(path):
        return None
    return _read(path, ['audioEnvelope'])['audioEnvelope'].ravel()


def iter_trials(path, features=('tx2',), area='6v', post_s=1.0):
    """Every trial with its timing and text: delay start to `post_s` after the go epoch ends (clipped to the
    block). In the competition layout a trial is the stored array, and phase and go_bin are None."""
    nd = load_neural(path, features, area)
    text = trial_labels(path)
    if nd.layout == 'competition':
        if len(text) != len(nd.x):
            raise ValueError(f'{path}: {len(text)} texts for {len(nd.x)} trials')
        for i, (x, b) in enumerate(zip(nd.x, nd.blocks)):
            yield Trial(nd.session, i, int(b), x, None, None, text[i])
        return
    tm = trial_timing(path)
    if tm is None:
        raise KeyError(f'{path}: continuous file without goTrialEpochs')
    if len(text) != len(tm['go']):
        raise ValueError(f'{path}: {len(text)} texts for {len(tm["go"])} trials')
    state = task_state(path)
    ends = nd.starts + np.array([len(x) for x in nd.x])
    post = int(round(post_s / nd.bin_s))
    for i, (g0, g1) in enumerate(tm['go']):
        j = int(np.searchsorted(nd.starts, g0, side='right') - 1)
        a = max(int(tm['delay'][i, 0]) if 'delay' in tm else int(g0), int(nd.starts[j]))
        b = min(int(g1) + post, int(ends[j]))
        yield Trial(nd.session, i, int(nd.blocks[j]), nd.x[j][a - nd.starts[j]:b - nd.starts[j]],
                    state[a:b], int(g0) - a, text[i],
                    {k: tuple(int(q) for q in v[i]) for k, v in tm.items()})
