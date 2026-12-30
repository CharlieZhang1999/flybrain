#!/usr/bin/env python
"""W9 T20 label builders for the four scoring targets of progress/week9/T20_willett_brief.md, and the playback flag.

  python scripts/w9_willett_labels.py        writes results/w9/labels/<file>.npz, labels/class_counts.csv, keep/<file>.npy

LABEL SIDE. Only the scorer (scripts/w6_label_free_score.py, W9 section) reads results/w9/labels/. Tracks are built on the
20 ms bins and then moved to the features' 60 ms grid. A 60 ms bin gets a class only if its three 20 ms bins agree.
  t1  preparing 0 (delay) / speaking 1 (voice onset to voice offset) / AMBIGUOUS 2 (go cue to onset, offset to button)
      Onset and offset come from w9_willett_voice.voice_times. Mouthed sessions and 05-26: 0.9 s after the cue, 0.6 s
      before the button; a go period too short for both is all ambiguous.
  t2  rest 0 / word 1 for every bin of a diagnostic trial, with the phase (0 delay, 1 go) and trial beside it
  t3  silent 0 / voiced 1 inside the go period, same threshold as t1; the first 0.2 s after the cue (microphone blip) and
      mixed bins are AMBIGUOUS. Not for mouthed sessions and 05-26.
  t4  cue number per 50-word trial, with its go window (first 1 s after go) and delay window (last 1 s before go) in 20 ms
      bins, because 1 s is not a whole number of 60 ms bins
NONE -1 marks bins outside every class of the target, playback included.
The fresh sentence sessions are skipped unless --fresh is given (Day 6).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import w9_willett as W  # noqa: E402
from scripts import w9_willett_features as FE  # noqa: E402
from scripts import w9_willett_voice as V  # noqa: E402

LAB = FE.OUT / 'labels'
NONE, AMBIGUOUS = -1, 2
PREPARING, SPEAKING = 0, 1
SILENT, VOICED = 0, 1
REST, WORD = 0, 1
MOUTHED_ON_S, MOUTHED_OFF_S = 0.9, 0.6
BAD_MICROPHONE = ('t12.2022.05.26',)
WINDOW_S = 1.0


def bins(seconds):
    return int(round(seconds / W.BIN_S))


def to_grid(track, start, mixed):
    """20 ms track -> 60 ms bins: the common value of the three bins, else `mixed` (NONE if any of them is NONE)."""
    tri = track[start[:, None] + np.arange(FE.R)]
    same = (tri == tri[:, :1]).all(1)
    return np.where(same, tri[:, 0], np.where((tri == NONE).any(1), NONE, mixed)).astype(np.int8)


def voice_span(env, delay, go):
    """(first, stop) 20 ms bins of the voice in one trial, or None when nothing is heard."""
    v = V.voice_times(env, delay, go)
    return None if v is None else (go[0] + bins(v[0]), go[1] - bins(v[1]))


def fixed_span(go):
    a, b = go[0] + bins(MOUTHED_ON_S), go[1] - bins(MOUTHED_OFF_S)
    return (a, b) if b > a else None


def preparing_speaking(n, timing, env=None):
    """t1 on 20 ms bins. env None: the fixed offsets."""
    y = np.full(n, NONE, np.int8)
    for d, g in zip(timing['delay'], timing['go']):
        y[slice(*d)] = PREPARING
        y[slice(*g)] = AMBIGUOUS
        span = fixed_span(g) if env is None else voice_span(env, d, g)
        if span is not None:
            y[slice(*span)] = SPEAKING
    return y


def voiced_silent(n, timing, env):
    """t3 on 20 ms bins, threshold of w9_willett_voice."""
    y = np.full(n, NONE, np.int8)
    skip = bins(V.SKIP_S)
    for d, g in zip(timing['delay'], timing['go']):
        base, e = np.median(env[slice(*d)]), env[slice(*g)]
        y[slice(*g)] = e > base + V.FRAC * (np.percentile(e, V.TOP) - base)
        y[g[0]:g[0] + skip] = AMBIGUOUS
    return y


def rest_word(n, timing, text):
    """t2 on 20 ms bins: (class, phase, trial)."""
    y, phase, trial = (np.full(n, NONE, np.int16) for _ in range(3))
    for i, (d, g, t) in enumerate(zip(timing['delay'], timing['go'], text)):
        for p, s in enumerate((slice(*d), slice(*g))):
            y[s], phase[s], trial[s] = REST if t == 'DO_NOTHING' else WORD, p, i
    return y, phase, trial


def word_windows(timing, text):
    """t4 per trial: cue number (index into names), go and delay windows, names."""
    names, cue = np.unique(text, return_inverse=True)
    go, w = timing['go'][:, 0], bins(WINDOW_S)
    if (np.diff(timing['go'])[:, 0] < w).any() or (np.diff(timing['delay'])[:, 0] < w).any():
        raise ValueError('a trial is shorter than its window')
    return cue, np.c_[go, go + w], np.c_[go - w, go], names


def trial_track(n, timing):
    y = np.full(n, NONE, np.int32)
    for i, (d, g) in enumerate(zip(timing['delay'], timing['go'])):
        y[d[0]:g[1]] = i
    return y


def build(path):
    """Write the labels and the keep flag of one file; return its row of counts."""
    tm, state = W.trial_timing(path), W.task_state(path)
    blocks = W._blocks(path, W._present(path))
    start, blk = FE.grid(blocks)
    keep = state != W.AFTER
    kept = keep[start[:, None] + np.arange(FE.R)].all(1)
    n = len(state)
    out = dict(start=start, block=blk, kept=kept)
    row = dict(file=path.stem, trials=len(tm['go']), bins=int(kept.sum()), playback_bins=int((~kept).sum()))
    if 'sentences' in path.stem:
        mode = str(W._read(path, ['speakingMode'])['speakingMode'][0])
        env = None if 'nonvocal' in mode or FE.session_of(path) in BAD_MICROPHONE else W.audio_envelope(path)
        out['trial'] = to_grid_int(trial_track(n, tm), start)
        out['t1'] = y = to_grid(preparing_speaking(n, tm, env), start, AMBIGUOUS)
        y[~kept] = NONE
        row.update(timing='fixed' if env is None else 'microphone', preparing=int((y == PREPARING).sum()),
                   speaking=int((y == SPEAKING).sum()), ambiguous=int((y == AMBIGUOUS).sum()), t1_none=int((y[kept] == NONE).sum()))
        row['ambiguous_share'] = row['ambiguous'] / row['bins']
        if env is not None:
            out['t3'] = y = to_grid(voiced_silent(n, tm, env), start, AMBIGUOUS)
            y[~kept] = NONE
            row.update(silent=int((y == SILENT).sum()), voiced=int((y == VOICED).sum()), t3_ambiguous=int((y == AMBIGUOUS).sum()))
    else:
        text = W.trial_labels(path)
        if 'diagnosticBlocks' in path.stem:
            c, phase, trial = rest_word(n, tm, text)
            out.update(t2=to_grid(c, start, NONE), phase=to_grid(phase, start, NONE), trial=to_grid_int(trial, start))
            rest = np.array([t == 'DO_NOTHING' for t in text])
            row.update(rest_trials=int(rest.sum()), word_trials=int((~rest).sum()), rest_bins=int((out['t2'] == REST).sum()),
                       word_bins=int((out['t2'] == WORD).sum()))
        else:
            cue, go, delay, names = word_windows(tm, text)
            out.update(t4=cue, go_window=go, delay_window=delay, names=names.astype(str), trial_block=blocks[tm['go'][:, 0]])
            row['words'] = len(names)
    for f in (LAB / f'{path.stem}.npz', FE.keep_path(path)):
        f.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(LAB / f'{path.stem}.npz', **out)
    np.save(FE.keep_path(path), keep)
    return row


def to_grid_int(track, start):
    """Trial number of a 60 ms bin: that of its middle 20 ms bin."""
    return track[start + 1].astype(np.int32)


def files():
    return (W.session_files('sentences') + W.session_files('diagnosticBlocks')
            + [f for f in W.session_files('tuningTasks') if 'fiftyWordSet' in f.stem])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--fresh', action='store_true', help='Day 6 only: the fresh sentence sessions as well')
    a = ap.parse_args()
    df = pd.DataFrame([build(f) for f in files() if a.fresh or not FE.is_fresh(f)])
    df.to_csv(LAB / 'class_counts.csv', index=False, float_format='%.4f')
    print(f'{len(df)} files -> {LAB}')


if __name__ == '__main__':
    main()
