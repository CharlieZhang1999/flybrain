#!/usr/bin/env python
"""W10 T21 label builder: T1, T2 and T3 of progress/week10/T21_dog_brief_DRAFT.md.

  python scripts/w10_dog_labels.py      # results/w10/labels/<session>.npz (not committed) and class_counts.csv (committed)

LABEL SIDE. Only the scorer and the supervised baselines may read these files. Run scripts/w10_dog_features.py first: the
T1 track lies on its 60 ms bins. Development dogs only.
  t1     per 60 ms bin. HEARING: from 0.1 s after sound onset to sound offset. SILENCE: a window as long as the sound that ends 0.1 s
         before onset, cut short where the previous trial has not ended yet. AMBIGUOUS: touches the 0.1 s either side of onset.
         A bin gets a class only if it lies wholly inside; NONE otherwise, and for sounds without an offset marker.
  trial  per bin: the sound it belongs to, counted from the end of the previous trial. Folds split bins by this number.
  time   per bin: seconds since the trial's start marker (baseline b); 1.538 s before onset where that marker is lost.
  word, object, match, complete, sound_s   per sound, in the order of w10_dog.sound_on. sound_s is the length (baseline e only).
  t3_*   per object marker: Fz in 20 ms bins from -0.2 to 1 s (uV, detrended, baseline removed), match, and keep = survives the
         authors' drop rule. 500 Hz sessions only: the rule counts samples.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import detrend

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import w10_dog as G  # noqa: E402
from scripts import w10_dog_features as FE  # noqa: E402

LAB = FE.OUT / 'labels'
NONE, SILENCE, HEARING, AMBIGUOUS = -1, 0, 1, 2
GUARD_S, START_S, TRIAL_S = 0.1, 1.538, 5.742           # START_S, TRIAL_S: medians, used only where a marker is lost
PRE, POST = 100, 500                                    # T3 samples at 500 Hz: -0.2 to 1 s, 600 in all, as ft_definetrial cuts
ABS_UV, REL_UV, REL_N, REL_STARTS = 110, 120, 51, 400   # the authors' rule, script lines 143-168


def hearing_mask(start, width, on, off, prev_end, fs):
    """T1 track over bins that begin at `start`. The one function that may span onset to offset."""
    y = np.full(len(start), NONE, np.int8)
    stop, g = start + width, GUARD_S * fs
    short = np.zeros(len(on), bool)
    for i in range(len(on)):
        if off[i] == G.MISSING:
            continue
        lo = on[i] - g - (off[i] - on[i])
        short[i] = lo < prev_end[i]
        y[(start >= max(lo, prev_end[i])) & (stop <= on[i] - g)] = SILENCE
        y[(start >= on[i] + g) & (stop <= off[i])] = HEARING
        y[(start < on[i] + g) & (stop > on[i] - g)] = AMBIGUOUS
    return y, short


def sound_seconds(on, off, fs):
    """Length of every sound in seconds, NaN without an offset. Input of baseline (e) and of nothing else."""
    return np.where(off == G.MISSING, np.nan, (off - on) / fs)


def authors_keep(ep):
    """True if a (channels, 600) epoch survives the authors' drop rule. `ep` is detrended and baseline-corrected."""
    if (np.abs(ep) > ABS_UV).any():
        return False
    w = np.lib.stride_tricks.sliding_window_view(ep, REL_N, axis=1)[:, :REL_STARTS]
    return not (w.max(2) + np.abs(w.min(2)) > REL_UV).any()


def object_epochs(c, at):
    """(n, channels, 600) epochs around the object, detrended, then minus the mean of -0.2 to 0 s; NaN where not usable."""
    out = np.full((len(at), len(c.uv), PRE + POST), np.nan)
    for i, s in enumerate(at):
        a, b = s - PRE, s + POST
        if s != G.MISSING and any(p <= a and b <= q for p, q in c.stretches) and np.isfinite(c.uv[:, a:b]).all():
            e = detrend(c.uv[:, a:b].astype(np.float64), axis=1)
            out[i] = e - e[:, :PRE + 1].mean(1, keepdims=True)
    return out


def session_labels(path, feat, c):
    """feat: the session's feature file; c: w10_dog_features.clean of the session."""
    e, fs = G.events(path), c.fs
    e = e[e['sound_on_sample'] != G.MISSING]
    on, off = G.sound_on(path), G.sound_off(path)
    if not np.array_equal(on, e['sound_on_sample']) or not np.array_equal(off, e['sound_off_sample']):
        raise ValueError(f'{path}: trials and sounds do not line up')
    end = np.where(e['end_sample'] == G.MISSING, on + int(TRIAL_S * fs), e['end_sample'])
    prev_end = np.r_[0, np.minimum(end[:-1], on[1:])]
    begin = np.where(e['start_sample'] == G.MISSING, on - int(START_S * fs), e['start_sample'])
    start, width = feat['start60'], int(feat['width60'])
    y, short = hearing_mask(start, width, on, off, prev_end, fs)
    trial = np.searchsorted(prev_end, start, 'right') - 1
    obj = G.events(path)
    obj = obj[obj['object_on_sample'] != G.MISSING]
    t3 = dict(t3_fz=np.zeros((0, 60)), t3_match=np.zeros(0, int), t3_keep=np.zeros(0, bool))
    if fs == 500:
        ep = object_epochs(c, obj['object_on_sample'])
        ok = np.isfinite(ep).all((1, 2))
        t3 = dict(t3_fz=ep[:, c.all_channels.index('Fz')].reshape(len(ep), 60, 10).mean(2), t3_match=obj['match'],
                  t3_keep=np.array([k and authors_keep(q) for k, q in zip(ok, ep)], bool))
    return dict(t1=y, start60=start, trial=trial, time=(start - begin[trial]) / fs, word=e['word'], object=e['object'], match=e['match'],
                complete=e['complete'], sound_s=sound_seconds(on, off, fs), silence_short=short, **t3)


def load(stem):
    with np.load(LAB / f'{stem}.npz') as d:
        return {k: d[k] for k in d.files}


def counts(stem, lab, feat):
    late, early = (np.isfinite(feat[k][:, 0, 0]) & lab['complete'] for k in ('win_late', 'win_early'))
    r = dict(dog=int(stem.split('_')[0]), session=stem, sounds=len(lab['word']), t1_silence=int((lab['t1'] == SILENCE).sum()),
             t1_hearing=int((lab['t1'] == HEARING).sum()), t1_ambiguous=int((lab['t1'] == AMBIGUOUS).sum()),
             t1_silence_cut_short=int(lab['silence_short'].sum()))
    for w in range(1, 6):
        r[f't2_late_word{w}'] = int((lab['word'][late] == w).sum())
    r['t2_late'], r['t2_early'] = int(late.sum()), int(early.sum())
    m, k = lab['t3_match'], lab['t3_keep']
    r.update(t3_match=int((m == 1).sum()), t3_mismatch=int((m == 0).sum()), t3_match_kept=int((k & (m == 1)).sum()),
             t3_mismatch_kept=int((k & (m == 0)).sum()))
    return r


def main():
    LAB.mkdir(parents=True, exist_ok=True)
    rows = []
    for p in FE.development_files():
        with np.load(FE.feature_path(p.stem)) as d:
            feat = {k: d[k] for k in d.files}
        lab = session_labels(p, feat, FE.clean(p))
        np.savez_compressed(LAB / f'{p.stem}.npz', **lab)
        rows.append(counts(p.stem, lab, feat))
    df = pd.DataFrame(rows)
    df.to_csv(LAB / 'class_counts.csv', index=False)
    print(df.drop(columns=['dog', 'session']).sum().to_string())


if __name__ == '__main__':
    main()
