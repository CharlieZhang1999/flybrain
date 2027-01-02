#!/usr/bin/env python
"""W10 T21 label-free features of the dog EEG: one file per development session under results/w10/features/ (not committed).

  python scripts/w10_dog_features.py           # builds what is missing; --force rebuilds

Reads the EEG and the sound onset and offset markers, never a word, an object or a match. Onsets and offsets only cut windows
of fixed length. Steps, in the order of progress/week10/T21_dog_brief_DRAFT.md:
  1 blanks      w10_dog.blank_samples on all six raw channels
  2 stretches   the recording is cut at blanks and at the joins of concatenated files. A stretch under 10 s is not used.
                A join is not marked in the data. It is taken at the largest one-sample jump between the last sound of one part
                and the first of the next, where no trial is running. Two joins are named by hand instead: JOIN_AT.
  3 filter      0.1-35 Hz on each stretch alone. Butterworth, forward and backward, order 5 (high-pass) and 6 (low-pass): the
                orders FieldTrip uses for the authors' settings (default 6, and 'reduce' lowers the unstable 0.1 Hz one to 5).
  4 clip        +-110 uV, for T1 and T2 only
  5 z-score     per channel and stretch, w10_dog.zscore. Samples where the raw signal of any kept channel is at the amplifier limit
                (beyond 500,000 uV) do not enter the mean and SD. They keep their value, so no bin or window is lost.
                A stretch with under 10 s of other samples uses all of its samples, and label-free training leaves it out:
                `train60` is False for its bins. Any label-free fit must take its rows from `train60`.
  6 bins        60 ms, from the first sample of each stretch, incomplete last bin dropped
Channels: per dog from results/w10/folds/dogs.json. The N400 check needs all six channels, unclipped and in uV: `uv`.
Fresh dogs have no entry in dogs.json and w10_dog refuses them, so nothing of them is ever built here.
"""
import argparse
import json
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import w10_dog as G  # noqa: E402

OUT = ROOT / 'results' / 'w10'
DOGS = OUT / 'folds' / 'dogs.json'
BAND, HP_ORDER, LP_ORDER = (0.1, 35.0), 5, 6
CLIP_UV, RAIL = 110.0, 5e5
MIN_STRETCH_S = 10.0
BIN_S, FINE_S = 0.06, 0.02                              # T1 features; N400 check
WIN_S, WIN_BINS = 1.0, 10                               # T2: 1 s as 10 means of 100 ms
SKIP_SATURATED = True                                   # samples at the amplifier limit do not enter the z-score mean and SD

# {session: {part that begins there: sample}}. The largest jump misses these two; the mains phase and the signal level break here.
# Evidence: progress/week10/dog_card.md, "Two joins placed by hand".
JOIN_AT = {'6_s1': {2: 298950}, '28_s1': {1: 304100}}


@dataclass
class Clean:
    uv: np.ndarray                                      # (all channels, samples) filtered, uV, NaN where unusable
    z: np.ndarray                                       # (kept channels, samples) clipped and z-scored, NaN where unusable
    bad: np.ndarray                                     # (samples,) blank, or in a stretch that is too short
    stretches: list                                     # [(start, stop)]
    channels: list                                      # names of the kept channels
    all_channels: list
    clipped: np.ndarray                                 # (kept channels,) share of usable samples beyond the clip
    fs: float
    unsaturated: list = ()                              # samples below the amplifier limit in each stretch


@lru_cache
def dog_table(path=None):
    return json.loads(Path(path or DOGS).read_text())['dogs']


def dog_channels(dog):
    if str(dog) not in dog_table(DOGS):
        raise PermissionError(f'dog {dog} is not a development dog')
    return dog_table(DOGS)[str(dog)]['channels']


def joins(x, first, last, fs):
    """Sample at which each later part of a concatenated file begins. first[k], last[k]: first and last sound onset of part k.
    The largest jump over all channels, each in units of its own median step, at least 6 s after the last sound of one part
    (the longest sound is 5 s) and 1 s before the first of the next; if that leaves no room, halfway."""
    out = []
    for a, b in zip(last[:-1], first[1:]):
        lo, hi = int(a + 6 * fs), int(b - fs)
        if hi - lo < 2:
            out.append(int(a + b) // 2)
            continue
        d = np.abs(np.diff(x[:, lo:hi], axis=1))
        d = d / (np.median(d, axis=1, keepdims=True) + 1e-3)
        out.append(lo + 1 + int(np.median(d, axis=0).argmax()))
    return out


def find_stretches(blank, cuts, fs):
    """[(start, stop)] between blanks and cuts, at least MIN_STRETCH_S long."""
    edge = np.flatnonzero(np.diff(np.r_[True, blank, True].astype(int)))
    out = []
    for a, b in zip(edge[::2], edge[1::2]):
        p = [a, *[c for c in cuts if a < c < b], b]
        out += [(int(i), int(j)) for i, j in zip(p[:-1], p[1:]) if j - i >= MIN_STRETCH_S * fs]
    return out


def bandpass(x, fs):
    y = sosfiltfilt(butter(LP_ORDER, BAND[1], 'low', fs=fs, output='sos'), x, axis=1)
    return sosfiltfilt(butter(HP_ORDER, BAND[0], 'high', fs=fs, output='sos'), y, axis=1)


def clean(path, skip_saturated=None):
    """Steps 1 to 5 for one session."""
    skip = SKIP_SATURATED if skip_saturated is None else skip_saturated
    keep = dog_channels(G.session_key(path)[0])
    rec = G.load_eeg(path)
    blank = G.blank_samples(rec.x)
    starts, raw = G.sound_on(path), G._raw_sound_on(path)
    part = np.r_[0, np.cumsum(np.diff(starts - raw) > 4)] if len(starts) else np.zeros(0, int)
    k = range(int(part[-1]) + 1) if len(part) else ()
    cuts = joins(rec.x, [starts[part == i][0] for i in k], [starts[part == i][-1] for i in k], rec.fs)
    for i, at in JOIN_AT.get(Path(path).stem, {}).items():
        if not starts[part == i - 1][-1] < at < starts[part == i][0]:
            raise ValueError(f'{path}: the named join {at} is not between parts {i - 1} and {i}')
        cuts[i - 1] = at
    st = find_stretches(blank, cuts, rec.fs)
    col = [rec.channels.index(c) for c in keep]
    uv = np.full(rec.x.shape, np.nan, np.float32)
    z = np.full((len(col), rec.x.shape[1]), np.nan, np.float32)
    bad, over, n_good = np.ones(len(blank), bool), np.zeros(len(col)), []
    for a, b in st:
        y = bandpass(rec.x[:, a:b].astype(np.float64), rec.fs)
        uv[:, a:b] = y
        over += (np.abs(y[col]) > CLIP_UV).sum(1)
        rail = (np.abs(rec.x[col, a:b]) > RAIL).any(0)
        n_good.append(int((~(rail | blank[a:b])).sum()))
        if not skip or n_good[-1] < MIN_STRETCH_S * rec.fs:
            rail = None                                 # off, or too little signal left for a mean and SD
        z[:, a:b] = G.zscore(np.clip(y[col], -CLIP_UV, CLIP_UV), blank[a:b], rail)
        bad[a:b] = blank[a:b]
    usable = sum(b - a for a, b in st)
    return Clean(uv, z, bad, st, list(keep), rec.channels, over / max(usable, 1), rec.fs, n_good)


def trainable(c):
    """(stretches,) False where under 10 s lie below the amplifier limit: not for label-free training."""
    return np.array([n >= MIN_STRETCH_S * c.fs for n in c.unsaturated], bool)


def bin_starts(stretches, width):
    """(start, stretch number) of every whole bin of `width` samples."""
    s = [a + width * np.arange((b - a) // width) for a, b in stretches]
    return (np.concatenate(s) if s else np.zeros(0, int)), np.repeat(np.arange(len(s)), [len(i) for i in s])


def bin_means(x, start, width):
    """(bins, channels) means. A bin with an unusable sample is NaN."""
    return x[:, start[:, None] + np.arange(width)].mean(2).T.astype(np.float32)


def windows(c, at, before, z=None):
    """(n, WIN_BINS, channels): the 1 s that ends (before=True) or starts at each marker, as 100 ms means. NaN where the marker
    is missing or the window is not clear of blanks."""
    z = c.z if z is None else z
    n, w = len(at), int(round(WIN_S * c.fs / WIN_BINS))
    out = np.full((n, WIN_BINS, len(c.channels)), np.nan, np.float32)
    for i, s in enumerate(at):
        a = s - w * WIN_BINS if before else s
        inside = any(p <= a and a + w * WIN_BINS <= q for p, q in c.stretches)
        if s != G.MISSING and inside and G.clear(c.bad, a, a + w * WIN_BINS):
            out[i] = z[:, a:a + w * WIN_BINS].reshape(len(z), WIN_BINS, w).mean(2).T
    return out


def rolled(c, rng):
    """Surrogate recording: z with every channel rolled by its own random lag inside each stretch."""
    z = c.z.copy()
    for a, b in c.stretches:
        for ch in range(len(z)):
            z[ch, a:b] = np.roll(z[ch, a:b], int(rng.integers(1, b - a)))
    return z


def session_features(path, c=None):
    c = clean(path) if c is None else c
    w, f = int(round(BIN_S * c.fs)), int(round(FINE_S * c.fs))
    s60, k60 = bin_starts(c.stretches, w)
    s20, k20 = bin_starts(c.stretches, f)
    return dict(x60=bin_means(c.z, s60, w), start60=s60, stretch60=k60, train60=trainable(c)[k60], width60=w, uv20=bin_means(c.uv, s20, f), start20=s20,
                stretch20=k20, win_late=windows(c, G.sound_off(path), True), win_early=windows(c, G.sound_on(path), False),
                channels=np.array(c.channels), all_channels=np.array(c.all_channels), clipped=c.clipped, fs=c.fs)


def development_files():
    return [p for p in G.session_files() if str(G.session_key(p)[0]) in dog_table(DOGS)]


def feature_path(stem):
    return OUT / 'features' / f'{stem}.npz'


def clipped_table():
    """One row per dog: share of usable samples beyond the clip for each kept channel (empty: channel not used), over its sessions
    weighted by their number of bins, and the session where the mean over channels is highest."""
    by_dog = {}
    for p in development_files():
        with np.load(feature_path(p.stem)) as d:
            by_dog.setdefault(G.session_key(p)[0], []).append((p.stem, len(d['x60']), list(d['channels']), d['clipped']))
    rows = []
    for dog, ss in sorted(by_dog.items()):
        share = np.average([s[3] for s in ss], axis=0, weights=[s[1] for s in ss])
        worst = max(ss, key=lambda s: s[3].mean())
        rows.append(dict(dog=dog, sessions=len(ss), bins60=sum(s[1] for s in ss), **{c: np.nan for c in ('F7', 'Fz', 'F8', 'A1', 'Cz')})
                    | {c: round(float(v), 3) for c, v in zip(ss[0][2], share)}
                    | dict(mean=round(float(share.mean()), 3), worst_session=worst[0], worst_mean=round(float(worst[3].mean()), 3)))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--force', action='store_true')
    a = ap.parse_args()
    (OUT / 'features').mkdir(parents=True, exist_ok=True)
    for p in development_files():
        if a.force or not feature_path(p.stem).exists():
            np.savez_compressed(feature_path(p.stem), **session_features(p))
    rows = []
    for p in development_files():
        with np.load(feature_path(p.stem)) as d:
            rows.append((p.stem, len(d['x60']), int(d['stretch60'].max()) + 1, int(np.isfinite(d['win_late'][:, 0, 0]).sum()),
                         int(np.isfinite(d['win_early'][:, 0, 0]).sum()),
                         ' '.join(f'{ch}:{v:.3f}' for ch, v in zip(d['channels'], d['clipped']))))
    (OUT / 'features' / 'summary.csv').write_text('session,bins60,stretches,windows_late,windows_early,clipped_share\n'
                                                  + ''.join(','.join(map(str, r)) + '\n' for r in rows))
    clipped_table().to_csv(OUT / 'features' / 'clipped_share.csv', index=False)
    print(f'{len(rows)} sessions -> {OUT / "features"}')


if __name__ == '__main__':
    main()
