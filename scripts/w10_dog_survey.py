#!/usr/bin/env python
"""W10 Day 1: progress/week10/dog_sessions.csv, one row per session file, and the numbers quoted in dog_card.md.

  python scripts/w10_dog_survey.py

Counts and times only, nothing is fitted. For the fresh dogs only headers and marker files are read, so the columns that
need the recording (marker shift, saturated channels) stay empty for them."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import w10_dog as G  # noqa: E402

CSV = ROOT / 'progress' / 'week10' / 'dog_sessions.csv'
RAIL = 5e5                                              # uV: the amplifier limit is about 551,000


def steps_ms(e, fs):
    """Milliseconds from sound onset to each marker, complete trials only."""
    c = e[e['complete']]
    return {f: (c[f + '_sample'] - c['sound_on_sample']) * 1000 / fs for f in ('sound_off', 'object_on', 'end')}


def row(p, fresh):
    h, (dog, _) = G.read_header(p), G.session_key(p)
    is_fresh = dog in fresh
    e = G.events(p, aligned=not is_fresh)
    c, fs, codes = e[e['complete']], h['fs'], G.markers(p)[0]
    med = {k: float(np.median(v)) if len(v) else np.nan for k, v in steps_ms(e, fs).items()}
    st = c[c['start_sample'] != G.MISSING]
    r = dict(dog=dog, session=p.stem, original_name=Path(h['marker_name']).stem, fresh=is_fresh,
             concatenated='concatenated' in h['marker_name'], fs_hz=fs, channels=len(h['channels']) - 1,
             minutes=h['n_samples'] / fs / 60, sound_onsets=G.count_sound_on(p), labelled_trials=len(c),
             **{f'word{w}': int((c['word'] == w).sum()) for w in range(1, 6)},
             match=int((c['match'] == 1).sum()), mismatch=int((c['match'] == 0).sum()),
             start_to_sound_ms=float(np.median(st['sound_on_sample'] - st['start_sample']) * 1000 / fs) if len(st) else np.nan,
             sound_ms=med['sound_off'], sound_to_object_ms=med['object_on'], sound_to_end_ms=med['end'],
             code_255=int((codes == 255).sum()), parts=np.nan, shift_s='', saturated='', trials_saturated_fz=np.nan,
             longest_gap_s=np.nan, blank_share=np.nan, trials_blank=np.nan)
    if not is_fresh:                                    # gaps depend on corrected positions
        on, rec = G.sound_on(p), G.load_eeg(p)
        rail = np.abs(rec.x) > RAIL
        fz = rail[rec.channels.index('Fz')]
        blank = G.blank_samples(rec.x)
        sh = np.unique(on - G._raw_sound_on(p))
        r.update(parts=len(sh), shift_s=' '.join(f'{s / fs:.1f}' for s in sh if s > 4),
                 saturated=' '.join(ch for ch, v in zip(rec.channels, rail.mean(1)) if v > 0.5),
                 trials_saturated_fz=int(sum(fz[i:i + int(6 * fs)].any() for i in on)), longest_gap_s=float(np.diff(on).max() / fs),
                 blank_share=round(float(blank.mean()), 4),
                 trials_blank=int(sum(blank[max(0, i - int(1.6 * fs)):i + int(6 * fs)].any() for i in on)))
    return r


def summary(df, files, fresh):
    print(f'{df.dog.nunique()} dogs, {len(df)} sessions, {df.minutes.sum() / 60:.1f} h, {df.sound_onsets.sum()} onsets, '
          f'{df.labelled_trials.sum()} complete; match {df.match.sum()} mismatch {df.mismatch.sum()}')
    g = df.groupby('dog')
    t = g[['sound_onsets', 'labelled_trials', *[f'word{w}' for w in range(1, 6)], 'match', 'mismatch', 'minutes']].sum()
    t.insert(0, 'sessions', g.size())
    print(t.round(0).astype(int).to_string())
    steps = [steps_ms(G.events(p, aligned=False), G.read_header(p)['fs']) for p in files]   # differences inside a trial
    for k in steps[0]:
        v = np.concatenate([s[k] for s in steps])
        print(k, len(v), 'min', v.min(), 'median', np.median(v), 'max', v.max())
    print('start to sound', np.nanmedian(df.start_to_sound_ms))
    conc = df[df.concatenated & ~df.fresh]
    late = sum(int((G.sound_on(p) - G._raw_sound_on(p) > 4).sum()) for p in files if G.session_key(p)[0] not in fresh)
    print(f'development: {len(conc)} concatenated, shifted {int((conc.shift_s != "").sum())}, onsets moved {late} of '
          f'{df[~df.fresh].sound_onsets.sum()}; fresh concatenated {int((df.concatenated & df.fresh).sum())}')
    sat = df[~df.fresh & (df.saturated != '')]
    print('sessions with a saturated channel', len(sat), 'of', int((~df.fresh).sum()),
          pd.Series(' '.join(sat.saturated).split()).value_counts().to_dict())
    b = df[df.blank_share > 0].sort_values('blank_share', ascending=False)
    print(b[['session', 'blank_share', 'trials_blank']].to_string())
    gap = df[~df.fresh].nlargest(5, 'longest_gap_s')
    print(gap[['session', 'longest_gap_s']].to_string())


def main():
    files, fresh = G.session_files(), G.fresh_dogs()
    df = pd.DataFrame([row(p, fresh) for p in files])
    CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(CSV, index=False, float_format='%.5g')
    summary(df, files, fresh)


if __name__ == '__main__':
    main()
