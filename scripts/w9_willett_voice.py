#!/usr/bin/env python
"""W9 Day 1: rough timing of the voice inside the go period, from the microphone loudness (audioEnvelope).

Threshold, per trial: delay-period median + 20 % of the way to the go period's 98th percentile (FRAC, TOP).
The first 0.2 s after the go cue is skipped (SKIP_S), because the microphone often has a blip at the cue.
first sound = first bin above the threshold; silence before the button = bins after the last one above it.
Prints the median over trials per session, then min / median / max over the sessions with voice, also at 10 % and
30 % to show how much the threshold matters. Mouthed sessions are left out. Reads timing, so label side only.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import w9_willett as W  # noqa: E402

FRAC, TOP, SKIP_S = 0.2, 98, 0.2


def voice_times(env, delay, go, frac=FRAC):
    """(first sound after the cue, silence before the button) in seconds for one trial; None if nothing is heard."""
    base = np.median(env[slice(*delay)])
    e, skip = env[slice(*go)], int(round(SKIP_S / W.BIN_S))
    loud = np.flatnonzero(e[skip:] > base + frac * (np.percentile(e, TOP) - base)) + skip
    return (loud[0] * W.BIN_S, (len(e) - 1 - loud[-1]) * W.BIN_S) if len(loud) else None


def session(path, frac):
    env, tm = W.audio_envelope(path), W.trial_timing(path)
    t = [voice_times(env, d, g, frac) for d, g in zip(tm['delay'], tm['go'])]
    return np.median([v for v in t if v], axis=0), sum(v is None for v in t), len(t)


def main():
    files = [f for f in W.session_files('sentences')
             if 'nonvocal' not in str(W._read(f, ['speakingMode'])['speakingMode'][0])]
    if not files:
        sys.exit(f'no sentence files in {W.DATA}')
    for frac in (FRAC, 0.1, 0.3):
        res = [session(f, frac) for f in files]
        if frac == FRAC:
            for f, (m, none, n) in zip(files, res):
                print(f'{f.stem}  first sound {m[0]:.2f} s  silence before button {m[1]:.2f} s  '
                      f'({none} of {n} trials without sound)')
        lo, mid, hi = np.percentile([m for m, _, _ in res], [0, 50, 100], axis=0)
        print(f'threshold {frac:.0%}, {len(files)} sessions: first sound {mid[0]:.2f} s ({lo[0]:.2f}-{hi[0]:.2f}), '
              f'silence before button {mid[1]:.2f} s ({lo[1]:.2f}-{hi[1]:.2f})')


if __name__ == '__main__':
    main()
