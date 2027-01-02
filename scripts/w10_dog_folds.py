#!/usr/bin/env python
"""W10 Day 1: fresh set and fold plan for the dog EEG. Reads headers and marker files only, never an EEG sample.

  python scripts/w10_dog_folds.py     # results/w10/folds/fresh.json and dogs.json

Nothing is fitted or scored here. An existing fresh.json is checked, never redrawn.
"""
import json
from pathlib import Path

import numpy as np

from scripts import w10_dog as G

OUT = G.ROOT / 'results' / 'w10' / 'folds'
MIN_ONSETS, N_FRESH, N_BLOCKS = 100, 5, 5
SHOWN = (0, 21)                                         # opened by the examples page, so they cannot be fresh
MIN_LABELLED = 10                                       # fewer labelled trials cannot hold two per word: no T2 fold
NO_LABELS = 'fewer than 10 complete labelled trials'


def draw(onsets):
    """(pool, fresh): 5 dogs from those with >= 100 sound onsets, the two example dogs excluded."""
    pool = sorted(d for d, n in onsets.items() if n >= MIN_ONSETS and d not in SHOWN)
    return pool, sorted(np.random.default_rng(0).choice(pool, N_FRESH, replace=False).tolist())


def plan(sessions, n):
    """Folds over `sessions` (names) with n[s] usable trials: leave one session out, or 5 contiguous blocks of trials.
    Block folds are [first, last + 1) positions in the list of usable trials of that session."""
    if len(sessions) >= 2:
        return dict(scheme='leave-session-out', folds=[dict(test=s, train=[t for t in sessions if t != s]) for s in sessions])
    s = sessions[0]
    edges = np.linspace(0, n[s], N_BLOCKS + 1).round().astype(int).tolist()
    return dict(scheme='leave-block-out', session=s, n_trials=n[s],
                folds=[dict(test=[a, b]) for a, b in zip(edges[:-1], edges[1:])])


def main():
    files = G.session_files()
    onsets, labelled = {}, {}
    for p in files:
        onsets[p.stem] = G.count_sound_on(p)
        labelled[p.stem] = int(G.events(p, aligned=False)['complete'].sum())
    dogs = {}
    for p in files:
        dogs.setdefault(G.session_key(p)[0], []).append(p.stem)
    per_dog = {d: sum(onsets[s] for s in ss) for d, ss in dogs.items()}
    pool, fresh = draw(per_dog)
    f = dict(rule='5 dogs, numpy default_rng(0).choice without replacement, from the sorted list of dogs with >= 100 real sound '
                  'onsets, dogs 0 and 21 excluded because the examples page opens them',
             rule_note='The plan said 200 trials, but it counted every marker twice (trigger and stimtype lines). Threshold in '
                       'real onsets agreed with the Chief Of Staff on 2027-01-01, before the draw.',
             onsets_total=sum(per_dog.values()), onsets_per_dog=per_dog, pool=pool, fresh=fresh,
             fresh_sessions={d: dogs[d] for d in fresh},
             day1_contact='headers and marker files only; w10_dog.load_eeg refuses these dogs unless allow_fresh=True')
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'fresh.json'
    f = json.loads(json.dumps(f))
    if path.exists() and json.loads(path.read_text())['fresh'] != f['fresh']:
        raise SystemExit('the fresh set on disk differs from the rule; it is fixed and will not be redrawn')
    path.write_text(json.dumps(f, indent=1) + '\n')

    out = {}
    for d, ss in dogs.items():
        if d in fresh:
            continue
        t2 = [s for s in ss if labelled[s] >= MIN_LABELLED]
        out[d] = dict(sessions=ss, onsets={s: onsets[s] for s in ss}, labelled_trials={s: labelled[s] for s in ss},
                      T1=plan(ss, onsets), T2=plan(t2, labelled),
                      T2_left_out={s: NO_LABELS for s in ss if s not in t2})
    (OUT / 'dogs.json').write_text(json.dumps(dict(
        note='Plan only, no fold has been run. T1 folds are over sound onsets, T2 folds over complete labelled trials.',
        dogs=out), indent=1) + '\n')
    print('pool', pool, 'fresh', fresh)
    for d, v in out.items():
        print(d, v['T1']['scheme'], v['T2']['scheme'], v['T2_left_out'])


if __name__ == '__main__':
    main()
