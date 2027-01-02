#!/usr/bin/env python
"""W10 Day 1: fresh set, and for each development dog its folds, usable channels and kind of stimuli.

  python scripts/w10_dog_folds.py     # results/w10/folds/fresh.json and dogs.json

Of the fresh dogs only headers and marker files are read. Nothing is fitted or scored here. An existing fresh.json is checked, never redrawn.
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
NO_OFFSETS = 'fewer than 10 sounds with an offset marker, so hardly any T1 bin'
MIN_PART = 10                                           # a shorter recording part joins the part before it
RAIL, RAIL_TRIALS, SPAN_S = 5e5, 0.05, (1.6, 6.0)       # uV; share of trials; seconds before and after sound onset
DROPPED = 'FCz'                                         # left out for every dog: saturated in 25 of 61 development sessions
SAME_MS, MAX_LENGTHS = 8, 3                             # repeated recordings: at most 3 sound lengths for every word


def draw(onsets):
    """(pool, fresh): 5 dogs from those with >= 100 sound onsets, the two example dogs excluded."""
    pool = sorted(d for d, n in onsets.items() if n >= MIN_ONSETS and d not in SHOWN)
    return pool, sorted(np.random.default_rng(0).choice(pool, N_FRESH, replace=False).tolist())


def join_parts(sizes):
    """Trials per recording part, in order; a part with fewer than MIN_PART trials joins the one before it."""
    out = []
    for n in sizes:
        if out and (n < MIN_PART or out[-1] < MIN_PART):
            out[-1] += n
        else:
            out.append(n)
    return out


def plan(sessions, parts):
    """Folds over `sessions` (names), parts[s] = usable trials per recording part of that file. Two or more sessions:
    leave one out. One session with two or more parts: leave one part out. Otherwise 5 contiguous blocks.
    Part and block folds are [first, last + 1) positions in the list of usable trials of that session."""
    if len(sessions) >= 2:
        return dict(scheme='leave-session-out', rule=f'{len(sessions)} usable sessions', folds=[dict(test=s, train=[t for t in sessions if t != s]) for s in sessions])
    s = sessions[0]
    n, size = sum(parts[s]), join_parts(parts[s])
    if len(size) >= 2:
        name, rule, edges = 'leave-part-out', f'one usable session, {len(size)} recording parts', np.r_[0, np.cumsum(size)].tolist()
        if len(size) < len(parts[s]):
            rule += f' (a part with fewer than {MIN_PART} trials was joined to its neighbour)'
    else:
        name, rule = 'leave-block-out', f'one usable session, one recording part: {N_BLOCKS} contiguous blocks'
        edges = np.linspace(0, n, N_BLOCKS + 1).round().astype(int).tolist()
    return dict(scheme=name, rule=rule, session=s, n_trials=n,
                folds=[dict(test=[a, b]) for a, b in zip(edges[:-1], edges[1:])])


def sizes(part):
    return np.unique(part, return_counts=True)[1].tolist()


def saturated_share(files):
    """{channel: share of the dog's trials in which it reaches the amplifier limit}, from 1.6 s before to 6 s after onset."""
    hit, n = 0, 0
    for p in files:
        rec = G.load_eeg(p)
        rail = np.abs(rec.x) > RAIL
        for i in G.sound_on(p):
            hit = hit + rail[:, max(0, i - int(SPAN_S[0] * rec.fs)):i + int(SPAN_S[1] * rec.fs)].any(1)
            n += 1
    return dict(zip(rec.channels, (hit / n).round(3).tolist()))


def n_lengths(ms):
    """Number of distinct sound lengths; neighbours within SAME_MS are one."""
    ms = np.sort(ms)
    return int(len(ms) > 0) + int((np.diff(ms) > SAME_MS).sum())


def stimuli(files):
    """('repeated recordings' or 'many recordings', distinct sound lengths per word) over all complete trials of a dog."""
    ms, word = [], []
    for p in files:
        e = G.events(p)
        e = e[e['complete']]
        ms.append((e['sound_off_sample'] - e['sound_on_sample']) * 1000 / G.read_header(p)['fs'])
        word.append(e['word'])
    ms, word = np.concatenate(ms), np.concatenate(word)
    k = [n_lengths(ms[word == w]) for w in range(1, 6)]
    return ('repeated' if max(k) <= MAX_LENGTHS else 'many') + ' recordings', k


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

    path_of, out = {p.stem: p for p in files}, {}
    for d, ss in dogs.items():
        if d in fresh:
            continue
        mine = [path_of[s] for s in ss]
        on_parts = {p.stem: sizes(G.sound_on(p) - G._raw_sound_on(p)) for p in mine}
        ev = {p.stem: G.events(p) for p in mine}
        t_parts = {s: sizes(e['part'][e['complete']]) for s, e in ev.items()}
        share = saturated_share(mine)
        keep = [c for c, v in share.items() if c != DROPPED and v <= RAIL_TRIALS]
        kind, k = stimuli(mine)
        offsets = {p.stem: int((G.sound_off(p) != G.MISSING).sum()) for p in mine}
        t1 = [s for s in ss if offsets[s] >= MIN_LABELLED]
        t2 = [s for s in ss if labelled[s] >= MIN_LABELLED]
        out[d] = dict(sessions=ss, onsets={s: onsets[s] for s in ss}, labelled_trials={s: labelled[s] for s in ss},
                      channels=keep, n_channels=len(keep), saturated_trials=share,
                      stimuli=kind, sound_lengths_per_word=k, T1=plan(t1, on_parts), T2=plan(t2, t_parts),
                      T1_left_out={s: NO_OFFSETS for s in ss if s not in t1},
                      T2_left_out={s: NO_LABELS for s in ss if s not in t2})
    (OUT / 'dogs.json').write_text(json.dumps(dict(
        note='Plan only, no fold has been run. T1 folds are over sound onsets, T2 folds over complete labelled trials.',
        channel_rule=f'{DROPPED} dropped for every dog; any other channel dropped for a dog when it exceeds {RAIL:g} uV in more than '
                     f'{RAIL_TRIALS:.0%} of its trials, {SPAN_S[0]} s before to {SPAN_S[1]} s after sound onset',
        stimuli_rule=f'repeated recordings: no word has more than {MAX_LENGTHS} distinct sound lengths over all complete trials of the '
                     f'dog (lengths within {SAME_MS} ms of a neighbour count as one); otherwise many recordings',
        dogs=out), indent=1) + '\n')
    print('pool', pool, 'fresh', fresh)
    for d, v in out.items():
        print(d, v['channels'], v['stimuli'], '|', v['T1']['rule'], '|', v['T2']['rule'], v['T2_left_out'])


if __name__ == '__main__':
    main()
