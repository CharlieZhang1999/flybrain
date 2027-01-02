#!/usr/bin/env python
"""W9 T20 fold manifests, results/w9/folds/. Needs only the file names and the block numbers.

  sessions.json              primary: 5 leave-sessions-out folds, consecutive in date (np.array_split), fresh set apart
  blocks_<file>.json         secondary: 5 leave-blocks-out folds inside each sentence session and the 50-word file,
                             blocks dealt by bl.folds (seed bl.SEED), as the fly episodes were
  diagnostic.json            target 2: 5 folds of consecutive diagnostic days (Amendment 1), all 16 days
Every fold lists its CEBRA early-stopping validation blocks: 12.5 % of the training blocks (T16: 12 of 96 episodes),
rounded, at least one per training session, drawn with T16's generator (bl.SEED + 77 + fold). fit + val = train.
Half of the diagnostic days have a single block, so there the 12.5 % are drawn from all training blocks together and a day
can lie wholly in fit or in val.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import w5_hidden_state_baseline as bl  # noqa: E402
from scripts import w9_willett as W  # noqa: E402
from scripts import w9_willett_features as FE  # noqa: E402

DIR = FE.OUT / 'folds'
N_FOLD, VAL_SHARE = 5, 12 / 96


def split_val(blocks, rng):
    blocks = sorted(int(b) for b in blocks)
    n = max(1, int(round(VAL_SHARE * len(blocks))))
    val = sorted(int(b) for b in rng.permutation(blocks)[:n])
    return dict(fit=[b for b in blocks if b not in val], val=val)


def session_folds(blocks, fresh):
    """blocks: {session: [block, ...]} of every sentence session."""
    dev = sorted(s for s in blocks if s not in fresh)
    out = []
    for k, test in enumerate(np.array_split(dev, N_FOLD)):
        rng = np.random.default_rng(bl.SEED + 77 + k)
        train = {s: split_val(blocks[s], rng) for s in dev if s not in test}
        out.append(dict(fold=k, test={str(s): sorted(int(b) for b in blocks[s]) for s in test}, train=train))
    return dict(scheme='leave-sessions-out, consecutive in date', fresh=sorted(fresh), folds=out)


def block_folds(blocks):
    out = []
    for k, test in enumerate(bl.folds(np.sort(blocks), N_FOLD, bl.SEED)):
        rng = np.random.default_rng(bl.SEED + 77 + k)
        out.append(dict(fold=k, test=[int(b) for b in test], train=split_val(np.setdiff1d(blocks, test), rng)))
    return dict(scheme='leave-blocks-out within the session', folds=out)


def day_folds(blocks):
    """blocks: {day: [block, ...]} of the diagnostic files."""
    days, out = sorted(blocks), []
    for k, test in enumerate(np.array_split(days, N_FOLD)):
        rng = np.random.default_rng(bl.SEED + 77 + k)
        pairs = [(d, int(b)) for d in days if d not in test for b in sorted(blocks[d])]
        val = {pairs[i] for i in rng.permutation(len(pairs))[:max(1, int(round(VAL_SHARE * len(pairs))))]}
        train = {}
        for q in pairs:
            train.setdefault(q[0], dict(fit=[], val=[]))['val' if q in val else 'fit'].append(q[1])
        out.append(dict(fold=k, test={str(d): sorted(int(b) for b in blocks[d]) for d in test}, train=train))
    return dict(scheme='leave-diagnostic-days-out, consecutive in date', folds=out)


def blocks_of(path):
    return np.unique(W._blocks(path, W._present(path)))


def main():
    DIR.mkdir(parents=True, exist_ok=True)
    sent = {FE.session_of(f): f for f in W.session_files('sentences')}
    if not sent:
        sys.exit(f'no sentence files in {W.DATA}')
    blocks = {s: blocks_of(f) for s, f in sent.items()}
    made = {'sessions': session_folds(blocks, FE.FRESH)}
    made['diagnostic'] = day_folds({FE.session_of(f): blocks_of(f) for f in W.session_files('diagnosticBlocks')})
    within = [f for s, f in sent.items() if s not in FE.FRESH]
    within += [f for f in W.session_files('tuningTasks') if 'fiftyWordSet' in f.stem]
    for f in within:
        made[f'blocks_{f.stem}'] = block_folds(blocks_of(f))
    for name, m in made.items():
        (DIR / f'{name}.json').write_text(json.dumps(m, indent=1) + '\n')
    print(f'{len(made)} manifests -> {DIR}')


if __name__ == '__main__':
    main()
