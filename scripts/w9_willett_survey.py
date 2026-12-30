#!/usr/bin/env python
"""W9 Day 1: counts and timing of every Willett file, written to progress/week9/willett_sessions.csv.
Descriptive only: reads labels and timing, fits nothing. About a minute with 3 processes."""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import w9_willett as W  # noqa: E402

OUT = ROOT / 'progress' / 'week9' / 'willett_sessions.csv'
ACTIVE_HZ = 2.0                       # the paper's threshold for a channel with spiking activity (tx2, -4.5 x RMS)


def continuous(path):
    nd = W.load_neural(path, ('tx2',), 'all')
    x = np.concatenate(nd.x)
    hz = x.mean(0) / W.BIN_S
    tm, st = W.trial_timing(path), W.task_state(path)
    text = W.trial_labels(path)
    d, g = (np.diff(tm[k], axis=1)[:, 0] * W.BIN_S for k in ('delay', 'go'))
    agree = all((st[a:b] == c).all() for k, c in (('delay', W.DELAY), ('go', W.SPEECH)) for a, b in tm[k])
    extra = W._read(path, [k for k in ('speakingMode', 'blockTypes') if k in W._present(path)])
    types = W._strings(extra['blockTypes']) if 'blockTypes' in extra else []
    row = dict(release=path.parent.name, file=path.stem, trials=len(text), unique_texts=len(set(text)),
               blocks=len(nd.x), realtime_blocks=sum(t.startswith('CL') for t in types), minutes=len(x) * W.BIN_S / 60,
               mode=str(extra['speakingMode'][0]) if 'speakingMode' in extra else '',
               block_types=' | '.join(sorted(set(types))), delay_min=d.min(), delay_median=np.median(d), delay_max=d.max(),
               go_min=g.min(), go_mean=g.mean(), go_median=np.median(g), go_max=g.max(), epochs_match_state=agree,
               active_6v=int((hz[:128] >= ACTIVE_HZ).sum()), active_44=int((hz[128:] >= ACTIVE_HZ).sum()),
               rest_trials=sum(t.lower().replace('_', ' ') == 'do nothing' for t in text),
               audio=W.audio_envelope(path) is not None)
    for code, name in enumerate(W.PHASES):
        row[f'{name.replace(" ", "_")}_minutes'] = (st == code).sum() * W.BIN_S / 60
    return row


def competition(path):
    nd, text = W.load_neural(path, ('tx2',)), W.trial_labels(path)
    n = np.array([len(x) for x in nd.x]) * W.BIN_S
    return dict(release='competitionData/' + path.parent.name, file=path.stem, trials=len(text),
                unique_texts=len(set(text) - {None}), blocks=len(set(nd.blocks.tolist())), minutes=n.sum() / 60,
                go_min=n.min(), go_mean=n.mean(), go_median=np.median(n), go_max=n.max())


def one(path):
    return competition(path) if 'competitionData' in path.parts else continuous(path)


def main():
    files = [f for r in W.RELEASES for f in W.session_files(r)]
    if not files:
        sys.exit('data/willett is empty; run scripts/w9_willett_fetch.py')
    with ProcessPoolExecutor(3) as ex:
        df = pd.DataFrame(list(ex.map(one, files)))
    df.to_csv(OUT, index=False, float_format='%.3f')
    print(f'{len(df)} files -> {OUT}')


if __name__ == '__main__':
    main()
