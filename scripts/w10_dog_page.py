#!/usr/bin/env python
"""W10 Day 1: progress/week10/dog_examples.html (self-contained), for the owner. Dogs 21 and 0 only.

The sound-onset average uses no label. The match/mismatch wave does: it is allowed on this page only. Nothing is fitted.
Run scripts/w10_dog_survey.py first (the table)."""
import base64
import html
import io
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.signal import butter, sosfiltfilt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import w10_dog as G  # noqa: E402

OUT = ROOT / 'progress' / 'week10' / 'dog_examples.html'
CSV = ROOT / 'progress' / 'week10' / 'dog_sessions.csv'
INK, INK2, GRID = '#191919', '#666666', '#dddddd'
BLUE, ORANGE = '#257de0', '#f47230'
DOGS = (21, 0)
BAND, REJECT = (0.1, 35), 110                           # Hz and uV, as in the authors' script
BASE, WIN = 0.2, (0.2, 0.6)                             # s
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'text.color': INK, 'axes.labelcolor': INK2,
                     'xtick.color': INK2, 'ytick.color': INK2, 'axes.edgecolor': GRID, 'axes.spines.top': False,
                     'axes.spines.right': False, 'figure.facecolor': 'white'})


def png(fig, dpi=110):
    b = io.BytesIO()
    fig.savefig(b, format='png', dpi=dpi, bbox_inches='tight')
    plt.close(fig)
    return base64.b64encode(b.getvalue()).decode()


def files(dog):
    return [p for p in G.session_files() if G.session_key(p)[0] == dog]


def trace(dog):
    """10 s around one trial, chosen by rule: the middle complete trial of the dog's session with the most trials."""
    p = max(files(dog), key=lambda q: G.count_sound_on(q))
    rec, e = G.load_eeg(p), G.events(p)
    e = e[e['complete']]
    t = e[len(e) // 2]
    a = t['sound_on_sample'] - int(2 * rec.fs)
    x = rec.x[:, a:a + int(10 * rec.fs)]
    tt = np.arange(x.shape[1]) / rec.fs - 2
    fig, ax = plt.subplots(len(x), 1, figsize=(10, 5.6), sharex=True, gridspec_kw=dict(hspace=0.15))
    for q, y, name in zip(ax, x, rec.channels):
        sat = (np.abs(y) > 5e5).mean() > 0.5
        y = y - np.median(y)
        q.plot(tt, y, color=INK2 if sat else BLUE, lw=0.8)
        q.set_ylabel(name, rotation=0, ha='right', va='center', color=INK)
        if sat:
            q.set_ylim(-50, 50)
            q.text(0.01, 0.8, 'saturated: no signal', transform=q.transAxes, fontsize=8.5, color=INK2)
        for f, s in (('sound_on', '-'), ('sound_off', '--'), ('object_on', '-'), ('end', '--')):
            q.axvline((t[f + '_sample'] - a) / rec.fs - 2, color=INK, lw=1, ls=s)
    for f, name in (('sound_on', 'sound on'), ('sound_off', 'sound off'), ('object_on', 'object'), ('end', 'trial end')):
        ax[0].annotate(name, ((t[f + '_sample'] - a) / rec.fs - 2, 1), xycoords=('data', 'axes fraction'), xytext=(2, 3),
                       textcoords='offset points', fontsize=8.5, color=INK2)
    ax[-1].set_xlabel('seconds from sound onset (µV on each axis, channel median removed, no filter)')
    ax[-1].set_xlim(-2, 8)
    return p.stem, int(t['trial']) + 1, png(fig)


def epochs(dog, channel, at_field, post):
    """(trials, samples) of one channel around a marker, filtered, baseline removed, trials over 110 uV dropped; the match
    flag of each kept trial; the number of trials before the drop. Sessions where the channel is saturated add nothing."""
    out, flag, total = [], [], 0
    for p in files(dog):
        rec = G.load_eeg(p)
        x = rec.x[rec.channels.index(channel)].astype(float)
        at, m = G.sound_on(p), None
        if at_field != 'sound_on':                      # the label use: match or mismatch, and the object time
            e = G.events(p)
            e = e[e['complete']]
            at, m = e[at_field + '_sample'], e['match']
        total += len(at)
        y = sosfiltfilt(butter(2, BAND[0], 'high', fs=rec.fs, output='sos'), x)
        y = sosfiltfilt(butter(6, BAND[1], 'low', fs=rec.fs, output='sos'), y)     # steep: 50 Hz mains is strong
        n0, n1 = int(BASE * rec.fs), int(post * rec.fs)
        for i, s in enumerate(at):
            if s - n0 < 0 or s + n1 > len(y) or (np.abs(x[s - n0:s + n1]) > 5e5).any():
                continue
            w = y[s - n0:s + n1] - y[s - n0:s].mean()
            if np.abs(w).max() <= REJECT:
                out.append(w)
                flag.append(-1 if m is None else m[i])
    return np.array(out), np.array(flag), total


def band(ax, t, mu, se, color, label=None):
    ax.fill_between(t, mu - se, mu + se, color=color, alpha=0.15, lw=0)
    ax.plot(t, mu, color=color, lw=2, label=label)


def onset_average():
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.3), sharey=True, gridspec_kw=dict(wspace=0.08))
    note = []
    for q, d in zip(ax, DOGS):
        for ch, c in (('Fz', BLUE), ('Cz', ORANGE)):
            E, _, n = epochs(d, ch, 'sound_on', 1.0)
            band(q, np.arange(E.shape[1]) / 500 - BASE, E.mean(0), E.std(0, ddof=1) / len(E) ** 0.5, c, ch)
            note.append(f'dog {d} {ch}: {len(E)} of {n} trials')
        q.set_title(f'Dog {d}', loc='left', fontsize=10)
        q.set_xlabel('seconds from sound onset')
        q.axvline(0, color=INK, lw=1)
        q.axhline(0, color=GRID, lw=1, zorder=0)
        q.legend(frameon=False, loc='upper left', ncols=2)
    ax[0].set_ylabel('µV from baseline')
    return png(fig), '; '.join(note)


def mismatch_wave():
    fig, ax = plt.subplots(2, 2, figsize=(10, 5.4), sharex=True, sharey='row', gridspec_kw=dict(wspace=0.08, hspace=0.12))
    stats = []
    for k, d in enumerate(DOGS):
        E, m, n = epochs(d, 'Fz', 'object_on', 1.0)
        t = np.arange(E.shape[1]) / 500 - BASE
        A, B = E[m == 1], E[m == 0]
        mu, se = [v.mean(0) for v in (A, B)], [v.std(0, ddof=1) / len(v) ** 0.5 for v in (A, B)]
        band(ax[0, k], t, mu[0], se[0], BLUE, f'match ({len(A)})')
        band(ax[0, k], t, mu[1], se[1], ORANGE, f'mismatch ({len(B)})')
        band(ax[1, k], t, mu[1] - mu[0], np.hypot(*se), INK2)
        w = (t >= WIN[0]) & (t <= WIN[1])
        a, b = A[:, w].mean(1), B[:, w].mean(1)
        stats.append(dict(dog=d, diff=b.mean() - a.mean(), se=np.hypot(a.std(ddof=1) / len(a) ** 0.5, b.std(ddof=1) / len(b) ** 0.5),
                          kept=len(E), n=n))
        ax[0, k].set_title(f'Dog {d}, Fz', loc='left', fontsize=10)
        ax[0, k].legend(frameon=False, loc='upper left', ncols=2)
        ax[1, k].set_xlabel('seconds from object onset')
        for q in ax[:, k]:
            q.axvspan(*WIN, color=GRID, alpha=0.45, lw=0, zorder=0)
            q.axvline(0, color=INK, lw=1)
            q.axhline(0, color=GRID, lw=1, zorder=0)
    ax[0, 0].set_ylabel('µV from baseline')
    ax[1, 0].set_ylabel('mismatch minus match (µV)')
    return png(fig), stats


def table(df):
    head = ('Session', 'Original recording', 'Minutes', 'Hz', 'Sounds', 'Labelled', 'Match / mismatch', 'Marker shift (s)', 'Saturated')
    rows = [(r.session, r.original_name, f'{r.minutes:.1f}', int(r.fs_hz), r.sound_onsets, r.labelled_trials,
             f'{r.match} / {r.mismatch}', r.shift_s or 'none', r.saturated or 'none') for r in df.itertuples()]
    f = lambda tag, v: ''.join(f'<{tag}>{html.escape(str(c))}</{tag}>' for c in v)  # noqa: E731
    return f'<div class="t"><table><thead><tr>{f("th", head)}</tr></thead><tbody>' \
        + ''.join(f'<tr>{f("td", r)}</tr>' for r in rows) + '</tbody></table></div>'


CSS = '''body{font:16px/1.55 system-ui,sans-serif;color:#191919;background:#fff;max-width:1040px;margin:0 auto;padding:24px 20px 60px}
h1{font-size:26px;line-height:1.25;margin:0 0 8px}h2{font-size:20px;margin:40px 0 6px}h3{font-size:17px;margin:28px 0 2px}
p{max-width:75ch;margin:8px 0}.s{color:#666;font-size:14px}img{width:100%;height:auto;display:block;margin:6px 0 0}
.t{overflow-x:auto}table{border-collapse:collapse;font-size:13.5px;font-variant-numeric:tabular-nums}
th,td{padding:5px 10px;text-align:right;border-bottom:1px solid #e4e4e4}th{font-weight:600;color:#666;vertical-align:bottom}
th:nth-child(-n+2),td:nth-child(-n+2){text-align:left}'''


def main():
    df = pd.read_csv(CSV, dtype=dict(shift_s=str), keep_default_na=False)
    img = lambda b, alt: f'<img alt="{html.escape(alt)}" src="data:image/png;base64,{b}">'  # noqa: E731
    parts = ['<h1>Dog EEG (Boros et al. 2024): what the recordings look like</h1>'
             '<p>Each dog hears a recorded phrase with one of its five object words, then sees an object that fits the word or '
             'does not. Dogs 21 and 0 have the most trials.</p>'
             '<p class="s">This page is for the project owner. Data: Boros, Magyari et al. 2024, '
             '<a href="https://doi.org/10.6084/m9.figshare.24499297">doi 10.6084/m9.figshare.24499297</a>, licence '
             '<a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>. Changes: channel medians removed, and for the '
             'averages filtered, cut into trials and averaged.</p>'
             '<h2>Ten seconds of one trial, unfiltered</h2>']
    for d in DOGS:
        s, i, b = trace(d)
        parts.append(f'<h3>Dog {d}</h3><p class="s">Session {s}, trial {i}: the middle trial of the session with the most '
                     f'trials.</p>' + img(b, f'Ten seconds of EEG, dog {d}'))
    b, note = onset_average()
    parts.append(f'<h2>Average after the sound starts</h2><p>No label is used here, only the sound onset. Bands are ±1 standard '
                 f'error over trials.</p>{img(b, "Sound-onset average at Fz and Cz")}<p class="s">Kept after dropping trials over '
                 f'{REJECT} µV: {note}. Filter {BAND[0]}-{BAND[1]} Hz, baseline 0.2 s before the sound.</p>')
    b, st = mismatch_wave()
    txt = ' '.join(f'Dog {s["dog"]}: {s["diff"]:+.1f} µV (standard error {s["se"]:.1f}, {s["kept"]} of {s["n"]} trials kept).' for s in st)
    parts.append('<h2>Object fits the word, or does not</h2><p><b>This figure uses the labels.</b> Such use is allowed on this '
                 f'page only. The grey area is 200-600 ms, where the paper reports its effect at a frontal electrode. Mean '
                 f'difference there, mismatch minus match: {txt}</p><p>Two dogs cannot confirm or refute the group effect in the '
                 f'paper.</p>{img(b, "Match and mismatch averages at Fz and their difference")}')
    parts.append('<h2>Sessions of these two dogs</h2><p class="s">Marker shift: how much later the later parts of a concatenated '
                 'file really start, compared with its marker file. Saturated: the channel sits at the amplifier limit for more '
                 'than half of the session.</p>' + table(df[df.dog.isin(DOGS)]))
    OUT.write_text('<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">'
                   f'<title>Dog EEG: examples</title><style>{CSS}</style></head><body>{"".join(parts)}</body></html>')
    print(OUT, f'{OUT.stat().st_size / 1e6:.2f} MB;', note, st)


if __name__ == '__main__':
    main()
