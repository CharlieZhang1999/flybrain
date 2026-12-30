#!/usr/bin/env python
"""W9 Day 1: build progress/week9/willett_examples.html (self-contained) from the Willett recordings.
Descriptive only: it shows labels and timing and fits nothing. Run scripts/w9_willett_survey.py first (the table)."""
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
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from scipy.ndimage import gaussian_filter1d  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import w9_willett as W  # noqa: E402

OUT = ROOT / 'progress' / 'week9' / 'willett_examples.html'
CSV = ROOT / 'progress' / 'week9' / 'willett_sessions.csv'
INK, INK2, GRID = '#191919', '#666666', '#dddddd'
BLUE, ORANGE, AQUA, VIOLET, YELLOW = '#257de0', '#f47230', '#00b894', '#6a4ce2', '#f2a600'
# Phase bars reuse one colour per phase in every figure. Each bar also carries its name.
PHASE_COLOR = {W.DELAY: BLUE, W.SPEECH: ORANGE, W.AFTER: AQUA}
PHASE_NAME = {W.DELAY: 'delay (reads, prepares)', W.SPEECH: 'go (attempts the sentence)', W.AFTER: 'after go'}
DIV = LinearSegmentedColormap.from_list('div', ['#0e3d7e', '#338ced', '#efefef', '#eb6263', '#8f1d1e'])
SMOOTH_S = 0.04
EXAMPLES = ('t12.2022.04.28', 't12.2022.07.14', 't12.2022.08.23')
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'text.color': INK, 'axes.labelcolor': INK2,
                     'xtick.color': INK2, 'ytick.color': INK2, 'axes.edgecolor': GRID, 'axes.spines.top': False,
                     'axes.spines.right': False, 'figure.facecolor': 'white'})


def zscored(path, area='all'):
    """(bins, channels) threshold crossings, z-scored within each block, and the session bin of every block start."""
    nd = W.load_neural(path, ('tx2',), area)
    z = []
    for x in nd.x:
        sd = x.std(0)
        z.append(np.where(sd > 0, (x - x.mean(0)) / np.where(sd > 0, sd, 1), 0).astype(np.float32))
    return np.concatenate(z), nd


def png(fig, dpi=110):
    b = io.BytesIO()
    fig.savefig(b, format='png', dpi=dpi, bbox_inches='tight')
    plt.close(fig)
    return base64.b64encode(b.getvalue()).decode()


def session_file(release, session):
    return next(f for f in W.session_files(release) if f.name.startswith(session))


def pick(path):
    """Two trials by rule, not by looks: the trial whose go period is nearest the session median, in the first
    open-loop block and in the last real-time block (or the last block if none is real-time)."""
    go = W.trial_timing(path)['go']
    n = go[:, 1] - go[:, 0]
    block = W._blocks(path, W._present(path))[go[:, 0]]
    d = W._read(path, ['blockList', 'blockTypes'])
    kinds = dict(zip(d['blockList'].ravel().astype(int), W._strings(d['blockTypes'])))
    order = [b for b in dict.fromkeys(block.tolist())]
    live = [b for b in order if kinds[b].startswith('CL')]
    out = []
    for b in (next(b for b in order if kinds[b].startswith('OL')), (live or order)[-1]):
        i = np.flatnonzero(block == b)
        out.append((int(i[np.argmin(abs(n[i] - np.median(n)))]), kinds[b]))
    return out


def runs(p):
    e = np.r_[0, np.flatnonzero(np.diff(p)) + 1, len(p)]
    return [(a, b, int(p[a])) for a, b in zip(e[:-1], e[1:])]


def example_figure(session):
    path = session_file('sentences', session)
    z, _ = zscored(path)
    tm, st, text, env = W.trial_timing(path), W.task_state(path), W.trial_labels(path), W.audio_envelope(path)
    mode = 'mouthed, no voice' if 'nonvocal' in str(W._read(path, ['speakingMode'])['speakingMode'][0]) else 'aloud'
    figs = []
    for i, kind in pick(path):
        a, g0, g1 = tm['delay'][i, 0], tm['go'][i, 0], tm['go'][i, 1]
        b = g1
        while b < len(st) and st[b] == W.AFTER:
            b += 1
        t0, t1 = (a - g0) * W.BIN_S, (b - g0) * W.BIN_S
        fig, ax = plt.subplots(3, 1, figsize=(10, 4.9), sharex=True, height_ratios=[0.22, 4, 0.7],
                               gridspec_kw=dict(hspace=0.06), layout=None)
        for r0, r1, code in runs(st[a:b]):
            x0, x1 = t0 + r0 * W.BIN_S, t0 + r1 * W.BIN_S
            ax[0].barh(0, x1 - x0 - 0.03, left=x0 + 0.015, height=1, color=PHASE_COLOR[code])
            ax[0].text(x0, 0.75, PHASE_NAME[code], ha='left', va='bottom', fontsize=8.5, color=INK2)
        ax[0].set_ylim(-0.5, 0.5)
        ax[0].axis('off')
        im = ax[1].imshow(gaussian_filter1d(z[a:b], SMOOTH_S / W.BIN_S, axis=0).T, aspect='auto', cmap=DIV, vmin=-2,
                          vmax=2, extent=(t0, t1, 256, 0), interpolation='nearest')
        ax[1].axhline(128, color=INK, lw=0.8)
        ax[1].set_yticks([64, 192], ['area 6v\n(128 ch.)', 'area 44\n(128 ch.)'])
        ax[1].tick_params(length=0)
        ax[2].plot(t0 + (np.arange(b - a) + 0.5) * W.BIN_S, env[a:b], color=INK2, lw=1)
        ax[2].set_yticks([])
        ax[2].set_ylabel('microphone', rotation=0, ha='right', va='center')
        for q in ax[1:]:
            q.axvline(0, color=INK, lw=1.5)
            if b > g1:
                q.axvline((g1 - g0) * W.BIN_S, color=INK, lw=1, ls=(0, (5, 3)))
        ax[2].set_xlabel('seconds from the go cue (solid line)')
        ax[2].set_xlim(t0, t1)
        cb = fig.colorbar(im, ax=ax, fraction=0.018, pad=0.015, ticks=[-2, 0, 2])
        cb.set_label('activity (SD from block mean)')
        cb.outline.set_visible(False)
        figs.append((session, i, kind, mode, text[i], (g0 - a) * W.BIN_S, (g1 - g0) * W.BIN_S, png(fig)))
    return figs


def aligned(x, go, pre, post):
    return np.stack([x[g - pre:g + post] for g in go])


def go_average(sessions, pre_s=2.0, post_s=3.0):
    """Sentence trials aligned to go. Only trials whose delay and go period fill the window, so every bin averages
    the same trials."""
    pre, post = int(pre_s / W.BIN_S), int(post_s / W.BIN_S)
    maps, n = [], []
    for s in sessions:
        path = session_file('sentences', s)
        z, _ = zscored(path)
        tm = W.trial_timing(path)
        keep = (np.diff(tm['delay'])[:, 0] >= pre) & (np.diff(tm['go'])[:, 0] >= post)
        maps.append(aligned(z, tm['go'][keep, 0], pre, post).mean(0))
        n.append((int(keep.sum()), len(keep)))
    t = (np.arange(-pre, post) + 0.5) * W.BIN_S
    k = len(sessions)
    fig, ax = plt.subplots(2, k + 1, figsize=(11, 5.6), height_ratios=[2.6, 1], width_ratios=[1] * k + [0.04],
                           squeeze=False, gridspec_kw=dict(hspace=0.12, wspace=0.12))
    cax, ax = ax[0, k], (ax[1, k].axis('off'), ax[:, :k])[1]          # the scale has its own column
    for j, (s, m) in enumerate(zip(sessions, maps)):
        im = ax[0, j].imshow(m.T, aspect='auto', cmap=DIV, vmin=-0.6, vmax=0.6, extent=(-pre_s, post_s, 256, 0),
                             interpolation='nearest')
        ax[0, j].axhline(128, color=INK, lw=0.8)
        ax[0, j].set_title(f'{s[4:]}: {n[j][0]} of {n[j][1]} trials', loc='left', fontsize=9.5)
        ax[0, j].set_yticks([64, 192], ['area 6v', 'area 44'] if j == 0 else ['', ''])
        ax[0, j].tick_params(length=0)
        ax[0, j].set_xticks([])
        ax[1, j].set_xlim(-pre_s, post_s)
        for sl, c, name in ((slice(0, 128), VIOLET, 'area 6v'), (slice(128, 256), YELLOW, 'area 44')):
            ax[1, j].plot(t, m[:, sl].mean(1), color=c, lw=2, label=name)
        ax[1, j].axhline(0, color=GRID, lw=1, zorder=0)
        ax[1, j].set_xlabel('seconds from the go cue')
        for q in ax[:, j]:
            q.axvline(0, color=INK, lw=1.2)
    lim = [min(q.get_ylim()[0] for q in ax[1]), max(q.get_ylim()[1] for q in ax[1])]
    for j, q in enumerate(ax[1]):
        q.set_ylim(lim)
        if j:
            q.set_yticklabels([])
    ax[1, 0].set_ylabel('channel mean (SD)')
    ax[1, 0].legend(frameon=False, fontsize=8.5, loc='upper left')
    cb = fig.colorbar(im, cax=cax, ticks=[-0.6, 0, 0.6])
    cb.set_label('trial mean (SD)')
    cb.outline.set_visible(False)
    stats = [(float(m[t < 0, :128].mean()), float(m[(t > 0.5) & (t < 2.5), :128].mean())) for m in maps]
    return png(fig), stats


def rest_average(pre_s=1.4, post_s=1.9):
    """Diagnostic blocks, all days: the 'do nothing' trials against the seven words, aligned to go."""
    pre, post = int(round(pre_s / W.BIN_S)), int(round(post_s / W.BIN_S))
    day, n_rest, n_word = [], 0, 0
    for path in W.session_files('diagnosticBlocks'):
        z, _ = zscored(path, '6v')
        tm, text = W.trial_timing(path), W.trial_labels(path)
        rest = np.array([t == 'DO_NOTHING' for t in text])
        fits = (np.diff(tm['delay'])[:, 0] >= pre) & (np.diff(tm['go'])[:, 0] >= post)
        s = aligned(z, tm['go'][fits, 0], pre, post)
        rest = rest[fits]
        day.append((s[rest].mean(0), s[~rest].mean(0)))
        n_rest += int(rest.sum())
        n_word += int((~rest).sum())
    R, S = (np.stack([d[k] for d in day]) for k in (0, 1))          # (days, bins, channels)
    t = (np.arange(-pre, post) + 0.5) * W.BIN_S
    fig, ax = plt.subplots(1, 5, figsize=(11, 3.9), width_ratios=[1, 1, 0.04, 0.45, 1.2], gridspec_kw=dict(wspace=0.12))
    ax[3].axis('off')                                                  # room for the scale's labels
    cax, ax = ax[2], ax[[0, 1, 4]]
    for q, m, name in ((ax[0], R, f'"do nothing" ({n_rest} trials)'), (ax[1], S, f'seven words ({n_word} trials)')):
        im = q.imshow(m.mean(0).T, aspect='auto', cmap=DIV, vmin=-0.6, vmax=0.6, extent=(-pre_s, post_s, 128, 0),
                      interpolation='nearest')
        q.set_title(name, loc='left', fontsize=9.5)
        q.set_yticks([])
        q.set_xlabel('seconds from the go cue')
        q.axvline(0, color=INK, lw=1.2)
    ax[0].set_ylabel('128 channels, area 6v')
    cb = fig.colorbar(im, cax=cax, ticks=[-0.6, 0, 0.6])
    cb.outline.set_visible(False)
    for m, c, name in ((S, ORANGE, 'seven words'), (R, INK2, 'do nothing')):
        y = gaussian_filter1d(m.mean(2), 2, axis=1)
        mu, se = y.mean(0), y.std(0, ddof=1) / np.sqrt(len(y))
        ax[2].fill_between(t, mu - se, mu + se, color=c, alpha=0.15, lw=0)
        ax[2].plot(t, mu, color=c, lw=2, label=name)
    ax[2].axvline(0, color=INK, lw=1.2)
    ax[2].axhline(0, color=GRID, lw=1, zorder=0)
    ax[2].set_xlabel('seconds from the go cue')
    ax[2].set_title(f'channel mean, {len(day)} days (band: ±1 SE)', loc='left', fontsize=9.5)
    ax[2].set_ylabel('mean (SD from block mean)', labelpad=2)
    ax[2].set_ylim(top=0.21)
    ax[2].legend(frameon=False, fontsize=8.5, loc='upper right')
    w = (t > 0.3) & (t < 1.3)
    higher = int((S[:, w].mean((1, 2)) > R[:, w].mean((1, 2))).sum())
    return png(fig), dict(days=len(day), higher=higher, rest=float(R[:, w].mean()), word=float(S[:, w].mean()),
                          n_rest=n_rest, n_word=n_word)


def table(df):
    head = ('Session (2022)', 'Speech', 'Trials', 'Blocks', 'of which real-time', 'Delay, median (s)', 'Go period, mean (s)',
            'Whole trial, mean (s)', 'After-go time (min)', 'Active channels, 6v', 'Active channels, 44')
    rows = []
    for r in df.itertuples():
        whole = r.minutes * 60 / r.trials
        rows.append((r.file[9:14].replace('.', '-'), 'mouthed' if 'nonvocal' in r.mode else 'aloud', r.trials, r.blocks,
                     int(r.realtime_blocks), f'{r.delay_median:.1f}', f'{r.go_mean:.1f}', f'{whole:.1f}',
                     f'{r.after_go_minutes:.1f}', f'{int(r.active_6v)} / 128', f'{int(r.active_44)} / 128'))
    f = lambda tag, v: ''.join(f'<{tag}>{html.escape(str(c))}</{tag}>' for c in v)  # noqa: E731
    return f'<table><thead><tr>{f("th", head)}</tr></thead><tbody>' + ''.join(f'<tr>{f("td", r)}</tr>' for r in rows) \
        + '</tbody></table>'


CSS = '''body{font:16px/1.55 system-ui,sans-serif;color:#191919;background:#fff;max-width:1040px;margin:0 auto;padding:24px 20px 60px}
h1{font-size:26px;line-height:1.25;margin:0 0 8px}h2{font-size:20px;margin:40px 0 6px}h3{font-size:17px;margin:28px 0 2px}
p{max-width:75ch;margin:8px 0}.s{color:#666;font-size:14px}img{width:100%;height:auto;display:block;margin:6px 0 0}
.t{overflow-x:auto}table{border-collapse:collapse;font-size:13.5px;font-variant-numeric:tabular-nums}
th,td{padding:5px 10px;text-align:right;border-bottom:1px solid #e4e4e4}th{font-weight:600;color:#666;vertical-align:bottom}
th:nth-child(-n+2),td:nth-child(-n+2){text-align:left}'''


def main():
    df = pd.read_csv(CSV)
    sent = df[df.release == 'sentences']
    ex = [e for s in EXAMPLES for e in example_figure(s)]
    avg, st = go_average(EXAMPLES)
    rest, rs = rest_average()
    img = lambda b, alt: f'<img alt="{html.escape(alt)}" src="data:image/png;base64,{b}">'  # noqa: E731
    parts = [NOTES_TOP.format(n=len(sent), trials=int(sent.trials.sum()), hours=sent.minutes.sum() / 60)]
    for s, i, kind, mode, text, dl, go, b in ex:
        live = 'real-time decoding on' if kind.startswith('CL') else 'no decoder running'
        parts.append(f'<h3>“{html.escape(text)}”</h3><p class="s">Session {s[4:]}, trial {i + 1}, {mode}, {live}. '
                     f'Delay {dl:.1f} s, go period {go:.1f} s.</p>' + img(b, f'Activity of 256 channels: {text}'))
    parts.append(AVG.format(**{f'{k}{j}': v for j, p in enumerate(st) for k, v in zip(('d', 'g'), p)}))
    parts.append(img(avg, 'Trial-averaged activity per channel aligned to the go cue'))
    parts.append(REST.format(**rs) + img(rest, 'Do nothing against seven words, aligned to the go cue'))
    parts.append('<h2>Sentence sessions</h2><p class="s">A channel counts as active at 2 threshold crossings per second '
                 'or more over the session. Real-time means the decoder ran during the block.</p><div class="t">'
                 + table(sent) + '</div>')
    parts.append(NOTES)
    OUT.write_text(f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" '
                   f'content="width=device-width"><title>Willett speech recordings: examples</title><style>{CSS}</style>'
                   f'</head><body>{"".join(parts)}</body></html>')
    print(f'{OUT} {OUT.stat().st_size / 1e6:.1f} MB', st, rs)


NOTES_TOP = '''<h1>What the Willett speech recordings look like</h1>
<p>One participant (T12, who has ALS) read a sentence on a screen, waited for a go cue, then tried to say it. Electrodes in
two speech-related brain areas recorded the whole time. There are {n} sentence sessions, {trials:,} trials and {hours:.0f}
hours.</p>
<h2>Six example trials</h2>
<p>Each row of a heat map is one channel and each column is 20 ms. Red means more activity than that channel's average
in the block, blue means less. The solid line is the go cue. A dashed line, where shown, is the button press that ends the
sentence. The trials were picked by rule: the one closest to the session's typical length in an early and a late block.</p>'''
AVG = '''<h2>Is speech onset visible? Yes, in area 6v</h2>
<p>These are averages over almost all trials of three sessions. Many 6v channels switch on a few tenths of a second after the
go cue and stay up while T12 speaks. The 6v average goes from {d0:.2f}, {d1:.2f} and {d2:.2f} during the delay to {g0:.2f},
{g1:.2f} and {g2:.2f} during speech. It works without voice too: in the third session T12 only mouthed the sentences. Area 44
changes little and mostly the other way.</p>
<p class="s">Trials are included if the delay lasts at least 2 s and the go period at least 3 s, so every column averages the
same trials.</p>'''
REST = '''<h2>Real rest against speech</h2>
<p>Sentence sessions contain no instructed rest: the delay is reading and preparing. Rest was only
instructed in separate single-cue tasks. The largest set is the short “diagnostic” blocks, where one cue in eight says “do
nothing”. There, 6v stays flat. For the seven words it starts rising
before the go cue, which is preparation, and peaks about 0.4 s after it. Words were above rest on {higher} of {days} days
(0.3 to 1.3 s after the cue).</p>'''
NOTES = '''<h2>What the data does and does not contain</h2>
<p>For every 20 ms the files say which part of the trial it was: delay, go, or, in real-time blocks only, a stretch after the
button press, which appears to be the playback of the decoded sentence. They also hold the sentence text and the microphone loudness. They do
<b>not</b> say when each word or phoneme was spoken: the text is for the whole sentence only. They do not say what T12 was doing
inside a period either, so “go” includes the reaction time before the first sound and the pause before the button press. In
the mouthed sessions the microphone cannot help find those moments. Two candidates for the hidden state therefore follow
from the data: <b>preparing against attempting speech</b> in the sentence sessions (30 hours or so, no true rest), or
<b>rest, preparing and attempting a word</b> in the diagnostic blocks (true rest, but only 256 rest trials of about 4 s,
delay included; the tuning tasks add 76).</p>'''

if __name__ == '__main__':
    main()
