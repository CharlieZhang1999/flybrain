#!/usr/bin/env python
"""W9 T20 Day 3: baselines, supervised ceilings and controls on the Willett recordings. No label-free unit is run here.

  python scripts/w9_baselines.py cache                     60 ms features of every development file -> baselines/cache/
  python scripts/w9_baselines.py run --part t1_session     one part; finished units are skipped
  python scripts/w9_baselines.py run --part t1_block_gru --shard 0/3
  python scripts/w9_baselines.py trial-shuffle             shuffled recordings for the Day 4 trial-shuffle control (label-free
                                                           units); needs the trial timing, so it is made here
Parts: t1_session, t1_session_gru, t2, t3_session, t1_block, t1_block_gru, t3_block, t4.

SUPERVISED: every model here is fitted on labels, which come only from the scorer (w6_label_free_score.w9_labels). The
features are those of the label-free path (w9_willett_features.runs). The fresh sentence sessions are never opened.
Specification: progress/week9/T20_willett_brief.md with Amendment 1. Choices it leaves open, fixed before the first run:
  scaling    channels z-scored on the training bins, on top of the z-score within block (T9 prep 'full').
  selection  on the manifest's validation blocks (fit / val), then a refit on fit + val, as T9 did with its inner split.
  weights    classes weighted to equal total weight in every fit, because the metric is balanced accuracy.
  (a)        total activity = sum over the 128 z-scored channels. One threshold and a direction, best training balanced
             accuracy. (b) the same rule on the time since the trial's first bin.
  logistic   L2, C from T9's grid, all 128 channels, one bin at a time. Deterministic: one seed for the real rows.
  biGRU      T9's network, optimiser, early stopping and regularisation grid (scripts/w5_hidden_state_ceiling.py), front
             'full' only (its 100-PC front keeps nearly all of 128 channels). Batches of 128 windows on session folds and
             32 on block folds instead of 8 episodes, because there are 10 to 100 times more windows. Input: windows of
             80 bins cut from the start of each block over its kept bins, whatever the trials do. They run across the
             playback gaps, because a window starting at a gap would tell the network where a trial starts.
  shift      targets 1 and 3: the label track of each block is rolled by its own lag, at least its longest trial away
             from zero in both directions, in training and test alike. Target 2: the rest / word sequence of each block
             is rolled by at least one trial, so the go windows stay in place. 3 seeds.
  surrogate  each channel rolled by its own random lag within block; labels stay. 3 seeds.
  target 2   fitted and scored on go-period bins. Fold score = mean over the test blocks of the balanced accuracy.
  target 4   each 1 s window = 5 means of 200 ms x 128 channels, blocks z-scored in 20 ms bins.
  ceiling    H1 and H2 use the better of the two ceilings by its mean over folds; the control must hold for both.
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import w5_hidden_state_baseline as bl  # noqa: E402
from scripts import w5_hidden_state_ceiling as cz  # noqa: E402
from scripts import w6_decoder_fixes as df  # noqa: E402
from scripts import w6_label_free_score as sc  # noqa: E402
from scripts import w9_willett as W  # noqa: E402
from scripts import w9_willett_decoder as D  # noqa: E402
from scripts import w9_willett_features as FE  # noqa: E402

OUT = FE.OUT / 'baselines'
UNITS, CACHE, FOLDS = OUT / 'units', OUT / 'cache', FE.OUT / 'folds'
SHUFFLED = FE.OUT / 'labelfree' / 'trial_shuffle'
SEEDS = (0, 1, 2)
WIN = bl.NB                                                    # 80 bins, T9's episode length
BATCH = dict(session=128, block=32)
GRU_GRID = [hp for hp in cz.GRID['gru_bi'] if hp['front'] == 'full']
WORDS = 't12.2022.05.03_fiftyWordSet'
PARTS = ('t1_session', 't1_session_gru', 't2', 't3_session', 't1_block', 't1_block_gru', 't3_block', 't4')


def log(m):
    df.log_to(OUT / 'run_log.txt', m)


# ---------------------------------------------------------------- models and controls (no file access)
def recalls(y, p, n=2):
    return [float((p[y == c] == c).mean()) if (y == c).any() else np.nan for c in range(n)]


def bacc(y, p, n=2):
    return float(np.nanmean(recalls(y, p, n)))


def fit_threshold(x, y):
    """(threshold, sign): class 1 where sign * x > sign * threshold, best balanced accuracy on these bins."""
    o = np.argsort(x, kind='stable')
    x, y = x[o], y[o]
    below1, below0 = np.cumsum(y == 1) / (y == 1).sum(), np.cumsum(y == 0) / (y == 0).sum()
    score = below0 - below1                                    # 2 bacc - 1 when class 1 lies above the cut
    last = np.r_[np.flatnonzero(np.diff(x) > 0), len(x) - 1]   # cuts only between different values
    i = last[np.argmax(np.abs(score[last]))]
    cut = x[i] if i == len(x) - 1 else (x[i] + x[i + 1]) / 2
    return float(cut), 1 if score[i] >= 0 else -1


def by_threshold(x, th):
    return (th[1] * x > th[1] * th[0]).astype(int)


def logistic(X, y, C, iters=50, tol=1e-8):
    """Minimiser of sklearn's L2 logistic loss with class_weight='balanced' (intercept not penalised), by Newton steps.
    X float32 tensor (n, d), y {0, 1} tensor. Returns (d + 1,) float64, intercept last."""
    import torch
    n, d = X.shape
    y = y.double()
    w = torch.where(y > 0, n / (2 * y.sum()), n / (2 * (n - y.sum())))
    ridge = torch.ones(d + 1, dtype=torch.float64, device=X.device)
    ridge[-1] = 0
    A = torch.cat([X.double(), torch.ones(n, 1, dtype=torch.float64, device=X.device)], 1)

    def loss(b):
        z = A @ b
        return C * (w * (torch.nn.functional.softplus(z) - y * z)).sum() + (ridge * b * b).sum() / 2
    b = torch.zeros(d + 1, dtype=torch.float64, device=X.device)
    f = loss(b)
    for _ in range(iters):
        p = torch.sigmoid(A @ b)
        g = C * (A.T @ (w * (p - y))) + ridge * b
        H = C * (A.T @ (A * (w * p * (1 - p))[:, None])) + torch.diag(ridge)
        step, t = torch.linalg.solve(H, g), 1.0
        while (new := loss(b - t * step)) > f and t > 1e-6:
            t /= 2
        b, done = b - t * step, f - new <= tol * abs(f)
        f = new
        if done:
            return b
    raise RuntimeError('logistic fit did not converge')


def roll_labels(y, block, trial, rng):
    """Each block's label track rolled by its own lag, at least its longest trial away from zero both ways."""
    out = y.copy()
    for b in np.unique(block):
        i = np.flatnonzero(block == b)
        t = trial[i]
        longest = int(np.bincount(t[t >= 0]).max())
        if len(i) <= 2 * longest:
            raise ValueError(f'block {b}: too short to shift by a whole trial')
        out[i] = np.roll(y[i], int(rng.integers(longest, len(i) - longest + 1)))
    return out


def roll_trials(y, block, trial, rng):
    """Each block's sequence of trial classes rolled by at least one trial; trial windows stay in place."""
    out = y.copy()
    for b in np.unique(block):
        i = np.flatnonzero((block == b) & (y >= 0))
        ids, first, inv = np.unique(trial[i], return_index=True, return_inverse=True)
        out[i] = np.roll(y[i][first], int(rng.integers(1, len(ids))))[inv]
    return out


def trial_shuffle(X, y, block, trial, rng):
    """Every channel of every trial takes its activity from another trial of the same block, at the same time within the trial.
    The time is counted from the start of the trial during the delay and from the go cue afterwards, so that the trial timing of
    the labels is kept although the delays differ in length. Returns (shuffled X, counts of bins by how they were filled).
    One donor per trial and channel, drawn at random. Where its delay or go period is too short, the next donor in the random
    order that is long enough takes over ('next'). Where no other trial of the block is long enough (only in the longest one),
    the last stretch of the longest other trial is repeated ('repeat'). y: target 1 classes; 0, preparing, is the delay."""
    out, n = np.empty_like(X), dict(first=0, next=0, repeat=0)
    ch = np.arange(X.shape[1])
    for b in np.unique(block):
        rows = np.flatnonzero(block == b)
        per = [rows[trial[rows] == t] for t in np.unique(trial[rows])]
        cue = [np.flatnonzero(y[r] == 0)[-1] + 1 for r in per]
        order = [rng.permuted(np.tile(np.delete(np.arange(len(per)), i)[:, None], X.shape[1]), axis=0) for i in range(len(per))]
        for phase in ([r[:c] for r, c in zip(per, cue)], [r[c:] for r, c in zip(per, cue)]):
            size = np.array([len(r) for r in phase])
            at = np.zeros((len(phase), max(size.max(), 1)), np.int64)
            for i, r in enumerate(phase):
                at[i, :len(r)] = r
            for i, r in enumerate(phase):
                if not len(r):
                    continue
                t, longest = np.arange(len(r)), np.delete(size, i).max()
                over = t >= longest
                if over.any():
                    w = min(longest, over.sum())
                    t[over] = longest - w + (t[over] - longest) % w
                reach = np.maximum.accumulate(size[order[i]], 0)              # longest donor so far, per channel
                k = (reach[None] <= t[:, None, None]).sum(1)                   # first donor that has this time
                out[r] = X[at[order[i][k, ch], t[:, None]], ch]
                n['repeat'] += int(over.sum()) * len(ch)
                n['next'] += int((k[~over] > 0).sum())
                n['first'] += int((k[~over] == 0).sum())
    return out, n


def windows(group, WIN=WIN):
    """(n, WIN) row numbers of back-to-back windows inside each run of equal `group`; -1 pads the last one."""
    out = []
    for i in np.split(np.arange(len(group)), np.flatnonzero(np.diff(group)) + 1):
        w = np.full(-(-len(i) // WIN) * WIN, -1)
        w[:len(i)] = i
        out.append(w.reshape(-1, WIN))
    return np.concatenate(out)


def since_start(trial, index, session):
    """Bins since the first bin of the trial, on the session's own grid."""
    key = session.astype(np.int64) * 100000 + trial
    u, at = np.unique(key, return_index=True)
    first = index[at]
    return index - first[np.searchsorted(u, key)]


# ---------------------------------------------------------------- data
class Data:
    """Bins of several files side by side: X, y, block, trial, index, session number; group = one id per (file, block)."""

    def __init__(self, stems, target):
        X, col = [], {k: [] for k in ('y', 'block', 'trial', 'index', 'ses', 'phase')}
        for s, stem in enumerate(stems):
            with np.load(CACHE / f'{stem}.npz') as d:
                x, block, index = d['x'], d['block'], d['index']
            lab = sc.w9_labels(stem, target)
            if not np.array_equal(lab['block'][index], block):
                raise ValueError(f'{stem}: labels and features are on different grids')
            X.append(x)
            phase = lab['phase'][index] if 'phase' in lab else np.zeros(len(index), int)
            for k, v in dict(y=lab['y'][index], block=block, trial=lab['trial'][index], index=index, ses=np.full(len(index), s),
                             phase=phase).items():
                col[k].append(v.astype(np.int64))
        self.X, self.stems, self.target = np.concatenate(X), list(stems), target
        for k, v in col.items():
            setattr(self, k, np.concatenate(v))
        self.group = self.ses * 1000 + self.block
        self.names = [stem.split('_')[0] for stem in stems]

    def mask(self, blocks):
        """Bins of {session: [block, ...]}; sessions that are not loaded are ignored."""
        want = [self.names.index(s) * 1000 + b for s, bs in blocks.items() if s in self.names for b in bs]
        return np.isin(self.group, want)

    def shifted(self, seed):
        rng = np.random.default_rng([bl.SEED, 1, seed])
        return (roll_trials if self.target == 't2' else roll_labels)(self.y, self.group, self.trial, rng)

    def surrogate(self, seed):
        return FE.surrogate(self.X, self.group, np.random.default_rng([bl.SEED, 2, seed]))


def dev_sentences(target='t1'):
    out = [f.stem for f in W.session_files('sentences') if not FE.is_fresh(f)]
    if target == 't3':
        out = [s for s in out if _has(s, 't3')]
    return out


def _has(stem, target):
    try:
        sc.w9_labels(stem, target)
    except KeyError:
        return False
    return True


def cache():
    CACHE.mkdir(parents=True, exist_ok=True)
    files = [f for f in W.session_files('sentences') if not FE.is_fresh(f)] + W.session_files('diagnosticBlocks')
    for f in files:
        if not (CACHE / f'{f.stem}.npz').exists():
            r = FE.runs(f)
            np.savez(CACHE / f'{f.stem}.npz', x=np.concatenate([q.x for q in r]), index=np.concatenate([q.index for q in r]),
                     block=np.concatenate([np.full(len(q.x), q.block) for q in r]))
    print(f'{len(files)} files -> {CACHE}')


def write_trial_shuffles():
    """One file of all development sentence sessions per seed, in the order of the label-free runner, and its bin positions."""
    SHUFFLED.mkdir(parents=True, exist_ok=True)
    for seed in SEEDS:
        rng, xs, at, n = np.random.default_rng([bl.SEED, 3, seed]), [], [], {}
        for s, stem in enumerate(dev_sentences()):
            d = Data([stem], 't1')
            x, m = trial_shuffle(d.X, d.y, d.block, d.trial, rng)
            xs.append(x)
            at.append(np.c_[np.full(len(x), s), d.block, d.index])
            n = {k: n.get(k, 0) + v for k, v in m.items()}
        at = np.concatenate(at)
        out = np.lib.format.open_memmap(SHUFFLED / f's{seed}.npy', 'w+', np.float32, (len(at), xs[0].shape[1]))
        np.concatenate(xs, out=out)
        out.flush()
        np.save(SHUFFLED / f's{seed}_bins.npy', at)
        total = sum(n.values())
        df.log_to(FE.OUT / 'labelfree' / 'run_log.txt', f'trial-shuffle recording, seed {seed}: {len(at)} bins; from the first donor '
                  f'{n["first"] / total:.4f}, from the next one long enough {n["next"] / total:.4f}, repeated stretch {n["repeat"] / total:.4f}')


def manifest(name):
    return json.loads((FOLDS / f'{name}.json').read_text())['folds']


def split_masks(d, fold, one=None):
    """Boolean masks (fit, val, test) over all bins of d. `one`: session name of a block manifest."""
    if one is not None:
        return [d.mask({one: b}) for b in (fold['train']['fit'], fold['train']['val'], fold['test'])]
    return [d.mask({s: v[k] for s, v in fold['train'].items()}) for k in ('fit', 'val')] + [d.mask(fold['test'])]


# ---------------------------------------------------------------- units
def score(d, y, pred, te):
    """Fold score of predictions on the scored test bins `te` (row numbers)."""
    yt = y[te]
    r = recalls(yt, pred)
    ses = {d.names[s]: bacc(yt[d.ses[te] == s], pred[d.ses[te] == s]) for s in np.unique(d.ses[te])}
    out = dict(bacc=float(np.mean(r)), recall0=r[0], recall1=r[1], n0=int((yt == 0).sum()), n1=int((yt == 1).sum()),
               by_session=ses)
    if d.target == 't2':
        g = d.group[te]
        out.update(bacc_pooled=out['bacc'], bacc=float(np.mean([bacc(yt[g == b], pred[g == b]) for b in np.unique(g)])))
    return out


def standardise(X, rows):
    import torch
    a = X[rows]
    mu, sd = a.mean(0), a.std(0, unbiased=False)
    return (X - mu) / torch.where(sd > 0, sd, torch.ones_like(sd))


def run_logistic(Xg, d, y, parts, scored):
    """Xg: features on the device. Chooses C on the validation blocks, refits on fit + val."""
    import torch
    fit, val, te = (np.flatnonzero(m & scored) for m in parts)
    pick = {}
    dev = Xg.device
    Y = torch.from_numpy(y).to(dev)

    def go(train, test, Cs):
        tr, ts = torch.from_numpy(train).to(dev), torch.from_numpy(test).to(dev)
        Xs = standardise(Xg, tr)
        A, B, out = Xs[tr], Xs[ts].double(), {}
        for C in Cs:
            b = logistic(A, Y[tr], C)
            out[C] = (B @ b[:-1] + b[-1] > 0).long().cpu().numpy()
        return out
    for C, p in go(fit, val, bl.C_GRID).items():
        pick[C] = bacc(y[val], p)
    C = max(bl.C_GRID, key=lambda c: (pick[c], -c))
    pred = go(np.sort(np.r_[fit, val]), te, (C,))[C]
    return pred, te, dict(C=C, val_bacc=pick[C])


def gru_epochs(net, opt, lossf, Xs, Yt, tr_w, rng, batch):
    import torch
    net.train()
    order = rng.permutation(len(tr_w))
    for b in np.array_split(order, max(1, len(order) // batch)):
        w = tr_w[torch.from_numpy(b).to(tr_w.device)]
        opt.zero_grad()
        lossf(net(Xs[w]).reshape(-1, 4), Yt[w].reshape(-1)).backward()
        opt.step()


def gru_predict(net, Xs, w):
    """Class per row number, for the rows inside the windows w."""
    import torch
    net.eval()
    out = torch.zeros(len(Xs), dtype=torch.long, device=Xs.device)
    with torch.no_grad():
        for q in torch.split(w, 1024):
            out[q.reshape(-1)] = net(Xs[q])[..., :2].argmax(-1).reshape(-1)
    return out[:-1].cpu().numpy()


def run_gru(Xg, d, y, parts, scored, seed, fold, batch):
    """T9's run_fold for 'gru_bi' on windows of runs of unequal length; bins outside the classes carry no loss."""
    import torch
    dev = Xg.device
    masks = [np.asarray(m) for m in parts]
    fit, val, te = (np.flatnonzero(m & scored) for m in masks)

    def wins(m):
        rows = np.flatnonzero(m)
        w = windows(d.group[rows], getattr(d, 'win', WIN))
        return torch.from_numpy(np.where(w >= 0, rows[w], len(m))).to(dev)

    def setup(train_mask):
        """Standardised input with a zero row for padding, targets (-100 where not trained), class weights."""
        rows = np.flatnonzero(train_mask & scored)
        Xs = torch.cat([standardise(Xg, torch.from_numpy(np.flatnonzero(train_mask)).to(dev)), torch.zeros(1, Xg.shape[1], device=dev)])
        t = np.full(len(y) + 1, -100)
        t[rows] = y[rows]
        n = np.bincount(y[rows], minlength=4)
        weight = np.divide(len(rows) / 2, n, out=np.zeros(4), where=n > 0)
        return Xs, torch.from_numpy(t).to(dev), torch.nn.CrossEntropyLoss(torch.tensor(weight, dtype=torch.float32, device=dev))

    def start(g, hp):
        s = D.rng_seed(seed, fold) + 100 * g
        torch.manual_seed(s)
        net = cz.build('gru_bi', Xg.shape[1], hp).to(dev)
        return net, torch.optim.AdamW(net.parameters(), lr=cz.LR, weight_decay=hp['wd']), np.random.default_rng(s)
    Xs, Yt, lossf = setup(masks[0])
    tr_w, va_w, scores = wins(masks[0]), wins(masks[1]), []
    for g, hp in enumerate(GRU_GRID):
        net, opt, rng = start(g, hp)
        best, best_ep, bad = -1.0, 0, 0
        for ep in range(1, cz.MAX_EP + 1):
            gru_epochs(net, opt, lossf, Xs, Yt, tr_w, rng, batch)
            ba = bacc(y[val], gru_predict(net, Xs, va_w)[val])
            if ba > best + 1e-4:
                best, best_ep, bad = ba, ep, 0
            else:
                bad += 1
                if bad >= cz.PATIENCE:
                    break
        scores.append((best, best_ep, ep))
    g = max(range(len(scores)), key=lambda j: (scores[j][0], -j))
    Xs, Yt, lossf = setup(masks[0] | masks[1])
    tr_w = wins(masks[0] | masks[1])
    net, opt, rng = start(g, GRU_GRID[g])
    for _ in range(scores[g][1]):
        gru_epochs(net, opt, lossf, Xs, Yt, tr_w, rng, batch)
    pred = gru_predict(net, Xs, wins(masks[2]))[te]
    return pred, te, dict(grid=g, epochs=scores[g][1], epochs_run=sum(s[2] for s in scores), val_bacc=scores[g][0])


def write_unit(row):
    UNITS.mkdir(parents=True, exist_ok=True)
    (UNITS / f'{unit_name(row)}.json').write_text(json.dumps(row, indent=1) + '\n')


def unit_name(k):
    return '_'.join([k['target'], k['scheme'], k['unit'], f'f{k["fold"]}', k['model'], k['control'], f's{k["seed"]}'])


def done(k):
    return (UNITS / f'{unit_name(k)}.json').exists()


def plan(models, d, folds, scheme, unit, one=None, batch=None, shard=(0, 1)):
    """Run every missing (fold, model, control, seed) of one data set. models: list of (model, control)."""
    import torch
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    base = dict(target=d.target, scheme=scheme, unit=unit)
    n = 0
    for model, control in models:
        many = control != 'real' or model == 'gru_bi'
        for seed in SEEDS if many else (0,):
            keys = [dict(base, fold=f['fold'], model=model, control=control, seed=seed) for f in folds]
            keys = [(k, f) for k, f in zip(keys, folds) if not done(k) and (k['fold'] + seed) % shard[1] == shard[0]]
            if not keys:
                continue
            y = d.shifted(seed) if control == 'shift' else d.y
            scored = (y == 0) | (y == 1)
            if d.target == 't2':
                scored &= d.phase == 1
            X = d.surrogate(seed) if control == 'surrogate' else d.X
            Xg = torch.from_numpy(X).to(dev) if model in ('logistic', 'gru_bi') else None
            for k, f in keys:
                t0 = time.time()
                parts = split_masks(d, f, one)
                info, train = {}, np.flatnonzero((parts[0] | parts[1]) & scored)
                te = np.flatnonzero(parts[2] & scored)
                if model in ('total_activity', 'trial_time'):
                    v = X.sum(1, dtype=np.float64) if model == 'total_activity' else since_start(d.trial, d.index, d.ses)
                    th = fit_threshold(v[train], y[train])
                    pred, info = by_threshold(v[te], th), dict(threshold=th[0], sign=th[1])
                elif model == 'majority':
                    pred = np.full(len(te), np.bincount(y[train]).argmax())
                elif model == 'logistic':
                    pred, te, info = run_logistic(Xg, d, y, parts, scored)
                else:
                    pred, te, info = run_gru(Xg, d, y, parts, scored, seed, f['fold'], batch)
                row = dict(k, **score(d, y, pred, te), n_train=len(train), info=info, wall_s=round(time.time() - t0, 2))
                write_unit(row)
                n += 1
                log(f'  {unit_name(k)}: bacc {row["bacc"]:.4f} {json.dumps(info)} ({row["wall_s"]:.1f} s)')
            del Xg
    return n


BASE1 = [('total_activity', 'real'), ('trial_time', 'real'), ('majority', 'real')]
LOG1 = [('logistic', 'real'), ('logistic', 'shift'), ('logistic', 'surrogate')]
GRU1 = [('gru_bi', 'real'), ('gru_bi', 'shift')]
BASE3 = [('majority', 'real'), ('logistic', 'real')]


def word_windows():
    """Target 4 inputs: {window: (trials, 5 x 128)}, cue and block per trial."""
    path = next(f for f in W.session_files('tuningTasks') if f.stem == WORDS)
    nd, lab = W.load_neural(path, ('tx2',), '6v'), sc.w9_labels(WORDS, 't4')
    keep, at, z = np.load(FE.keep_path(path)), 0, []
    for x in nd.x:
        z.append(FE.zscore(x, keep[at:at + len(x)]))
        at += len(x)
    z = np.concatenate(z)
    f = {}
    for w in ('go', 'delay'):
        a = lab[f'{w}_window']
        idx = a[:, :1] + np.arange(a[0, 1] - a[0, 0])
        f[w] = z[idx].reshape(len(a), 5, -1, z.shape[1]).mean(2).reshape(len(a), -1).astype(np.float64)
    return f, lab['y'], lab['block']


def run_words():
    from sklearn.linear_model import LogisticRegression
    F, y, block = word_windows()
    nc = int(y.max()) + 1
    n = 0

    def go(X, tr, te, C):
        mu, sd = X[tr].mean(0), X[tr].std(0)
        sd[sd == 0] = 1.0
        m = LogisticRegression(C=C, class_weight='balanced', max_iter=3000).fit((X[tr] - mu) / sd, y[tr])
        return m.predict((X[te] - mu) / sd)
    for w, X in F.items():
        for f in manifest(f'blocks_{WORDS}'):
            fit, val, te = (np.flatnonzero(np.isin(block, b)) for b in (f['train']['fit'], f['train']['val'], f['test']))
            tr = np.sort(np.r_[fit, val])
            for model in ('majority', 'logistic'):
                k = dict(target=f't4_{w}', scheme='block', unit=WORDS.split('_')[0], fold=f['fold'], model=model, control='real', seed=0)
                if done(k):
                    continue
                t0, info = time.time(), {}
                if model == 'majority':
                    pred = np.full(len(te), np.bincount(y[tr]).argmax())
                else:
                    s = {C: bacc(y[val], go(X, fit, val, C), nc) for C in bl.C_GRID}
                    C = max(bl.C_GRID, key=lambda c: (s[c], -c))
                    pred, info = go(X, tr, te, C), dict(C=C, val_bacc=s[C])
                row = dict(k, bacc=bacc(y[te], pred, nc), n_test=len(te), n_train=len(tr), info=info,
                           wall_s=round(time.time() - t0, 2))
                write_unit(row)
                n += 1
                log(f'  {unit_name(k)}: bacc {row["bacc"]:.4f} {json.dumps(info)} ({row["wall_s"]:.1f} s)')
    return n


def run(part, shard):
    import torch
    t0, gpu = time.time(), torch.cuda.is_available()
    if gpu:
        torch.cuda.reset_peak_memory_stats()
    tag = part if shard[1] == 1 else f'{part}_{shard[0]}of{shard[1]}'
    log(f'{tag} start, torch {torch.__version__}, {torch.cuda.get_device_name(0) if gpu else "cpu"}')
    n = 0
    if part in ('t1_session', 't1_session_gru'):
        d = Data(dev_sentences(), 't1')
        n = plan(GRU1 if 'gru' in part else BASE1 + LOG1, d, manifest('sessions'), 'session', 'all', batch=BATCH['session'], shard=shard)
    elif part == 't3_session':
        n = plan(BASE3, Data(dev_sentences('t3'), 't3'), manifest('sessions'), 'session', 'all')
    elif part == 't2':
        days = [f.stem for f in W.session_files('diagnosticBlocks')]
        n = plan([('total_activity', 'real'), ('majority', 'real'), ('logistic', 'real'), ('logistic', 'shift')], Data(days, 't2'),
                 manifest('diagnostic'), 'day', 'all')
    elif part in ('t1_block', 't1_block_gru', 't3_block'):
        target = part[:2]
        models = GRU1 if 'gru' in part else BASE1 + LOG1 if target == 't1' else BASE3
        for i, stem in enumerate(dev_sentences(target)):
            if i % shard[1] != shard[0]:
                continue
            s = stem.split('_')[0]
            n += plan(models, Data([stem], target), manifest(f'blocks_{stem}'), 'block', s, one=s, batch=BATCH['block'])
    elif part == 't4':
        n = run_words()
    wall = time.time() - t0
    row = dict(part=tag, units=n, wall_s=round(wall, 1), gpu_reserved_mb=round(torch.cuda.max_memory_reserved() / 2 ** 20) if gpu else 0,
               cpu_maxrss_mb=round(df.rss_mb()))
    p = OUT / 'resources.csv'
    new = not p.exists()
    with open(p, 'a', newline='') as fh:
        w = csv.DictWriter(fh, row)
        if new:
            w.writeheader()
        w.writerow(row)
    log(f'{tag} done {json.dumps(row)}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('command', choices=['cache', 'run', 'trial-shuffle'])
    ap.add_argument('--part', choices=PARTS)
    ap.add_argument('--shard', default='0/1', help='i/n: this process takes every n-th fold or session')
    a = ap.parse_args()
    if a.command == 'cache':
        return cache()
    if a.command == 'trial-shuffle':
        return write_trial_shuffles()
    if a.part is None:
        ap.error('run needs --part')
    run(a.part, tuple(int(q) for q in a.shard.split('/')))


if __name__ == '__main__':
    main()
