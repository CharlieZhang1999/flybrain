#!/usr/bin/env python
"""W10 T21 baselines, supervised ceilings and controls on the dog EEG, within one dog. Adapted from scripts/w9_baselines.py.

  python scripts/w10_dog_baselines.py --target t1 --dog 21       # REFUSED until the brief is locked, see require_lock

SUPERVISED: every model here is fitted on labels (w10_dog_labels.load). The features are those of the label-free path.
Specification: progress/week10/T21_dog_brief_DRAFT.md. Choices made here, as in Week 9 unless noted:
  T1         one 60 ms bin at a time, SILENCE against HEARING; bins of other classes are never scored.
  T2         one sound at a time, 10 means of 100 ms x channels; `late` (last 1.0 s, main) or `early` (first 1 s).
  folds      results/w10/folds/dogs.json. Bins follow the sound they belong to, so no sound is in both train and test.
  selection  inner split of the training sounds into 4 contiguous blocks per session. Logistic: C by 4-fold CV over C_GRID. biGRU:
             grid point and epochs on the first block, as T9. Then a refit on all training data.
  scaling    inputs z-scored on the training rows, on top of the z-score per stretch. Classes weighted to equal total weight.
  activity   (a) Week 9 summed z-scored firing. EEG is signed, so here it is the root mean square over channels.
  time       (b) seconds since the trial's start marker, one threshold. T1 only.
  majority   (c)
  f7f8       (d) logistic on F7 and F8, or the one of them the dog has. T1 only. Dog 12 has neither.
  length     (e) logistic on the sound's length. T2 only. length_nn: the word whose training sounds have the nearest length, a stronger
             reading of the same input, because a linear rule on one number cannot name 5 words with 3 lengths each.
             HD3 uses the better of the two for each dog.
  logistic   L2, multinomial, minimised with L-BFGS. Deterministic.
  biGRU      T9's network, optimiser, grid and early stopping. T1: windows of 80 bins. T2: the 10 bins of a sound, mean log
             probability over them. 3 seeds.
  shift      T1: the label track of each stretch rolled by at least its longest trial. T2: words permuted within session.
             In many sessions trials come at a nearly regular pace, so a shift can land in phase with them and score far from chance. So the T1
             logistic gets 10 shifts per dog, and HD1 is judged on the median over dogs of their mean (see hd1). Others: 3.
  surrogate  every channel rolled by its own lag within stretch; for T2 on the 2 ms signal, then windows are cut again.
  perm_p     T2, HD3: words permuted within session, the whole logistic fit including the choice of C repeated.
"""
import argparse
import json
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_softmax

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import w10_dog as G  # noqa: E402
from scripts import w10_dog_features as FE  # noqa: E402
from scripts import w10_dog_labels as LA  # noqa: E402

BRIEF = ROOT / 'progress' / 'week10' / 'T21_dog_brief.md'      # the locked brief; the draft has another name
OUT = FE.OUT / 'baselines'
C_GRID = (0.001, 0.01, 0.1, 1.0)                               # T9's grid
SEED, SEEDS, INNER = 7500, (0, 1, 2), 4
SHIFTS = tuple(range(10))                                       # HD1: label shifts per dog
WIN, BATCH = 80, 32
MODELS = dict(t1=('activity', 'time', 'majority', 'f7f8', 'logistic', 'bigru'),
              t2=('majority', 'length', 'length_nn', 'logistic', 'bigru'))
CONTROLS = ('real', 'shift', 'surrogate')


def require_lock(brief=None):
    """No score and no run log on real recordings before the Chief Of Staff has locked the brief."""
    b = BRIEF if brief is None else brief
    if not b.exists() or 'DRAFT' in b.read_text().split('\n## ')[0]:
        raise SystemExit(f'the brief is not locked ({b.name} missing or still marked DRAFT): no run on recordings')


# ---------------------------------------------------------------- data
@dataclass
class Data:
    """Rows of one dog. T1: a row is a bin. T2: a row is a sound."""
    X: np.ndarray            # T1 (n, channels); T2 (n, 10, channels)
    y: np.ndarray            # T1 LA classes; T2 0-4, -1 where the sound has no word or no clear window
    ses: np.ndarray          # session number
    pos: np.ndarray          # number the folds use: T1 the sound in its session, T2 the complete trial in its session
    group: np.ndarray        # stretch (T1) or session (T2): rolls stay inside
    extra: np.ndarray        # T1 seconds since trial start; T2 sound length in seconds
    names: list
    channels: list
    target: str

    @property
    def k(self):
        return 2 if self.target == 't1' else 5

    @property
    def scored(self):
        return (self.y >= 0) & (self.y < self.k)


def load_dog(dog, target, window='late'):
    d = FE.dog_table(FE.DOGS)[str(dog)]
    left_out = d['T1_left_out' if target == 't1' else 'T2_left_out']
    names = [s for s in d['sessions'] if s not in left_out]
    out = {k: [] for k in ('X', 'y', 'ses', 'pos', 'group', 'extra')}
    for i, s in enumerate(names):
        lab = LA.load(s)
        with np.load(FE.feature_path(s)) as f:
            if target == 't1':
                if not np.array_equal(f['start60'], lab['start60']):
                    raise ValueError(f'{s}: labels and features are on different grids')
                x, y, pos, extra, group = f['x60'], lab['t1'], lab['trial'], lab['time'], f['stretch60'] + 1000 * i
            else:
                done = lab['complete']
                x = f[f'win_{window}'][done]
                y = np.where(np.isfinite(x).all((1, 2)), lab['word'][done] - 1, -1)
                pos, extra, group = np.arange(len(x)), lab['sound_s'][done], np.full(len(x), i)
        for key, v in dict(X=x, y=y, ses=np.full(len(x), i), pos=pos, group=group, extra=extra).items():
            out[key].append(np.asarray(v))
    cat = {k: np.concatenate(v) for k, v in out.items()}
    cat['y'] = cat['y'].astype(np.int64)
    return Data(**cat, names=names, channels=d['channels'], target=target)


def fold_masks(d, plan):
    """[(train, test)] row masks for one entry of dogs.json."""
    out = []
    for f in plan['folds']:
        te = d.ses == d.names.index(f['test']) if plan['scheme'] == 'leave-session-out' \
            else (d.pos >= f['test'][0]) & (d.pos < f['test'][1])
        out.append((~te, te))
    return out


def inner_blocks(d, rows):
    """Inner fold 0-3 of each row: the training sounds of each session in 4 contiguous blocks."""
    out = np.zeros(len(rows), int)
    for s in np.unique(d.ses[rows]):
        i = np.flatnonzero(d.ses[rows] == s)
        u, inv = np.unique(d.pos[rows][i], return_inverse=True)
        out[i] = inv * INNER // len(u)
    return out


# ---------------------------------------------------------------- controls
def shifted(d, seed):
    rng = np.random.default_rng([SEED, 1, seed])
    y = d.y.copy()
    for g in np.unique(d.group):
        i = np.flatnonzero((d.group == g) if d.target == 't1' else (d.group == g) & d.scored)
        if d.target == 't2':
            y[i] = y[rng.permutation(i)]
            continue
        lab = d.y[i] != LA.NONE
        if not lab.any():
            continue
        longest = int(np.bincount(d.pos[i][lab]).max())
        if len(i) <= 2 * longest:
            raise ValueError(f'stretch {g}: too short to shift by a whole trial')
        y[i] = np.roll(d.y[i], int(rng.integers(longest, len(i) - longest + 1)))
    return replace(d, y=y)


def surrogate(d, seed, window='late'):
    rng = np.random.default_rng([SEED, 2, seed])
    if d.target == 't1':
        X = d.X.copy()
        for g in np.unique(d.group):
            i = np.flatnonzero(d.group == g)
            for c in range(X.shape[1]):
                X[i, c] = np.roll(X[i, c], int(rng.integers(1, len(i))))
        return replace(d, X=X)
    parts = []
    for s in d.names:
        p = G.DATA / f'{s}.vhdr'
        c = FE.clean(p)
        z = FE.rolled(c, rng)
        w = FE.windows(c, G.sound_off(p), True, z) if window == 'late' else FE.windows(c, G.sound_on(p), False, z)
        parts.append(w[LA.load(s)['complete']])
    return replace(d, X=np.concatenate(parts))


# ---------------------------------------------------------------- models
def recalls(y, p, k):
    return [float((p[y == c] == c).mean()) if (y == c).any() else np.nan for c in range(k)]


def bacc(y, p, k):
    return float(np.nanmean(recalls(y, p, k)))


def weights(y, k):
    n = np.bincount(y, minlength=k)
    return np.divide(len(y) / max((n > 0).sum(), 1), n, out=np.zeros(k), where=n > 0)


def standardise(a, *rest):
    mu, sd = a.mean(0), a.std(0)
    sd = np.where(sd > 0, sd, 1)
    return [(x - mu) / sd for x in (a, *rest)]


def softmax_fit(X, y, k, C):
    """Multinomial L2 logistic regression with balanced class weights: sklearn's loss, C * sum(w * nll) + |W|^2 / 2, intercepts
    free. Returns (W (k, d), b (k,))."""
    n, d = X.shape
    w = weights(y, k)[y]
    Y = np.eye(k)[y]

    def f(v):
        W, b = v[:k * d].reshape(k, d), v[k * d:]
        L = log_softmax(X @ W.T + b, axis=1)
        R = (np.exp(L) - Y) * w[:, None]
        return -C * (w * L[np.arange(n), y]).sum() + (W * W).sum() / 2, np.r_[(C * R.T @ X + W).ravel(), C * R.sum(0)]
    r = minimize(f, np.zeros(k * (d + 1)), jac=True, method='L-BFGS-B', options=dict(maxiter=2000, ftol=1e-12, gtol=1e-6))
    return r.x[:k * d].reshape(k, d), r.x[k * d:]


def logistic(X, y, tr, te, inner, k):
    """C by inner CV on balanced accuracy, refit, predict. Returns (predictions, info)."""
    X = X.reshape(len(X), -1).astype(np.float64)
    hits = {C: np.zeros(len(tr), int) for C in C_GRID}
    for b in np.unique(inner):
        a, v = tr[inner != b], tr[inner == b]
        if not len(a):
            continue
        A, V = standardise(X[a], X[v])
        for C in C_GRID:
            W, c = softmax_fit(A, y[a], k, C)
            hits[C][inner == b] = (V @ W.T + c).argmax(1)
    val = {C: bacc(y[tr], p, k) for C, p in hits.items()}
    C = max(C_GRID, key=lambda q: (val[q], -q))
    A, T = standardise(X[tr], X[te])
    W, c = softmax_fit(A, y[tr], k, C)
    return (T @ W.T + c).argmax(1), dict(C=C, val_bacc=val[C])


def threshold(v, y, tr, te):
    """One cut and a direction on one number, best training balanced accuracy."""
    o = np.argsort(v[tr], kind='stable')
    x, t = v[tr][o], y[tr][o]
    s = np.cumsum(t == 0) / (t == 0).sum() - np.cumsum(t == 1) / (t == 1).sum()
    last = np.r_[np.flatnonzero(np.diff(x) > 0), len(x) - 1]
    i = last[np.argmax(np.abs(s[last]))]
    cut = x[i] if i == len(x) - 1 else (x[i] + x[i + 1]) / 2
    up = s[i] >= 0
    return ((v[te] > cut) if up else (v[te] <= cut)).astype(int), dict(threshold=float(cut), hearing_above=bool(up))


def nearest(v, y, tr, te):
    """Word of the training sound with the nearest value; ties to the most frequent word among them."""
    out = []
    for q in v[te]:
        gap = np.abs(v[tr] - q)
        out.append(np.bincount(y[tr][gap <= gap.min() + 1e-9]).argmax())
    return np.array(out, int), {}


def sequences(rows, group, size):
    """(n, size) row numbers of back-to-back windows over rows that follow one another in the same group; -1 pads the last."""
    out = []
    for i in np.split(rows, np.flatnonzero((np.diff(rows) != 1) | (np.diff(group[rows]) != 0)) + 1):
        w = np.full(-(-len(i) // size) * size, -1)
        w[:len(i)] = i
        out.append(w.reshape(-1, size))
    return np.concatenate(out)


def bigru(X, y, group, train, test, val, k, seed, size):
    """T9's gru_bi. X (rows, channels); y -1 where a row carries no loss; masks over rows. Returns (log probabilities of all
    rows, info). The window grid follows the recording, not the trials."""
    import torch
    from scripts import w5_hidden_state_ceiling as cz
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    grid = [hp for hp in cz.GRID['gru_bi'] if hp['front'] == 'full']
    n = len(X)

    def wins(m):
        w = sequences(np.flatnonzero(m), group, size)
        return torch.from_numpy(np.where(w >= 0, w, n)).to(dev)

    def setup(m, g):
        s = (SEED + 1000 * seed + g) % 2**31
        torch.manual_seed(s)
        net = cz.build('gru_bi', X.shape[1], grid[g])
        net.out = torch.nn.Linear(net.out.in_features, k)
        net = net.to(dev)
        Z = np.r_[standardise(X[m], X)[1], np.zeros((1, X.shape[1]))].astype(np.float32)
        t = np.r_[np.where(m & (y >= 0), y, -100), -100]
        loss = torch.nn.CrossEntropyLoss(torch.tensor(weights(y[m & (y >= 0)], k), dtype=torch.float32, device=dev))
        return net, torch.optim.AdamW(net.parameters(), lr=cz.LR, weight_decay=grid[g]['wd']), loss, torch.from_numpy(Z).to(dev), \
            torch.from_numpy(t).to(dev), np.random.default_rng(s)

    def epoch(net, opt, loss, Z, t, rng, w):
        net.train()
        for b in np.array_split(rng.permutation(len(w)), max(1, len(w) // BATCH)):
            q = w[torch.from_numpy(b).to(dev)]
            if (t[q] >= 0).any():
                opt.zero_grad()
                loss(net(Z[q]).reshape(-1, k), t[q].reshape(-1)).backward()
                opt.step()

    def predict(net, Z, w):
        net.eval()
        out = torch.full((n + 1, k), float('nan'), device=dev)
        with torch.no_grad():
            for q in torch.split(w, 1024):
                out[q.reshape(-1)] = torch.log_softmax(net(Z[q]), -1).reshape(-1, k)
        return out[:-1].cpu().numpy()
    fit, tried = train & ~val, []
    wf, wv = wins(fit), wins(val)
    vy = val & (y >= 0)
    for g in range(len(grid)):
        net, opt, loss, Z, t, rng = setup(fit, g)
        best, at, bad = -1.0, 1, 0
        for ep in range(1, cz.MAX_EP + 1):
            epoch(net, opt, loss, Z, t, rng, wf)
            ba = bacc(y[vy], predict(net, Z, wv)[vy].argmax(1), k)
            if ba > best + 1e-4:
                best, at, bad = ba, ep, 0
            else:
                bad += 1
                if bad >= cz.PATIENCE:
                    break
        tried.append((best, at))
    g = max(range(len(tried)), key=lambda j: (tried[j][0], -j))
    net, opt, loss, Z, t, rng = setup(train, g)
    w = wins(train)
    for _ in range(tried[g][1]):
        epoch(net, opt, loss, Z, t, rng, w)
    return predict(net, Z, wins(test)), dict(grid=g, epochs=tried[g][1], val_bacc=tried[g][0])


# ---------------------------------------------------------------- one model on one dog
def fit_predict(d, model, tr_mask, te_mask, seed=0):
    """(predictions, test rows, info); None for f7f8 in a dog with neither channel."""
    tr, te = np.flatnonzero(tr_mask & d.scored), np.flatnonzero(te_mask & d.scored)
    y, k = d.y, d.k
    inner = inner_blocks(d, tr)
    if model == 'majority':
        return np.full(len(te), np.bincount(y[tr]).argmax()), te, {}
    if model == 'activity':
        p, info = threshold(np.sqrt((d.X ** 2).mean(1)), y, tr, te)
    elif model == 'time':
        p, info = threshold(d.extra, y, tr, te)
    elif model == 'f7f8':
        col = [i for i, c in enumerate(d.channels) if c in ('F7', 'F8')]
        if not col:
            return None
        p, info = logistic(d.X[:, col], y, tr, te, inner, k)
    elif model == 'length':
        p, info = logistic(d.extra[:, None], y, tr, te, inner, k)
    elif model == 'length_nn':
        p, info = nearest(d.extra, y, tr, te)
    elif model == 'logistic':
        p, info = logistic(d.X, y, tr, te, inner, k)
    elif model == 'bigru' and d.target == 't1':
        val = np.zeros(len(y), bool)                   # every bin of the first inner block, scored or not
        for s in np.unique(d.ses[tr]):
            m = d.ses[tr] == s
            val |= (d.ses == s) & np.isin(d.pos, np.unique(d.pos[tr][m & (inner == 0)]))
        L, info = bigru(d.X, np.where(d.scored, y, -1), d.group, tr_mask, te_mask, val & tr_mask, k, seed, WIN)
        p = L[te].argmax(1)
    elif model == 'bigru':
        b = d.X.shape[1]
        rep = lambda a: np.repeat(a, b)                # noqa: E731
        m = np.zeros((3, len(y)), bool)
        m[0, tr], m[1, te], m[2, tr[inner == 0]] = True, True, True
        L, info = bigru(np.nan_to_num(d.X).reshape(len(y) * b, -1), rep(y), rep(np.arange(len(y))), rep(m[0]), rep(m[1]), rep(m[2]),
                        k, seed, b)
        p = L.reshape(len(y), b, k)[te].mean(1).argmax(1)
    else:
        raise ValueError(model)
    return p, te, info


def evaluate(d, plan, model, seed=0):
    """Balanced accuracy per fold and over the pooled test rows of all folds. A fold whose training data lack a class still counts."""
    folds, ys, ps = [], [], []
    for f, (tr, te) in enumerate(fold_masks(d, plan)):
        r = fit_predict(d, model, tr, te, seed)
        if r is None:
            return None
        p, rows, info = r
        folds.append(dict(fold=f, bacc=bacc(d.y[rows], p, d.k), n=len(rows), info=info))
        ys.append(d.y[rows])
        ps.append(p)
    y, p = np.concatenate(ys), np.concatenate(ps)
    return dict(bacc=bacc(y, p, d.k), recall=recalls(y, p, d.k), folds=folds)


def permutation_p(d, plan, n=1000, seed=0):
    """HD3: share of word permutations (within session) whose logistic score reaches the real one."""
    real = evaluate(d, plan, 'logistic')['bacc']
    null = [evaluate(shifted(d, 10000 * (seed + 1) + i), plan, 'logistic')['bacc'] for i in range(n)]
    return (1 + sum(v >= real - 1e-12 for v in null)) / (1 + n), real, null


def counts_for_hd3(p, ceiling, length, length_nn):
    """The HD3 rule for one dog: above chance, and at least 0.05 above baseline (e), the better of its two versions."""
    return bool(p < 0.05 and ceiling >= max(length, length_nn) + 0.05 - 1e-12)


def hd3(rows, p):
    """HD3 for one dog from the rows of run() on T2."""
    s = {r['model']: r['bacc'] for r in rows if r['control'] == 'real' and r['model'] != 'bigru'}
    return dict(p=p, ceiling=s['logistic'], length=s['length'], length_nn=s['length_nn'], baseline_e=max(s['length'], s['length_nn']),
                counts=counts_for_hd3(p, s['logistic'], s['length'], s['length_nn']))


def hd1(per_dog):
    """HD1 from {dog: rows of run() on T1}. Control: mean of the 10 shifts of a dog, then the median over dogs, within 0.03 of
    0.50. The spread within each dog is reported and decides nothing."""
    score = lambda rows, c: [r['bacc'] for r in rows if r['model'] == 'logistic' and r['control'] == c]      # noqa: E731
    dogs = {}
    for dog, rows in per_dog.items():
        s = np.array(score(rows, 'shift'))
        if len(s) != len(SHIFTS):
            raise ValueError(f'dog {dog}: {len(s)} shifts, not {len(SHIFTS)}')
        dogs[dog] = dict(real=score(rows, 'real')[0], shift_mean=float(s.mean()), shift_sd=float(s.std(ddof=1)), shift_min=float(s.min()),
                         shift_max=float(s.max()))
    real, shift = (float(np.median([v[k] for v in dogs.values()])) for k in ('real', 'shift_mean'))
    return dict(dogs=dogs, real=real, shift=shift, control_ok=bool(abs(shift - 0.5) <= 0.03 + 1e-12),
                passed=bool(real >= 0.70 and abs(shift - 0.5) <= 0.03 + 1e-12))


def run(d, plan, window='late', models=None, log=print):
    rows = []
    for control in CONTROLS:
        for model in models or MODELS[d.target]:
            if control != 'real' and model not in ('logistic', 'bigru', 'f7f8'):
                continue
            ten = d.target == 't1' and control == 'shift' and model == 'logistic'
            for seed in SHIFTS if ten else SEEDS if control != 'real' or model == 'bigru' else (0,):
                q = d if control == 'real' else shifted(d, seed) if control == 'shift' else surrogate(d, seed, window)
                t0 = time.time()
                r = evaluate(q, plan, model, seed)
                if r is not None:
                    rows.append(dict(target=d.target, window=window if d.target == 't2' else '', model=model, control=control, seed=seed,
                                     **r, wall_s=round(time.time() - t0, 2)))
                    log(f'  {d.target} {model} {control} s{seed}: {r["bacc"]:.4f}')
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--target', choices=('t1', 't2'), required=True)
    ap.add_argument('--dog', type=int, required=True)
    ap.add_argument('--window', choices=('late', 'early'), default='late')
    ap.add_argument('--permutations', type=int, default=1000)
    a = ap.parse_args()
    require_lock()
    OUT.mkdir(parents=True, exist_ok=True)

    def log(m):
        with open(OUT / 'run_log.txt', 'a') as f:
            f.write(f'{time.strftime("%Y-%m-%dT%H:%M:%S%z")} dog {a.dog} {m}\n')
    d = load_dog(a.dog, a.target, a.window)
    plan = FE.dog_table(FE.DOGS)[str(a.dog)][a.target.upper()]
    res = dict(dog=a.dog, rows=run(d, plan, a.window, log=log))
    if a.target == 't2':
        res['perm_p'], res['perm_real'], res['perm_null'] = permutation_p(d, plan, a.permutations)
        if a.window == 'late':                         # HD3 is about the main window only
            res['hd3'] = hd3(res['rows'], res['perm_p'])
    name = a.target + (f'_{a.window}' if a.target == 't2' else '')
    (OUT / f'{name}_dog{a.dog}.json').write_text(json.dumps(res, indent=1) + '\n')


if __name__ == '__main__':
    main()
