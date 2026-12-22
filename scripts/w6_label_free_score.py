#!/usr/bin/env python
"""W6 T15 scorer for the label-free decoders (extended in T16, T17 and T18). This is the ONLY module that reads the state
labels (results/w5/hidden_state/dataset/labels/, through w5_hidden_state_baseline.labels()).
The fitting code (scripts/w6_label_free.py) hands it cluster ids and latents; labels never flow back.

Scores (all per outer fold; the map / probe are fitted on the training folds only)
  hungarian_map   K = number of states: one-to-one cluster -> state map that maximises the
                  agreement on the TRAINING bins (scipy linear_sum_assignment).
  majority_map    K > 4: each cluster -> its majority TRAINING state (many-to-one); a cluster
                  with no training bin maps to the overall majority training state.
  bacc            balanced accuracy (mean recall over the states present), chance 0.25.
  ami             adjusted mutual information (arithmetic normalisation, the sklearn default),
                  numpy / scipy only so the scorer runs without sklearn.
  probe           L2 logistic regression (C = PROBE_C, standardised latents) trained on the training
                  labels and tested on the held-out fold (needs sklearn). Reported, not label-free.
Word labels per bin (from specs.json, observable stimulus, not labels/): the set of words that are
on at the bin centre, joined with '+', or 'none'.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import gammaln

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import w5_hidden_state_baseline as bl  # noqa: E402

N_STATES = 4
PROBE_C = 1.0


# ---------------------------------------------------------------- labels (only here)
def state_labels():
    """(N_EP, 80) state id per 50 ms bin (baseline 0, hunger 1, thirst 2, arousal 3)."""
    return bl.labels().astype(np.int64)


def word_labels(specs=None):
    """(N_EP, 80) int word-combination id per bin and the list of names (id 0 = 'none')."""
    if specs is None:
        specs = json.loads((bl.DS / 'specs.json').read_text())
    centre = (np.arange(bl.NB) + 0.5) * bl.BIN_S
    names = ['none']
    ids = {'none': 0}
    W = np.zeros((len(specs), bl.NB), np.int64)
    for k, s in enumerate(specs):
        for b, c in enumerate(centre):
            on = sorted(w['word'] for w in s['words'] if w['onset'] <= c < w['offset'])
            key = '+'.join(on) if on else 'none'
            if key not in ids:
                ids[key] = len(names)
                names.append(key)
            W[k, b] = ids[key]
    return W, names


# ---------------------------------------------------------------- metrics
def contingency(a, b):
    _, ai = np.unique(a, return_inverse=True)
    _, bi = np.unique(b, return_inverse=True)
    C = np.zeros((ai.max() + 1, bi.max() + 1), np.int64)
    np.add.at(C, (ai, bi), 1)
    return C


def ami(a, b):
    """Adjusted mutual information, arithmetic mean normalisation (= sklearn's default)."""
    a, b = np.asarray(a).ravel(), np.asarray(b).ravel()
    C = contingency(a, b)
    N = C.sum()
    r, c = C.sum(1), C.sum(0)
    if len(r) == 1 and len(c) == 1:
        return 1.0
    if len(r) == 1 or len(c) == 1:
        return 0.0
    nz = C > 0
    mi = float(np.sum(C[nz] / N * (np.log(C[nz] * N) - np.log(np.outer(r, c)[nz]))))
    ha = -float(np.sum(r / N * np.log(r / N)))
    hb = -float(np.sum(c / N * np.log(c / N)))
    # expected MI under the hypergeometric model (Vinh et al. 2010)
    emi = 0.0
    lgN = gammaln(N + 1)
    for ai in r:
        for bj in c:
            lo, hi = max(1, ai + bj - N), min(ai, bj)
            if hi < lo:
                continue
            n = np.arange(lo, hi + 1, dtype=float)
            term = n / N * (np.log(N * n) - np.log(ai * bj))
            lp = (gammaln(ai + 1) + gammaln(bj + 1) + gammaln(N - ai + 1) + gammaln(N - bj + 1) - lgN
                  - gammaln(n + 1) - gammaln(ai - n + 1) - gammaln(bj - n + 1) - gammaln(N - ai - bj + n + 1))
            emi += float(np.sum(term * np.exp(lp)))
    den = 0.5 * (ha + hb) - emi
    if abs(den) < 1e-15:
        return 0.0
    return (mi - emi) / den


def bacc(y, p, classes=range(N_STATES)):
    y, p = np.asarray(y).ravel(), np.asarray(p).ravel()
    return float(np.mean([(p[y == c] == c).mean() for c in classes if (y == c).any()]))


def hungarian_map(c_tr, y_tr, K, n_states=N_STATES):
    """cluster -> state (array of length K), one-to-one where K <= n_states, maximising training
    agreement. Clusters left unassigned (K > n_states) get their majority training state."""
    M = np.zeros((K, n_states), np.int64)
    np.add.at(M, (np.asarray(c_tr).ravel(), np.asarray(y_tr).ravel()), 1)
    rows, cols = linear_sum_assignment(-M)
    mp = M.argmax(1)
    mp[rows] = cols
    return mp


def majority_map(c_tr, y_tr, K, n_states=N_STATES):
    y_tr = np.asarray(y_tr).ravel()
    M = np.zeros((K, n_states), np.int64)
    np.add.at(M, (np.asarray(c_tr).ravel(), y_tr), 1)
    mp = M.argmax(1)
    mp[M.sum(1) == 0] = np.bincount(y_tr, minlength=n_states).argmax()
    return mp


def score_clusters(c_tr, c_te, y_tr, y_te, w_te, K):
    """Fit the cluster -> state map on the training bins, apply it to the held-out bins."""
    mp = hungarian_map(c_tr, y_tr, K) if K <= N_STATES else majority_map(c_tr, y_tr, K)
    pred = mp[np.asarray(c_te).ravel()]
    return dict(bacc=bacc(y_te, pred), ami_state=ami(c_te, y_te), ami_word=ami(c_te, w_te),
                bacc_train=bacc(y_tr, mp[np.asarray(c_tr).ravel()]), map=mp.tolist())


def probe(Z_tr, Z_te, y_tr, y_te, seed=0):
    from sklearn.linear_model import LogisticRegression
    if len(np.unique(y_tr)) < 2:
        return float('nan')
    Ztr, Zte = Z_tr.reshape(-1, Z_tr.shape[-1]), Z_te.reshape(-1, Z_te.shape[-1])
    mu, sd = Ztr.mean(0), Ztr.std(0)
    sd[sd == 0] = 1.0
    m = LogisticRegression(C=PROBE_C, max_iter=3000, random_state=seed)
    m.fit((Ztr - mu) / sd, np.asarray(y_tr).ravel())
    return bacc(y_te, m.predict((Zte - mu) / sd))


# ================================================================ T16 additions (scripts/w6_decoder_fixes.py)
# Still the only module that reads labels/. Adds per-state recall and confusion, AMI with the
# observable nuisances (words, looming on, bg_hz tercile), and the probe with an inner-CV C.
PROBE_C_GRID = (0.01, 0.1, 1.0, 10.0)
PROBE_INNER = 4


def looming_labels(specs):
    """(N_EP, 80) 1 where a looming stimulus is on at the bin centre (specs.json, observable)."""
    centre = (np.arange(bl.NB) + 0.5) * bl.BIN_S
    L = np.zeros((len(specs), bl.NB), np.int64)
    for k, s in enumerate(specs):
        for w in s['words']:
            if w['word'] == 'looming':
                L[k] |= ((centre >= w['onset']) & (centre < w['offset'])).astype(np.int64)
    return L


def bg_tercile(specs):
    """(N_EP,) bg_hz tercile of each episode (edges: terciles over all 120 episodes)."""
    bg = np.array([s['bg_hz'] for s in specs], float)
    return np.digitize(bg, np.quantile(bg, [1 / 3, 2 / 3]))


def recall_confusion(y, p, n=N_STATES):
    y, p = np.asarray(y).ravel(), np.asarray(p).ravel()
    M = np.zeros((n, n))
    np.add.at(M, (y, p), 1)
    M = M / np.maximum(M.sum(1, keepdims=True), 1)
    return np.diag(M).tolist(), M.round(4).tolist()


_LAB = {}
# W7 T17 (scripts/w7_ladder.py): samples of R label bins (R = 10: the 0.5 s blood-flow samples) are
# scored against the majority 50 ms label of their window; set_bins(R) switches, reset() empties the
# cache (needed when bl.DS points at another dataset).
_RES = {'r': 1}


def reset():
    _LAB.clear()


def set_bins(r):
    if int(r) != _RES['r']:
        _RES['r'] = int(r)
        _LAB.clear()


def window_majority(Y, r):
    """(n_ep, nb) integer labels -> (n_ep, nb // r): the majority label of each window of r bins
    (ties: the lowest id)."""
    Y = np.asarray(Y)
    if r == 1:
        return Y
    ne, nb = Y.shape
    w = Y[:, :nb // r * r].reshape(ne, nb // r, r)
    n = int(Y.max()) + 1
    cnt = (w[..., None] == np.arange(n)).sum(2)
    return cnt.argmax(-1).astype(Y.dtype)


def state_labels_binned():
    """state_labels() at the current sample size (set_bins)."""
    return window_majority(state_labels(), _RES['r'])


def _labels(specs):
    if 'y' not in _LAB:
        r = _RES['r']
        _LAB['y'] = window_majority(state_labels(), r)
        _LAB['W'] = window_majority(word_labels(specs)[0], r)
        _LAB['L'] = window_majority(looming_labels(specs), r)
        _LAB['B'] = bg_tercile(specs)
    return _LAB['y'], _LAB['W'], _LAB['L'], _LAB['B']


def score_all(cl, tr, te, specs):
    """cl: {name: (c_tr, c_te, K)} cluster ids of the training / held-out episodes. Maps fitted on
    the training bins (Hungarian for K <= 4, majority for K > 4)."""
    y, W, L, B = _labels(specs)
    out = {}
    for name, (ctr, cte, K) in cl.items():
        ctr, cte = np.asarray(ctr).astype(np.int64), np.asarray(cte).astype(np.int64)
        K = int(max(K, ctr.max() + 1, cte.max() + 1))
        r = score_clusters(ctr, cte, y[tr], y[te], W[te], K)
        mp = np.array(r['map'])
        rec, conf = recall_confusion(y[te], mp[cte.ravel()])
        r.update(K=K, recall=rec, confusion=conf, ami_loom=ami(cte, L[te]),
                 ami_bg=ami(cte, np.repeat(B[te], cte.shape[1])),
                 occupancy=(np.bincount(cte.ravel(), minlength=K) / cte.size).round(4).tolist())
        out[name] = r
    return out


def probe_cv(Ztr, Zte, tr, te, seed=0):
    """Latent probe (not label-free): L2 logistic regression, C from PROBE_C_GRID by inner 4-fold CV by
    episode on the training episodes (balanced accuracy)."""
    from sklearn.linear_model import LogisticRegression
    y = state_labels_binned() if 'y' not in _LAB else _LAB['y']
    ytr, yte = y[tr], y[te]
    a, b = Ztr.reshape(-1, Ztr.shape[-1]).astype(np.float64), Zte.reshape(-1, Zte.shape[-1]).astype(np.float64)
    mu, sd = a.mean(0), a.std(0)
    sd[sd == 0] = 1.0
    a, b = (a - mu) / sd, (b - mu) / sd
    nb = Ztr.shape[1]
    inner = bl.folds(np.arange(len(tr)), PROBE_INNER, seed)
    cv = []
    for C in PROBE_C_GRID:
        s = []
        for va in inner:
            fi = np.setdiff1d(np.arange(len(tr)), va)
            rows_f = (fi[:, None] * nb + np.arange(nb)).ravel()
            rows_v = (va[:, None] * nb + np.arange(nb)).ravel()
            m = LogisticRegression(C=C, max_iter=2000, random_state=seed).fit(a[rows_f], ytr.ravel()[rows_f])
            s.append(bacc(ytr.ravel()[rows_v], m.predict(a[rows_v])))
        cv.append(float(np.mean(s)))
    C = PROBE_C_GRID[int(np.argmax(cv))]
    m = LogisticRegression(C=C, max_iter=3000, random_state=seed).fit(a, ytr.ravel())
    p = m.predict(b)
    rec, _ = recall_confusion(yte, p)
    m1 = LogisticRegression(C=PROBE_C, max_iter=3000, random_state=seed).fit(a, ytr.ravel())     # T15's fixed C
    return dict(bacc=bacc(yte, p), C=C, cv=cv, recall=rec, bacc_c1=bacc(yte, m1.predict(b)))


def score_fixed(c_te, te, mp, specs):
    """Per-state recall and the nuisance AMIs of stored held-out clusters with a stored map (used for
    the T15 v0 units, whose JSONs hold the map but not these numbers)."""
    y, W, L, B = _labels(specs)
    c_te = np.asarray(c_te).astype(np.int64)
    rec, conf = recall_confusion(y[te], np.asarray(mp)[c_te.ravel()])
    return dict(recall=rec, confusion=conf, ami_loom=ami(c_te, L[te]), ami_bg=ami(c_te, np.repeat(B[te], bl.NB)))


def latent_nuisance(Ztr, Zte, tr, te, specs):
    """How much of the observable nuisance the latents carry (no state labels): held-out linear R2
    of bg_hz from the latents (fitted on the training bins)."""
    bg = np.array([s['bg_hz'] for s in specs], float)
    a, b = Ztr.reshape(-1, Ztr.shape[-1]).astype(np.float64), Zte.reshape(-1, Zte.shape[-1]).astype(np.float64)
    A = np.c_[a, np.ones(len(a))]
    t = np.repeat(bg[tr], Ztr.shape[1])
    coef = np.linalg.lstsq(A, t, rcond=None)[0]
    pt = np.c_[b, np.ones(len(b))] @ coef
    tt = np.repeat(bg[te], Zte.shape[1])
    return dict(r2_bg=float(1 - ((tt - pt) ** 2).sum() / ((tt - t.mean()) ** 2).sum()))


# ================================================================ T18 additions (scripts/w7_close_gap.py)
# Few-label curve: how much a few labelled episodes buy on top of the label-free latents.
FEW_N = (5, 20, 50)
FEW_DRAWS = 3
FEW_SEED = 18000


def few_label_draw(n_tr, n, draw, fold):
    """Positions (within the training episodes of the fold) of the n labelled episodes of a draw. Depends on
    the fold, n and the draw only (the same episodes for every latent source and seed)."""
    rng = np.random.default_rng([FEW_SEED, int(fold), int(n), int(draw)])
    return np.sort(rng.choice(n_tr, min(n, n_tr), replace=False))


def few_label_curve(Ztr, Zte, tr, te, fold, ns=FEW_N, draws=FEW_DRAWS):
    """L2 logistic regression (C = PROBE_C) on the latents of n labelled TRAINING episodes (random draws),
    standardised with the statistics of all training latents (unlabelled), graded on the held-out fold."""
    from sklearn.linear_model import LogisticRegression
    y = state_labels_binned() if 'y' not in _LAB else _LAB['y']
    ytr, yte = y[tr], y[te]
    a = Ztr.reshape(-1, Ztr.shape[-1]).astype(np.float64)
    mu, sd = a.mean(0), a.std(0)
    sd[sd == 0] = 1.0
    A = ((Ztr - mu) / sd).astype(np.float64)
    B = ((Zte - mu) / sd).reshape(-1, Zte.shape[-1]).astype(np.float64)
    out = {}
    for n in ns:
        r = []
        for d in range(draws):
            pos = few_label_draw(len(tr), n, d, fold)
            yy = ytr[pos].ravel()
            if len(np.unique(yy)) < 2:
                r.append(dict(draw=d, bacc=0.25, n_states_seen=1, eps=pos.tolist()))
                continue
            m = LogisticRegression(C=PROBE_C, max_iter=3000, random_state=d).fit(A[pos].reshape(-1, A.shape[-1]), yy)
            r.append(dict(draw=d, bacc=bacc(yte, m.predict(B)), n_states_seen=int(len(np.unique(yy))),
                          eps=pos.tolist()))
        out[str(n)] = r
    return out
