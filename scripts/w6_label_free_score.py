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


# ================================================================ T19 additions (scripts/w8_calibration.py)
# Calibrated confidence and abstention. Still the only module that reads labels/. Everything fitted with labels
# here (the per-cluster state mix, the temperature, the conformal threshold) uses TRAINING-fold labels only:
# the temperature and the threshold are fitted on training bins that were held out from the clustering by an
# inner split (cross-fitting, scripts/w8_calibration.inner_fits). Held-out labels enter only the metrics.
N_ECE = 10                 # equal-width confidence bins of the ECE and the reliability diagram
MIX_ALPHA = 1.0            # pseudo-count per cluster x state of the training-fold state mix
CONF_ALPHA = 0.10          # split conformal miscoverage (target coverage 90 %)
LOGT_BOUNDS = (-9.0, 9.0)  # search range of log(temperature)
COVS = (1.0, 0.8, 0.5)     # coverages of the accuracy table
RC_GRID = tuple(np.round(np.arange(0.05, 1.0001, 0.05), 2))    # coverages of the risk-coverage curves
LOW_FRAC = 0.2             # 'low-confidence bins' = the least confident 20 %
EDGE_S = 0.25              # half-width (s) of the segment-edge zones (episode start, 2 s switch, episode end)


def softmax_T(L, T):
    """Row softmax of logits L / T (last axis)."""
    z = np.asarray(L, np.float64) / float(T)
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


def cluster_state_mix(c, y, K, alpha=MIX_ALPHA, n_states=N_STATES):
    """(K, n_states) state mix of each cluster on the given (training) bins, with alpha pseudo-counts."""
    M = np.zeros((K, n_states))
    np.add.at(M, (np.asarray(c).ravel(), np.asarray(y).ravel()), 1.0)
    M += alpha
    return M / M.sum(1, keepdims=True)


def state_prob(L, T, mix):
    """p(state | bin) = softmax(L / T) @ mix, for logits L (..., K) -> (n_bins, n_states); rows sum to 1."""
    K = mix.shape[0]
    return softmax_T(np.asarray(L).reshape(-1, K), T) @ mix


def fit_temperature(Ls, mixes, ys, bounds=LOGT_BOUNDS):
    """Temperature minimising the mean negative log-likelihood of p(state) over the given calibration bins
    (lists of logits, mixes and labels, one entry per inner split)."""
    from scipy.optimize import minimize_scalar
    yy = [np.asarray(y).ravel() for y in ys]

    def nll(lt):
        T = np.exp(lt)
        tot, n = 0.0, 0
        for L, mix, y in zip(Ls, mixes, yy):
            p = state_prob(L, T, mix)
            tot -= np.log(np.maximum(p[np.arange(len(y)), y], 1e-300)).sum()
            n += len(y)
        return tot / n
    r = minimize_scalar(nll, bounds=bounds, method='bounded', options=dict(xatol=1e-4))
    return float(np.exp(r.x)), float(r.fun)


def conformal_threshold(p_cal, y_cal, alpha=CONF_ALPHA):
    """Split conformal (LAC score 1 - p_true): the ceil((n + 1)(1 - alpha))-th smallest calibration score
    (1.0, i.e. the full set, if that rank exceeds n)."""
    y = np.asarray(y_cal).ravel()
    s = np.sort(1.0 - np.asarray(p_cal)[np.arange(len(y)), y])
    k = int(np.ceil((len(s) + 1) * (1 - alpha)))
    return float(s[k - 1]) if k <= len(s) else 1.0


def conformal_sets(p, q):
    """(n, n_states) bool: the states with 1 - p <= q."""
    return (1.0 - np.asarray(p)) <= q + 1e-12


def fit_calibration(inner, c_tr, K, tr, alpha=CONF_ALPHA, y=None):
    """Everything label-assisted of one decoder, from TRAINING-fold labels only.
    inner: [(fit_pos, held_pos, c_fit, L_held)] cross-fitted label-free clusterings (positions within tr: the
    clustering of split j saw only fit_pos; L_held are its logits on held_pos). c_tr: the full training-fold
    clusters. Returns the temperature (NLL on the inner held bins), the full training-fold state mix, the
    conformal threshold (on the inner held bins) and diagnostics."""
    y = state_labels_binned() if y is None else y
    ytr = np.asarray(y)[tr]
    Ls, mixes, ys = [], [], []
    for fit_pos, held_pos, c_fit, L_held in inner:
        mixes.append(cluster_state_mix(c_fit, ytr[fit_pos], K))
        Ls.append(np.asarray(L_held).reshape(-1, K))
        ys.append(ytr[held_pos].ravel())
    T, nll = fit_temperature(Ls, mixes, ys)
    p_cal = np.concatenate([state_prob(L, T, m) for L, m in zip(Ls, mixes)])
    y_cal = np.concatenate(ys)
    q = conformal_threshold(p_cal, y_cal, alpha)
    return dict(T=T, nll_cal=nll, mix=cluster_state_mix(c_tr, ytr, K), q=q, n_cal=int(len(y_cal)),
                ece_cal=ece(p_cal.max(1), p_cal.argmax(1) == y_cal)[0])


# ---------------------------------------------------------------- metrics (pure; labels passed in)
def ece(conf, correct, n_bins=N_ECE):
    """Expected calibration error with n_bins equal-width bins on [0, 1] (the last bin includes 1), and the
    reliability table (count, summed confidence, summed correctness per bin)."""
    conf, correct = np.asarray(conf, float).ravel(), np.asarray(correct, float).ravel()
    b = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    n = np.bincount(b, minlength=n_bins).astype(float)
    sc_ = np.bincount(b, conf, minlength=n_bins)
    sa = np.bincount(b, correct, minlength=n_bins)
    e = float(np.sum(np.abs(sa - sc_)) / max(len(conf), 1))
    return e, dict(n=n.tolist(), conf=sc_.tolist(), acc=sa.tolist())


def brier(p, y):
    """Multi-class Brier score: mean over bins of sum_s (p_s - 1[y = s])^2."""
    p = np.asarray(p, float)
    y = np.asarray(y).ravel()
    O = np.zeros_like(p)
    O[np.arange(len(y)), y] = 1.0
    return float(((p - O) ** 2).sum(1).mean())


def auroc(score, pos):
    """Area under the ROC curve of `score` for the positives `pos` (ties count 1/2); nan if one class only."""
    from scipy.stats import rankdata
    score, pos = np.asarray(score, float).ravel(), np.asarray(pos, bool).ravel()
    n1, n0 = pos.sum(), (~pos).sum()
    if n1 == 0 or n0 == 0:
        return float('nan')
    r = rankdata(score)
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def confidence_order(conf, seed=0):
    """Indices from most to least confident; ties broken at random (fixed seed)."""
    conf = np.asarray(conf, float).ravel()
    tb = np.random.default_rng(seed).random(len(conf))
    return np.lexsort((tb, -conf))


def risk_coverage(conf, y, pred, covs=COVS, grid=RC_GRID, seed=0):
    """Keep the most confident share c of the bins: accuracy and balanced accuracy at each coverage of covs and
    of grid, and the area under the risk (error rate) - coverage curve over every k = 1..n."""
    y, pred = np.asarray(y).ravel(), np.asarray(pred).ravel()
    o = confidence_order(conf, seed)
    ok = (y == pred)[o].astype(float)
    n = len(ok)
    aurc = float(np.mean(1.0 - np.cumsum(ok) / np.arange(1, n + 1)))

    def at(c):
        k = max(1, int(round(c * n)))
        keep = o[:k]
        return float(ok[:k].mean()), bacc(y[keep], pred[keep])
    tab = {f'{c:g}': dict(zip(('acc', 'bacc'), at(c))) for c in covs}
    curve = [dict(cov=float(c), **dict(zip(('acc', 'bacc'), at(c)))) for c in grid]
    return dict(aurc=aurc, at=tab, curve=curve)


def position_class(nb, r=1, T=None, edge_s=EDGE_S):
    """(nb,) class of each sample of an episode by its centre time: 0 start, 1 the 2 s segment boundary,
    2 end, 3 interior (edge zones of half-width edge_s; fixed by the design, no labels)."""
    T = bl.T if T is None else T
    bs = bl.BIN_S * r
    t = (np.arange(nb) + 0.5) * bs
    c = np.full(nb, 3)
    c[t <= edge_s + 1e-9] = 0
    c[np.abs(t - T / 2) <= edge_s + 1e-9] = 1
    c[t >= T - edge_s - 1e-9] = 2
    return c


def low_confidence_profile(conf, y_te, low=LOW_FRAC, seed=0, r=1):
    """Where the least confident share `low` of the held-out bins falls: share per true state and per position
    class (start / boundary with a state change / boundary without one / end / interior), against base shares."""
    Y = np.asarray(y_te)
    ne, nb = Y.shape
    o = confidence_order(conf, seed)
    k = max(1, int(round(low * len(o))))
    lowm = np.zeros(ne * nb, bool)
    lowm[o[::-1][:k]] = True
    pc = np.tile(position_class(nb, r), ne)
    switch = np.repeat(Y[:, 0] != Y[:, -1], nb)
    cls = np.where(pc == 1, np.where(switch, 1, 4), pc)    # 1 = boundary of a switching episode, 4 = no switch
    names = ['start', 'switch', 'end', 'interior', 'boundary_noswitch']
    yv = Y.ravel()
    return dict(state_low=[float((yv[lowm] == s).mean()) for s in range(N_STATES)],
                state_base=[float((yv == s).mean()) for s in range(N_STATES)],
                pos_low={nm: float((cls[lowm] == j).mean()) for j, nm in enumerate(names)},
                pos_base={nm: float((cls == j).mean()) for j, nm in enumerate(names)})


def conformal_report(sets, y):
    y = np.asarray(y).ravel()
    hit = sets[np.arange(len(y)), y]
    size = sets.sum(1)
    return dict(coverage=float(hit.mean()), size=float(size.mean()),
                coverage_state=[float(hit[y == s].mean()) if (y == s).any() else float('nan') for s in range(N_STATES)],
                size_state=[float(size[y == s].mean()) if (y == s).any() else float('nan') for s in range(N_STATES)],
                empty=float((size == 0).mean()))


def calibration_scores(decoders, hard, lf_conf, tr, te, specs, seed=0, alpha=CONF_ALPHA, r=1):
    """Score one unit. decoders: {name: dict(inner=[...], c_tr, L_te, K)} label-assisted probability decoders
    (fitted here on training-fold labels, fit_calibration); hard: (c_tr, c_te, K) the adopted T18 decoder
    (k-means K 16, majority naming on the training bins); lf_conf: {name: (n_te_bins,) label-free confidence
    of the hard decoder}. Held-out labels enter only the metrics below."""
    y = _labels(specs)[0]
    yte = y[te]
    yv = yte.ravel()
    out = dict(prob={}, lf={})
    for name, d in decoders.items():
        fit = fit_calibration(d['inner'], d['c_tr'], d['K'], tr, alpha, y=y)
        p = state_prob(d['L_te'], fit['T'], fit['mix'])
        pred = p.argmax(1)
        conf = p.max(1)
        e, rel = ece(conf, pred == yv)
        sets = conformal_sets(p, fit['q'])
        out['prob'][name] = dict(
            T=fit['T'], q=fit['q'], n_cal=fit['n_cal'], nll_cal=fit['nll_cal'], ece_cal=fit['ece_cal'],
            mix=np.round(fit['mix'], 6).tolist(), ece=e, reliability=rel, brier=brier(p, yv),
            nll=float(-np.log(np.maximum(p[np.arange(len(yv)), yv], 1e-300)).mean()),
            auroc=auroc(conf, pred == yv), bacc=bacc(yv, pred), acc=float((pred == yv).mean()),
            mean_conf=float(conf.mean()), rc=risk_coverage(conf, yv, pred, seed=seed),
            conformal=conformal_report(sets, yv), low=low_confidence_profile(conf, yte, seed=seed, r=r),
            row_sum_err=float(np.abs(p.sum(1) - 1).max()))
    c_tr, c_te, K = hard
    mp = majority_map(c_tr, y[tr], K)
    pred = mp[np.asarray(c_te).ravel()]
    out['hard'] = dict(bacc=bacc(yv, pred), acc=float((pred == yv).mean()), map=mp.tolist())
    for name, conf in lf_conf.items():
        conf = np.asarray(conf, float).ravel()
        out['lf'][name] = dict(auroc=auroc(conf, pred == yv), rc=risk_coverage(conf, yv, pred, seed=seed),
                               low=low_confidence_profile(conf, yte, seed=seed, r=r),
                               mean=float(conf.mean()))
    return out


# ================================================================ W9 Willett labels (only here)
W9_LAB = ROOT / 'results' / 'w9' / 'labels'


def w9_labels(stem, target):
    """Labels of one Willett file on its 60 ms grid (built by scripts/w9_willett_labels.py). target 't1' | 't2' | 't3':
    dict(y, block, trial) (t2 also phase); 't4': dict(y, go_window, delay_window, block) per trial, windows in 20 ms bins."""
    with np.load(W9_LAB / f'{stem}.npz') as d:
        if target not in d:
            raise KeyError(f'{stem} has no target {target}')
        if target == 't4':
            return dict(y=d['t4'], go_window=d['go_window'], delay_window=d['delay_window'], block=d['trial_block'])
        out = dict(y=d[target], block=d['block'], trial=d['trial'])
        return dict(out, phase=d['phase']) if target == 't2' else out


def lift_map(c_tr, y_tr, K):
    """Amendment 1 A of the T20 brief, for target 2 (rest 0, word 1; words outnumber rest 7 to 1): a cluster is 'rest' when
    its share of rest among its training bins exceeds the share of rest among all training bins, otherwise 'word'. A tie or
    a cluster without a training bin is 'word'. Whole-number comparison, so a tie is exact."""
    c_tr, y_tr = np.asarray(c_tr).ravel(), np.asarray(y_tr).ravel()
    if not np.isin(y_tr, (0, 1)).all():
        raise ValueError('lift_map takes rest / word bins only')
    n = np.bincount(c_tr, minlength=K)
    rest = np.bincount(c_tr[y_tr == 0], minlength=K)
    return np.where(rest * len(y_tr) > rest.sum() * n, 0, 1)


def score_rest_word(c_tr, c_te, lab_tr, lab_te, K):
    """Target 2 score of one fold. c_*: cluster per bin. lab_*: dict(y, phase, group) per bin, group = one id per (day,
    block). Clusters are named on the training go-period bins; only test go-period bins are scored, each block on its own,
    and bacc is the mean over blocks (as in scripts/w9_baselines.py)."""
    def go(c, lab):
        i = (np.asarray(lab['phase']) == 1) & np.isin(lab['y'], (0, 1))
        return np.asarray(c)[i], np.asarray(lab['y'])[i], np.asarray(lab['group'])[i]
    c, y, _ = go(c_tr, lab_tr)
    mp = lift_map(c, y, K)
    ct, yt, g = go(c_te, lab_te)
    pred = mp[ct]
    return dict(bacc=float(np.mean([bacc(yt[g == b], pred[g == b], (0, 1)) for b in np.unique(g)])),
                bacc_pooled=bacc(yt, pred, (0, 1)), bacc_train=bacc(y, mp[c], (0, 1)), base_rate=float((y == 0).mean()), map=mp.tolist())


# ---------------------------------------------------------------- Day 4: label-free units (scripts/w9_labelfree.py)
def w9_bin_labels(names, ses, block, index, target, step=1):
    """Labels of bins given by (number of the session in names, block, position on the session's 60 ms grid). step > 1: a sample
    covers the bins index to index + step - 1 and gets their majority class (T17's rule for the blood-flow rung)."""
    out = {}
    for s in np.unique(ses):
        i = ses == s
        lab = w9_labels(f'{names[s]}_{"diagnosticBlocks" if target == "t2" else "sentences"}', target)
        if not np.array_equal(lab['block'][index[i]], block[i]):
            raise ValueError(f'{names[s]}: clusters and labels are on different grids')
        for k in ('y', 'phase') if target == 't2' else ('y',):
            v = lab[k][index[i]] if step == 1 else window_majority(lab[k][index[i][:, None] + np.arange(step)], step)[:, 0]
            out.setdefault(k, np.zeros(len(ses), np.int64))[i] = v
    return out


def mutual_information(a, b):
    """In nats, from the joint counts of two integer arrays."""
    M = contingency(a, b) / len(a)
    e = M.sum(1, keepdims=True) @ M.sum(0, keepdims=True)
    return float((M[M > 0] * np.log(M[M > 0] / e[M > 0])).sum())


def w9_score_t1(u, conf, K, seed, alpha=CONF_ALPHA):
    """Target 1 scores of one unit. u: names and, for role fit / val / test, ses_, block_, index_ and c_ (hard clusters, k-means
    on fit + val); L_test its logits; cv_fit, Lv_val the k-means on fit alone (km_val). conf: {name: label-free confidence
    per test bin}. Only preparing / speaking bins enter. Names, mixes, temperature and conformal threshold come from the
    training blocks; test labels enter the metrics only."""
    y, on = {}, {}
    for r in ('fit', 'val', 'test'):
        y[r] = w9_bin_labels(u['names'], *(u[f'{k}_{r}'] for k in ('ses', 'block', 'index')), 't1', u.get('step', 1))['y']
        on[r] = np.isin(y[r], (0, 1))
        y[r] = y[r][on[r]]
    c = {r: u[f'c_{r}'][on[r]].astype(np.int64) for r in on}
    ctr, ytr, yte = np.r_[c['fit'], c['val']], np.r_[y['fit'], y['val']], y['test']
    ses_tr, ses_te = np.r_[u['ses_fit'][on['fit']], u['ses_val'][on['val']]], u['ses_test'][on['test']]
    two = (0, 1)
    mp = majority_map(ctr, ytr, K, 2)
    pred = mp[c['test']]
    hard = dict(bacc=bacc(yte, pred, two), recall=[float((pred[yte == s] == s).mean()) for s in two], acc=float((pred == yte).mean()),
                bacc_train=bacc(ytr, mp[ctr], two), map=mp.tolist(), n_test=int(len(yte)), n_train=int(len(ytr)),
                by_session={u['names'][s]: bacc(yte[ses_te == s], pred[ses_te == s], two) for s in np.unique(ses_te)})
    mi = {f'{a}_{w}': mutual_information(x, v) for w, x, q, v in (('train', ctr, ses_tr, ytr), ('test', c['test'], ses_te, yte))
          for a, v in (('state', v), ('session', q))}
    adj = {f'{a}_{w}': ami(x, v) for w, x, q, v in (('train', ctr, ses_tr, ytr), ('test', c['test'], ses_te, yte))
           for a, v in (('state', v), ('session', q))}
    Lv, Lt = u['Lv_val'][on['val']].astype(np.float64), u['L_test'][on['test']].astype(np.float64)
    mix_fit = cluster_state_mix(u['cv_fit'][on['fit']].astype(np.int64), y['fit'], K, n_states=2)
    T, nll = fit_temperature([Lv], [mix_fit], [y['val']])
    q = conformal_threshold(state_prob(Lv, T, mix_fit), y['val'], alpha)
    p = state_prob(Lt, T, cluster_state_mix(ctr, ytr, K, n_states=2))
    pp, cf = p.argmax(1), p.max(1)
    e, rel = ece(cf, pp == yte)
    sets = conformal_sets(p, q)
    prob = dict(T=T, q=q, nll_cal=nll, n_cal=int(len(Lv)), ece=e, reliability=rel, mean_conf=float(cf.mean()), acc=float((pp == yte).mean()),
                bacc=bacc(yte, pp, two), brier=brier(p, yte), auroc=auroc(cf, pp == yte), rc=risk_coverage(cf, yte, pp, seed=seed),
                coverage=float(sets[np.arange(len(yte)), yte].mean()), set_size=float(sets.sum(1).mean()))
    lf = {k: dict(auroc=auroc(v[on['test']], pred == yte), rc=risk_coverage(v[on['test']], yte, pred, seed=seed)) for k, v in conf.items()}
    return dict(hard=hard, mi=mi, ami=adj, prob=prob, lf=lf)


def w9_score_t2(u, K):
    """Target 2 score of one unit (score_rest_word), same unit layout."""
    tr = {k: np.r_[u[f'{k}_fit'], u[f'{k}_val']] for k in ('ses', 'block', 'index', 'c')}
    te = {k: u[f'{k}_test'] for k in tr}
    lab = []
    for q in (tr, te):
        b = w9_bin_labels(u['names'], q['ses'], q['block'], q['index'], 't2')
        lab.append(dict(b, group=q['ses'].astype(np.int64) * 1000 + q['block']))
    return score_rest_word(tr['c'].astype(np.int64), te['c'].astype(np.int64), *lab, K)
