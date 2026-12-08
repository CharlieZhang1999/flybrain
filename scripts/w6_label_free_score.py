#!/usr/bin/env python
"""W6 T15 scorer for the label-free decoders. This is the ONLY module of T15 that reads the state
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
