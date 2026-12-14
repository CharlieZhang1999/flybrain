#!/usr/bin/env python
"""W6 T16: fixes to the label-free decoders of T15 (brief progress/week5/team/T16_decoder_fixes_brief.md,
write-up progress/week6/decoder_fixes.md). Extends scripts/w6_label_free.py (T15 = the "v0" row).

Everything in this module is label-free: no function here reads labels/ or takes a label argument.
Labels enter only in scripts/w6_label_free_score.py, after the latents and clusters of a unit are fixed.

Known inputs the models may use: spikes, the word / looming schedule of specs.json, bg_hz and the
episode boundaries. The 2 s segment boundary is NOT used; the change-point decoder only knows
"at most one change per episode at an unknown time".

Front end (rank 1)
  resid     ridge regression of each neuron's z-scored sqrt counts (T15 'full' prep) on the known
            inputs, fitted on the training bins of the fold; the residual goes to PCA / CEBRA / VAE.
            Design (known_design): per word (17, incl. looming) and per modality (7) 6 causal lags
            (lag 0..5 bins) of the fraction of the bin the word is on (word columns x rate_hz / 100,
            modality columns as 0/1 overlap), plus bg_hz; intercept. Ridge penalty per neuron from
            RIDGE_ALPHAS by inner 4-fold CV by episode on the training episodes (reconstruction MSE).
            The VAE also gets the same design as a linear input to its Poisson decoder, so its
            latents need not explain the known drive.
Methods
  PCA       't15': T15 (90 % variance, at most 50 PCs). 'pa': parallel analysis (Horn; PCs whose
            eigenvalue exceeds the 95th percentile of PA_PERM column-permuted copies), cap PA_MAX.
  CEBRA     'sk3k': the T15 sklearn path (cebra.CEBRA, 3000 iterations, concatenated episodes).
            Own loop (cebra_fit): the same offset10-model, FixedCosineInfoNCE (temperature 1),
            Adam 3e-4, batch 512, time offset 10, on the 50-PC projection of the front end; samplers
              'concat'      = the cebra 0.7 time-contrastive sampler (episodes concatenated, windows
                              clamped at the ends, reference / negative uniform over [0, N - 10)).
              'episode'     positives never cross an episode edge; every episode is padded like
                              transform pads it (replicate 5 left / 4 right), so train == transform.
              'episode_bg'  as 'episode', and each batch is drawn from one bg_hz tercile (tercile
                              edges from the fit episodes): references and negatives come from the
                              same tercile, so bg_hz cannot tell a positive from the negatives.
            Validation InfoNCE on N_VAL inner-validation episodes (same sampler, fixed RNG).
  VAE       T15 LFADS-lite encoder on the front-end features; Poisson decoder of raw counts with a
            linear known-input pathway; posterior-mean latent; validation Poisson NLL on the
            inner-validation episodes.
  Inner validation split: N_VAL of the training episodes of each fold (same for every seed / size),
  used for the CEBRA / VAE validation losses; the networks are fitted on the rest; latents of all
  training episodes are returned (clustering uses all of them).
Clustering suite (fitted on training-episode latents; held-out by predict / Viterbi)
  T15 kinds   kmeans / hmm (diag) at K 4 and 8, unwhitened (as T15).
  gmm         full-covariance GMM on whitened latents (whitening from the training bins).
  tkm         outlier-trimmed k-means (trim TRIM of the bins farthest from their centroid).
  cp          per-episode change-point decoder: "one state throughout" vs "one switch at tau"
              (tau in CP_TAU) by summed GMM component log-likelihood minus a BIC penalty CP_PEN
              for the 2 extra parameters (tau, second state); label each bin from the segmentation.
  shmm        sticky full-covariance HMM: Dirichlet transmat_prior with self-transition pseudo-count
              kappa, the smallest kappa in STICKY_KAPPA whose fitted expected dwell >= DWELL_MIN bins.
  K selection: K* = smallest K in K_GRID whose 3-fold inner-CV held-out GMM log-likelihood is
              within one SE of the best (training episodes only); also K = 4 fixed.
  consensus   across seeds: k-means (K 4) on the concatenated one-hot cluster ids of all seeds
              (= clustering on the co-association / Hamming distance), fitted on training bins.
Usage
  python scripts/w6_decoder_fixes.py run --jobs <step> [--workers 4 --threads 1]   (resumable)
  python scripts/w6_decoder_fixes.py summary
"""
import argparse
import json
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import w5_hidden_state_baseline as bl  # noqa: E402
from scripts import w6_label_free as lf  # noqa: E402

OUT = ROOT / 'results' / 'w6' / 'decoder_fixes'
FIG = ROOT / 'results' / 'figures' / 'w6' / 'decoder_fixes'
CACHE = Path(os.environ.get('W6DF_CACHE', Path.home() / 'w6_decoder_fixes_cache'))
LF_CACHE = Path(os.environ.get('W6_CACHE', Path.home() / 'w6_label_free_cache'))

LAGS = 6
RIDGE_ALPHAS = np.logspace(-2, 5, 15)
RIDGE_INNER = 4
N_VAL = 12
PA_PERM, PA_MAX = 3, 300
CEBRA_PC = 50
CEBRA_LOOP = dict(batch=512, lr=3e-4, offset=10, units=32, temperature=1.0)
VAL_BATCHES = 20
ES_EVERY, ES_PATIENCE = 250, 2000   # early stopping by validation InfoNCE (extra row, outside the brief)
VAE_HP2 = dict(lf.VAE_HP)
TRIM = 0.10
CP_TAU = (4, 76)
CP_PEN = np.log(80.0)               # BIC: 0.5 * (2 extra parameters) * ln(80 bins)
K_GRID = tuple(range(2, 9))
STICKY_KAPPA = (0, 300, 1000, 3000, 10000, 30000, 100000)
DWELL_MIN = 20                      # bins (1 s)
GMM_INIT = 5
CEBRA_DIMS_SWEEP = (3, 8, 16, 32)
VAE_DIMS_SWEEP = (4, 8, 16)


def log_to(path, m):
    line = f'{time.strftime("%Y-%m-%d %H:%M:%S")} {m}'
    print(line, flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'a') as fh:
        fh.write(line + '\n')


def rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


# ================================================================ known inputs (specs.json only)
def load_specs():
    return json.loads((bl.DS / 'specs.json').read_text())


def bg_of(specs):
    return np.array([s['bg_hz'] for s in specs], float)


def known_design(specs, lags=LAGS, nb=bl.NB, bin_s=bl.BIN_S):
    """(n_ep, nb, p) design of the known inputs and the column names."""
    vocab = sorted({w['word'] for s in specs for w in s['words']})
    mods = sorted({w['modality'] for s in specs for w in s['words']})
    wi, mi = {w: j for j, w in enumerate(vocab)}, {m: j for j, m in enumerate(mods)}
    nw = len(vocab) + len(mods)
    D = np.zeros((len(specs), nb, nw * lags + 1), np.float32)
    edges = np.arange(nb + 1) * bin_s
    for k, s in enumerate(specs):
        for w in s['words']:
            ov = np.clip(np.minimum(edges[1:], w['offset']) - np.maximum(edges[:-1], w['onset']), 0, None) / bin_s
            for l in range(lags):
                D[k, l:, wi[w['word']] * lags + l] += ov[:nb - l] * w['rate_hz'] / 100
                D[k, l:, (len(vocab) + mi[w['modality']]) * lags + l] += ov[:nb - l]
        D[k, :, -1] = s['bg_hz']
    names = [f'{v}_l{l}' for v in vocab + mods for l in range(lags)] + ['bg_hz']
    return D, names


# ================================================================ ridge removal (rank 1)
def _svd(D):
    U, s, Vt = np.linalg.svd(D, full_matrices=False)
    keep = s > s[0] * 1e-10
    return U[:, keep], s[keep], Vt[keep].T


def ridge_fit(Dtr, Ftr, alphas=RIDGE_ALPHAS, n_inner=RIDGE_INNER, seed=0):
    """Per-neuron ridge of Ftr (n_ep, nb, n) on Dtr (n_ep, nb, p), penalty per neuron by inner CV by
    episode (reconstruction MSE). Returns a dict with the coefficients and the CV record."""
    ne, nb, p = Dtr.shape
    n = Ftr.shape[2]
    inner = bl.folds(np.arange(ne), n_inner, seed)
    err = np.zeros((len(alphas), n))
    for va in inner:
        fi = np.setdiff1d(np.arange(ne), va)
        D1, Y1 = Dtr[fi].reshape(-1, p).astype(np.float64), Ftr[fi].reshape(-1, n)
        dm, ym = D1.mean(0), Y1.mean(0)
        U, s, V = _svd(D1 - dm)
        UtY = U.T @ (Y1 - ym)
        Dv, Yv = Dtr[va].reshape(-1, p) - dm, Ftr[va].reshape(-1, n) - ym
        DvV = Dv @ V
        for j, a in enumerate(alphas):
            P = DvV @ ((s / (s ** 2 + a))[:, None] * UtY)
            err[j] += ((Yv - P) ** 2).sum(0)
    best = err.argmin(0)
    alpha = np.asarray(alphas)[best]
    D1, Y1 = Dtr.reshape(-1, p).astype(np.float64), Ftr.reshape(-1, n)
    dm, ym = D1.mean(0), Y1.mean(0)
    U, s, V = _svd(D1 - dm)
    UtY = U.T @ (Y1 - ym)
    B = V @ ((s[:, None] / (s[:, None] ** 2 + alpha[None, :])) * UtY)
    return dict(B=B.astype(np.float32), dm=dm.astype(np.float32), ym=ym.astype(np.float32), alpha=alpha,
                cv_mse=err.min(0) / Ftr[:, :, 0].size)


def ridge_resid(r, D, F):
    ne, nb, p = D.shape
    P = (D.reshape(-1, p) - r['dm']) @ r['B'] + r['ym']
    return (F.reshape(-1, F.shape[2]) - P).reshape(F.shape).astype(np.float32)


def zprep(X, tr, te):
    """Continuous signals (W7 EEG / blood-flow rungs): z-score on the training bins only, no sqrt and
    no spike-count filter; the 'counts' returned for the decoder are the same z-scored signals."""
    a = np.asarray(X[tr], np.float64).reshape(-1, X.shape[2])
    mu, sd = a.mean(0), a.std(0)
    sd[sd == 0] = 1.0
    Ftr = ((np.asarray(X[tr], np.float64) - mu) / sd).astype(np.float32)
    Fte = ((np.asarray(X[te], np.float64) - mu) / sd).astype(np.float32)
    return Ftr, Fte, Ftr, Fte


def front(X, tr, te, D, kind, seed=0, prep='sqrt'):
    """-> Ftr, Fte (features fed to the methods), Ctr, Cte (raw counts of the kept neurons), info.
    prep: 'sqrt' (T15 / T16: sqrt counts of neurons with >= 5 training spikes, z-scored) or 'z'
    (zprep, for continuous signals)."""
    Ftr, Fte, Ctr, Cte = lf.prep(X, tr, te) if prep == 'sqrt' else zprep(X, tr, te)
    info = dict(n_neurons=int(Ftr.shape[2]))
    if kind == 'resid':
        t0 = time.time()
        r = ridge_fit(D[tr], Ftr, seed=seed)
        Rtr, Rte = ridge_resid(r, D[tr], Ftr), ridge_resid(r, D[te], Fte)
        info.update(ridge_r2_train=float(1 - (Rtr ** 2).sum() / ((Ftr - Ftr.mean((0, 1))) ** 2).sum()),
                    ridge_r2_test=float(1 - (Rte ** 2).sum() / ((Fte - Ftr.mean((0, 1))) ** 2).sum()),
                    ridge_alpha_median=float(np.median(r['alpha'])),
                    ridge_alpha_hist={f'{a:.3g}': int((r['alpha'] == a).sum()) for a in RIDGE_ALPHAS},
                    ridge_s=time.time() - t0)
        Ftr, Fte = Rtr, Rte
    elif kind != 'raw':
        raise ValueError(kind)
    return Ftr, Fte, Ctr, Cte, info


def val_split(n_tr, fold, n_val=None):
    """Inner validation episodes (positions within the training episodes), fixed per fold."""
    n_val = N_VAL if n_val is None else n_val
    p = np.random.default_rng(bl.SEED + 77 + fold).permutation(n_tr)
    return np.sort(p[n_val:]), np.sort(p[:n_val])


# ================================================================ PCA
def parallel_analysis(Ftr, seed, n_perm=PA_PERM, n_max=PA_MAX, q=95):
    """Horn's parallel analysis on the training bins: number of leading PCs whose eigenvalue exceeds
    the q-th percentile of the matching eigenvalue of column-permuted data."""
    from sklearn.decomposition import PCA
    a = Ftr.reshape(-1, Ftr.shape[2])
    k = min(n_max + 1, a.shape[1], a.shape[0])
    p = PCA(n_components=k, svd_solver='randomized', random_state=seed).fit(a)
    rng = np.random.default_rng(seed)
    null = []
    for _ in range(n_perm):
        b = np.empty_like(a)
        for j in range(a.shape[1]):
            b[:, j] = a[rng.permutation(len(a)), j]
        null.append(PCA(n_components=min(k, 20), svd_solver='randomized', random_state=seed).fit(b).explained_variance_)
    thr = np.percentile(np.array(null), q, axis=0)
    thr = np.concatenate([thr, np.full(k - len(thr), thr[-1])])      # permuted spectrum is flat: extend
    above = p.explained_variance_ > thr
    n = int(np.argmin(above)) if not above.all() else k
    cum = np.cumsum(p.explained_variance_ratio_)
    return p, max(n, 1), dict(pa_n=int(n), pa_cap_binds=bool(n >= n_max), pa_null_top=float(thr[0]),
                              n90=int(np.searchsorted(cum, 0.90) + 1) if cum[-1] >= 0.9 else None,
                              var_kept_cap=float(cum[-1]))


def pca_latents(Ftr, Fte, seed, kind):
    if kind == 't15':
        return lf._pca(Ftr, Fte, seed)
    p, n, info = parallel_analysis(Ftr, seed)
    a, b = Ftr.reshape(-1, Ftr.shape[2]), Fte.reshape(-1, Fte.shape[2])
    Ztr, Zte = p.transform(a)[:, :n], p.transform(b)[:, :n]
    info.update(n_pc=n, var_kept=float(np.cumsum(p.explained_variance_ratio_)[n - 1]))
    return (Ztr.reshape(*Ftr.shape[:2], n).astype(np.float32), Zte.reshape(*Fte.shape[:2], n).astype(np.float32), info)


# ================================================================ CEBRA own loop (ranks 2, 4, 5)
class Sampler:
    """Index sampler for time-contrastive learning on (n_ep, nb, d) inputs. Yields (ref, pos, neg)
    windows of shape (B, d, 10). kind: 'concat' | 'episode' | 'episode_bg'."""

    def __init__(self, P, kind, gen, bg=None, offset=10, left=5, right=5):
        import torch
        self.kind, self.g, self.off, self.L, self.R = kind, gen, offset, left, right
        self.ne, self.nb, self.d = P.shape
        if kind == 'concat':
            self.S = torch.from_numpy(np.ascontiguousarray(P.reshape(-1, self.d)))
            self.N = len(self.S)
        else:
            Pp = np.concatenate([np.repeat(P[:, :1], left, 1), P, np.repeat(P[:, -1:], right - 1, 1)], 1)
            self.Pp = torch.from_numpy(np.ascontiguousarray(Pp))       # (ne, nb + 9, d): transform padding
            self.groups = None
            if kind == 'episode_bg':
                q = np.quantile(bg, [1 / 3, 2 / 3])
                ter = np.digitize(bg, q)
                self.ter = ter
                self.groups = [torch.from_numpy(np.flatnonzero(ter == t)) for t in range(3) if (ter == t).any()]
                self.gp = torch.tensor([len(x) for x in self.groups], dtype=torch.float)
            elif kind != 'episode':
                raise ValueError(kind)
        self.win = torch.arange(left + right)

    def _rand(self, hi, n):
        import torch
        return torch.randint(0, hi, (n,), generator=self.g)

    def indices(self, B):
        """(ref, pos, neg) as (episode, t) pairs for the episode samplers or flat indices for concat."""
        import torch
        if self.kind == 'concat':
            ref = self._rand(self.N - self.off, B)
            return ref, ref + self.off, self._rand(self.N - self.off, B)
        if self.kind == 'episode':
            pool = None
        else:
            gi = int(torch.multinomial(self.gp, 1, generator=self.g))
            pool = self.groups[gi]
        def ep(n):
            return self._rand(self.ne, n) if pool is None else pool[self._rand(len(pool), n)]
        e_ref, t_ref = ep(B), self._rand(self.nb - self.off, B)
        e_neg, t_neg = ep(B), self._rand(self.nb - self.off, B)
        return (e_ref, t_ref), (e_ref, t_ref + self.off), (e_neg, t_neg)

    def windows(self, idx):
        if self.kind == 'concat':
            i = idx.clamp(self.L, self.N - self.R)
            return self.S[i[:, None] - self.L + self.win[None]].transpose(1, 2)
        e, t = idx
        return self.Pp[e[:, None], t[:, None] + self.win[None]].transpose(1, 2)    # padded coords

    def batch(self, B):
        r, p, n = self.indices(B)
        return self.windows(r), self.windows(p), self.windows(n)


CEBRA_ARCH = dict(model='offset10-model', offset=10, left=5, right=5)     # T16 (80-bin episodes)
CEBRA_ARCH_1 = dict(model='offset1-model', offset=1, left=0, right=1)     # W7 blood-flow rung (8 samples)


def cebra_transform(model, P, arch=None):
    """Per-episode transform with replicate padding (5 left, 4 right), as cebra does. With the
    receptive-field-1 architecture (arch['left'] == 0) every sample is embedded on its own."""
    import torch
    arch = CEBRA_ARCH if arch is None else arch
    if arch['left'] == 0 and arch['right'] == 1:
        model.eval()
        with torch.no_grad():
            out = model(torch.from_numpy(np.ascontiguousarray(P.reshape(-1, P.shape[2], 1))))
        return out.reshape(P.shape[0], P.shape[1], -1).numpy().astype(np.float32)
    L, R = arch['left'], arch['right'] - 1
    Pp = np.concatenate([np.repeat(P[:, :1], L, 1), P, np.repeat(P[:, -1:], R, 1)], 1)
    model.eval()
    with torch.no_grad():
        out = model(torch.from_numpy(np.ascontiguousarray(Pp)).transpose(1, 2))      # (ne, dim, nb)
    if out.dim() == 2:
        out = out[None]
    return out.transpose(1, 2).numpy().astype(np.float32)


def cebra_val_loss(model, crit, P, kind, bg, seed=12345, n_batch=VAL_BATCHES, B=512, arch=None):
    import torch
    arch = CEBRA_ARCH if arch is None else arch
    g = torch.Generator().manual_seed(seed)
    s = Sampler(P, kind, g, bg=bg, offset=arch['offset'], left=arch['left'], right=arch['right'])
    model.eval()
    tot = []
    with torch.no_grad():
        for _ in range(n_batch):
            r, p, n = s.batch(B)
            tot.append(float(crit(model(r), model(p), model(n))[0]))
    model.train()
    return float(np.mean(tot))


def cebra_fit(Pfit, Pval, Pall, Pte, seed, dim=8, iters=10000, kind='concat', bg_fit=None, bg_val=None,
              log_every=500, hp=CEBRA_LOOP, early_stop=None, es_every=None, arch=None):
    """Own CEBRA-Time loop. Pfit (network training episodes), Pval (validation episodes),
    Pall (all training episodes, for the latents), Pte (held-out) -> Ztr, Zte, info.
    early_stop (iterations of patience; None = off): validation InfoNCE every es_every iterations,
    keep the weights with the lowest one, stop once it has not improved for early_stop iterations
    (label-free: the validation episodes are training episodes, the loss uses no labels).
    arch: network / time offset / window (default CEBRA_ARCH = T16's offset10-model, offset 10)."""
    import copy
    import torch
    import cebra
    arch = CEBRA_ARCH if arch is None else arch
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    model = cebra.models.init(arch['model'], num_neurons=Pfit.shape[2], num_units=hp['units'], num_output=dim)
    crit = cebra.models.criterions.FixedCosineInfoNCE(temperature=hp['temperature'])
    opt = torch.optim.Adam(model.parameters(), lr=hp['lr'])
    smp = Sampler(Pfit, kind, g, bg=bg_fit, offset=arch['offset'], left=arch['left'], right=arch['right'])
    log_every = min(log_every, iters)
    es_every = ES_EVERY if es_every is None else es_every
    hist, curve, es_curve = [], [], []
    es_best = (np.inf, None, 0)
    model.train()
    for it in range(1, iters + 1):
        r, p, n = smp.batch(hp['batch'])
        opt.zero_grad()
        loss = crit(model(r), model(p), model(n))[0]
        loss.backward()
        opt.step()
        hist.append(loss.item())
        if it % log_every == 0:
            v = cebra_val_loss(model, crit, Pval, kind, bg_val, arch=arch) if Pval is not None and len(Pval) else None
            curve.append(dict(it=it, train=float(np.mean(hist[-log_every:])), val=v))
        if early_stop and it % es_every == 0:
            v = cebra_val_loss(model, crit, Pval, kind, bg_val, arch=arch)
            es_curve.append(dict(it=it, val=v))
            if v < es_best[0]:
                es_best = (v, copy.deepcopy(model.state_dict()), it)
            elif it - es_best[2] >= early_stop:
                break
    if early_stop and es_best[1] is not None:
        model.load_state_dict(es_best[1])
    tr_last = [c['train'] for c in curve]
    va_last = [c['val'] for c in curve if c['val'] is not None]
    info = dict(iters=iters, dim=dim, sampler=kind, curve=curve, val_infonce=va_last[-1] if va_last else None,
                train_infonce=tr_last[-1],
                # plateau: change of the 500-iteration mean training loss over the last 2000 iterations
                plateau_delta_train=float(tr_last[-1] - tr_last[-5]) if len(tr_last) >= 5 else None,
                plateau_delta_val=float(va_last[-1] - va_last[-5]) if len(va_last) >= 5 else None)
    if early_stop:
        info.update(es_best_it=es_best[2], es_stop_it=it, es_patience=early_stop, es_curve=es_curve,
                    val_infonce=float(es_best[0]), val_infonce_last=va_last[-1] if va_last else None)
    Ztr, Zte = cebra_transform(model, Pall, arch), cebra_transform(model, Pte, arch)
    return Ztr, Zte, info


# ================================================================ VAE with a known-input decoder pathway
def _vae2_net(n, p, hp):
    import torch
    from torch import nn

    base = lf._vae_net(n, hp)

    class VAE2(nn.Module):
        def __init__(self):
            super().__init__()
            self.b = base
            self.known = nn.Linear(p, n, bias=False)
            nn.init.zeros_(self.known.weight)

        def encode(self, x):
            return self.b.encode(x)

        def rate(self, z, d):
            return self.b.dec(z) + self.known(d)

        def forward(self, x, d):
            mu, lv = self.encode(x)
            z = mu + torch.exp(0.5 * lv) * torch.randn_like(mu)
            return self.rate(z, d), mu, lv

    return VAE2()


def _gauss_nll(mean, target, log_input=True, full=False, reduction='sum'):
    """Unit-variance Gaussian NLL (signature of poisson_nll_loss; log_input ignored). full adds the
    0.5 ln(2 pi) constant per value."""
    v = 0.5 * (mean - target) ** 2
    if full:
        v = v + 0.5 * np.log(2 * np.pi)
    return v.sum() if reduction == 'sum' else v.mean()


def vae_fit(Ffit, Cfit, Dfit, Fval, Cval, Dval, Fall, Fte, seed, z=8, hp=None, eval_every=10, lik='poisson'):
    """Front-end features -> encoder; raw counts <- Poisson decoder(z) + linear(known design).
    lik='gauss' (W7 continuous rungs): unit-variance Gaussian decoder of the z-scored signals instead."""
    import torch
    hp = dict(VAE_HP2 if hp is None else hp, z=z)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = _vae2_net(Ffit.shape[2], Dfit.shape[2], hp)
    with torch.no_grad():
        if lik == 'poisson':
            net.b.dec.bias.copy_(torch.log(torch.from_numpy(Cfit.reshape(-1, Cfit.shape[2]).mean(0)) + 1e-3))
        else:
            net.b.dec.bias.copy_(torch.from_numpy(Cfit.reshape(-1, Cfit.shape[2]).mean(0).astype(np.float32)))
    opt = torch.optim.Adam(net.parameters(), lr=hp['lr'])
    X, C, Dt = torch.from_numpy(Ffit), torch.from_numpy(Cfit.astype(np.float32)), torch.from_numpy(Dfit)
    pnll = torch.nn.functional.poisson_nll_loss if lik == 'poisson' else _gauss_nll
    curve, hist = [], []

    def val_nll():
        if Fval is None or not len(Fval):
            return None
        net.eval()
        with torch.no_grad():
            mu, _ = net.encode(torch.from_numpy(Fval))
            r = net.rate(mu, torch.from_numpy(Dval))
            v = float(pnll(r, torch.from_numpy(Cval.astype(np.float32)), log_input=True, full=True,
                           reduction='sum')) / Cval[:, :, 0].size
        net.train()
        return v

    for ep in range(hp['epochs']):
        beta = min(1.0, (ep + 1) / hp['kl_warm'])
        net.train()
        tot = 0.0
        for b in np.array_split(rng.permutation(len(X)), max(1, len(X) // hp['batch'])):
            opt.zero_grad()
            logr, mu, lv = net(X[b], Dt[b])
            nll = pnll(logr, C[b], log_input=True, full=False, reduction='sum')
            kl = -0.5 * torch.sum(1 + lv - mu ** 2 - lv.exp())
            loss = (nll + beta * kl) / len(b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            tot += float(loss.detach()) * len(b)
        hist.append(tot / len(X))
        if (ep + 1) % eval_every == 0:
            curve.append(dict(epoch=ep + 1, train=hist[-1], val_nll_per_bin=val_nll()))
    net.eval()
    with torch.no_grad():
        Ztr = net.encode(torch.from_numpy(Fall))[0].numpy()
        Zte = net.encode(torch.from_numpy(Fte))[0].numpy()
    vals = [c['val_nll_per_bin'] for c in curve if c['val_nll_per_bin'] is not None]
    return Ztr.astype(np.float32), Zte.astype(np.float32), dict(
        epochs=hp['epochs'], z=z, curve=curve, final_loss=hist[-1], val_nll=vals[-1] if vals else None,
        plateau_delta_val=float(vals[-1] - vals[-5]) if len(vals) >= 5 else None)


# ================================================================ clustering suite (rank 3)
def whiten(Ztr, Zte, eps=1e-6):
    a, b = Ztr.reshape(-1, Ztr.shape[2]).astype(np.float64), Zte.reshape(-1, Zte.shape[2]).astype(np.float64)
    mu = a.mean(0)
    w, V = np.linalg.eigh(np.cov(a - mu, rowvar=False).reshape(a.shape[1], a.shape[1]))
    W = V / np.sqrt(np.maximum(w, eps * max(w.max(), eps)))
    return ((a - mu) @ W).reshape(Ztr.shape), ((b - mu) @ W).reshape(Zte.shape)


def gmm_fit(a, K, seed, n_init=GMM_INIT):
    from sklearn.mixture import GaussianMixture
    return GaussianMixture(K, covariance_type='full', n_init=n_init, reg_covar=1e-3, max_iter=300,
                           random_state=seed).fit(a)


def trimmed_kmeans(a, b, K, seed, trim=TRIM, n_iter=50):
    from sklearn.cluster import KMeans
    C = KMeans(K, n_init=10, random_state=seed).fit(a).cluster_centers_
    for _ in range(n_iter):
        d = ((a[:, None, :] - C[None]) ** 2).sum(-1)
        lab, dist = d.argmin(1), d.min(1)
        keep = dist <= np.quantile(dist, 1 - trim)
        C2 = np.array([a[keep & (lab == k)].mean(0) if (keep & (lab == k)).any() else C[k] for k in range(K)])
        if np.allclose(C2, C):
            break
        C = C2
    pred = lambda x: ((x[:, None, :] - C[None]) ** 2).sum(-1).argmin(1)
    return pred(a), pred(b)


def changepoint_decode(LL, tau=CP_TAU, pen=CP_PEN):
    """LL (n_ep, nb, K) per-bin component log-likelihoods -> (labels (n_ep, nb), switch bin or -1).
    For each episode: one state throughout vs one switch at bin t in [tau[0], tau[1]] (two free
    states), BIC penalty pen on the switch model."""
    ne, nb, K = LL.shape
    lab = np.zeros((ne, nb), np.int64)
    sw = np.full(ne, -1)
    for k in range(ne):
        cs = np.vstack([np.zeros(K), np.cumsum(LL[k], 0)])
        one = cs[nb].max()
        ts = np.arange(tau[0], tau[1] + 1)
        s1 = cs[ts].max(1)
        s2 = (cs[nb][None] - cs[ts]).max(1)
        j = int(np.argmax(s1 + s2))
        if s1[j] + s2[j] - pen > one:
            t = ts[j]
            lab[k, :t], lab[k, t:] = cs[t].argmax(), (cs[nb] - cs[t]).argmax()
            sw[k] = t if lab[k, 0] != lab[k, -1] else -1
        else:
            lab[k] = cs[nb].argmax()
    return lab, sw


def gmm_component_ll(m, a):
    """log N(a | mu_k, Sigma_k) per bin and component (no mixing weights)."""
    return m._estimate_log_prob(a)


def sticky_hmm(a, b, K, seed, lengths_tr, lengths_te, kappas=None, dwell=DWELL_MIN):
    """Full-covariance HMM with a Dirichlet self-transition prior; smallest kappa reaching the
    target expected dwell on the training data (label-free)."""
    from hmmlearn.hmm import GaussianHMM
    rec = []
    for kap in (STICKY_KAPPA if kappas is None else kappas):
        m = GaussianHMM(K, covariance_type='full', n_iter=lf.HMM_ITER, tol=1e-3, random_state=seed,
                        init_params='mc', params='stmc', min_covar=1e-3,
                        transmat_prior=1.0 + kap * np.eye(K))
        m.startprob_ = np.full(K, 1.0 / K)
        T = np.full((K, K), (1 - lf.HMM_STAY) / (K - 1))
        np.fill_diagonal(T, lf.HMM_STAY)
        m.transmat_ = T
        m.fit(a, lengths=lengths_tr)
        _sanitize_hmm(m)
        ctr = m.predict(a, lengths=lengths_tr)
        occ = np.bincount(ctr, minlength=K) / len(ctr)
        dw = float(np.sum(occ / np.maximum(1 - np.diag(m.transmat_), 1e-9)))
        rec.append(dict(kappa=kap, dwell=dw))
        if dw >= dwell:
            break
    return ctr, m.predict(b, lengths=lengths_te), dict(kappa=kap, dwell_bins=dw, search=rec)


def select_k(Ztr_w, seed, ks=None, n_inner=3):
    """K* by 3-fold inner-CV held-out GMM log-likelihood on the training episodes (1-SE rule)."""
    ks = K_GRID if ks is None else ks
    ne = len(Ztr_w)
    inner = bl.folds(np.arange(ne), n_inner, seed)
    ll = np.zeros((len(ks), n_inner))
    bic = []
    for i, K in enumerate(ks):
        for j, va in enumerate(inner):
            fi = np.setdiff1d(np.arange(ne), va)
            m = gmm_fit(Ztr_w[fi].reshape(-1, Ztr_w.shape[2]), K, seed, n_init=2)
            ll[i, j] = m.score(Ztr_w[va].reshape(-1, Ztr_w.shape[2]))
        bic.append(float(gmm_fit(Ztr_w.reshape(-1, Ztr_w.shape[2]), K, seed, n_init=2).bic(Ztr_w.reshape(-1, Ztr_w.shape[2]))))
    mean, se = ll.mean(1), ll.std(1, ddof=1) / np.sqrt(n_inner)
    b = int(mean.argmax())
    kstar = int(ks[int(np.flatnonzero(mean >= mean[b] - se[b])[0])])
    return kstar, dict(k_star=kstar, k_bic=int(ks[int(np.argmin(bic))]), cv_ll=mean.tolist(), cv_se=se.tolist(),
                       bic=bic)


def _sanitize_hmm(m):
    """An EM fit can leave a state with no occupancy (NaN / zero transition row). Give such a row the
    initial sticky prior and renormalise; untouched when the fit is regular."""
    K = m.n_components
    T = np.nan_to_num(np.asarray(m.transmat_, float), nan=0.0)
    bad = T.sum(1) <= 0
    T[bad] = (1 - lf.HMM_STAY) / (K - 1)
    T[bad, np.flatnonzero(bad)] = lf.HMM_STAY
    m.transmat_ = T / T.sum(1, keepdims=True)
    p = np.nan_to_num(np.asarray(m.startprob_, float), nan=0.0)
    m.startprob_ = p / p.sum() if p.sum() > 0 else np.full(K, 1.0 / K)
    return int(bad.sum())


def safe_cluster(Ztr, Zte, kind, K, seed):
    """lf.cluster (T15), with the HMM made robust to an empty state (same result when no state is empty)."""
    try:
        return lf.cluster(Ztr, Zte, kind, K, seed)
    except ValueError:
        if kind != 'hmm':
            raise
    from hmmlearn.hmm import GaussianHMM
    a, b = Ztr.reshape(-1, Ztr.shape[2]).astype(np.float64), Zte.reshape(-1, Zte.shape[2]).astype(np.float64)
    m = GaussianHMM(K, covariance_type='diag', n_iter=lf.HMM_ITER, tol=1e-3, random_state=seed,
                    init_params='mc', params='stmc')
    m.startprob_ = np.full(K, 1.0 / K)
    T = np.full((K, K), (1 - lf.HMM_STAY) / (K - 1))
    np.fill_diagonal(T, lf.HMM_STAY)
    m.transmat_ = T
    m.fit(a, lengths=[Ztr.shape[1]] * len(Ztr))
    _sanitize_hmm(m)
    ctr = m.predict(a, lengths=[Ztr.shape[1]] * len(Ztr))
    cte = m.predict(b, lengths=[Zte.shape[1]] * len(Zte))
    return ctr.reshape(Ztr.shape[:2]).astype(np.int64), cte.reshape(Zte.shape[:2]).astype(np.int64)


def cluster_suite(Ztr, Zte, seed, suite='full'):
    """Label-free clusterings -> {name: (c_tr (ntr, nb), c_te (nte, nb), K)}, info."""
    out, info = {}, {}
    t0 = time.time()
    for kind in lf.CLUSTS:
        for K in lf.KS:
            c = safe_cluster(Ztr, Zte, kind, K, seed)
            out[f'{kind}{K}'] = (c[0], c[1], K)
    info['t15_s'] = time.time() - t0
    if suite == 't15':
        return out, info
    ntr, nte, nb = len(Ztr), len(Zte), Ztr.shape[1]
    Wtr, Wte = whiten(Ztr, Zte)
    a, b = Wtr.reshape(-1, Wtr.shape[2]), Wte.reshape(-1, Wte.shape[2])
    t0 = time.time()
    kstar, kinfo = select_k(Wtr, seed)
    info['ksel'] = kinfo
    info['ksel_s'] = time.time() - t0
    for K, tag in ((4, '4'), (kstar, 'K')):
        t0 = time.time()
        m = gmm_fit(a, K, seed)
        out[f'gmm{tag}'] = (m.predict(a).reshape(ntr, nb), m.predict(b).reshape(nte, nb), K)
        ctr, _ = changepoint_decode(gmm_component_ll(m, a).reshape(ntr, nb, K))
        cte, sw = changepoint_decode(gmm_component_ll(m, b).reshape(nte, nb, K))
        out[f'cp{tag}'] = (ctr, cte, K)
        info[f'cp{tag}_frac_switch_test'] = float((sw >= 0).mean())
        info[f'gmm{tag}_s'] = time.time() - t0
    t0 = time.time()
    c = trimmed_kmeans(a, b, 4, seed)
    out['tkm4'] = (c[0].reshape(ntr, nb), c[1].reshape(nte, nb), 4)
    info['tkm_s'] = time.time() - t0
    t0 = time.time()
    ctr, cte, sinfo = sticky_hmm(a, b, 4, seed, [nb] * ntr, [nb] * nte)
    out['shmm4'] = (ctr.reshape(ntr, nb), cte.reshape(nte, nb), 4)
    info['shmm'] = sinfo
    info['shmm_s'] = time.time() - t0
    return out, info


CONSENSUS_OF = ('gmm4', 'cp4', 'shmm4')


def consensus(ids_tr, ids_te, K=4, seed=0):
    """ids_*: list over seeds of (n_ep, nb) cluster ids. k-means on concatenated one-hot ids
    (squared Euclidean = 2 x the number of disagreeing seeds = co-association distance)."""
    from sklearn.cluster import KMeans
    n = int(max(c.max() for c in list(ids_tr) + list(ids_te))) + 1

    def onehot(L):
        return np.concatenate([np.eye(n)[np.asarray(c).ravel()] for c in L], 1)
    A, B = onehot(ids_tr), onehot(ids_te)
    km = KMeans(K, n_init=20, random_state=seed).fit(A)
    return km.labels_.reshape(np.shape(ids_tr[0])), km.predict(B).reshape(np.shape(ids_te[0]))


# ================================================================ label-free selection (rank 6, best seed)
def consistency(Zs):
    """Run-to-run consistency (CEBRA): mean over ordered pairs of seeds of the R2 of a linear map
    (with intercept) from one run's latents to the other's, on the same (validation) bins."""
    r2 = []
    for i, a in enumerate(Zs):
        A = np.c_[a.reshape(-1, a.shape[-1]), np.ones(a[..., 0].size)]
        for j, b in enumerate(Zs):
            if i == j:
                continue
            B = b.reshape(-1, b.shape[-1])
            coef = np.linalg.lstsq(A, B, rcond=None)[0]
            r2.append(float(1 - ((B - A @ coef) ** 2).sum() / ((B - B.mean(0)) ** 2).sum()))
    return float(np.mean(r2)) if r2 else float('nan')


def select_size(recs, method):
    """recs: dicts with size, seed, fold, val (validation InfoNCE for CEBRA, validation Poisson NLL
    per bin for the VAE; lower is better) and, for CEBRA, consistency. Rule (fixed before any run):
    candidates = sizes whose mean val is within one SD (over seeds x folds) of the best size's mean;
    CEBRA picks the candidate with the highest run-to-run consistency, the VAE the smallest candidate."""
    sizes = sorted({r['size'] for r in recs})
    st = {}
    for z in sizes:
        v = np.array([r['val'] for r in recs if r['size'] == z], float)
        c = [r.get('consistency') for r in recs if r['size'] == z and r.get('consistency') is not None]
        st[z] = dict(val=float(v.mean()), val_sd=float(v.std(ddof=1)) if len(v) > 1 else 0.0, n=len(v),
                     consistency=float(np.mean(c)) if c else None)
    best = min(sizes, key=lambda z: st[z]['val'])
    cand = [z for z in sizes if st[z]['val'] <= st[best]['val'] + st[best]['val_sd']]
    if method == 'cebra':
        sel = max(cand, key=lambda z: (st[z]['consistency'] if st[z]['consistency'] is not None else -np.inf, -z))
    else:
        sel = min(cand)
    return dict(selected=int(sel), best_val=int(best), candidates=[int(z) for z in cand], stats=st)


def best_seed(recs):
    """Seed with the lowest validation loss (InfoNCE / Poisson NLL), never test accuracy."""
    return int(min(recs, key=lambda r: r['val'])['seed'])


# ================================================================ units: latent specs, steps, jobs
# latent spec -> how the latents of one (method, cfg, track, seed, fold) are made
LATENT_SPECS = {
    'pca_v1': dict(method='pca', front='resid', pca='t15'),
    'pca_pa': dict(method='pca', front='resid', pca='pa'),
    'cebra_v1': dict(method='cebra', front='resid', impl='sk', iters=lf.CEBRA_ITERS, dim=8, split=False),
    'cebra_v2': dict(method='cebra', front='resid', impl='loop', sampler='concat', iters=10000, dim=8, split=True),
    'vae_v1': dict(method='vae', front='resid', z=8, split=False),
}
for _d in (3, 8, 16, 32):
    LATENT_SPECS[f'cebra_v4_d{_d}'] = dict(method='cebra', front='resid', impl='loop', sampler='episode_bg',
                                           iters=10000, dim=_d, split=True)
# diagnostics (outside the brief's steps): the own loop at T15's 3000 iterations, to separate the
# iteration count from the other v2 / v4 changes
LATENT_SPECS['cebra_v2_3k'] = dict(LATENT_SPECS['cebra_v2'], iters=3000)
LATENT_SPECS['cebra_v4_d8_3k'] = dict(LATENT_SPECS['cebra_v4_d8'], iters=3000)
# extra row (outside the brief): the selected final CEBRA with label-free early stopping, because the
# validation InfoNCE of the 10k-iteration fits is lowest at 500-1000 iterations and rises after
LATENT_SPECS['cebra_v4_d32_es'] = dict(LATENT_SPECS['cebra_v4_d32'], early_stop=ES_PATIENCE)
for _z in (4, 8, 16):
    LATENT_SPECS[f'vae_v2_z{_z}'] = dict(method='vae', front='resid', z=_z, split=True)


def label_free_unit(spec, suite, X, D, bg, tr, te, fold, seed, threads=1):
    """Everything label-free for one unit: latents and the clustering suite."""
    Ztr, Zte, info = fit_latents2(spec, X, D, bg, tr, te, fold, seed, threads)
    cl, cinfo = cluster_suite(Ztr, Zte, seed, suite)
    return Ztr, Zte, cl, info, cinfo


def fit_latents2(spec, X, D, bg, tr, te, fold, seed, threads=1):
    """Label-free: activity, known inputs and the episode split -> Ztr (all training eps), Zte, info."""
    import torch
    torch.set_num_threads(threads)
    s = LATENT_SPECS[spec] if isinstance(spec, str) else spec
    t0 = time.time()
    Ftr, Fte, Ctr, Cte, info = front(X, tr, te, D, s['front'], seed=fold, prep=s.get('prep', 'sqrt'))
    info['front_s'] = time.time() - t0
    t1 = time.time()
    if s['method'] == 'pca':
        Ztr, Zte, i = pca_latents(Ftr, Fte, seed, s['pca'])
    elif s['method'] == 'cebra':
        if s['impl'] == 'sk':
            Ztr, Zte, i = lf._cebra(Ftr, Fte, seed, iters=s['iters'])
        else:
            Ptr, Pte, pi = lf._pca(Ftr, Fte, seed, n_max=CEBRA_PC, var=1.01)
            fi, va = val_split(len(tr), fold) if s['split'] else (np.arange(len(tr)), np.array([], int))
            Ztr, Zte, i = cebra_fit(Ptr[fi], Ptr[va], Ptr, Pte, seed, dim=s['dim'], iters=s['iters'],
                                    kind=s['sampler'], bg_fit=bg[tr][fi], bg_val=bg[tr][va],
                                    early_stop=s.get('early_stop'), arch=s.get('arch'))
            i.update(n_pc_in=pi['n_pc'], var_in=pi['var_kept'])
    elif s['method'] == 'vae':
        fi, va = val_split(len(tr), fold) if s['split'] else (np.arange(len(tr)), np.array([], int))
        Dtr = D[tr]
        Ztr, Zte, i = vae_fit(Ftr[fi], Ctr[fi], Dtr[fi], Ftr[va] if len(va) else None, Ctr[va], Dtr[va], Ftr, Fte,
                              seed, z=s['z'], hp=s.get('hp'), lik=s.get('lik', 'poisson'))
    else:
        raise ValueError(s)
    info.update(i)
    info['fit_s'] = time.time() - t1
    return Ztr, Zte, info


# steps of the ablation: which latent spec and which clustering suite
STEPS = {
    'v1': dict(pca='pca_v1', cebra='cebra_v1', vae='vae_v1', suite='t15', seeds=range(3)),
    'v2': dict(pca='pca_v1', cebra='cebra_v2', vae='vae_v2_z8', suite='t15', seeds=range(10)),
    'v3': dict(pca='pca_v1', cebra='cebra_v2', vae='vae_v2_z8', suite='full', seeds=range(10)),
    'v4': dict(pca='pca_v1', cebra='cebra_v4_d8', vae='vae_v2_z8', suite='full', seeds=range(10)),
}
PRIMARY = {'t15': 'hmm4', 'full': 'cp4'}      # pre-specified primary clustering per suite


def latent_path(spec, cfg, track, seed, fold):
    """CEBRA / VAE latents on the mount (small, needed for consistency and figures); PCA latents
    (up to 300 dims) in the local cache (refitted in ~30 s if lost)."""
    base = CACHE if spec.startswith('pca') else OUT / 'cache'
    return base / 'latents' / f'{spec}_{cfg}_{track}_s{seed}_f{fold}.npz'


def clusters_path(spec, suite, cfg, track, seed, fold):
    return OUT / 'cache' / 'clusters' / f'{spec}_{suite}_{cfg}_{track}_s{seed}_f{fold}.npz'


def score_path(spec, suite, cfg, track, seed, fold):
    return OUT / 'units' / f'{spec}_{suite}_{cfg}_{track}_s{seed}_f{fold}.json'


def cons_path(spec, cfg, track, fold, nseed):
    return OUT / 'units' / f'{spec}_consensus{nseed}_{cfg}_{track}_f{fold}.json'


# ---------------------------------------------------------------- data cache
_XC = {}


def get_X(cfg, track):
    key = (cfg, track)
    if key in _XC:
        return _XC[key]
    p = CACHE / 'X' / f'X_{cfg}_{track}.npy'
    if not p.exists():
        from scripts import w5_three_arm_decode as td
        ts = lf.load_tracks([cfg], [track])
        sets, mask, n = ts[cfg]
        X = td.inputs('A', cfg, sets[track], mask, n)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(f'.{os.getpid()}.tmp.npy')
        np.save(tmp, X)
        os.replace(tmp, p)
    _XC.clear()
    _XC[key] = np.load(p, mmap_mode='r')
    return _XC[key]


def track_alias(cfg, track):
    """calib no_direct has the same active neurons as calib no_hop1 (T11/T15): alias it."""
    return 'no_hop1' if (cfg == 'calib' and track == 'no_direct') else track


# ---------------------------------------------------------------- one job = one latent unit (+ its scoring)
def do_unit(spec, suite, cfg, track, seed, fold, threads=1, logp=None):
    from scripts import w6_label_free_score as sc
    folds = bl.folds(np.arange(bl.N_EP), bl.N_FOLD, bl.SEED)
    te = folds[fold]
    tr = np.setdiff1d(np.arange(bl.N_EP), te)
    rng_seed = bl.SEED + 1000 * seed + fold
    specs = load_specs()
    D, _ = known_design(specs)
    bg = bg_of(specs)
    lp = latent_path(spec, cfg, track, seed, fold)
    lp.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if lp.exists():
        z = np.load(lp, allow_pickle=False)
        Ztr, Zte = z['Ztr'].astype(np.float32), z['Zte'].astype(np.float32)
        info = json.loads(str(z['info']))
        fresh = False
    else:
        X = np.asarray(get_X(cfg, track))
        Ztr, Zte, info = fit_latents2(spec, X, D, bg, tr, te, fold, rng_seed, threads)
        info.update(spec=spec, cfg=cfg, track=track, seed=seed, fold=fold, rng_seed=rng_seed,
                    fit_wall_s=time.time() - t0, fit_maxrss_mb=rss_mb(), threads=threads)
        tmp = lp.with_suffix(f'.{os.getpid()}.tmp.npz')
        np.savez_compressed(tmp, Ztr=Ztr.astype(np.float16), Zte=Zte.astype(np.float16), tr=tr, te=te,
                            info=json.dumps(info, default=float))
        os.replace(tmp, lp)
        fresh = True
    cp = clusters_path(spec, suite, cfg, track, seed, fold)
    t1 = time.time()
    if cp.exists():
        with np.load(cp) as c:
            cl = {k[3:]: (c['tr_' + k[3:]], c['te_' + k[3:]], int(c['K_' + k[3:]])) for k in c.files if k.startswith('te_')}
            cinfo = json.loads(str(c['info']))
    else:
        cl, cinfo = cluster_suite(Ztr, Zte, rng_seed, suite)
        cinfo['cluster_wall_s'] = time.time() - t1
        cp.parent.mkdir(parents=True, exist_ok=True)
        tmp = cp.with_suffix(f'.{os.getpid()}.tmp.npz')
        np.savez_compressed(tmp, info=json.dumps(cinfo, default=float),
                            **{f'tr_{k}': v[0].astype(np.int8) for k, v in cl.items()},
                            **{f'te_{k}': v[1].astype(np.int8) for k, v in cl.items()},
                            **{f'K_{k}': np.array(v[2]) for k, v in cl.items()})
        os.replace(tmp, cp)
    # ---- scoring (labels only inside the scorer)
    rows = sc.score_all(cl, tr, te, specs)
    probe = sc.probe_cv(Ztr, Zte, tr, te, rng_seed)
    extra = sc.latent_nuisance(Ztr, Zte, tr, te, specs)
    rec = dict(spec=spec, suite=suite, cfg=cfg, track=track, seed=seed, fold=fold, fit=info, cluster=cinfo,
               rows=rows, probe=probe, nuisance=extra, maxrss_mb=rss_mb(), fresh_fit=fresh,
               unit_wall_s=time.time() - t0)
    sp = score_path(spec, suite, cfg, track, seed, fold)
    sp.parent.mkdir(parents=True, exist_ok=True)
    sp.write_text(json.dumps(rec, indent=1, default=float))
    if logp is not None:
        prim = PRIMARY[suite]
        r = rows.get(prim, {})
        log_to(logp, f'  {spec}/{suite} {cfg}/{track} s{seed} f{fold}: fit {info.get("fit_s", 0):.0f} s'
                     f'{"" if fresh else " (cached)"}, cluster {cinfo.get("cluster_wall_s", 0):.0f} s, '
                     f'{prim} {r.get("bacc", float("nan")):.3f}, probe {probe["bacc"]:.3f}, '
                     f'val {info.get("val_infonce", info.get("val_nll"))}, rss {rss_mb():.0f} MB')
    return rec


def do_consensus(spec, cfg, track, fold, seeds, logp=None):
    from scripts import w6_label_free_score as sc
    folds = bl.folds(np.arange(bl.N_EP), bl.N_FOLD, bl.SEED)
    te = folds[fold]
    tr = np.setdiff1d(np.arange(bl.N_EP), te)
    specs = load_specs()
    t0 = time.time()
    cl = {}
    for kind in CONSENSUS_OF:
        Ltr, Lte = [], []
        for s in seeds:
            with np.load(clusters_path(spec, 'full', cfg, track, s, fold)) as c:
                Ltr.append(c['tr_' + kind].astype(np.int64))
                Lte.append(c['te_' + kind].astype(np.int64))
        ctr, cte = consensus(Ltr, Lte, 4, bl.SEED + fold)
        cl[f'cons_{kind}'] = (ctr, cte, 4)
    rows = sc.score_all(cl, tr, te, specs)
    rec = dict(spec=spec, suite='consensus', cfg=cfg, track=track, fold=fold, seeds=list(seeds), rows=rows,
               wall_s=time.time() - t0)
    p = cons_path(spec, cfg, track, fold, len(seeds))
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(rec, indent=1, default=float))
    if logp is not None:
        log_to(logp, f'  consensus {spec} {cfg}/{track} f{fold} ({len(seeds)} seeds): '
                     + ', '.join(f'{k} {v["bacc"]:.3f}' for k, v in rows.items()))
    return rec


# ---------------------------------------------------------------- job lists
def jobs_for(name):
    """Named job groups -> list of ('unit', spec, suite, cfg, track, seed, fold) / ('cons', ...)."""
    F = range(5)
    J = []

    def units(spec, suite, cfg='calib', track='full', seeds=range(10), folds=F):
        return [('unit', spec, suite, cfg, track, s, f) for s in seeds for f in folds]

    def cons(spec, cfg='calib', track='full', seeds=range(10), folds=F):
        return [('cons', spec, cfg, track, f, tuple(seeds)) for f in folds]
    if name == 'time1':            # one fold per step, for the projection
        for spec, suite in [('pca_v1', 't15'), ('cebra_v1', 't15'), ('vae_v1', 't15'), ('pca_v1', 'full'),
                            ('cebra_v2', 'full'), ('vae_v2_z8', 'full'), ('cebra_v4_d8', 'full'), ('pca_pa', 'full')]:
            J += units(spec, suite, seeds=[0], folds=[0])
    elif name == 'v1':
        for spec in ('pca_v1', 'cebra_v1', 'vae_v1'):
            J += units(spec, 't15', seeds=range(3))
    elif name == 'v2v3':           # v2 latents with the full suite (v2 = its T15 kinds, v3 = the rest)
        for spec in ('cebra_v2', 'vae_v2_z8', 'pca_v1'):
            J += units(spec, 'full')
    elif name == 'v2v3_cons':
        for spec in ('cebra_v2', 'vae_v2_z8', 'pca_v1'):
            J += cons(spec)
    elif name == 'diag':
        for spec in ('cebra_v2_3k', 'cebra_v4_d8_3k'):
            J += units(spec, 'full', seeds=range(3))
    elif name == 'v4':
        J += units('cebra_v4_d8', 'full')
    elif name == 'v4_cons':
        J += cons('cebra_v4_d8')
    elif name == 'sweep':          # sizes on 3 seeds (cut 2 of the brief: CEBRA dims on 3 seeds only)
        for spec in ('cebra_v4_d3', 'cebra_v4_d16', 'cebra_v4_d32', 'vae_v2_z4', 'vae_v2_z16'):
            J += units(spec, 'full', seeds=range(3))
        J += units('pca_pa', 'full')
    elif name.startswith('es:'):              # es:<cfg>:<track>[:<seeds>]  early-stopped CEBRA (extra row)
        _, cfg, track, *ns = name.split(':')
        J += units('cebra_v4_d32_es', 'full', cfg, track, range(int(ns[0])) if ns else range(10))
    elif name.startswith('escons:'):
        _, cfg, track, *ns = name.split(':')
        J += cons('cebra_v4_d32_es', cfg, track, range(int(ns[0])) if ns else range(10))
    elif name.startswith('final:'):          # final:<cebra spec>:<vae spec>:<cfg>:<track>[:<seeds>]
        _, cs, vs, cfg, track, *ns = name.split(':')
        seeds = range(int(ns[0])) if ns else range(10)
        for spec in (cs, vs, 'pca_pa'):
            J += units(spec, 'full', cfg, track, seeds)
    elif name.startswith('finalcons:'):
        _, cs, vs, cfg, track, *ns = name.split(':')
        seeds = range(int(ns[0])) if ns else range(10)
        for spec in (cs, vs, 'pca_pa'):
            J += cons(spec, cfg, track, seeds)
    else:
        raise ValueError(name)
    return J


def job_done(j):
    if j[0] == 'unit':
        _, spec, suite, cfg, track, s, f = j
        return score_path(spec, suite, cfg, track, s, f).exists()
    _, spec, cfg, track, f, seeds = j
    return cons_path(spec, cfg, track, f, len(seeds)).exists()


def _worker_init(threads):
    for v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[v] = str(threads)
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(threads)
    except ImportError:
        pass
    import torch
    torch.set_num_threads(threads)


def _run_job(j, threads, logp):
    import warnings
    warnings.filterwarnings('ignore')
    t0 = time.time()
    try:
        if j[0] == 'unit':
            _, spec, suite, cfg, track, s, f = j
            do_unit(spec, suite, cfg, track, s, f, threads, logp)
        else:
            _, spec, cfg, track, f, seeds = j
            do_consensus(spec, cfg, track, f, seeds, logp)
        return j, time.time() - t0, None
    except Exception as e:                                       # noqa: BLE001
        import traceback
        return j, time.time() - t0, traceback.format_exc()[-2000:]


def run(a):
    logp = OUT / 'run_log.txt'
    J = []
    for name in a.jobs.split(','):
        J += [j for j in jobs_for(name) if not job_done(j)]
    log_to(logp, f'== run {a.jobs}: {len(J)} jobs to do, {a.workers} workers x {a.threads} threads (pid {os.getpid()})')
    if a.workers == 1:
        _worker_init(a.threads)
        for j in J:
            _, dt, err = _run_job(j, a.threads, logp)
            if err:
                log_to(logp, f'  ERROR {j}: {err}')
    else:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor, as_completed
        ctx = mp.get_context('spawn')
        with ProcessPoolExecutor(a.workers, mp_context=ctx, initializer=_worker_init, initargs=(a.threads,)) as ex:
            futs = [ex.submit(_run_job, j, a.threads, logp) for j in J]
            for fu in as_completed(futs):
                j, dt, err = fu.result()
                if err:
                    log_to(logp, f'  ERROR {j}: {err}')
    log_to(logp, f'== done {a.jobs}')


def main():
    if sys.argv[1:2] == ['summary']:
        from scripts import w6_decoder_fixes_summary as su
        su.summary()
        return
    if sys.argv[1:2] == ['select']:              # label-free size selection from the sweep -> selection.json
        from scripts import w6_decoder_fixes_summary as su
        units, fits = su.load_units()
        si = su.sizes(units, fits)
        sel = su.selected_specs(si)
        (OUT / 'selection.json').write_text(json.dumps(dict(selected=sel, cebra=si['cebra'][0], vae=si['vae'][0]),
                                                       indent=1, default=float))
        log_to(OUT / 'run_log.txt', f'== selection (label-free): {sel}')
        print(f"{sel['cebra']}:{sel['vae']}")
        return
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['run'])
    ap.add_argument('--jobs', required=True)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--threads', type=int, default=1)
    run(ap.parse_args())


if __name__ == '__main__':
    main()
