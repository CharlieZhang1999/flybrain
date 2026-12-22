#!/usr/bin/env python
"""W7 T18: close the label-free gap (brief progress/week5/team/T18_close_gap_brief.md, write-up
progress/week7/close_gap.md). Extends scripts/w6_decoder_fixes.py (T16) and scripts/w7_ladder.py (T17):
same front end (known-input ridge removal), CEBRA loop, scorer; adds more clusters, longer CEBRA time
offsets, regime-switching models (sticky HMM, rSLDS), NDT-style masked pretraining and the combined method.

Everything in this module is label-free: no function reads labels/ or takes a label argument. Labels enter
only in scripts/w6_label_free_score.py (score_all, probe_cv, few_label_curve), after the latents and the
clusters of a unit are fixed.

Baseline (T17 locked primary): known-input removal (training bins only), CEBRA-Time, sampler episode_bg,
d 32 (T16 label-free rule), early stopping on validation InfoNCE (12 held-out training episodes, every 250
its, patience 2000, max 10000), k-means K 4, Hungarian naming on the training bins. Control latents of
seeds 0-2 are T16's cached units (identical spec, seed and fold), fresh ones T17's.

Latent sources ('src')
  cebra_o10   the baseline latents (CEBRA time offset 10 bins = 0.5 s)
  cebra_o20   as baseline, time offset 20 bins (1 s)       (Part B)
  cebra_o40   as baseline, time offset 40 bins (2 s)       (Part B)
  ndt_z<d>    NDT-style masked pretraining, linear bottleneck d in NDT_DIMS (Part D)
  ndts_z<d>   extra row (outside the brief): the same with the brief's small fallback network (2 layers,
              d 64), at the selected bottleneck dim, real wiring only
Clusterings of every latent unit (fitted on the training-episode latents, held-out by predict / Viterbi)
  kmeans<K>   K in KS (Part A); K > 4 is named many-to-one (majority training state, in the scorer)
  kmeans_sil  K of KS with the best mean silhouette on a subsample of the training latents (label-free)
  shmm<K>     sticky full-covariance Gaussian HMM (Part C1) on whitened latents, each episode its own
              sequence, Dirichlet transition prior whose mode has self-transition 1 - 1/DWELL (expected
              dwell DWELL = 40 bins = 2 s); prior strength (pseudo-transitions per row) = the smallest of
              STICKY_STRENGTHS whose fitted expected dwell on the training episodes is >= DWELL_MIN
  rslds4      recurrent SLDS (Part C2, Linderman lab ssm), separate job, if the package works
Label-free picks
  offset      highest run-to-run consistency (T16 consistency: R2 of linear maps between seeds'
              validation latents), real wiring, mean over folds
  NDT dim     lowest mean validation masked Poisson loss (12 held-out training episodes), real wiring
  K           silhouette (per unit, above)
Usage
  python scripts/w7_close_gap.py run --jobs <group>[,<group>] [--workers 4]   (resumable)
  python scripts/w7_close_gap.py select_offset | select_ndt | combined
  python scripts/w7_close_gap.py summary
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import w5_hidden_state_baseline as bl  # noqa: E402
from scripts import w6_decoder_fixes as df  # noqa: E402

OUT = ROOT / 'results' / 'w7' / 'close_gap'
FIG = ROOT / 'results' / 'figures' / 'w7' / 'close_gap'
CACHE = Path(os.environ.get('W7CG_CACHE', Path.home() / 'w7_close_gap_cache'))
T16_LAT = ROOT / 'results' / 'w6' / 'decoder_fixes' / 'cache' / 'latents'
T17_LAT = Path(os.environ.get('W7_CACHE', Path.home() / 'w7_ladder_cache')) / 'latents'

SEEDS = (0, 1, 2)
FOLDS = range(5)
CFGS = ('calib', 'shuffle')
KS = (4, 8, 12, 16)
SIL_N = 4000                       # training bins subsampled for the silhouette
OFFSETS = (10, 20, 40)
DWELL = 40                         # bins (2 s): expected dwell of the sticky prior
STICKY_STRENGTH = 1000.0           # default pseudo-transitions per row of the Dirichlet prior
STICKY_STRENGTHS = (1e3, 3e3, 1e4, 3e4, 1e5)   # searched (label-free) until the fitted dwell >= DWELL_MIN
DWELL_MIN = 30                     # bins (1.5 s, 'about 2 s')
HMM_ITER = 100
NDT_DIMS = (8, 16, 32)
NDT_HP = dict(d=128, layers=4, heads=4, ff=256, dropout=0.2, mask_bins=0.25, mask_cells=0.10, lr=1e-3,
              batch=8, max_epochs=600, eval_every=5, patience=60, val_draws=4, clip=1.0)
NDT_HP_SMALL = dict(NDT_HP, d=64, layers=2)     # the brief's fallback if one fold projects over 2 worker-h
RSLDS_HP = dict(D=4, iters=25, test_iters=10)


def src_spec(src):
    if src.startswith('cebra_o'):
        off = int(src[7:])
        return dict(df.LATENT_SPECS['cebra_v4_d32_es'], arch=dict(df.CEBRA_ARCH, offset=off))
    if src.startswith('ndt_z'):
        return dict(method='ndt', front='resid', z=int(src[5:]), split=True)
    if src.startswith('ndts_z'):        # extra (outside the brief): the brief's small fallback network
        return dict(method='ndt', front='resid', z=int(src[6:]), split=True, hp=NDT_HP_SMALL)
    raise ValueError(src)


# ================================================================ datasets
def use_dataset(ds):
    """'control' (frozen W5 control) or 'fresh' (T17 Part A episodes). The first fresh access is logged."""
    from scripts import w7_ladder as L
    if ds == 'fresh':
        p = OUT / 'fresh_first_read.txt'
        if not p.exists():
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime()) + f' pid {os.getpid()}\n')
    return L.use_dataset(ds)


def get_X(ds, cfg):
    if ds == 'control':
        return df.get_X(cfg, 'full')
    from scripts import w7_ladder as L
    return L.counts(ds, cfg)[0]


# ================================================================ sticky HMM (Part C1)
def sticky_prior(K, dwell=DWELL, strength=STICKY_STRENGTH):
    """Dirichlet concentration of each transition row: its mode has self-transition 1 - 1 / dwell (expected
    dwell = dwell bins) and the rest spread evenly; `strength` pseudo-transitions per row."""
    p = 1.0 - 1.0 / dwell
    A = np.full((K, K), strength * (1 - p) / (K - 1))
    np.fill_diagonal(A, strength * p)
    return 1.0 + A


def prior_dwell(prior):
    """Expected dwell (bins) of the mode of a Dirichlet transition prior (hmmlearn MAP: counts + prior - 1)."""
    M = prior - 1.0
    M = M / M.sum(1, keepdims=True)
    return 1.0 / (1.0 - np.diag(M))


def episode_lengths(Z):
    """(n_ep, nb, d) -> one sequence per episode (no cross-episode transition)."""
    return [Z.shape[1]] * Z.shape[0]


def _hmm_one(a, b, ltr, lte, K, seed, strength):
    from hmmlearn.hmm import GaussianHMM
    prior = sticky_prior(K, strength=strength)
    m = GaussianHMM(K, covariance_type='full', n_iter=HMM_ITER, tol=1e-3, random_state=seed, init_params='mc',
                    params='stmc', min_covar=1e-3, transmat_prior=prior)
    m.startprob_ = np.full(K, 1.0 / K)
    M = prior - 1.0
    m.transmat_ = M / M.sum(1, keepdims=True)
    m.fit(a, lengths=ltr)
    nbad = df._sanitize_hmm(m)
    ctr = m.predict(a, lengths=ltr)
    occ = np.bincount(ctr, minlength=K) / len(ctr)
    dw = float(np.sum(occ / np.maximum(1 - np.diag(m.transmat_), 1e-9)))
    return m, ctr, dict(strength=strength, prior_dwell=float(prior_dwell(prior)[0]), fitted_dwell=dw,
                        empty_states=nbad, converged=bool(m.monitor_.converged), n_iter=int(m.monitor_.iter))


def sticky_hmm_fit(Ztr, Zte, K, seed, whitened=True, strengths=STICKY_STRENGTHS, dwell_min=DWELL_MIN):
    """Sticky full-covariance HMM fitted on the training episodes (each its own sequence). The prior mode has
    expected dwell DWELL (2 s); its strength is the smallest of `strengths` whose fitted expected dwell on the
    training episodes reaches dwell_min (label-free; the largest if none does). Viterbi labels of the
    training and held-out episodes and an info dict."""
    if whitened:
        Ztr, Zte = df.whiten(Ztr, Zte)
    a = Ztr.reshape(-1, Ztr.shape[2]).astype(np.float64)
    b = Zte.reshape(-1, Zte.shape[2]).astype(np.float64)
    ltr, lte = episode_lengths(Ztr), episode_lengths(Zte)
    search = []
    for st in strengths:
        m, ctr, hi = _hmm_one(a, b, ltr, lte, K, seed, st)
        search.append(hi)
        if hi['fitted_dwell'] >= dwell_min:
            break
    cte = m.predict(b, lengths=lte)
    P = ctr.reshape(Ztr.shape[:2])
    runs = 1 + (P[:, 1:] != P[:, :-1]).sum(1)          # Viterbi runs inside episodes only
    info = dict(search[-1], K=K, search=search, viterbi_mean_run_bins=float(P.size / runs.sum()),
                n_seq_train=len(ltr))
    return P.astype(np.int64), cte.reshape(Zte.shape[:2]).astype(np.int64), info


# ================================================================ k-means K sweep + silhouette (Part A)
def kmeans_sweep(Ztr, Zte, seed, ks=KS):
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    a, b = Ztr.reshape(-1, Ztr.shape[2]).astype(np.float64), Zte.reshape(-1, Zte.shape[2]).astype(np.float64)
    rng = np.random.default_rng(seed)
    sub = rng.choice(len(a), min(SIL_N, len(a)), replace=False)
    out, sil = {}, {}
    for K in ks:
        km = KMeans(K, n_init=10, random_state=seed).fit(a)
        out[f'kmeans{K}'] = (km.labels_.reshape(Ztr.shape[:2]), km.predict(b).reshape(Zte.shape[:2]), K)
        sil[K] = float(silhouette_score(a[sub], km.labels_[sub]))
    kbest = max(ks, key=lambda k: sil[k])
    out['kmeans_sil'] = out[f'kmeans{kbest}']
    return out, dict(silhouette={str(k): v for k, v in sil.items()}, k_sil=int(kbest))


def cluster_set(Ztr, Zte, seed, hmm_ks=(4, 8)):
    """All label-free clusterings of a latent unit -> {name: (c_tr, c_te, K)}, info."""
    t0 = time.time()
    out, info = kmeans_sweep(Ztr, Zte, seed)
    info['kmeans_s'] = time.time() - t0
    for K in hmm_ks:
        t0 = time.time()
        ctr, cte, hi = sticky_hmm_fit(Ztr, Zte, K, seed)
        out[f'shmm{K}'] = (ctr, cte, K)
        info[f'shmm{K}'] = dict(hi, s=time.time() - t0)
    return out, info


# ================================================================ rSLDS (Part C2)
def rslds_fit(Ztr, Zte, K, seed, hp=RSLDS_HP):
    """Recurrent SLDS (ssm): K discrete states, D continuous dims, Gaussian emissions of the whitened latents,
    each episode its own sequence; Laplace-EM. Most likely discrete states of the training episodes (from
    the fit posterior) and the held-out episodes (posterior fitted with the parameters frozen)."""
    import ssm
    Wtr, Wte = df.whiten(Ztr, Zte)
    dtr = [w.astype(np.float64) for w in Wtr]
    dte = [w.astype(np.float64) for w in Wte]
    npr = np.random.get_state()
    np.random.seed(seed % (2 ** 31))
    m = ssm.SLDS(Wtr.shape[2], K, hp['D'], transitions='recurrent', dynamics='gaussian', emissions='gaussian',
                 single_subspace=True)
    m.initialize(dtr)
    elbo, q = m.fit(dtr, method='laplace_em', variational_posterior='structured_meanfield',
                    num_iters=hp['iters'], initialize=False, alpha=0.0)
    ctr = np.array([m.most_likely_states(x, y) for x, y in zip(q.mean_continuous_states, dtr)])
    elbo_te, qte = m.approximate_posterior(dte, method='laplace_em', variational_posterior='structured_meanfield',
                                           num_iters=hp['test_iters'])
    cte = np.array([m.most_likely_states(x, y) for x, y in zip(qte.mean_continuous_states, dte)])
    np.random.set_state(npr)
    return ctr.astype(np.int64), cte.astype(np.int64), dict(K=K, D=hp['D'], elbo_last=float(elbo[-1]),
                                                             elbo_first=float(elbo[0]))


# ================================================================ NDT-style masked pretraining (Part D)
def _ndt_net(n, p, nb, dz, hp):
    import torch
    from torch import nn

    class NDT(nn.Module):
        def __init__(self):
            super().__init__()
            d = hp['d']
            self.inp = nn.Linear(n, d)
            self.pos = nn.Parameter(torch.randn(nb, d) * 0.02)          # learned time embeddings
            self.mask_tok = nn.Parameter(torch.zeros(d))                  # marks a whole masked bin
            self.drop = nn.Dropout(hp['dropout'])
            layer = nn.TransformerEncoderLayer(d, hp['heads'], hp['ff'], hp['dropout'], batch_first=True,
                                               norm_first=True)
            self.enc = nn.TransformerEncoder(layer, hp['layers'], enable_nested_tensor=False)
            self.norm = nn.LayerNorm(d)
            self.bott = nn.Linear(d, dz)                                  # linear bottleneck (the latents)
            self.read = nn.Linear(dz, n)
            self.known = nn.Linear(p, n, bias=False)                      # known-input pathway of the rate
            nn.init.zeros_(self.known.weight)

        def latents(self, x, bins=None):
            h = self.inp(x)
            if bins is not None:
                h = h + bins[..., None].to(h.dtype) * self.mask_tok
            h = self.drop(h + self.pos[None, :x.shape[1]])
            return self.bott(self.norm(self.enc(h)))

        def forward(self, x, d, bins=None):
            z = self.latents(x, bins)
            return self.read(z) + self.known(d), z

    return NDT()


def ndt_mask(B, nb, n, gen, hp=NDT_HP):
    """(bins (B, nb) bool, cells (B, nb, n) bool): exactly round(mask_bins * nb) whole bins per window,
    plus mask_cells of the remaining neuron-bin cells at random. cells includes the masked bins."""
    import torch
    nm = int(round(hp['mask_bins'] * nb))
    bins = torch.zeros(B, nb, dtype=torch.bool)
    for i in range(B):
        bins[i, torch.randperm(nb, generator=gen)[:nm]] = True
    cells = torch.rand(B, nb, n, generator=gen) < hp['mask_cells']
    return bins, cells | bins[..., None]


def ndt_input(x, cells):
    """Masked cells are zeroed (the z-scored mean), so the input never holds a target."""
    return x.masked_fill(cells, 0.0)


def ndt_loss(logr, C, cells):
    """Poisson NLL (log rate) averaged over the masked cells only."""
    import torch
    return torch.nn.functional.poisson_nll_loss(logr[cells], C[cells], log_input=True, full=False,
                                                reduction='mean')


def ndt_fit(Ffit, Cfit, Dfit, Fval, Cval, Dval, Fall, Dall, Fte, Dte, seed, dz, hp=None, log=None):
    """Masked-count pretraining on the fit episodes, early stopping on the masked loss of the validation
    episodes (fixed masks). Returns the bottleneck latents of all training and held-out episodes (unmasked
    input, eval mode) and an info dict. No labels anywhere."""
    import copy
    import torch
    hp = NDT_HP if hp is None else hp
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    ne, nb, n = Ffit.shape
    net = _ndt_net(n, Dfit.shape[2], nb, dz, hp)
    with torch.no_grad():
        net.read.bias.copy_(torch.log(torch.from_numpy(Cfit.reshape(-1, n).mean(0).astype(np.float32)) + 1e-3))
    opt = torch.optim.Adam(net.parameters(), lr=hp['lr'])
    X, C, D = (torch.from_numpy(np.ascontiguousarray(a, np.float32)) for a in (Ffit, Cfit, Dfit))
    Xv, Cv, Dv = (torch.from_numpy(np.ascontiguousarray(a, np.float32)) for a in (Fval, Cval, Dval))
    gv = torch.Generator().manual_seed(12345)
    vmasks = [ndt_mask(len(Xv), nb, n, gv, hp) for _ in range(hp['val_draws'])]

    def val_loss():
        net.eval()
        with torch.no_grad():
            v = [float(ndt_loss(net(ndt_input(Xv, c), Dv, b)[0], Cv, c)) for b, c in vmasks]
        net.train()
        return float(np.mean(v))

    best = (np.inf, None, 0)
    curve = []
    t0 = time.time()
    for ep in range(1, hp['max_epochs'] + 1):
        perm = torch.randperm(ne, generator=gen)
        tot = []
        for idx in perm.split(hp['batch']):
            b, c = ndt_mask(len(idx), nb, n, gen, hp)
            opt.zero_grad()
            logr, _ = net(ndt_input(X[idx], c), D[idx], b)
            loss = ndt_loss(logr, C[idx], c)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), hp['clip'])
            opt.step()
            tot.append(float(loss.detach()))
        if ep % hp['eval_every'] == 0:
            v = val_loss()
            curve.append(dict(epoch=ep, train=float(np.mean(tot)), val=v, s=time.time() - t0))
            if log is not None and ep % (hp['eval_every'] * 10) == 0:
                log(f'    ndt z{dz} epoch {ep}: train {np.mean(tot):.4f} val {v:.4f} ({time.time() - t0:.0f} s)')
            if v < best[0]:
                best = (v, copy.deepcopy(net.state_dict()), ep)
            elif ep - best[2] >= hp['patience']:
                break
    net.load_state_dict(best[1])
    net.eval()
    with torch.no_grad():
        def lat(F):
            return net.latents(torch.from_numpy(np.ascontiguousarray(F, np.float32))).numpy().astype(np.float32)
        Ztr, Zte = lat(Fall), lat(Fte)
    return Ztr, Zte, dict(z=dz, val_masked=float(best[0]), best_epoch=best[2], stop_epoch=ep, curve=curve,
                          hp={k: v for k, v in hp.items()}, n_params=int(sum(p.numel() for p in net.parameters())))


def fit_latents(src, X, D, bg, tr, te, fold, seed, threads=1, hp=None, log=None):
    """Label-free: activity, known inputs and the episode split -> Ztr (all training eps), Zte, info."""
    import torch
    torch.set_num_threads(threads)
    s = src_spec(src)
    if s['method'] == 'cebra':
        Ztr, Zte, info = df.fit_latents2(s, X, D, bg, tr, te, fold, seed, threads)
        info['offset'] = s['arch']['offset']
        return Ztr, Zte, info
    t0 = time.time()
    Ftr, Fte, Ctr, Cte, info = df.front(X, tr, te, D, s['front'], seed=fold)
    info['front_s'] = time.time() - t0
    fi, va = df.val_split(len(tr), fold)
    Dtr = D[tr]
    t1 = time.time()
    Ztr, Zte, i = ndt_fit(Ftr[fi], Ctr[fi], Dtr[fi], Ftr[va], Ctr[va], Dtr[va], Ftr, Dtr, Fte, D[te], seed, s['z'],
                          hp=hp or s.get('hp'), log=log)
    info.update(i)
    info['fit_s'] = time.time() - t1
    return Ztr, Zte, info


# ================================================================ units
def unit_name(ds, src, cfg, seed, fold):
    return f'{ds}_{src}_{cfg}_s{seed}_f{fold}'


def latent_path(*a):
    return CACHE / 'latents' / f'{unit_name(*a)}.npz'


def unit_path(*a):
    return OUT / 'units' / f'{unit_name(*a)}.json'


def rslds_path(*a):
    return OUT / 'units_rslds' / f'{unit_name(*a)}.json'


def split(fold):
    folds = bl.folds(np.arange(bl.N_EP), bl.N_FOLD, bl.SEED)
    te = folds[fold]
    return np.setdiff1d(np.arange(bl.N_EP), te), te


def reuse_path(ds, src, cfg, seed, fold):
    """Baseline latents already fitted with the identical spec / seed / fold: T16 (control), T17 (fresh)."""
    if src != 'cebra_o10':
        return None
    p = (T16_LAT / f'cebra_v4_d32_es_{cfg}_full_s{seed}_f{fold}.npz' if ds == 'control'
         else T17_LAT / f'fresh_r1_{cfg}_cebra_d32_s{seed}_f{fold}.npz')
    return p if p.exists() else None


def _hp_for(src):
    p = OUT / 'ndt_hp.json'          # written if the one-fold projection forces the small network
    if src.startswith('ndt') and p.exists():
        return json.loads(p.read_text())['hp']
    return None


def get_latents(ds, src, cfg, seed, fold, threads=1, logp=None):
    use_dataset(ds)
    tr, te = split(fold)
    lp = latent_path(ds, src, cfg, seed, fold)
    reuse = reuse_path(ds, src, cfg, seed, fold)
    srcp = lp if lp.exists() else reuse
    if srcp is not None:
        with np.load(srcp, allow_pickle=False) as z:
            Ztr, Zte = z['Ztr'].astype(np.float32), z['Zte'].astype(np.float32)
            info = json.loads(str(z['info']))
        info['source'] = 'reused (T16 / T17 cache)' if srcp == reuse else 'cache'
        return Ztr, Zte, info, False
    t0 = time.time()
    rng_seed = bl.SEED + 1000 * seed + fold                            # T16's convention
    specs = df.load_specs()
    D, _ = df.known_design(specs)
    bg = df.bg_of(specs)
    X = np.asarray(get_X(ds, cfg))
    log = (lambda m: df.log_to(logp, m)) if logp is not None else None
    Ztr, Zte, info = fit_latents(src, X, D, bg, tr, te, fold, rng_seed, threads, hp=_hp_for(src), log=log)
    info = {k: v for k, v in info.items() if k not in ('ridge_alpha_hist',)}
    info.update(ds=ds, src=src, cfg=cfg, seed=seed, fold=fold, rng_seed=rng_seed, fit_wall_s=time.time() - t0,
                fit_maxrss_mb=df.rss_mb(), threads=threads)
    lp.parent.mkdir(parents=True, exist_ok=True)
    tmp = lp.with_suffix(f'.{os.getpid()}.tmp.npz')
    np.savez_compressed(tmp, Ztr=Ztr.astype(np.float16), Zte=Zte.astype(np.float16),
                        info=json.dumps(info, default=float))
    os.replace(tmp, lp)
    return Ztr.astype(np.float16).astype(np.float32), Zte.astype(np.float16).astype(np.float32), info, True


def _slim(info):
    return {k: v for k, v in info.items() if k not in ('curve', 'ridge_alpha_hist', 'es_curve')}


def do_unit(ds, src, cfg, seed, fold, threads=1, logp=None):
    from scripts import w6_label_free_score as sc
    t0 = time.time()
    Ztr, Zte, info, fresh = get_latents(ds, src, cfg, seed, fold, threads, logp)
    tr, te = split(fold)
    rng_seed = bl.SEED + 1000 * seed + fold
    t1 = time.time()
    cl, cinfo = cluster_set(Ztr, Zte, rng_seed)
    cinfo['cluster_wall_s'] = time.time() - t1
    specs = df.load_specs()
    rows = sc.score_all(cl, tr, te, specs)                           # labels only inside the scorer
    probe = sc.probe_cv(Ztr, Zte, tr, te, rng_seed)
    few = sc.few_label_curve(Ztr, Zte, tr, te, fold) if cfg == 'calib' else None
    curve = info.get('curve') if src.startswith('ndt') else info.get('es_curve')
    rec = dict(ds=ds, src=src, cfg=cfg, seed=seed, fold=fold, fit=_slim(info), fit_curve=curve, cluster=cinfo,
               rows=rows, probe=probe, few=few, fresh_fit=fresh, maxrss_mb=df.rss_mb(),
               unit_wall_s=time.time() - t0, threads=threads)
    p = unit_path(ds, src, cfg, seed, fold)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(rec, indent=1, default=float))
    os.replace(tmp, p)
    if logp is not None:
        df.log_to(logp, f'  {unit_name(ds, src, cfg, seed, fold)}: fit {info.get("fit_s", 0):.0f} s'
                        f'{"" if fresh else " (" + info.get("source", "") + ")"}, kmeans4 {rows["kmeans4"]["bacc"]:.3f}'
                        f', shmm8 {rows["shmm8"]["bacc"]:.3f}, K_sil {cinfo["k_sil"]}, probe {probe["bacc"]:.3f}, '
                        f'{rec["unit_wall_s"]:.0f} s, rss {df.rss_mb():.0f} MB')
    return rec


def do_rslds(ds, src, cfg, seed, fold, threads=1, logp=None):
    from scripts import w6_label_free_score as sc
    t0 = time.time()
    Ztr, Zte, info, _ = get_latents(ds, src, cfg, seed, fold, threads, logp)
    tr, te = split(fold)
    rng_seed = bl.SEED + 1000 * seed + fold
    ctr, cte, ri = rslds_fit(Ztr, Zte, 4, rng_seed)
    ri['fit_s'] = time.time() - t0
    rows = sc.score_all({'rslds4': (ctr, cte, 4)}, tr, te, df.load_specs())
    rec = dict(ds=ds, src=src, cfg=cfg, seed=seed, fold=fold, rslds=ri, rows=rows, unit_wall_s=time.time() - t0)
    p = rslds_path(ds, src, cfg, seed, fold)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(rec, indent=1, default=float))
    if logp is not None:
        df.log_to(logp, f'  rslds {unit_name(ds, src, cfg, seed, fold)}: {rows["rslds4"]["bacc"]:.3f}, '
                        f'{rec["unit_wall_s"]:.0f} s')
    return rec


# ================================================================ label-free selections
def val_latents(ds, src, cfg, seed, fold):
    tr, _ = split(fold)
    _, va = df.val_split(len(tr), fold)
    Ztr, _, info, _ = get_latents(ds, src, cfg, seed, fold)
    return Ztr[va].astype(np.float64), info


def select_offset(ds='control'):
    """Offset with the highest run-to-run consistency of the validation latents (real wiring; mean over
    folds of T16's consistency across the 3 seeds). Validation InfoNCE is not comparable across offsets."""
    rec = {}
    for off in OFFSETS:
        cons = []
        for f in FOLDS:
            cons.append(df.consistency([val_latents(ds, f'cebra_o{off}', 'calib', s, f)[0] for s in SEEDS]))
        rec[off] = dict(consistency=float(np.mean(cons)), per_fold=cons)
    sel = max(OFFSETS, key=lambda o: rec[o]['consistency'])
    out = dict(selected=int(sel), stats={str(k): v for k, v in rec.items()})
    (OUT / 'selection_offset.json').write_text(json.dumps(out, indent=1))
    return out


def select_ndt(ds='control'):
    """NDT bottleneck dim with the lowest mean validation masked loss (real wiring, seeds x folds)."""
    st = {}
    for d in NDT_DIMS:
        v = [val_latents(ds, f'ndt_z{d}', 'calib', s, f)[1]['val_masked'] for s in SEEDS for f in FOLDS]
        st[d] = dict(val_masked=float(np.mean(v)), sd=float(np.std(v, ddof=1)), n=len(v))
    sel = min(NDT_DIMS, key=lambda d: st[d]['val_masked'])
    out = dict(selected=int(sel), stats={str(k): v for k, v in st.items()})
    (OUT / 'selection_ndt.json').write_text(json.dumps(out, indent=1))
    return out


def combined_choice():
    """Fixed in the brief before any T18 run: NDT latents if NDT + kmeans4 beats the CEBRA baseline on the
    control (real wiring, mean over seeds x folds) by >= 0.02, else CEBRA with the offset picked in B;
    clustering = sticky HMM with K 8, many-to-one naming. (This rule reads the stored control scores.)"""
    def mean_bacc(src):
        v = [json.loads(unit_path('control', src, 'calib', s, f).read_text())['rows']['kmeans4']['bacc']
             for s in SEEDS for f in FOLDS]
        return float(np.mean(v))
    nd = json.loads((OUT / 'selection_ndt.json').read_text())['selected']
    off = json.loads((OUT / 'selection_offset.json').read_text())['selected']
    b, n = mean_bacc('cebra_o10'), mean_bacc(f'ndt_z{nd}')
    src = f'ndt_z{nd}' if n >= b + 0.02 else f'cebra_o{off}'
    out = dict(src=src, clustering='shmm8', baseline_kmeans4=b, ndt_kmeans4=n, ndt_dim=nd, offset=off,
               rule='NDT if ndt kmeans4 >= baseline + 0.02 (control, real) else CEBRA at the B offset')
    (OUT / 'combined.json').write_text(json.dumps(out, indent=1))
    return out


# ================================================================ jobs
def jobs_for(name):
    J = []

    def units(ds, src, cfgs=CFGS, seeds=SEEDS, folds=FOLDS, kind='unit'):
        return [(kind, ds, src, c, s, f) for c in cfgs for s in seeds for f in folds]
    if name == 'A':                     # A and C1 on the baseline latents (one unit = all clusterings)
        J += units('control', 'cebra_o10')
    elif name == 'B':
        for o in OFFSETS[1:]:
            J += units('control', f'cebra_o{o}')
    elif name == 'B20':
        J += units('control', 'cebra_o20')
    elif name == 'C2':
        J += units('control', 'cebra_o10', kind='rslds')
    elif name == 'C2one':
        J += [('rslds', 'control', 'cebra_o10', 'calib', 0, 0)]
    elif name == 'Done':
        J += [('unit', 'control', 'ndt_z32', 'calib', 0, 0)]
    elif name == 'Dsweep':
        for d in NDT_DIMS:
            J += units('control', f'ndt_z{d}', cfgs=('calib',))
    elif name == 'Dshuf':
        d = json.loads((OUT / 'selection_ndt.json').read_text())['selected']
        J += units('control', f'ndt_z{d}', cfgs=('shuffle',))
    elif name == 'Dsmall':              # extra row: small NDT at the selected dim, real wiring
        d = json.loads((OUT / 'selection_ndt.json').read_text())['selected']
        J += units('control', f'ndts_z{d}', cfgs=('calib',))
    elif name == 'E':
        src = json.loads((OUT / 'combined.json').read_text())['src']
        J += units('fresh', src)
    else:
        raise ValueError(name)
    return J


def job_done(j):
    return (unit_path if j[0] == 'unit' else rslds_path)(*j[1:]).exists()


def _run_job(j, threads, logp):
    import warnings
    warnings.filterwarnings('ignore')
    t0 = time.time()
    if job_done(j):                              # done by another runner meanwhile
        return j, 0.0, None
    try:
        (do_unit if j[0] == 'unit' else do_rslds)(*j[1:], threads=threads, logp=logp)
        return j, time.time() - t0, None
    except Exception:                                            # noqa: BLE001
        import traceback
        return j, time.time() - t0, traceback.format_exc()[-2500:]


def run(a):
    logp = OUT / 'run_log.txt'
    J = []
    for n in a.jobs.split(','):
        J += [j for j in jobs_for(n) if not job_done(j) and j not in J]
    if a.reverse:                                # a second runner on the same list starts from the end
        J = J[::-1]
    df.log_to(logp, f'== run {a.jobs}: {len(J)} jobs to do, {a.workers} workers x {a.threads} threads '
                    f'(pid {os.getpid()})')
    t0 = time.time()
    nerr = 0
    if a.workers == 1:
        df._worker_init(a.threads)
        for j in J:
            _, dt, err = _run_job(j, a.threads, logp)
            if err:
                nerr += 1
                df.log_to(logp, f'  ERROR {j}: {err}')
    else:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor, as_completed
        ctx = mp.get_context('spawn')
        with ProcessPoolExecutor(a.workers, mp_context=ctx, initializer=df._worker_init,
                                 initargs=(a.threads,)) as ex:
            futs = [ex.submit(_run_job, j, a.threads, logp) for j in J]
            for fu in as_completed(futs):
                j, dt, err = fu.result()
                if err:
                    nerr += 1
                    df.log_to(logp, f'  ERROR {j}: {err}')
    df.log_to(logp, f'== done {a.jobs} ({nerr} errors, wall {time.time() - t0:.0f} s)')
    with open(OUT / 'wall.csv', 'a') as fh:
        fh.write(f'{a.jobs},{len(J)},{a.workers},{time.time() - t0:.1f},{time.strftime("%Y-%m-%d %H:%M:%S")}\n')


def main():
    cmd = sys.argv[1:2]
    if cmd == ['summary']:
        from scripts import w7_close_gap_summary as su
        su.summary()
        return
    if cmd == ['select_offset']:
        print(json.dumps(select_offset(), indent=1))
        return
    if cmd == ['select_ndt']:
        print(json.dumps(select_ndt(), indent=1))
        return
    if cmd == ['combined']:
        print(json.dumps(combined_choice(), indent=1))
        return
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['run'])
    ap.add_argument('--jobs', required=True)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--threads', type=int, default=1)
    ap.add_argument('--reverse', action='store_true')
    run(ap.parse_args())


if __name__ == '__main__':
    main()
