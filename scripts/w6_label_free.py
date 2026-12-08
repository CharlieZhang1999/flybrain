#!/usr/bin/env python
"""W6 T15: label-free decoders on the frozen W5 control (brief
progress/week5/team/T15_label_free_decoders_brief.md, write-up progress/week6/label_free.md).

Data   the control dataset only (results/w5/hidden_state/dataset/activity, read-only), 50 ms bins
       (80 per episode), the three T11 input tracks (full / no_hop1 / no_direct; loader and neuron
       sets from scripts/w5_three_arm_decode.py, arm A), the T7/T11 5-fold CV by episode
       (bl.folds(arange(120), 5, 7500)).
Fitting is label-free: fit_latents() and cluster() take activity only. Labels enter only in
scripts/w6_label_free_score.py (the only T15 module that reads labels/), after the latents and
the clusters of a fold are fixed.
Preprocessing (training episodes of the fold only; = T9 'full' front, ceiling.prep): neurons with
>= 5 training spikes, sqrt counts, z-score on the training bins.
Methods (hyperparameters fixed here before any scoring, never tuned on labels)
  m1_pca    PCA (randomized, seed) keeping 90 % of the variance, at most 50 PCs (unwhitened).
  m2_cebra  CEBRA-Time (cebra package, Schneider et al. 2023): conditional='time', time_offsets 10
            bins, output dim 8, offset10-model, cosine distance, temperature 1, batch 512,
            lr 3e-4, CEBRA_ITERS iterations. Input: the 50-PC projection of m1 (fitted on the
            training fold) to keep the CPU cost low. Training bins are concatenated episode after
            episode (positives can straddle an episode edge for the last 10 bins of an episode);
            transform is per episode (edge padding by cebra).
  m3_vae    LFADS-lite: input dropout -> linear 64 + ReLU -> bidirectional GRU (64) -> per-bin
            Gaussian latent (8) -> linear Poisson decoder of the raw binned counts of the kept
            neurons; ELBO with KL to N(0, I), KL weight warmed up linearly over the first
            VAE_HP['kl_warm'] epochs; fixed epoch count (no early stopping). Latent = posterior mean.
Clustering of the latents (fitted on the training bins, applied to the held-out bins)
  kmeans    sklearn KMeans, n_init 10, seed.
  hmm       hmmlearn GaussianHMM, diagonal covariances, K states, transitions initialised at
            stay = 1 - 1/40 (states last 2 s = 40 bins), all parameters learned by EM over the
            training episodes as separate sequences; held-out states by Viterbi per episode.
  K = 4 (Hungarian map) and K = 8 (many-to-one map), maps fitted on the training bins (scorer).
Seeds 0, 1, 2 per method.
Usage
  python scripts/w6_label_free.py run --methods m1_pca [--cfgs calib,shuffle] [--tracks ...]
         [--seeds 0,1,2] [--folds 0,1,2,3,4] [--threads 4]       (resumable: finished units skipped)
  python scripts/w6_label_free.py summary                         (tables, figures, hypotheses)
Outputs: results/w6/label_free/ (mount): units/<method>_<cfg>_<track>_s<seed>_f<fold>.json, run_log.txt,
resources.csv, latents_best/ (held-out latents of the best seed only); local cache of every
seed's held-out latents in $W6_CACHE (default ~/w6_label_free_cache, not on the mount);
results/figures/w6/label_free/ (git): results.csv, best.csv, summary.md, figures.
"""
import argparse
import json
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import w5_hidden_state_baseline as bl  # noqa: E402
from scripts import w5_hidden_state_ceiling as cz  # noqa: E402

OUT = ROOT / 'results' / 'w6' / 'label_free'
FIG = ROOT / 'results' / 'figures' / 'w6' / 'label_free'
CACHE = Path(os.environ.get('W6_CACHE', Path.home() / 'w6_label_free_cache'))
REF_CSV = ROOT / 'results' / 'w5' / 'three_arm' / 'decode' / 'summary.csv'
METHODS = ('m1_pca', 'm2_cebra', 'm3_vae')
CLUSTS = ('kmeans', 'hmm')
KS = (4, 8)
SEEDS = (0, 1, 2)
TRACKS = ('full', 'no_hop1', 'no_direct')
CFGS = ('calib', 'shuffle')
PCA_VAR, PCA_MAX = 0.90, 50
CEBRA_ITERS = 3000
CEBRA_HP = dict(model_architecture='offset10-model', conditional='time', time_offsets=10, output_dimension=8,
                distance='cosine', temperature=1.0, batch_size=512, learning_rate=3e-4)
VAE_HP = dict(d_in=64, h=64, z=8, epochs=150, lr=1e-3, batch=8, kl_warm=50, in_drop=0.2)
HMM_STAY, HMM_ITER = 1 - 1 / 40, 100


# ================================================================ label-free part
def prep(X, tr, te):
    """z-scored sqrt counts (ceiling 'full' front) and the raw counts of the same kept neurons."""
    Ftr, Fte = cz.prep(X, tr, te, 'full')
    keep = np.flatnonzero(X[tr].sum((0, 1)) >= bl.N_MIN)
    return Ftr, Fte, X[tr][:, :, keep], X[te][:, :, keep]


def _pca(Ftr, Fte, seed, n_max=PCA_MAX, var=PCA_VAR):
    from sklearn.decomposition import PCA
    a, b = Ftr.reshape(-1, Ftr.shape[2]), Fte.reshape(-1, Fte.shape[2])
    p = PCA(n_components=min(n_max, a.shape[1], a.shape[0]), svd_solver='randomized', random_state=seed).fit(a)
    cum = np.cumsum(p.explained_variance_ratio_)
    d = int(min(len(cum), np.searchsorted(cum, var) + 1))
    Ztr, Zte = p.transform(a)[:, :d], p.transform(b)[:, :d]
    return (Ztr.reshape(*Ftr.shape[:2], d).astype(np.float32), Zte.reshape(*Fte.shape[:2], d).astype(np.float32),
            dict(n_pc=d, var_kept=float(cum[d - 1])))


def _cebra(Ftr, Fte, seed, iters=CEBRA_ITERS):
    import torch
    import cebra
    Ptr, Pte, info = _pca(Ftr, Fte, seed, n_max=PCA_MAX, var=1.01)        # all PCA_MAX PCs as input
    from cebra.distributions import base as cbase
    torch.manual_seed(seed)
    np.random.seed(seed)
    # cebra 0.7 seeds its sampling generators from the OS (HasGenerator: generator.seed()); reseed
    # them from the (seeded) global torch RNG so a fit is reproducible for a given seed.
    orig = cbase.HasGenerator.__init__

    def _seeded_init(self, device, seed=None):
        orig(self, device, seed)
        self._seed = int(torch.randint(0, 2 ** 31 - 1, (1,)))
        self._generator = torch.Generator(device=self.device)
        self._generator.manual_seed(self._seed)

    cbase.HasGenerator.__init__ = _seeded_init
    try:
        m = cebra.CEBRA(**CEBRA_HP, max_iterations=iters, device='cpu', verbose=False)
        m.fit(Ptr.reshape(-1, Ptr.shape[2]))
    finally:
        cbase.HasGenerator.__init__ = orig
    Ztr = np.stack([m.transform(e) for e in Ptr]).astype(np.float32)
    Zte = np.stack([m.transform(e) for e in Pte]).astype(np.float32)
    loss = m.state_dict_['loss'] if hasattr(m, 'state_dict_') else None
    return Ztr, Zte, dict(n_pc_in=info['n_pc'], var_in=info['var_kept'], iters=iters,
                          final_loss=float(np.mean([float(v) for v in loss[-100:]])) if loss is not None and len(loss) else None)


def _vae_net(n, hp):
    import torch
    from torch import nn

    class VAE(nn.Module):
        def __init__(self):
            super().__init__()
            self.drop = nn.Dropout(hp['in_drop'])
            self.inp = nn.Linear(n, hp['d_in'])
            self.gru = nn.GRU(hp['d_in'], hp['h'], batch_first=True, bidirectional=True)
            self.mu = nn.Linear(2 * hp['h'], hp['z'])
            self.lv = nn.Linear(2 * hp['h'], hp['z'])
            self.dec = nn.Linear(hp['z'], n)

        def encode(self, x):
            h = self.gru(torch.relu(self.inp(self.drop(x))))[0]
            return self.mu(h), self.lv(h).clamp(-8, 8)

        def forward(self, x):
            mu, lv = self.encode(x)
            z = mu + torch.exp(0.5 * lv) * torch.randn_like(mu)
            return self.dec(z), mu, lv

    return VAE()


def _vae(Ftr, Fte, Ctr, seed, hp=VAE_HP):
    import torch
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = _vae_net(Ftr.shape[2], hp)
    with torch.no_grad():
        net.dec.bias.copy_(torch.log(torch.from_numpy(Ctr.reshape(-1, Ctr.shape[2]).mean(0)) + 1e-3))
    opt = torch.optim.Adam(net.parameters(), lr=hp['lr'])
    X, C = torch.from_numpy(Ftr), torch.from_numpy(Ctr.astype(np.float32))
    hist = []
    for ep in range(hp['epochs']):
        beta = min(1.0, (ep + 1) / hp['kl_warm'])
        net.train()
        tot = 0.0
        for b in np.array_split(rng.permutation(len(X)), max(1, len(X) // hp['batch'])):
            opt.zero_grad()
            logr, mu, lv = net(X[b])
            nll = torch.nn.functional.poisson_nll_loss(logr, C[b], log_input=True, full=False, reduction='sum')
            kl = -0.5 * torch.sum(1 + lv - mu ** 2 - lv.exp())
            loss = (nll + beta * kl) / len(b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            tot += float(loss.detach()) * len(b)
        hist.append(tot / len(X))
    net.eval()
    with torch.no_grad():
        Ztr = net.encode(X)[0].numpy()
        Zte = net.encode(torch.from_numpy(Fte))[0].numpy()
    return Ztr.astype(np.float32), Zte.astype(np.float32), dict(epochs=hp['epochs'], final_loss=hist[-1],
                                                                loss_first=hist[0])


def fit_latents(method, X, tr, te, seed, **kw):
    """Label-free: activity X (N_EP, 80, n) and the episode split only -> (Ztr, Zte, info)."""
    Ftr, Fte, Ctr, _ = prep(X, tr, te)
    info = dict(n_neurons=int(Ftr.shape[2]))
    if method == 'm1_pca':
        Ztr, Zte, i = _pca(Ftr, Fte, seed)
    elif method == 'm2_cebra':
        Ztr, Zte, i = _cebra(Ftr, Fte, seed, **kw)
    elif method == 'm3_vae':
        Ztr, Zte, i = _vae(Ftr, Fte, Ctr, seed, **kw)
    else:
        raise ValueError(method)
    info.update(i)
    return Ztr, Zte, info


def cluster(Ztr, Zte, kind, K, seed):
    """Label-free clustering fitted on the training latents -> (c_tr (ntr, 80), c_te (nte, 80))."""
    a, b = Ztr.reshape(-1, Ztr.shape[2]).astype(np.float64), Zte.reshape(-1, Zte.shape[2]).astype(np.float64)
    if kind == 'kmeans':
        from sklearn.cluster import KMeans
        km = KMeans(K, n_init=10, random_state=seed).fit(a)
        ctr, cte = km.labels_, km.predict(b)
    elif kind == 'hmm':
        from hmmlearn.hmm import GaussianHMM
        m = GaussianHMM(K, covariance_type='diag', n_iter=HMM_ITER, tol=1e-3, random_state=seed,
                        init_params='mc', params='stmc')
        m.startprob_ = np.full(K, 1.0 / K)
        T = np.full((K, K), (1 - HMM_STAY) / (K - 1))
        np.fill_diagonal(T, HMM_STAY)
        m.transmat_ = T
        m.fit(a, lengths=[Ztr.shape[1]] * len(Ztr))
        ctr = m.predict(a, lengths=[Ztr.shape[1]] * len(Ztr))
        cte = m.predict(b, lengths=[Zte.shape[1]] * len(Zte))
    else:
        raise ValueError(kind)
    return ctr.reshape(Ztr.shape[:2]).astype(np.int64), cte.reshape(Zte.shape[:2]).astype(np.int64)


def fit_unit(method, X, tr, te, seed, **kw):
    """Everything label-free for one (method, fold, seed): latents and all clusterings."""
    t0 = time.time()
    Ztr, Zte, info = fit_latents(method, X, tr, te, seed, **kw)
    info['fit_s'] = time.time() - t0
    t1 = time.time()
    cl = {(kind, K): cluster(Ztr, Zte, kind, K, seed) for kind in CLUSTS for K in KS}
    info['cluster_s'] = time.time() - t1
    return Ztr, Zte, cl, info


# ================================================================ scoring (labels enter here only)
def score_unit(Ztr, Zte, cl, tr, te, y, W, seed):
    from scripts import w6_label_free_score as sc
    rows = []
    for (kind, K), (ctr, cte) in cl.items():
        r = sc.score_clusters(ctr, cte, y[tr], y[te], W[te], K)
        rows.append(dict(clust=kind, K=K, **r))
    return rows, sc.probe(Ztr, Zte, y[tr], y[te], seed)


def process_unit(method, X, tr, te, seed, y, W, **kw):
    """One (method, fold, seed): label-free fit first, then scoring. y and W go to the scorer only."""
    Ztr, Zte, cl, info = fit_unit(method, X, tr, te, seed, **kw)
    rows, pr = score_unit(Ztr, Zte, cl, tr, te, y, W, seed)
    return Ztr, Zte, cl, info, rows, pr


def unit_path(method, cfg, track, seed, f):
    return OUT / 'units' / f'{method}_{cfg}_{track}_s{seed}_f{f}.json'


def load_tracks(cfgs, tracks):
    """{cfg: {track: neuron idx}} from the T11 decoder, plus the decoder mask."""
    from scripts import w5_three_arm_decode as td
    meta = pd.read_parquet(ROOT / 'data' / 'malecns' / 'malecns_traced_meta.parquet')
    out = {}
    for cfg in cfgs:
        sets, mask = td.track_sets(meta, cfg)
        out[cfg] = ({t: sets[t] for t in tracks}, mask, len(meta))
    return out


def rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def run(a):
    from scripts import w5_three_arm_decode as td
    from scripts import w6_label_free_score as sc
    import torch
    torch.set_num_threads(a.threads)
    (OUT / 'units').mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)

    def logf(m):
        line = f'{time.strftime("%Y-%m-%d %H:%M:%S")} {m}'
        print(line, flush=True)
        with open(OUT / 'run_log.txt', 'a') as fh:
            fh.write(line + '\n')

    y = sc.state_labels()
    W, _ = sc.word_labels()
    folds = bl.folds(np.arange(bl.N_EP), bl.N_FOLD, bl.SEED)
    methods, cfgs, tracks = a.methods.split(','), a.cfgs.split(','), a.tracks.split(',')
    seeds, fsel = [int(s) for s in a.seeds.split(',')], [int(f) for f in a.folds.split(',')]
    ts = load_tracks(cfgs, tracks)
    logf(f'== run {methods} {cfgs} {tracks} seeds {seeds} folds {fsel} (pid {os.getpid()})')
    for cfg in cfgs:
        sets, mask, n = ts[cfg]
        seen = {}
        for track in tracks:
            key = hash(sets[track].tobytes())
            if key in seen:                                   # identical neuron set: same inputs
                alias = OUT / 'units' / f'alias_{cfg}_{track}.json'
                alias.write_text(json.dumps(dict(cfg=cfg, track=track, same_as=seen[key])))
                logf(f'[{cfg}/{track}] same neuron set as {seen[key]} ({len(sets[track]):,}); aliased, not refitted')
                continue
            seen[key] = track
            todo = [(m, s, f) for m in methods for s in seeds for f in fsel
                    if not unit_path(m, cfg, track, s, f).exists()]
            if not todo:
                continue
            X = td.inputs('A', cfg, sets[track], mask, n)
            logf(f'[{cfg}/{track}] {len(sets[track]):,} input neurons, {X.shape[2]:,} active; {len(todo)} units')
            for m, s, f in todo:
                te = folds[f]
                tr = np.setdiff1d(np.arange(bl.N_EP), te)
                seed = bl.SEED + 1000 * s + f
                t0 = time.time()
                Ztr, Zte, cl, info, rows, pr = process_unit(m, X, tr, te, seed, y, W)
                info.update(method=m, cfg=cfg, track=track, seed=s, fold=f, rng_seed=seed, probe=pr, rows=rows,
                            wall_s=time.time() - t0, maxrss_mb=rss_mb(), n_active=int(X.shape[2]),
                            torch_threads=a.threads)
                np.savez_compressed(CACHE / f'{m}_{cfg}_{track}_s{s}_f{f}.npz', Zte=Zte.astype(np.float16), te=te,
                                    **{f'c_{k}{K}': c[1].astype(np.int8) for (k, K), c in cl.items()})
                unit_path(m, cfg, track, s, f).write_text(json.dumps(info, indent=1, default=float))
                best = max(rows, key=lambda r: r['bacc'] if r['K'] == 4 else -1)
                logf(f'  {m} {cfg}/{track} s{s} f{f}: fit {info["fit_s"]:.0f} s, cluster {info["cluster_s"]:.0f} s, '
                     f'bacc ' + ', '.join(f'{r["clust"]}{r["K"]} {r["bacc"]:.3f}' for r in rows)
                     + f'; probe {pr:.3f}; maxrss {info["maxrss_mb"]:.0f} MB (best K4 {best["clust"]})')
            del X
    logf('== done')


# ================================================================ summary
def _units():
    recs, probes, res = [], [], []
    for p in sorted((OUT / 'units').glob('m*_*.json')):
        u = json.loads(p.read_text())
        base = dict(method=u['method'], cfg=u['cfg'], track=u['track'], seed=u['seed'], fold=u['fold'])
        for r in u['rows']:
            recs.append(dict(base, clust=r['clust'], K=r['K'], bacc=r['bacc'], ami_state=r['ami_state'],
                             ami_word=r['ami_word'], probe=u['probe']))
        res.append(dict(base, fit_s=u['fit_s'], cluster_s=u['cluster_s'], wall_s=u['wall_s'], maxrss_mb=u['maxrss_mb'],
                        n_neurons=u['n_neurons']))
    df = pd.DataFrame(recs)
    for p in sorted((OUT / 'units').glob('alias_*.json')):
        al = json.loads(p.read_text())
        src = df[(df.cfg == al['cfg']) & (df.track == al['same_as'])].copy()
        src['track'] = al['track']
        df = pd.concat([df, src], ignore_index=True)
    return df, pd.DataFrame(res)


def table(df):
    g = df.groupby(['method', 'clust', 'K', 'cfg', 'track'])
    t = g.agg(n=('bacc', 'size'), bacc=('bacc', 'mean'), bacc_sd=('bacc', 'std'), ami_state=('ami_state', 'mean'),
              ami_state_sd=('ami_state', 'std'), ami_word=('ami_word', 'mean'), ami_word_sd=('ami_word', 'std'),
              probe=('probe', 'mean'), probe_sd=('probe', 'std')).reset_index()
    return t


def refs():
    r = pd.read_csv(REF_CSV)
    r = r[(r.arm == 'A') & (r.labels == 'real')]
    return pd.DataFrame(dict(method='supervised_' + r.model, clust='-', K=np.nan, cfg=r.cfg, track=r.track, n=5,
                             bacc=r.bacc_fold_mean, bacc_sd=r.bacc_fold_sd))


def summary():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    FIG.mkdir(parents=True, exist_ok=True)
    df, res = _units()
    t = table(df)
    rf = refs()
    full = pd.concat([t, rf], ignore_index=True)
    order = {m: i for i, m in enumerate(METHODS + ('supervised_linear', 'supervised_gru_bi'))}
    full = full.sort_values(['track', 'cfg', 'method', 'clust', 'K'], key=lambda c: c.map(order) if c.name == 'method'
                            else c.map({x: i for i, x in enumerate(TRACKS)}) if c.name == 'track' else c)
    full.to_csv(FIG / 'results.csv', index=False, float_format='%.4f')
    full.to_csv(OUT / 'results.csv', index=False, float_format='%.4f')
    # best K = 4 row per method x track x wiring (the label-free score; K = 8 is the sensitivity row)
    k4 = t[t.K == 4]
    best = k4.loc[k4.groupby(['method', 'cfg', 'track']).bacc.idxmax()].copy()
    best = pd.concat([best, rf], ignore_index=True)
    best.to_csv(FIG / 'best.csv', index=False, float_format='%.4f')
    # resources
    rs = res.groupby('method').agg(units=('fit_s', 'size'), fit_s=('fit_s', 'mean'), cluster_s=('cluster_s', 'mean'),
                                   wall_s_unit=('wall_s', 'mean'), wall_h_total=('wall_s', lambda s: s.sum() / 3600),
                                   maxrss_mb=('maxrss_mb', 'max')).reset_index()
    rs.to_csv(FIG / 'resources.csv', index=False, float_format='%.2f')
    rs.to_csv(OUT / 'resources.csv', index=False, float_format='%.2f')
    hyp = hypotheses(t, df)
    (FIG / 'hypotheses.json').write_text(json.dumps(hyp, indent=1, default=float))
    fig_bars(best, plt)
    fig_view(t, plt)
    md = ['# W6 T15 label-free decoders: results (auto-generated by scripts/w6_label_free.py summary)', '',
          'Mean +- SD over seeds x folds (supervised references: over the 5 folds). K = 4 rows: Hungarian map; '
          'K = 8: many-to-one map; maps fitted on the training folds.', '',
          '## Best K = 4 row per method x track x wiring', '', _md(best), '', '## Resources', '', rs.to_markdown(index=False,
                                                                                                         floatfmt='.2f'),
          '', '## Hypotheses', '', '```', json.dumps(hyp, indent=1, default=float), '```', '', '## Full table', '',
          _md(full)]
    (FIG / 'summary.md').write_text('\n'.join(md) + '\n')
    print('\n'.join(md))


def _md(t):
    def pm(m, s):
        return '' if pd.isna(m) else (f'{m:.3f}' if pd.isna(s) else f'{m:.3f} +- {s:.3f}')
    lines = ['| method | clust | K | wiring | track | n | bacc | AMI state | AMI word | latent probe |', '|' + '---|' * 10]
    for _, r in t.iterrows():
        lines.append(f'| {r.method} | {r.clust} | {"" if pd.isna(r.K) else int(r.K)} | {r.cfg} | {r.track} | {int(r.n)} | '
                     f'{pm(r.bacc, r.bacc_sd)} | {pm(r.get("ami_state"), r.get("ami_state_sd"))} | '
                     f'{pm(r.get("ami_word"), r.get("ami_word_sd"))} | {pm(r.get("probe"), r.get("probe_sd"))} |')
    return '\n'.join(lines)


def hypotheses(t, df):
    k4 = t[t.K == 4]
    out = {}
    cf = k4[(k4.track == 'full') & (k4.cfg == 'calib')]
    b = cf.loc[cf.bacc.idxmax()]
    out['H1'] = dict(best=f'{b.method}/{b.clust}', bacc=b.bacc, sd=b.bacc_sd, holds=bool(b.bacc >= 0.5))
    sh = k4[(k4.track == 'full') & (k4.cfg == 'shuffle') & (k4.method == b.method) & (k4.clust == b.clust)]
    sh = sh.iloc[0] if len(sh) else pd.Series(dict(bacc=np.nan, bacc_sd=np.nan))
    best_sh = k4[(k4.track == 'full') & (k4.cfg == 'shuffle')].bacc.max()
    out['H2'] = dict(real=b.bacc, real_sd=b.bacc_sd, shuffle=sh.bacc, shuffle_sd=sh.bacc_sd, diff=b.bacc - sh.bacc,
                     best_shuffle_any=best_sh, holds=bool(b.bacc - sh.bacc > max(b.bacc_sd, sh.bacc_sd)))
    nh = k4[k4.track == 'no_hop1']
    out['H3'] = dict(max_bacc=nh.bacc.max(), rows={f'{r.method}/{r.clust}/{r.cfg}': r.bacc for _, r in nh.iterrows()},
                     holds=bool(nh.bacc.max() < 0.35))
    h4 = {}
    for m in METHODS:
        for c in CLUSTS:
            r = k4[(k4.track == 'full') & (k4.method == m) & (k4.clust == c)]
            for _, x in r.iterrows():
                h4[f'{m}/{c}/{x.cfg}'] = dict(ami_state=x.ami_state, ami_word=x.ami_word,
                                              words_more=bool(x.ami_word > x.ami_state))
    out['H4'] = h4
    return out


def fig_bars(best, plt):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True)
    cols = {'calib': '#2b6cb0', 'shuffle': '#a0aec0'}
    lab = {'m1_pca': 'M1 PCA', 'm2_cebra': 'M2 CEBRA', 'm3_vae': 'M3 VAE'}
    for ax, track in zip(axes, TRACKS):
        for j, m in enumerate(METHODS):
            for d, cfg in ((-0.18, 'calib'), (0.18, 'shuffle')):
                r = best[(best.method == m) & (best.cfg == cfg) & (best.track == track)]
                if len(r):
                    r = r.iloc[0]
                    ax.bar(j + d, r.bacc, 0.34, yerr=r.bacc_sd, color=cols[cfg], capsize=3,
                           label=('real wiring' if cfg == 'calib' else 'shuffled') if j == 0 else None)
                    ax.text(j + d, 0.02, r.clust, rotation=90, ha='center', va='bottom', fontsize=7, color='white')
        for cfg, ls in (('calib', '-'), ('shuffle', '--')):
            g = best[(best.method == 'supervised_gru_bi') & (best.cfg == cfg) & (best.track == track)]
            if len(g):
                ax.axhline(g.bacc.iloc[0], color='#c53030', ls=ls, lw=1.2,
                           label=f'supervised GRU ({"real" if cfg == "calib" else "shuffled"})')
        ax.axhline(0.25, color='k', ls=':', lw=1, label='chance')
        ax.set_xticks(range(3), [lab[m] for m in METHODS])
        ax.set_title(track)
        ax.set_ylim(0, 1)
    axes[0].set_ylabel('balanced accuracy (K = 4, best of k-means / HMM)')
    axes[-1].legend(fontsize=7, loc='upper right')
    fig.suptitle('Label-free decoders on the control (mean +- SD over 3 seeds x 5 folds)')
    fig.tight_layout()
    fig.savefig(FIG / 'bacc_by_track.png', dpi=130)
    plt.close(fig)


def fig_view(t, plt):
    """First two latent dims of the held-out bins of fold 0, best method on full / calib, best seed."""
    from scripts import w6_label_free_score as sc
    k4 = t[(t.K == 4) & (t.track == 'full') & (t.cfg == 'calib')]
    b = k4.loc[k4.bacc.idxmax()]
    df, _ = _units()
    d = df[(df.method == b.method) & (df.clust == b.clust) & (df.K == 4) & (df.cfg == 'calib') & (df.track == 'full')]
    seed = int(d.groupby('seed').bacc.mean().idxmax())
    src = CACHE / f'{b.method}_calib_full_s{seed}_f0.npz'
    dst = OUT / 'latents_best'
    dst.mkdir(parents=True, exist_ok=True)
    for f in range(bl.N_FOLD):
        p = CACHE / f'{b.method}_calib_full_s{seed}_f{f}.npz'
        if p.exists():
            (dst / p.name).write_bytes(p.read_bytes())
    with np.load(src) as z:
        Z, te = z['Zte'].astype(np.float32), z['te']
    y = sc.state_labels()[te].ravel()
    W, names = sc.word_labels()
    w = W[te].ravel()
    Z = Z.reshape(-1, Z.shape[-1])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    sc_cols = ['#718096', '#dd6b20', '#3182ce', '#c53030']
    for c, s in enumerate(cz.STATES):
        axes[0].scatter(Z[y == c, 0], Z[y == c, 1], s=5, alpha=0.6, color=sc_cols[c], label=s)
    axes[0].set_title(f'by state ({b.method}, seed {seed}, fold 0 held-out)')
    axes[0].legend(fontsize=7, markerscale=3)
    top = [k for k, _ in sorted(zip(*np.unique(w, return_counts=True)), key=lambda x: -x[1])[:8]]
    cmap = plt.get_cmap('tab10')
    for j, k in enumerate(top):
        axes[1].scatter(Z[w == k, 0], Z[w == k, 1], s=5, alpha=0.6, color=cmap(j), label=names[k])
    rest = ~np.isin(w, top)
    axes[1].scatter(Z[rest, 0], Z[rest, 1], s=5, alpha=0.4, color='#cbd5e0', label='other word sets')
    axes[1].set_title('by active word(s)')
    axes[1].legend(fontsize=6, markerscale=3)
    for ax in axes:
        ax.set_xlabel('latent dim 1')
        ax.set_ylabel('latent dim 2')
    fig.tight_layout()
    fig.savefig(FIG / 'latent_view.png', dpi=130)
    plt.close(fig)


def main():
    if sys.argv[1:2] == ['summary']:
        summary()
        return
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['run'])
    ap.add_argument('--methods', default=','.join(METHODS))
    ap.add_argument('--cfgs', default=','.join(CFGS))
    ap.add_argument('--tracks', default=','.join(TRACKS))
    ap.add_argument('--seeds', default=','.join(map(str, SEEDS)))
    ap.add_argument('--folds', default='0,1,2,3,4')
    ap.add_argument('--threads', type=int, default=4)
    run(ap.parse_args())


if __name__ == '__main__':
    main()
