#!/usr/bin/env python
"""W9 T20 label-free decoder: early-stopped CEBRA-Time and k-means K 16 on the 60 ms runs of w9_willett_features.

  python scripts/w9_willett_decoder.py smoke      one unit on the GPU, no result kept (Day 2)

Same network, loss, optimiser, batch, early-stopping rule, PCA step and k-means as the fly's cebra_d32 (T16 / T17 / T18);
all numbers come from w6_decoder_fixes and w7_ladder. fit_rung_latents itself cannot run here, for three reasons:
  1. it needs equal-length episodes; the recordings are runs of unequal length. RunSampler draws the reference bin
     uniformly over all bins that have a positive 10 bins later in the same run. On equal-length runs that is T16's
     episode sampler.
  2. it regresses out known inputs (words, background drive); no such inputs exist here, so that step is left out.
  3. it draws negatives within a background-drive tercile; there is no such variable, so negatives come from all runs.
Input scaling is the ladder's rule for continuous signals (prep 'z': z-score on the training bins).
No label is read here. Labels meet the clusters only in scripts/w6_label_free_score.py.
"""
import argparse
import copy
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import w5_hidden_state_baseline as bl  # noqa: E402
from scripts import w6_decoder_fixes as df  # noqa: E402
from scripts import w9_willett as W  # noqa: E402
from scripts import w9_willett_features as FE  # noqa: E402

K, DIM = 16, 32
ARCH, HP = df.CEBRA_ARCH, df.CEBRA_LOOP
SPEC = df.LATENT_SPECS['cebra_v4_d32_es']


def rng_seed(seed, fold):
    return bl.SEED + 1000 * seed + fold


def fit_front(train, seed):
    """z-score and PCA fitted on the training bins. In place, because the session folds hold a million bins."""
    from sklearn.decomposition import PCA
    a = np.concatenate(train, dtype=np.float64)
    mu = a.mean(0)
    sd = np.concatenate([a[:, j:j + 16].std(0) for j in range(0, a.shape[1], 16)])      # std copies its input
    sd[sd == 0] = 1.0
    a -= mu
    a /= sd
    return mu, sd, PCA(n_components=min(df.CEBRA_PC, a.shape[1]), svd_solver='randomized', random_state=seed, copy=False).fit(a)


def prepare(train, others, seed, front=None):
    """Lists of (bins, channels) arrays. z-score and PCA are fitted on the training bins; returns both lists projected."""
    mu, sd, p = fit_front(train, seed) if front is None else front
    f = lambda xs: [p.transform((x - mu) / sd).astype(np.float32) for x in xs]  # noqa: E731
    return f(train), f(others)


class RunSampler:
    """(reference, positive, negative) windows of shape (B, d, 10) from runs of any length, replicate-padded per run."""

    def __init__(self, xs, gen, device='cpu', arch=ARCH):
        import torch
        L, R_, off = arch['left'], arch['right'], arch['offset']
        self.g, self.off, self.dev = gen, off, device
        pad, valid, at = [], [], 0
        for x in xs:
            pad.append(np.concatenate([np.repeat(x[:1], L, 0), x, np.repeat(x[-1:], R_ - 1, 0)]))
            valid.append(at + np.arange(max(len(x) - off, 0)))
            at += len(pad[-1])
        self.S = torch.from_numpy(np.concatenate(pad)).to(device)
        self.valid = torch.from_numpy(np.concatenate(valid)).to(device)       # window starts whose positive exists
        self.win = torch.arange(L + R_, device=device)

    def starts(self, B):
        import torch
        pick = lambda: self.valid[torch.randint(0, len(self.valid), (B,), generator=self.g, device=self.dev)]  # noqa: E731
        ref = pick()
        return ref, ref + self.off, pick()

    def windows(self, i):
        return self.S[i[:, None] + self.win[None]].transpose(1, 2)

    def batch(self, B):
        return tuple(self.windows(i) for i in self.starts(B))


def val_loss(model, crit, xs, device, arch=ARCH):
    """Validation InfoNCE on the same fixed draws at every check."""
    import torch
    s = RunSampler(xs, torch.Generator(device).manual_seed(12345), device, arch)
    model.eval()
    with torch.no_grad():
        v = [float(crit(*(model(w) for w in s.batch(HP['batch'])))[0]) for _ in range(df.VAL_BATCHES)]
    model.train()
    return float(np.mean(v))


def fit_cebra(fit, val, seed, device='cuda', iters=SPEC['iters'], patience=SPEC['early_stop'], every=df.ES_EVERY, arch=ARCH):
    """df.cebra_fit's loop on runs. arch: network, time offset and window (df.CEBRA_ARCH_1 on the blood-flow rung). Returns the network with the lowest validation loss and a fit record."""
    import cebra
    import torch
    torch.manual_seed(seed)
    model = cebra.models.init(arch['model'], num_neurons=fit[0].shape[1], num_units=HP['units'], num_output=DIM).to(device)
    crit = cebra.models.criterions.FixedCosineInfoNCE(temperature=HP['temperature'])
    opt = torch.optim.Adam(model.parameters(), lr=HP['lr'])
    smp = RunSampler(fit, torch.Generator(device).manual_seed(seed), device, arch)
    best, curve = (np.inf, None, 0), []
    model.train()
    for it in range(1, iters + 1):
        opt.zero_grad()
        crit(*(model(w) for w in smp.batch(HP['batch'])))[0].backward()
        opt.step()
        if it % every == 0:
            v = val_loss(model, crit, val, device, arch)
            curve.append(dict(it=it, val=v))
            if v < best[0]:
                best = (v, copy.deepcopy(model.state_dict()), it)
            elif it - best[2] >= patience:
                break
    if best[1] is not None:
        model.load_state_dict(best[1])
    return model, dict(es_best_it=best[2], es_stop_it=it, es_curve=curve, val_infonce=best[0])


def embed(model, xs, device='cuda', arch=ARCH):
    """Latents of every bin of every run, replicate-padded per run as in training."""
    import torch
    L, R_ = arch['left'], arch['right'] - 1
    model.eval()
    out = []
    with torch.no_grad():
        for x in xs:
            if (L, R_) == (0, 0):                                  # receptive field 1: every sample on its own, as df.cebra_transform
                out.append(model(torch.from_numpy(x[:, :, None]).to(device)).reshape(len(x), DIM).cpu().numpy().astype(np.float32))
                continue
            p = np.concatenate([np.repeat(x[:1], L, 0), x, np.repeat(x[-1:], R_, 0)])
            z = model(torch.from_numpy(p).to(device).T[None])
            out.append(z.reshape(DIM, len(x)).T.cpu().numpy().astype(np.float32))
    return out


def kmeans(train, seed):
    """T18's k-means on all training bins."""
    from sklearn.cluster import KMeans
    return KMeans(K, n_init=10, random_state=seed).fit(np.concatenate(train).astype(np.float64))


def cluster(train, others, seed):
    """T18's k-means on all training bins: ids of both lists and logits -d^2 of the others."""
    km = kmeans(train, seed)
    each = lambda xs: [km.predict(x.astype(np.float64)) for x in xs]  # noqa: E731
    return each(train), each(others), [-km.transform(x.astype(np.float64)) ** 2 for x in others]


def smoke():
    """05-17, block fold 0, seed 0. Checks shapes and finiteness; stores wall time and memory, no loss, cluster or latent."""
    import torch
    out = FE.OUT / 'smoke'
    out.mkdir(parents=True, exist_ok=True)
    log = lambda m: df.log_to(out / 'run_log.txt', m)  # noqa: E731
    path = next(f for f in W.session_files('sentences') if '2022.05.17' in f.stem)
    fold = json.loads((FE.OUT / 'folds' / f'blocks_{path.stem}.json').read_text())['folds'][0]
    torch.cuda.reset_peak_memory_stats()
    log(f'smoke start {path.stem} block fold 0 seed 0 on {torch.cuda.get_device_name(0)}, torch {torch.__version__}')
    t = [time.time()]
    runs = FE.runs(path)
    role = {b: r for r, bs in dict(fit=fold['train']['fit'], val=fold['train']['val'], test=fold['test']).items() for b in bs}
    part = {r: [q.x for q in runs if role[q.block] == r] for r in ('fit', 'val', 'test')}
    nf = len(part['fit'])
    tr, te = prepare(part['fit'] + part['val'], part['test'], rng_seed(0, 0))
    t.append(time.time())
    model, info = fit_cebra(tr[:nf], tr[nf:], rng_seed(0, 0))
    torch.cuda.synchronize()
    t.append(time.time())
    Ztr, Zte = embed(model, tr), embed(model, te)
    c_tr, c_te, logit = cluster(Ztr, Zte, rng_seed(0, 0))
    t.append(time.time())
    for x, z, c in zip(tr + te, Ztr + Zte, c_tr + c_te):
        assert z.shape == (len(x), DIM) and np.isfinite(z).all() and len(c) == len(x)
    assert len(np.unique(np.concatenate(c_tr))) == K and all(np.isfinite(q).all() for q in logit)
    d = np.diff(t)
    row = dict(unit='smoke', session=path.stem, train_bins=sum(map(len, tr)), test_bins=sum(map(len, te)),
               iterations=info['es_stop_it'], prepare_s=round(d[0], 1), cebra_s=round(d[1], 1), embed_cluster_s=round(d[2], 1),
               wall_s=round(t[-1] - t[0], 1), gpu_allocated_mb=round(torch.cuda.max_memory_allocated() / 2 ** 20),
               gpu_reserved_mb=round(torch.cuda.max_memory_reserved() / 2 ** 20), cpu_maxrss_mb=round(df.rss_mb()))
    with open(out / 'resources.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, row)
        w.writeheader()
        w.writerow(row)
    log('smoke done ' + json.dumps(row))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('command', choices=['smoke'])
    ap.parse_args()
    smoke()


if __name__ == '__main__':
    main()
