#!/usr/bin/env python
"""W9 T20 Day 4, label-free part: early-stopped CEBRA-Time and k-means K 16 on the Willett recordings.

  python scripts/w9_labelfree.py --part t1_session | t1_session_surrogate | t2_day | t1_block [--shard 0/2]

NO LABEL IS READ HERE and this module imports nothing that reads one. Each unit (data set x fold x seed) writes its clusters
to results/w9/labelfree/clusters/<unit>.npz; scripts/w9_labelfree_score.py hands them to the scorer afterwards. Specification:
progress/week9/T20_willett_brief.md with Amendments 1 to 3. The decoder is scripts/w9_willett_decoder.py, unchanged.

A unit: z-score and PCA 50 on fit + val bins, CEBRA trained on the fit blocks with early stopping on the val blocks, latents
of all bins, k-means 16 on fit + val (the hard decoder). For the T19 km_val calibration a second k-means sees the fit blocks
only and gives its distances on the val blocks. Random state bl.SEED + 1000 seed + fold throughout.
Surrogate: the same recording as on Day 3 (every channel rolled by its own lag within block, same generator), then the same
pipeline. Run on session folds, the brief's primary scheme.
The CEBRA weights, the front and the cluster centres are kept in results/w9/labelfree/models/ for the later days.
Order in the files: bins in the order of the session files, runs in time order.
"""
import argparse
import csv
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import w5_hidden_state_baseline as bl  # noqa: E402
from scripts import w6_decoder_fixes as df  # noqa: E402
from scripts import w9_willett as W  # noqa: E402
from scripts import w9_willett_decoder as D  # noqa: E402
from scripts import w9_willett_features as FE  # noqa: E402

OUT = FE.OUT / 'labelfree'
CLUSTERS, MODELS = OUT / 'clusters', OUT / 'models'
CACHE, FOLDS = FE.OUT / 'baselines' / 'cache', FE.OUT / 'folds'
SEEDS = (0, 1, 2)
PARTS = ('t1_session', 't1_session_surrogate', 't2_day', 't1_block')


def log(m):
    df.log_to(OUT / 'run_log.txt', m)


# ---------------------------------------------------------------- bins
def load_bins(files):
    """dict(x, ses, block, index, names): features of several files side by side, from the Day 3 cache or the recordings."""
    col = {k: [] for k in ('x', 'ses', 'block', 'index')}
    for s, f in enumerate(files):
        if FE.is_fresh(f):
            raise PermissionError(f'{f.stem} is in the fresh set, untouched until Day 6')
        p = CACHE / f'{f.stem}.npz'
        if p.exists():
            with np.load(p) as d:
                x, block, index = d['x'], d['block'], d['index']
        else:
            r = FE.runs(f)
            x, index = np.concatenate([q.x for q in r]), np.concatenate([q.index for q in r])
            block = np.concatenate([np.full(len(q.x), q.block) for q in r])
        for k, v in dict(x=x, ses=np.full(len(x), s), block=block, index=index).items():
            col[k].append(v)
    return dict({k: np.concatenate(v) for k, v in col.items()}, names=[FE.session_of(f) for f in files])


def cut_runs(ses, block, index):
    """First bin of every run after the first: a new file, a new block or a gap in the grid."""
    return np.flatnonzero((np.diff(ses) != 0) | (np.diff(block) != 0) | (np.diff(index) != 1)) + 1


def pick(d, blocks):
    """Row numbers of the bins of {session: [block, ...]}."""
    want = [d['names'].index(s) * 1000 + int(b) for s, bs in blocks.items() for b in bs]
    return np.flatnonzero(np.isin(d['ses'] * 1000 + d['block'], want))


def roles(fold, one=None):
    """{'fit' | 'val' | 'test': {session: blocks}} of a manifest fold. one: the session of a block manifest."""
    if one is not None:
        return dict(fit={one: fold['train']['fit']}, val={one: fold['train']['val']}, test={one: fold['test']})
    return dict({k: {s: v[k] for s, v in fold['train'].items()} for k in ('fit', 'val')}, test=fold['test'])


# ---------------------------------------------------------------- one unit
def runs_of(d, rows):
    return np.split(rows, cut_runs(d['ses'][rows], d['block'][rows], d['index'][rows]))


def encode(d, rows, seed, device):
    """CEBRA part of a unit. Returns the latents per role and what is needed to apply the model again."""
    runs = {k: runs_of(d, r) for k, r in rows.items()}
    xs = {k: [d['x'][i] for i in v] for k, v in runs.items()}
    train = xs['fit'] + xs['val']
    front = D.fit_front(train, seed)
    tr, te = D.prepare(train, xs['test'], seed, front)
    n = len(xs['fit'])
    model, info = D.fit_cebra(tr[:n], tr[n:], seed, device=device)
    z = {k: np.concatenate(D.embed(model, v, device)) for k, v in (('fit', tr[:n]), ('val', tr[n:]), ('test', te))}
    if not all(np.isfinite(v).all() for v in z.values()):
        raise RuntimeError('latents are not finite')
    mu, sd, pca = front
    kept = dict(mu=mu, sd=sd, pca_mean=pca.mean_, pca_components=pca.components_,
                **{f'net.{k}': v.cpu().numpy() for k, v in model.state_dict().items()})
    return z, kept, info


def assign(z, seed):
    """k-means part of a unit: hard clusters, distances on the test bins, and the km_val pair."""
    km = D.kmeans([z['fit'], z['val']], seed)
    f8 = {k: v.astype(np.float64) for k, v in z.items()}
    hard = {f'c_{k}': km.predict(v).astype(np.uint8) for k, v in f8.items()}
    on_fit = D.kmeans([z['fit']], seed)
    return dict(hard, L_test=(-km.transform(f8['test']) ** 2).astype(np.float32), cv_fit=on_fit.predict(f8['fit']).astype(np.uint8),
                Lv_val=(-on_fit.transform(f8['val']) ** 2).astype(np.float32)), km.cluster_centers_


def unit_name(k):
    return '_'.join([k['target'], k['scheme'], k['unit'], f'f{k["fold"]}', k['control'], f's{k["seed"]}'])


def finish(key, z, kept, info, where, t_gpu):
    """Clustering and writing; runs beside the next unit's CEBRA fit."""
    t = time.time()
    c, centres = assign(z, D.rng_seed(key['seed'], key['fold']))
    name = unit_name(key)
    meta = dict(key, es_best_it=info['es_best_it'], es_stop_it=info['es_stop_it'], val_infonce=info['val_infonce'],
                cebra_s=round(t_gpu, 1), kmeans_s=round(time.time() - t, 1), names=where.pop('names'))
    MODELS.mkdir(parents=True, exist_ok=True)
    np.savez(MODELS / f'{name}.npz', centres=centres, **kept)
    tmp = CLUSTERS / f'{name}.tmp.npz'
    np.savez(tmp, meta=json.dumps(meta), **where, **c)
    tmp.replace(CLUSTERS / f'{name}.npz')                          # a unit exists only when it is complete
    log(f'  {name}: {len(z["fit"]) + len(z["val"])} training and {len(z["test"])} test bins, best iteration {info["es_best_it"]} of '
        f'{info["es_stop_it"]}, CEBRA {t_gpu:.1f} s, k-means {meta["kmeans_s"]:.1f} s')


def do_units(d, folds, base, one=None, control='real', seeds=SEEDS, device='cuda'):
    """All missing units of one data set. One CEBRA fit on the GPU and one clustering on the CPU overlap."""
    CLUSTERS.mkdir(parents=True, exist_ok=True)
    n, waiting = 0, None
    with ThreadPoolExecutor(1) as pool:
        for seed in seeds:
            todo = [(f, k) for f in folds for k in [dict(base, fold=f['fold'], seed=seed, control=control)]
                    if not (CLUSTERS / f'{unit_name(k)}.npz').exists()]
            if not todo:
                continue
            q = d
            if control == 'surrogate':
                rng = np.random.default_rng([bl.SEED, 2, seed])           # as in Day 3
                q = dict(d, x=FE.surrogate(d['x'], d['ses'] * 1000 + d['block'], rng))
            for f, key in todo:
                t = time.time()
                rows = {k: pick(q, b) for k, b in roles(f, one).items()}
                z, kept, info = encode(q, rows, D.rng_seed(seed, f['fold']), device)
                where = {f'{c}_{k}': q[c][r] for k, r in rows.items() for c in ('ses', 'block', 'index')}
                if waiting is not None:
                    waiting.result()                                     # at most one clustering behind
                waiting = pool.submit(finish, key, z, kept, info, dict(where, names=q['names']), time.time() - t)
                n += 1
            del q
        if waiting is not None:
            waiting.result()
    return n


# ---------------------------------------------------------------- parts
def manifest(name):
    return json.loads((FOLDS / f'{name}.json').read_text())['folds']


def dev_files():
    return [f for f in W.session_files('sentences') if not FE.is_fresh(f)]


def run(part, shard):
    import torch
    t0 = time.time()
    torch.cuda.reset_peak_memory_stats()
    tag = part if shard[1] == 1 else f'{part}_{shard[0]}of{shard[1]}'
    log(f'{tag} start, torch {torch.__version__}, {torch.cuda.get_device_name(0)}')
    if part == 't1_block':
        n = 0
        for i, f in enumerate(dev_files()):
            if i % shard[1] == shard[0]:
                s = FE.session_of(f)
                n += do_units(load_bins([f]), manifest(f'blocks_{f.stem}'), dict(target='t1', scheme='block', unit=s), one=s)
    elif part == 't2_day':
        n = do_units(load_bins(W.session_files('diagnosticBlocks')), manifest('diagnostic'), dict(target='t2', scheme='day', unit='all'))
    else:
        n = do_units(load_bins(dev_files()), manifest('sessions'), dict(target='t1', scheme='session', unit='all'),
                     control='surrogate' if part.endswith('surrogate') else 'real')
    row = dict(part=tag, units=n, wall_s=round(time.time() - t0, 1), gpu_reserved_mb=round(torch.cuda.max_memory_reserved() / 2 ** 20),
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
    ap.add_argument('--part', choices=PARTS, required=True)
    ap.add_argument('--shard', default='0/1', help='i/n: this process takes every n-th session of t1_block')
    a = ap.parse_args()
    run(a.part, tuple(int(q) for q in a.shard.split('/')))


if __name__ == '__main__':
    main()
