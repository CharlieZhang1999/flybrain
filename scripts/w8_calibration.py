#!/usr/bin/env python
"""W8 T19: calibrated confidence and abstention (brief progress/week5/team/T19_calibration_brief.md on the project
mount, write-up progress/week8/calibration.md). Builds on the T18 adopted method (scripts/w7_close_gap.py): known-input
ridge removal, early-stopped CEBRA-Time (offset 10, sampler episode_bg, d 32), k-means K = 16, each cluster named by
its majority training-fold state. T17 ladder rungs come from scripts/w7_ladder.py.

Everything in this module is label-free: no function reads labels/ or takes a label argument. Labels enter only in
scripts/w6_label_free_score.py (calibration_scores / fit_calibration), which fits the state mix, the temperature and
the conformal threshold on TRAINING-fold labels, and grades the held-out fold.

Datasets / rungs (one 'unit' = dataset x rung x wiring x seed x fold; seeds 0-2, folds 0-4 as in T16-T18)
  control r1       the frozen W5 control, all active neurons: T16's cached CEBRA latents (cebra_v4_d32_es, identical
                   to T18's cebra_o10 baseline)
  fresh r1         T17's 120 fresh episodes, all active neurons (T17 / T18 fresh latents were in a local cache that
                   did not survive the container; refitted here with the identical spec, seed and fold)
  control r4       64 pooled regions               } T17 primary settings: CEBRA-ES d 32 (the label-free dim
  control r5c16s3  EEG 16 channels, SNR 3          } pick on every rung), r6 with the offset-1 network and 0.5 s
  control r6       blood flow, 8 samples / episode } samples (scored against the majority 50 ms label)
Decoders of a unit (fitted on the training-fold latents)
  hard   k-means K 16 (sklearn, n_init 10, random_state = T16's rng seed; = T18's kmeans16), majority naming
  km     label-assisted probability: logits -d^2 to the 16 centroids, softmax with temperature T, times each
         cluster's training-fold state mix -> p(state)
  gmm    the same with a diagonal-covariance GMM (K 16) and its weighted log-likelihoods as logits
  km_val the km decoder with T and the conformal threshold fitted on CEBRA's validation episodes instead (added
         after the first control run showed under-coverage, see the write-up)
  km and gmm are cross-fitted: INNER = 4 inner splits of the training episodes; for split j the clustering is refitted
  on the other 3/4 (label-free) and gives logits on the held 1/4. The scorer fits T (NLL) and the conformal
  threshold on those held training bins, with the mix of split j's own clusters; the full-training clustering
  and mix are then used on the scored fold.
Label-free confidences of the hard decoder (no label anywhere)
  margin  distance to the second-nearest minus the nearest centroid
  seed    agreement across the 3 CEBRA seeds of the same fold: the other seeds' clusters are aligned to this
          seed's by Hungarian matching of the co-occurrence on the training bins; share of the 3 seeds whose
          (aligned) cluster equals this seed's
  stab    temporal stability: share of the +-STAB_W neighbouring bins of the episode with the same cluster
  meanrank  mean of the three per-unit normalised ranks
Usage
  python scripts/w8_calibration.py run [--jobs control,fresh,r4,r5,r6] [--workers 4]     (resumable)
  python scripts/w8_calibration.py summary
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

OUT = ROOT / 'results' / 'w8' / 'calibration'
FIG = ROOT / 'results' / 'figures' / 'w8' / 'calibration'
T16_LAT = ROOT / 'results' / 'w6' / 'decoder_fixes' / 'cache' / 'latents'
T17_VAL = ROOT / 'results' / 'w7' / 'ladder' / 'val_latents'
T17_UNITS = ROOT / 'results' / 'w7' / 'ladder' / 'units'
T18_UNITS = ROOT / 'results' / 'w7' / 'close_gap' / 'units'

SEEDS = (0, 1, 2)
FOLDS = range(5)
CFGS = ('calib', 'shuffle')
K = 16
INNER = 4
INNER_SEED = 19000
STAB_W = 5
GMM_REG = 1e-4
METHOD = 'cebra_d32'
DATASETS = {                  # job group -> (dataset, rung)
    'control': ('control', 'r1'),
    'fresh': ('fresh', 'r1'),
    'r4': ('control', 'r4'),
    'r5': ('control', 'r5c16s3'),
    'r6': ('control', 'r6'),
}
LF_CONFS = ('margin', 'seed', 'stab', 'meanrank')


def rng_seed(seed, fold):
    return bl.SEED + 1000 * seed + fold                   # T16's convention


def split(fold):
    folds = bl.folds(np.arange(bl.N_EP), bl.N_FOLD, bl.SEED)
    te = folds[fold]
    return np.setdiff1d(np.arange(bl.N_EP), te), te


def r_of(rung):
    from scripts import w7_ladder as L
    return L.BF_WIN if rung == 'r6' else 1


# ================================================================ latents (label-free)
def latent_path(ds, rung, cfg, seed, fold):
    return OUT / 'latents' / f'{ds}_{rung}_{cfg}_{METHOD}_s{seed}_f{fold}.npz'


def reuse_path(ds, rung, cfg, seed, fold):
    """T16's identical units (control, all neurons)."""
    if ds == 'control' and rung == 'r1':
        p = T16_LAT / f'cebra_v4_d32_es_{cfg}_full_s{seed}_f{fold}.npz'
        return p if p.exists() else None
    return None


def fit_latents(ds, rung, cfg, seed, fold, threads=1):
    """T17's primary latents of a rung (scripts/w7_ladder.do_unit without its scoring)."""
    from scripts import w7_ladder as L
    L.use_dataset(ds)
    tr, te = split(fold)
    specs = df.load_specs()
    D = L.design(rung, specs)
    bg = df.bg_of(specs)
    X, xinfo = L.rung_X(ds, cfg, rung)
    t0 = time.time()
    Ztr, Zte, info = L.fit_rung_latents(METHOD, rung, np.asarray(X), D, bg, tr, te, fold, rng_seed(seed, fold),
                                        threads)
    info = L._slim(info)
    info.update(xinfo={k: v for k, v in xinfo.items() if k not in ('drawn_ids', 'noise_sd', 'signal_sd')},
                fit_wall_s=time.time() - t0, fit_maxrss_mb=df.rss_mb(), threads=threads, rng_seed=rng_seed(seed, fold))
    return Ztr, Zte, info


def get_latents(ds, rung, cfg, seed, fold, threads=1):
    """(Ztr, Zte, info, source) from the T16 cache, this task's cache, or a new fit (cached on the mount)."""
    lp = latent_path(ds, rung, cfg, seed, fold)
    reuse = reuse_path(ds, rung, cfg, seed, fold)
    src = reuse if reuse is not None else (lp if lp.exists() else None)
    if src is not None:
        with np.load(src, allow_pickle=False) as z:
            Ztr, Zte = z['Ztr'].astype(np.float32), z['Zte'].astype(np.float32)
            info = json.loads(str(z['info']))
        return Ztr, Zte, info, ('T16 cache' if src == reuse else 'T19 cache')
    Ztr, Zte, info = fit_latents(ds, rung, cfg, seed, fold, threads)
    lp.parent.mkdir(parents=True, exist_ok=True)
    tmp = lp.with_suffix(f'.{os.getpid()}.tmp.npz')
    np.savez_compressed(tmp, Ztr=Ztr.astype(np.float16), Zte=Zte.astype(np.float16),
                        info=json.dumps(info, default=float))
    os.replace(tmp, lp)
    return Ztr.astype(np.float16).astype(np.float32), Zte.astype(np.float16).astype(np.float32), info, 'fitted'


def t17_check(ds, rung, cfg, seed, fold, Ztr):
    """Max |difference| between these latents' validation episodes and T17's stored validation latents."""
    from scripts import w7_ladder as L
    p = T17_VAL / f'{L.unit_name(ds, rung, cfg, METHOD, seed, fold)}.npz'
    if not p.exists():
        return None
    tr, _ = split(fold)
    _, va = df.val_split(len(tr), fold)
    with np.load(p) as z:
        Zva = z['Zva'].astype(np.float32)
    return float(np.abs(Zva - Ztr[va]).max())


# ================================================================ clusterings (label-free)
def kmeans_logits(a, b, seed):
    """k-means K on the rows of a; (labels of a, labels of b, logits -d^2 of a, of b)."""
    from sklearn.cluster import KMeans
    km = KMeans(K, n_init=10, random_state=seed).fit(a)
    La, Lb = -km.transform(a) ** 2, -km.transform(b) ** 2
    return km.labels_.astype(np.int64), km.predict(b).astype(np.int64), La, Lb


def gmm_logits(a, b, seed):
    """Diagonal GMM with K components; (labels, labels, weighted log-likelihood logits of a, of b)."""
    from sklearn.mixture import GaussianMixture
    g = GaussianMixture(K, covariance_type='diag', reg_covar=GMM_REG, random_state=seed, max_iter=200).fit(a)
    La, Lb = g._estimate_weighted_log_prob(a), g._estimate_weighted_log_prob(b)
    return La.argmax(1).astype(np.int64), Lb.argmax(1).astype(np.int64), La, Lb


def inner_splits(n_tr, fold, n=INNER):
    """Positions (within the training episodes) of the INNER held-out groups; fixed per fold."""
    p = np.random.default_rng(INNER_SEED + fold).permutation(n_tr)
    return [np.sort(p[j::n]) for j in range(n)]


def inner_fits(Ztr, fold, seed, fitter):
    """Cross-fitted clusterings of the training episodes: [(fit_pos, held_pos, c_fit, L_held)]."""
    ne, nb, d = Ztr.shape
    out = []
    for held in inner_splits(ne, fold):
        fit = np.setdiff1d(np.arange(ne), held)
        a = Ztr[fit].reshape(-1, d).astype(np.float64)
        b = Ztr[held].reshape(-1, d).astype(np.float64)
        ca, _, _, Lb = fitter(a, b, seed)
        out.append((fit, held, ca.reshape(len(fit), nb), Lb.reshape(len(held), nb, K)))
    return out


def decoder(Ztr, Zte, fold, seed, kind):
    """Full-training clustering + cross-fitted inner clusterings of one decoder kind ('km' | 'gmm')."""
    fitter = kmeans_logits if kind == 'km' else gmm_logits
    ne, nb, d = Ztr.shape
    a = Ztr.reshape(-1, d).astype(np.float64)
    b = Zte.reshape(-1, d).astype(np.float64)
    ca, cb, La, Lb = fitter(a, b, seed)
    out = dict(c_tr=ca.reshape(ne, nb), c_te=cb.reshape(len(Zte), nb), L_tr=La, L_te=Lb, K=K,
               inner=inner_fits(Ztr, fold, seed, fitter))
    if kind == 'km':
        out['inner_val'] = val_fit(Ztr, fold, seed, fitter)
    return out


def val_fit(Ztr, fold, seed, fitter):
    """One split whose held part is CEBRA's own validation episodes (df.val_split: the 12 training episodes used
    only for early stopping, never for a gradient step), so the calibration bins are out-of-sample for the encoder
    as well as for the clustering: [(fit_pos, val_pos, c_fit, L_val)]."""
    ne, nb, d = Ztr.shape
    fit, va = df.val_split(ne, fold)
    ca, _, _, Lb = fitter(Ztr[fit].reshape(-1, d).astype(np.float64), Ztr[va].reshape(-1, d).astype(np.float64), seed)
    return [(fit, va, ca.reshape(len(fit), nb), Lb.reshape(len(va), nb, K))]


# ================================================================ label-free confidences
def margin(L):
    """Distance to the second-nearest minus the nearest centroid, from logits -d^2 (n, K)."""
    d = np.sqrt(np.maximum(-np.asarray(L, np.float64), 0.0))
    s = np.sort(d, 1)
    return s[:, 1] - s[:, 0]


def stability(C, w=STAB_W):
    """(n_ep, nb) clusters -> (n_ep * nb,) share of the +-w neighbouring bins (inside the episode) with the same
    cluster."""
    C = np.asarray(C)
    ne, nb = C.shape
    same = np.zeros((ne, nb))
    cnt = np.zeros((ne, nb))
    for k in range(1, w + 1):
        eq = (C[:, k:] == C[:, :-k]).astype(float)
        same[:, k:] += eq
        same[:, :-k] += eq
        cnt[:, k:] += 1
        cnt[:, :-k] += 1
    return (same / np.maximum(cnt, 1)).ravel()


def align(c_ref, c_other, K=K):
    """Map (length K) of c_other's clusters onto c_ref's, maximising their co-occurrence (Hungarian); clusters
    left over keep their best match."""
    from scipy.optimize import linear_sum_assignment
    M = np.zeros((K, K))
    np.add.at(M, (np.asarray(c_other).ravel(), np.asarray(c_ref).ravel()), 1.0)
    r, c = linear_sum_assignment(-M)
    mp = M.argmax(1)
    mp[r] = c
    return mp


def seed_agreement(ctr, cte, me):
    """ctr, cte: lists over seeds of training / held-out clusters of one fold. Share of the seeds whose aligned
    held-out cluster equals seed `me`'s (alignment on the training bins only)."""
    ref = np.asarray(cte[me]).ravel()
    agree = np.zeros(ref.shape)
    for s in range(len(ctr)):
        if s == me:
            agree += 1
            continue
        mp = align(ctr[me], ctr[s])
        agree += (mp[np.asarray(cte[s]).ravel()] == ref)
    return agree / len(ctr)


def mean_rank(confs):
    """Mean of the normalised (0, 1] average ranks of several confidences."""
    from scipy.stats import rankdata
    return np.mean([rankdata(c) / len(c) for c in confs], 0)


def label_free_confidences(hard_te_L, c_te, agree):
    m = margin(hard_te_L)
    st = stability(c_te)
    return dict(margin=m, seed=agree, stab=st, meanrank=mean_rank([m, agree, st]))


# ================================================================ units
def unit_name(ds, rung, cfg, seed, fold):
    return f'{ds}_{rung}_{cfg}_s{seed}_f{fold}'


def unit_path(*a):
    return OUT / 'units' / f'{unit_name(*a)}.json'


def label_free_fold(ds, rung, cfg, fold, threads=1, logp=None, with_gmm=True):
    """All label-free work of one fold: latents of the 3 seeds, decoders, confidences. No labels."""
    lat, dec, timing = {}, {}, {}
    for s in SEEDS:
        t0 = time.time()
        Ztr, Zte, info, source = get_latents(ds, rung, cfg, s, fold, threads)
        t1 = time.time()
        d = dict(km=decoder(Ztr, Zte, fold, rng_seed(s, fold), 'km'))
        if with_gmm:
            d['gmm'] = decoder(Ztr, Zte, fold, rng_seed(s, fold), 'gmm')
        lat[s] = (Ztr, Zte, info, source)
        dec[s] = d
        timing[s] = dict(latent_s=t1 - t0, cluster_s=time.time() - t1)
        if logp is not None and source == 'fitted':
            df.log_to(logp, f'    fitted {unit_name(ds, rung, cfg, s, fold)} in {t1 - t0:.0f} s')
    ctr = [dec[s]['km']['c_tr'] for s in SEEDS]
    cte = [dec[s]['km']['c_te'] for s in SEEDS]
    conf = {s: label_free_confidences(dec[s]['km']['L_te'], dec[s]['km']['c_te'], seed_agreement(ctr, cte, i))
            for i, s in enumerate(SEEDS)}
    return lat, dec, conf, timing


def do_fold(ds, rung, cfg, fold, threads=1, logp=None):
    from scripts import w7_ladder as L
    from scripts import w6_label_free_score as sc
    t0 = time.time()
    L.use_dataset(ds)
    r = r_of(rung)
    sc.set_bins(r)
    lat, dec, conf, timing = label_free_fold(ds, rung, cfg, fold, threads, logp)
    tr, te = split(fold)
    specs = df.load_specs()
    for s in SEEDS:
        t1 = time.time()
        d = dec[s]
        decs = {k: dict(inner=v['inner'], c_tr=v['c_tr'], L_te=v['L_te'], K=K) for k, v in d.items()}
        decs['km_val'] = dict(decs['km'], inner=d['km']['inner_val'])
        res = sc.calibration_scores(decs, (d['km']['c_tr'], d['km']['c_te'], K), conf[s], tr, te, specs,
                                    seed=rng_seed(s, fold), r=r)       # labels only inside the scorer
        Ztr, Zte, info, source = lat[s]
        check = dict(source=source)
        if source != 'T16 cache':
            check['t17_val_maxdiff'] = t17_check(ds, rung, cfg, s, fold, Ztr)
        ref = (T18_UNITS / f'{ds}_cebra_o10_{cfg}_s{s}_f{fold}.json') if rung == 'r1' else None
        if ref is not None and ref.exists():
            check['t18_kmeans16_bacc'] = json.loads(ref.read_text())['rows']['kmeans16']['bacc']
        rec = dict(ds=ds, rung=rung, cfg=cfg, seed=s, fold=fold, nb=int(Ztr.shape[1]), n_te_bins=int(Zte.shape[0] * Zte.shape[1]),
                   fit={k: v for k, v in info.items() if k not in ('es_curve', 'curve', 'ridge_alpha_hist')},
                   check=check, scores=res, latent_s=timing[s]['latent_s'], cluster_s=timing[s]['cluster_s'],
                   score_s=time.time() - t1, fold_wall_s=time.time() - t0, maxrss_mb=df.rss_mb(), threads=threads)
        p = unit_path(ds, rung, cfg, s, fold)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(f'.{os.getpid()}.tmp')
        tmp.write_text(json.dumps(rec, indent=1, default=float))
        os.replace(tmp, p)
        if logp is not None:
            pk = res['prob']['km']
            df.log_to(logp, f'  {unit_name(ds, rung, cfg, s, fold)} ({source}): hard {res["hard"]["bacc"]:.3f}'
                            f' [T18 {check.get("t18_kmeans16_bacc", float("nan")):.3f}], km bacc {pk["bacc"]:.3f}'
                            f' ECE {pk["ece"]:.3f} AUROC {pk["auroc"]:.3f} cov {pk["conformal"]["coverage"]:.3f}'
                            f' T {pk["T"]:.3g}; margin AUROC {res["lf"]["margin"]["auroc"]:.3f}')
    return ds, rung, cfg, fold


# ================================================================ jobs / runner
def jobs_for(name):
    ds, rung = DATASETS[name]
    return [(ds, rung, c, f) for c in CFGS for f in FOLDS]


def job_done(j):
    return all(unit_path(*j[:3], s, j[3]).exists() for s in SEEDS)


def _run_job(j, threads, logp):
    import warnings
    warnings.filterwarnings('ignore')
    t0 = time.time()
    if job_done(j):
        return j, 0.0, None
    try:
        do_fold(*j, threads=threads, logp=logp)
        return j, time.time() - t0, None
    except Exception:                                            # noqa: BLE001
        import traceback
        return j, time.time() - t0, traceback.format_exc()[-2500:]


def _worker_init(threads):
    """df._worker_init without requiring torch (the control rung needs no fit)."""
    for v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[v] = str(threads)
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(threads)
    except ImportError:
        pass
    try:
        import torch
        torch.set_num_threads(threads)
    except ImportError:
        pass


def run(a):
    logp = OUT / 'run_log.txt'
    J = []
    for n in a.jobs.split(','):
        J += [j for j in jobs_for(n) if not job_done(j)]
    df.log_to(logp, f'== run {a.jobs}: {len(J)} fold jobs to do, {a.workers} workers x {a.threads} threads '
                    f'(pid {os.getpid()})')
    t0 = time.time()
    nerr = 0
    if a.workers == 1:
        _worker_init(a.threads)
        for j in J:
            _, dt, err = _run_job(j, a.threads, logp)
            if err:
                nerr += 1
                df.log_to(logp, f'  ERROR {j}: {err}')
    else:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor, as_completed
        ctx = mp.get_context('spawn')
        with ProcessPoolExecutor(a.workers, mp_context=ctx, initializer=_worker_init,
                                 initargs=(a.threads,)) as ex:
            futs = [ex.submit(_run_job, j, a.threads, logp) for j in J]
            for fu in as_completed(futs):
                j, dt, err = fu.result()
                if err:
                    nerr += 1
                    df.log_to(logp, f'  ERROR {j}: {err}')
                else:
                    df.log_to(logp, f'  done {j} in {dt:.0f} s')
    df.log_to(logp, f'== done {a.jobs} ({nerr} errors, wall {time.time() - t0:.0f} s)')
    with open(OUT / 'wall.csv', 'a') as fh:
        fh.write(f'{a.jobs},{len(J)},{a.workers},{time.time() - t0:.1f},{time.strftime("%Y-%m-%d %H:%M:%S")}\n')


def main():
    if sys.argv[1:2] == ['summary']:
        from scripts import w8_calibration_summary as su
        su.summary()
        return
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['run'])
    ap.add_argument('--jobs', default='control,fresh,r4,r5,r6')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--threads', type=int, default=1)
    run(ap.parse_args())


if __name__ == '__main__':
    main()
