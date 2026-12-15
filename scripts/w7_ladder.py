#!/usr/bin/env python
"""W7 T17: the observation ladder (brief progress/week5/team/T17_observation_ladder_brief.md, write-up
progress/week7/ladder.md). Extends scripts/w6_decoder_fixes.py (T16): same front end, CEBRA loop, VAE,
PCA, clustering and scorer; only the rung transforms, the dataset switch and the job lists are new.

Everything in this module is label-free (no function reads labels/ or takes a label argument), except
ceiling_fold(), the supervised biGRU ceiling, which gets its labels from the scorer
(scripts/w6_label_free_score.py, still the only reader of labels/).

Datasets   'control' = the frozen W5 control (results/w5/hidden_state/dataset/, read-only);
           'fresh'   = the 120 fresh episodes of Part A (results/w7/fresh/, scripts/w5_hidden_state.py
                       --profile fresh: words seeds 82000 + k, state seeds 83000 + k).
Rungs (signals derived from the spike counts per 50 ms bin of the full-track neurons = brain minus the
153-neuron decoder mask; every transform is fixed before any scoring and uses no labels)
  r1        all active neurons (the T16 'full' input; r1nh = the no-hop-1 track)
  r2d<j>    1 % of the neurons, random draw j (0-4) from the wiring's active full-track neurons (the
            rung-1 population; same draw seed for both wirings)
  r3d<j>    0.1 % of the neurons, as r2
  r4        pooled: spike sum per region; regions = N_PARCEL k-means parcels of the soma positions of
            all full-track neurons (the metadata has no neuropil column, and its super-classes give
            only ~10 groups in the brain; see the write-up)
  r5c<n>s<snr>  EEG-like: n channels (8, 16, 32) at Fibonacci points of a sphere around the brain
            (centre = median soma position, radius = EEG_R_SCALE x the 99th percentile soma distance);
            channel = sum over neurons of counts / max(r, EEG_RMIN)^2 (r in um), plus white noise of
            SD = SD(channel) / sqrt(SNR) (SNR as a power ratio; SD over all bins of the wiring);
            noise seed EEG_NOISE_SEED + 100 n + snr (the same for both wirings)
  r6        blood-flow: the r4 parcel signals summed into ultrasound-sized voxels (VOXEL_UM, by parcel
            centroid), convolved with a gamma hemodynamic kernel peaking at HRF_PEAK_S (causal; the
            history before t = 0 is the episode's mean of its first 0.5 s), averaged over 0.5 s windows
            -> 8 samples per episode. Each sample is scored against the majority 50 ms label of its
            window (scorer set_bins(10)).
Signal type: r1-r4 are counts (T16 front: sqrt, >= 5 training spikes, z-score); r5-r6 are continuous
(z-score only; the VAE decodes them with a unit-variance Gaussian instead of a Poisson). Known-input
removal (T16 ridge) is applied after each rung's transform; for r6 the known design is convolved with
the same kernel and resampled the same way, with R6_LAGS lags of 0.5 s instead of 6 x 50 ms.
Methods (locked in the brief)
  primary   CEBRA-ES (T16 'final + ES': episode_bg sampler, early stopping on validation InfoNCE every
            250 its, patience 2000, max 10000) + k-means K 4 (T16 kmeans4); output dim per rung by T16's
            rule (dims 3/8/16/32 on 3 seeds x 5 folds of the real wiring; validation InfoNCE within one
            SD of the best -> highest run-to-run consistency). r6: receptive-field-1 network
            (offset1-model) and time offset 1 sample (0.5 s), since an episode has only 8 samples.
  secondary VAE (T16 final, z 4) + kmeans4; PCA (parallel analysis, capped at the signal count) +
            kmeans4; CEBRA-ES + cp4 (T16 change-point decoder; tau range and penalty scaled to the
            episode length: (4, 76) and ln 80 for 80 bins as in T16, (1, 7) and ln 8 for r6).
  ceilings  latent linear probe (scorer probe_cv, inner-CV C) on every unit; supervised biGRU (T11
            pipeline, scripts/w5_hidden_state_ceiling.py run_fold 'gru_bi') per rung / draw and wiring.
Usage
  python scripts/w7_ladder.py run --jobs <group>[,<group>] [--workers 4]   (resumable)
  python scripts/w7_ladder.py summary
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
from scripts import w5_hidden_state as h  # noqa: E402
from scripts import w6_decoder_fixes as df  # noqa: E402

OUT = ROOT / 'results' / 'w7' / 'ladder'
FIG = ROOT / 'results' / 'figures' / 'w7' / 'ladder'
CACHE = Path(os.environ.get('W7_CACHE', Path.home() / 'w7_ladder_cache'))
T16_LAT = ROOT / 'results' / 'w6' / 'decoder_fixes' / 'cache' / 'latents'     # T16 CEBRA / VAE latents (mount)
T16_PCA = df.CACHE / 'latents'                                                 # T16 PCA latents (local)
META = ROOT / 'data' / 'malecns' / 'malecns_traced_meta.parquet'
ANNOT = ROOT / 'data' / 'malecns' / 'body-annotations-male-cns-v1.0-minconf-0.5.feather'

SEEDS = (0, 1, 2)
FOLDS = range(5)
CFGS = ('calib', 'shuffle')
N_DRAWS = 5
SUB_FRAC = {'r2': 0.01, 'r3': 0.001}
SUB_SEED0 = 17000
N_PARCEL, PARCEL_SEED = 64, 17100
EEG_CH = (8, 16, 32)
EEG_SNR = (1, 3, 10)
EEG_R_SCALE, EEG_RMIN = 1.1, 20.0
EEG_NOISE_SEED = 17200
VOXEL_UM = (100.0, 100.0, 300.0)          # fUS-like: 100 um in plane, 300 um elevation (z)
HRF_PEAK_S, HRF_SHAPE, HRF_LEN_S = 1.5, 6.0, 6.0
BF_WIN = 10                               # 50 ms bins per 0.5 s blood-flow sample
R6_LAGS = 2
CEBRA_DIMS = df.CEBRA_DIMS_SWEEP          # (3, 8, 16, 32)
VAE_Z = 4                                 # T16 final VAE (z selected by validation NLL in T16)
UM_PER_VOX = 8e-3                         # maleCNS coordinates are 8 nm voxels


# ================================================================ datasets
def use_dataset(ds):
    """Point the loaders (scripts/w5_hidden_state.py profile, bl.DS) and the scorer cache at a dataset."""
    from scripts import w6_label_free_score as sc
    if ds not in ('control', 'fresh'):
        raise ValueError(ds)
    h.use_profile(ds)
    if bl.DS != h.OUT:
        bl.DS = h.OUT
        sc.reset()
    return bl.DS


# ================================================================ rung transforms (label-free)
def rung_kind(rung):
    if rung in ('r1', 'r1nh'):
        return 'all'
    if rung[:2] in SUB_FRAC:
        return 'sub'
    if rung == 'r4':
        return 'pool'
    if rung.startswith('r5'):
        return 'eeg'
    if rung == 'r6':
        return 'bold'
    raise ValueError(rung)


def eeg_params(rung):
    """'r5c16s3' -> (16, 3)."""
    c, s = rung[3:].split('s')
    return int(c), float(s)


def signal_type(rung):
    return 'cont' if rung_kind(rung) in ('eeg', 'bold') else 'counts'


def n_bins(rung):
    return bl.NB // BF_WIN if rung == 'r6' else bl.NB


def subsample(pool_ids, frac, draw, seed0=SUB_SEED0, tag=0):
    """Random neurons (sorted ids) of pool_ids: round(frac * len) of them (at least 1); fixed seed."""
    pool_ids = np.asarray(pool_ids)
    n = max(1, int(round(frac * len(pool_ids))))
    rng = np.random.default_rng(seed0 + 100 * tag + draw)
    return np.sort(rng.choice(pool_ids, n, replace=False))


def kmeans_np(P, K, seed, n_iter=100):
    """Plain Lloyd k-means with k-means++ seeding (numpy only, deterministic for a seed)."""
    rng = np.random.default_rng(seed)
    P = np.asarray(P, np.float64)
    C = [P[rng.integers(len(P))]]
    d2 = ((P - C[0]) ** 2).sum(1)
    for _ in range(1, K):
        C.append(P[rng.choice(len(P), p=d2 / d2.sum())])
        d2 = np.minimum(d2, ((P - C[-1]) ** 2).sum(1))
    C = np.array(C)
    lab = None
    for _ in range(n_iter):
        D = ((P[:, None, :] - C[None]) ** 2).sum(-1)
        new = D.argmin(1)
        if lab is not None and (new == lab).all():
            break
        lab = new
        C = np.array([P[lab == k].mean(0) if (lab == k).any() else C[k] for k in range(K)])
    return lab, C


def pool(X, groups, n_groups):
    """(ne, nb, n) -> (ne, nb, n_groups): sum of the columns of each group (groups: id per column)."""
    G = np.zeros((X.shape[2], n_groups), np.float32)
    G[np.arange(X.shape[2]), np.asarray(groups)] = 1.0
    return np.asarray(X, np.float32) @ G


def fibonacci_sphere(n, centre, radius):
    """n points spread evenly on a sphere (golden-angle spiral)."""
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    th = np.pi * (1 + 5 ** 0.5) * i
    u = np.c_[np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)]
    return np.asarray(centre, float) + radius * u


def eeg_weights(pos, elec, rmin=EEG_RMIN):
    """(n_neurons, n_ch) 1 / r^2 weights, r = max(|pos - electrode|, rmin) in um."""
    r = np.sqrt(((np.asarray(pos)[:, None, :] - np.asarray(elec)[None]) ** 2).sum(-1))
    return (1.0 / np.maximum(r, rmin) ** 2).astype(np.float64)


def add_noise(S, snr, seed):
    """White noise per channel with SD = SD(channel over all bins) / sqrt(snr). Returns (S + noise, sd)."""
    S = np.asarray(S, np.float64)
    sd = S.reshape(-1, S.shape[2]).std(0) / np.sqrt(snr)
    rng = np.random.default_rng(seed)
    return (S + rng.normal(0, 1, S.shape) * sd).astype(np.float32), sd


def hrf_kernel(bin_s=bl.BIN_S, peak=HRF_PEAK_S, shape=HRF_SHAPE, length=HRF_LEN_S):
    """Gamma kernel t^(a-1) exp(-t / theta), peak (a - 1) theta = peak; sums to 1."""
    theta = peak / (shape - 1)
    t = np.arange(int(round(length / bin_s))) * bin_s
    k = t ** (shape - 1) * np.exp(-t / theta)
    return k / k.sum()


def hemo(S, kernel, pre_bins=BF_WIN):
    """Causal convolution per episode and signal; before t = 0 the signal is held at its mean over the
    first pre_bins bins (steady state)."""
    S = np.asarray(S, np.float64)
    ne, nb, n = S.shape
    L = len(kernel)
    pre = np.repeat(S[:, :pre_bins].mean(1, keepdims=True), L, 1)
    Z = np.concatenate([pre, S], 1)
    out = np.zeros_like(S)
    for j in range(L):
        out += kernel[j] * Z[:, L - j:L - j + nb]
    return out


def resample(S, r=BF_WIN):
    """Mean over consecutive windows of r bins: (ne, nb, n) -> (ne, nb // r, n)."""
    ne, nb, n = S.shape
    return np.asarray(S)[:, :nb // r * r].reshape(ne, nb // r, r, n).mean(2)


def voxel_ids(xyz, size=VOXEL_UM):
    """Voxel index (compact, 0..n-1) of points on a grid of the given size, and the voxel keys."""
    q = np.floor((np.asarray(xyz) - np.asarray(xyz).min(0)) / np.asarray(size)).astype(int)
    keys, ids = np.unique(q, axis=0, return_inverse=True)
    return ids.ravel(), keys


# ---------------------------------------------------------------- anatomy (metadata, fixed)
_GEO = {}


def neuron_positions():
    """(n_model_neurons, 3) soma positions in um (body annotations somaLocation, 8 nm voxels); missing
    ones get the median of their type, else of their super-class, else the overall median. Also
    returns the 'imputed' flag."""
    if 'pos' in _GEO:
        return _GEO['pos'], _GEO['imp']
    import pandas as pd
    p = CACHE / 'geo' / 'positions.npz'
    if p.exists():
        with np.load(p) as z:
            _GEO['pos'], _GEO['imp'] = z['pos'], z['imp']
        return _GEO['pos'], _GEO['imp']
    m = pd.read_parquet(META)
    a = pd.read_feather(ANNOT, columns=['bodyId', 'somaLocation'])
    j = m[['bodyId', 'type', 'superclass']].merge(a, on='bodyId', how='left')
    P = np.array([np.asarray(x, float) if x is not None and not isinstance(x, float) else [np.nan] * 3
                  for x in j.somaLocation], float) * UM_PER_VOX
    imp = ~np.isfinite(P[:, 0])
    for col in ('type', 'superclass'):
        miss = ~np.isfinite(P[:, 0])
        if not miss.any():
            break
        med = pd.DataFrame(P).groupby(j[col].to_numpy()).median()
        for k in np.flatnonzero(miss):
            g = j[col].iloc[k]
            if isinstance(g, str) and g in med.index and np.isfinite(med.loc[g].to_numpy()).all():
                P[k] = med.loc[g].to_numpy()
    miss = ~np.isfinite(P[:, 0])
    P[miss] = np.nanmedian(P, 0)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez(p, pos=P, imp=imp)
    _GEO['pos'], _GEO['imp'] = P, imp
    return P, imp


def full_track_ids():
    """Model neuron ids of the full track (brain minus the decoder mask), sorted."""
    if 'full' not in _GEO:
        from scripts import w6_label_free as lf
        ts = lf.load_tracks(['calib'], ['full'])
        _GEO['full'] = np.asarray(ts['calib'][0]['full'])
    return _GEO['full']


def geometry():
    """Parcels of the full-track neurons, EEG electrodes, parcel voxels; written to OUT/geometry.json."""
    if 'parcel' in _GEO:
        return _GEO['geo']
    pos, imp = neuron_positions()
    ids = full_track_ids()
    P = pos[ids]
    lab, C = kmeans_np(P, N_PARCEL, PARCEL_SEED)
    parcel = -np.ones(len(pos), np.int64)
    parcel[ids] = lab
    centre = np.median(P, 0)
    rad = EEG_R_SCALE * np.percentile(np.sqrt(((P - centre) ** 2).sum(1)), 99)
    elec = {n: fibonacci_sphere(n, centre, rad) for n in EEG_CH}
    vox, keys = voxel_ids(C)
    geo = dict(n_parcel=N_PARCEL, parcel_seed=PARCEL_SEED, parcel_sizes=np.bincount(lab, minlength=N_PARCEL).tolist(),
               parcel_centroids_um=C.round(1).tolist(), sphere_centre_um=centre.round(1).tolist(),
               sphere_radius_um=float(rad), electrodes_um={str(n): e.round(1).tolist() for n, e in elec.items()},
               eeg_rmin_um=EEG_RMIN, voxel_um=list(VOXEL_UM), n_voxels=int(vox.max() + 1),
               parcel_voxel=vox.tolist(), voxel_keys=keys.tolist(), n_full=int(len(ids)),
               n_pos_imputed=int(imp[ids].sum()), hrf=dict(peak_s=HRF_PEAK_S, shape=HRF_SHAPE, length_s=HRF_LEN_S),
               noise_seed=f'{EEG_NOISE_SEED} + 100 n_ch + snr', sub_seed=f'{SUB_SEED0} + 100 rung + draw')
    _GEO.update(parcel=parcel, elec=elec, vox=vox, geo=geo)
    OUT.mkdir(parents=True, exist_ok=True)
    gp = OUT / 'geometry.json'
    if not gp.exists():
        gp.write_text(json.dumps(geo, indent=1))
    return geo


# ---------------------------------------------------------------- inputs per rung
def counts(ds, cfg, track='full'):
    """(N_EP, 80, n_active) spike counts of the track's active neurons and their model ids (cached)."""
    use_dataset(ds)
    p = CACHE / 'X' / f'{ds}_{cfg}_{track}.npy'
    pi = CACHE / 'X' / f'{ds}_{cfg}_{track}_ids.npy'
    if not (p.exists() and pi.exists()):
        from scripts import w6_label_free as lf
        ts = lf.load_tracks([cfg], [track])
        sets, mask, n = ts[cfg]
        X, ids = _load_counts(cfg, sets[track], mask, n)
        p.parent.mkdir(parents=True, exist_ok=True)
        for q, a in ((pi, ids), (p, X)):
            tmp = q.with_suffix(f'.{os.getpid()}.tmp.npy')
            np.save(tmp, a)
            os.replace(tmp, q)
    return np.load(p, mmap_mode='r'), np.load(pi)


def _load_counts(cfg, inp_idx, mask, n):
    """As scripts/w5_three_arm_decode.inputs (arm A), also returning the model ids of the columns."""
    col = -np.ones(n, np.int64)
    col[inp_idx] = np.arange(len(inp_idx))
    eps = []
    for k in range(bl.N_EP):
        with np.load(h.act_path(k, cfg)) as d:
            t, i = d['t'], d['i']
        if np.isin(i, mask).any():
            raise RuntimeError(f'ep{k:03d}_{cfg}: decoder-mask neurons in the activity file')
        c = col[i.astype(np.int64)]
        ok = c >= 0
        eps.append((np.minimum(t[ok] // int(round(bl.BIN_S / bl.STEP)), bl.NB - 1), c[ok]))
    active = np.unique(np.concatenate([c for _, c in eps]))
    pos = -np.ones(len(inp_idx), np.int64)
    pos[active] = np.arange(len(active))
    X = np.zeros((bl.N_EP, bl.NB, len(active)), np.float32)
    for k, (b, c) in enumerate(eps):
        np.add.at(X[k], (b, pos[c]), 1.0)
    return X, np.asarray(inp_idx)[active]


def sub_ids(ds, cfg, rung):
    """Neuron ids of a subsampling rung draw: 1 % / 0.1 % of the wiring's active full-track neurons (the
    rung-1 population; the same draw seed for both wirings)."""
    return subsample(counts(ds, cfg)[1], SUB_FRAC[rung[:2]], int(rung.split('d')[1]), tag=int(rung[1]))


_XR = {}


def rung_X(ds, cfg, rung):
    """(N_EP, nb, n_signals) inputs of a rung (cached in memory and on the local disk) and an info dict."""
    key = (ds, cfg, rung)
    if key in _XR:
        return _XR[key]
    kind = rung_kind(rung)
    p = CACHE / 'rungs' / f'{ds}_{cfg}_{rung}.npz'
    if kind == 'all':
        X, ids = counts(ds, cfg, 'no_hop1' if rung == 'r1nh' else 'full')
        info = dict(n_signals=int(X.shape[2]))
    elif p.exists():
        with np.load(p) as z:
            X, info = z['X'], json.loads(str(z['info']))
    else:
        Xa, ids = counts(ds, cfg)
        Xa = np.asarray(Xa)
        if kind == 'sub':
            sel = sub_ids(ds, cfg, rung)
            cols = np.flatnonzero(np.isin(ids, sel))
            X = Xa[:, :, cols]
            info = dict(n_drawn=int(len(sel)), n_active_drawn=int(len(cols)), drawn_ids=sel.tolist())
        else:
            geometry()
            if kind in ('pool', 'bold'):
                X = pool(Xa, _GEO['parcel'][ids], N_PARCEL)
                info = dict(n_parcel=N_PARCEL)
                if kind == 'bold':
                    V = pool(X, _GEO['vox'], int(_GEO['vox'].max() + 1))
                    X = resample(hemo(V, hrf_kernel())).astype(np.float32)
                    info = dict(n_voxels=int(V.shape[2]))
            else:
                n, snr = eeg_params(rung)
                pos, _ = neuron_positions()
                S = Xa @ eeg_weights(pos[ids], _GEO['elec'][n]).astype(np.float32)
                X, sd = add_noise(S, snr, EEG_NOISE_SEED + 100 * n + int(snr))
                info = dict(n_ch=n, snr=snr, noise_sd=sd.tolist(), signal_sd=(sd * np.sqrt(snr)).tolist())
        info['n_signals'] = int(X.shape[2])
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(f'.{os.getpid()}.tmp.npz')
        np.savez_compressed(tmp, X=X.astype(np.float32), info=json.dumps(info))
        os.replace(tmp, p)
    _XR.clear()
    _XR[key] = (X, info)
    return X, info


def design(rung, specs):
    """Known-input design of a rung: T16's known_design (80 bins); for r6 the word / modality columns at
    lag 0 are convolved with the hemodynamic kernel (no stimulus before t = 0), resampled like the
    signals, and given R6_LAGS causal lags of one sample; bg_hz last."""
    if rung != 'r6':
        return df.known_design(specs)[0]
    D0 = df.known_design(specs, lags=1)[0].astype(np.float64)
    k = hrf_kernel()
    ne, nb, p = D0.shape
    C = np.zeros((ne, nb, p - 1))
    for j in range(len(k)):
        if j < nb:
            C[:, j:] += k[j] * D0[:, :nb - j, :p - 1]
    R = resample(C)
    nr = R.shape[1]
    out = np.zeros((ne, nr, (p - 1) * R6_LAGS + 1), np.float32)
    for l in range(R6_LAGS):
        out[:, l:, l * (p - 1):(l + 1) * (p - 1)] = R[:, :nr - l]
    out[:, :, -1] = D0[:, :nr, -1]
    return out


# ================================================================ methods
def spec_for(method, rung):
    """Latent spec (T16 LATENT_SPECS form) of a method on a rung."""
    cont = signal_type(rung) == 'cont'
    extra = dict(prep='z') if cont else {}
    if method.startswith('cebra'):
        d = int(method.split('_d')[1])
        s = dict(df.LATENT_SPECS[f'cebra_v4_d{d}_es' if d == 32 else f'cebra_v4_d{d}'], early_stop=df.ES_PATIENCE,
                 **extra)
        if rung == 'r6':
            s['arch'] = df.CEBRA_ARCH_1
        return s
    if method == 'vae':
        return dict(df.LATENT_SPECS[f'vae_v2_z{VAE_Z}'], **extra, **(dict(lik='gauss') if cont else {}))
    if method == 'pca':
        return dict(df.LATENT_SPECS['pca_pa'], **extra)
    raise ValueError(method)


def t16_latent(method, rung, cfg, seed, fold):
    """The identical T16 unit (same data, spec, seed and fold) for r1 / r1nh on the control, if cached."""
    track = {'r1': 'full', 'r1nh': 'no_hop1'}.get(rung)
    if track is None:
        return None
    name = {'cebra_d32': 'cebra_v4_d32_es', 'vae': f'vae_v2_z{VAE_Z}', 'pca': 'pca_pa'}.get(method)
    if name is None:
        return None
    base = T16_PCA if method == 'pca' else T16_LAT
    p = base / f'{name}_{cfg}_{track}_s{seed}_f{fold}.npz'
    return p if p.exists() else None


def cp_params(nb):
    """Change-point range and penalty for nb bins: T16's (4, 76) and ln 80 at 80 bins."""
    lo = max(1, int(round(4 * nb / 80)))
    return (lo, nb - lo), float(np.log(nb))


def ladder_suite(Ztr, Zte, seed, with_cp):
    """Label-free clusterings: kmeans4 (T16 / T15 kind, the primary) and, for CEBRA, gmm4 + cp4."""
    from scripts import w6_label_free as lf
    out, info = {}, {}
    t0 = time.time()
    c = lf.cluster(Ztr, Zte, 'kmeans', 4, seed)
    out['kmeans4'] = (c[0], c[1], 4)
    info['kmeans_s'] = time.time() - t0
    if with_cp:
        t0 = time.time()
        ntr, nte, nb = len(Ztr), len(Zte), Ztr.shape[1]
        Wtr, Wte = df.whiten(Ztr, Zte)
        a, b = Wtr.reshape(-1, Wtr.shape[2]), Wte.reshape(-1, Wte.shape[2])
        m = df.gmm_fit(a, 4, seed)
        tau, pen = cp_params(nb)
        out['gmm4'] = (m.predict(a).reshape(ntr, nb), m.predict(b).reshape(nte, nb), 4)
        ctr, _ = df.changepoint_decode(df.gmm_component_ll(m, a).reshape(ntr, nb, 4), tau, pen)
        cte, sw = df.changepoint_decode(df.gmm_component_ll(m, b).reshape(nte, nb, 4), tau, pen)
        out['cp4'] = (ctr, cte, 4)
        info.update(cp4_frac_switch_test=float((sw >= 0).mean()), cp_tau=list(tau), cp_pen=pen,
                    gmm_s=time.time() - t0)
    return out, info


def fit_rung_latents(method, rung, X, D, bg, tr, te, fold, seed, threads=1):
    """Label-free: rung signals, known inputs and the split -> Ztr, Zte, info (T16 fit_latents2)."""
    return df.fit_latents2(spec_for(method, rung), X, D, bg, tr, te, fold, seed, threads)


# ================================================================ units
def unit_name(ds, rung, cfg, method, seed, fold):
    return f'{ds}_{rung}_{cfg}_{method}_s{seed}_f{fold}'


def unit_path(*a):
    return OUT / 'units' / f'{unit_name(*a)}.json'


def latent_path(*a):
    return CACHE / 'latents' / f'{unit_name(*a)}.npz'


def val_latent_path(*a):
    return OUT / 'val_latents' / f'{unit_name(*a)}.npz'


def ceil_path(ds, rung, cfg, fold):
    return OUT / 'ceiling' / f'{ds}_{rung}_{cfg}_gru_bi_f{fold}.json'


def split(fold):
    folds = bl.folds(np.arange(bl.N_EP), bl.N_FOLD, bl.SEED)
    te = folds[fold]
    return np.setdiff1d(np.arange(bl.N_EP), te), te


def _slim(info):
    """Drop the long training curves from a fit record (the ES curve is kept)."""
    return {k: v for k, v in info.items() if k not in ('curve', 'ridge_alpha_hist')}


def do_unit(ds, rung, cfg, method, seed, fold, threads=1, logp=None):
    from scripts import w6_label_free_score as sc
    use_dataset(ds)
    sc.set_bins(BF_WIN if rung == 'r6' else 1)
    tr, te = split(fold)
    rng_seed = bl.SEED + 1000 * seed + fold                     # T16's convention
    specs = df.load_specs()
    D = design(rung, specs)
    bg = df.bg_of(specs)
    key = (ds, rung, cfg, method, seed, fold)
    lp = latent_path(*key)
    t0 = time.time()
    reuse = t16_latent(method, rung, cfg, seed, fold) if ds == 'control' else None
    src = lp if lp.exists() else reuse
    if src is not None:
        with np.load(src, allow_pickle=False) as z:
            Ztr, Zte = z['Ztr'].astype(np.float32), z['Zte'].astype(np.float32)
            info = json.loads(str(z['info']))
        fresh = False
        info['source'] = 'T16 cache' if src == reuse else 'W7 cache'
    else:
        X, xinfo = rung_X(ds, cfg, rung)
        Ztr, Zte, info = fit_rung_latents(method, rung, np.asarray(X), D, bg, tr, te, fold, rng_seed, threads)
        info.update(xinfo={k: v for k, v in xinfo.items() if k != 'drawn_ids'}, fit_wall_s=time.time() - t0,
                    fit_maxrss_mb=df.rss_mb(), threads=threads, rng_seed=rng_seed)
        info = _slim(info)
        fresh = True
        lp.parent.mkdir(parents=True, exist_ok=True)
        tmp = lp.with_suffix(f'.{os.getpid()}.tmp.npz')
        np.savez_compressed(tmp, Ztr=Ztr.astype(np.float16), Zte=Zte.astype(np.float16),
                            info=json.dumps(info, default=float))
        os.replace(tmp, lp)
    if method.startswith('cebra') and cfg == 'calib':           # validation latents for the consistency rule
        vp = val_latent_path(*key)
        if not vp.exists():
            _, va = df.val_split(len(tr), fold)
            vp.parent.mkdir(parents=True, exist_ok=True)
            tmp = vp.with_suffix(f'.{os.getpid()}.tmp.npz')
            np.savez_compressed(tmp, Zva=Ztr[va].astype(np.float16), val=np.float64(info.get('val_infonce', np.nan)))
            os.replace(tmp, vp)
    t1 = time.time()
    cl, cinfo = ladder_suite(Ztr, Zte, rng_seed, method.startswith('cebra'))
    cinfo['cluster_wall_s'] = time.time() - t1
    rows = sc.score_all(cl, tr, te, specs)                       # labels only inside the scorer
    probe = sc.probe_cv(Ztr, Zte, tr, te, rng_seed)
    rec = dict(ds=ds, rung=rung, cfg=cfg, method=method, seed=seed, fold=fold, fit=info, cluster=cinfo, rows=rows,
               probe=probe, fresh_fit=fresh, maxrss_mb=df.rss_mb(), unit_wall_s=time.time() - t0, threads=threads,
               nb=int(Ztr.shape[1]))
    sp = unit_path(*key)
    sp.parent.mkdir(parents=True, exist_ok=True)
    tmp = sp.with_suffix(f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(rec, indent=1, default=float))
    os.replace(tmp, sp)
    if logp is not None:
        df.log_to(logp, f'  {unit_name(*key)}: fit {info.get("fit_s", 0):.0f} s{"" if fresh else " (" + info["source"] + ")"}'
                        f', kmeans4 {rows["kmeans4"]["bacc"]:.3f}, probe {probe["bacc"]:.3f}, '
                        f'val {info.get("val_infonce", info.get("val_nll"))}, {rec["unit_wall_s"]:.0f} s, '
                        f'rss {df.rss_mb():.0f} MB')
    return rec


# ---------------------------------------------------------------- supervised ceiling (labels from the scorer)
def _cont_prep(X, tr, te, front):
    """Ceiling front end for continuous rungs: z-score ('full') or z-score + whitened PCs ('pca', at most
    bl.K_PC), training episodes only; as ceiling.prep without the sqrt and the spike filter."""
    from sklearn.decomposition import PCA
    Ftr, Fte, _, _ = df.zprep(X, tr, te)
    if front == 'pca':
        a, b = Ftr.reshape(-1, Ftr.shape[2]), Fte.reshape(-1, Fte.shape[2])
        p = PCA(n_components=min(bl.K_PC, a.shape[1]), svd_solver='full', random_state=bl.SEED).fit(a)
        a, b = p.transform(a), p.transform(b)
        s = a.std(0)
        s[s == 0] = 1.0
        Ftr, Fte = (a / s).reshape(len(tr), X.shape[1], -1), (b / s).reshape(len(te), X.shape[1], -1)
    return Ftr.astype(np.float32), Fte.astype(np.float32)


def ceiling_fold(ds, rung, cfg, fold, threads=1, logp=None):
    """Supervised biGRU (T11 pipeline: scripts/w5_hidden_state_ceiling.py run_fold('gru_bi'), its 4-point
    grid and early stopping) on the rung signals. Labels: the scorer's state_labels_binned()."""
    import torch
    from scripts import w5_hidden_state_ceiling as cz
    from scripts import w6_label_free_score as sc
    torch.set_num_threads(threads)
    use_dataset(ds)
    sc.set_bins(BF_WIN if rung == 'r6' else 1)
    y = sc.state_labels_binned().astype(np.int64)
    X, xinfo = rung_X(ds, cfg, rung)
    X = np.asarray(X)
    tr, te = split(fold)
    t0 = time.time()
    lines = []
    orig = cz.prep
    if signal_type(rung) == 'cont':
        cz.prep = _cont_prep
    try:
        prob, info = cz.run_fold('gru_bi', X, y, fold, te, lines.append)
    finally:
        cz.prep = orig
    pred = prob.argmax(-1)
    rec, conf = sc.recall_confusion(y[te], pred)
    out = dict(ds=ds, rung=rung, cfg=cfg, fold=fold, model='gru_bi', bacc=cz.bacc(y[te], pred), recall=rec,
               confusion=conf, info=info, wall_s=time.time() - t0, threads=threads, n_signals=xinfo['n_signals'])
    p = ceil_path(ds, rung, cfg, fold)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(out, indent=1, default=float))
    os.replace(tmp, p)
    if logp is not None:
        df.log_to(logp, f'  ceiling gru_bi {ds}/{rung}/{cfg} f{fold}: bacc {out["bacc"]:.3f} ({out["wall_s"]:.0f} s)')
    return out


# ================================================================ label-free dimension selection per rung
def sel_path(ds, rung):
    return OUT / 'selection' / f'{ds}_{rung}.json'


def sweep_complete(ds, rung):
    return all(unit_path(ds, rung, 'calib', f'cebra_d{d}', s, f).exists()
               for d in CEBRA_DIMS for s in SEEDS for f in FOLDS)


def select_dim(ds, rung):
    """T16's rule on the real-wiring sweep (validation InfoNCE and consistency only, no labels)."""
    p = sel_path(ds, rung)
    if p.exists():
        return json.loads(p.read_text())['selected']
    if not sweep_complete(ds, rung):
        return None
    recs = []
    for d in CEBRA_DIMS:
        for f in FOLDS:
            Zs, vals = [], []
            for s in SEEDS:
                with np.load(val_latent_path(ds, rung, 'calib', f'cebra_d{d}', s, f)) as z:
                    Zs.append(z['Zva'].astype(np.float64))
                    vals.append(float(z['val']))
            cons = df.consistency(Zs)
            recs += [dict(size=d, seed=s, fold=f, val=v, consistency=cons) for s, v in zip(SEEDS, vals)]
    sel = df.select_size(recs, 'cebra')
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(dict(ds=ds, rung=rung, **sel, recs=recs), indent=1, default=float))
    return sel['selected']


def dim_for(ds, rung):
    """Selected CEBRA dim: r1nh uses r1's (as T16 used the full-track choice for no-hop-1)."""
    return select_dim(ds, 'r1' if rung == 'r1nh' else rung)


# ================================================================ job lists
def ladder_rungs(cut=None):
    """Part B rungs (control dataset). cut: set of applied cuts ('r3draws', 'snr1')."""
    cut = cut or set()
    r = ['r1']
    r += [f'r2d{j}' for j in range(N_DRAWS)]
    r += [f'r3d{j}' for j in range(3 if 'r3draws' in cut else N_DRAWS)]
    r += ['r4']
    r += [f'r5c{n}s{s}' for n in EEG_CH for s in EEG_SNR if not ('snr1' in cut and s == 1)]
    r += ['r6']
    return r


SECONDARY_ONLY = ('r1', 'r4', 'r5c32s3', 'r6')               # cut 3 of the brief


def cuts():
    p = OUT / 'cuts.json'
    return set(json.loads(p.read_text())['cuts']) if p.exists() else set()


def jobs_for(name):
    """-> list of ('unit', ds, rung, cfg, method, seed, fold) / ('ceil', ds, rung, cfg, fold) /
    ('cebra_sel', ds, rung, cfg, seed, fold): the last kind is resolved to the selected dim at run time."""
    J = []

    def units(ds, rung, cfgs=CFGS, methods=('vae', 'pca'), seeds=SEEDS, folds=FOLDS):
        return [('unit', ds, rung, c, m, s, f) for m in methods for c in cfgs for s in seeds for f in folds]

    def sweep(ds, rung, seeds=SEEDS, folds=FOLDS):
        return [('unit', ds, rung, 'calib', f'cebra_d{d}', s, f) for d in CEBRA_DIMS for s in seeds for f in folds]

    def sel(ds, rung, cfgs=CFGS, seeds=SEEDS, folds=FOLDS):
        return [('cebra_sel', ds, rung, c, s, f) for c in cfgs for s in seeds for f in folds]

    def ceil(ds, rung):
        return [('ceil', ds, rung, c, f) for c in CFGS for f in FOLDS]
    if name == 'partA':
        J += sweep('fresh', 'r1') + sel('fresh', 'r1') + units('fresh', 'r1') + ceil('fresh', 'r1')
    elif name == 'time1':            # one fold per rung (seed 0, fold 0, real wiring), for the projection
        for rung in ('r2d0', 'r3d0', 'r4', 'r5c32s3', 'r6'):
            J += [('unit', 'control', rung, 'calib', m, 0, 0) for m in ('cebra_d8', 'cebra_d32', 'vae', 'pca')]
            J += [('ceil', 'control', rung, 'calib', 0)]
    elif name == 'partB':
        c = cuts()
        for rung in ladder_rungs(c):
            J += sweep('control', rung) + sel('control', rung)
            if 'secondary' not in c or rung in SECONDARY_ONLY:
                J += units('control', rung)
            J += ceil('control', rung) if rung != 'r1' else []
        J += sel('control', 'r1nh') + units('control', 'r1nh')
    else:
        raise ValueError(name)
    return J


def resolve(j):
    """A 'cebra_sel' job -> the unit job at the selected dim (None while the sweep is not finished)."""
    if j[0] != 'cebra_sel':
        return j
    _, ds, rung, cfg, s, f = j
    d = dim_for(ds, rung)
    return None if d is None else ('unit', ds, rung, cfg, f'cebra_d{d}', s, f)


def job_done(j):
    if j[0] == 'unit':
        return unit_path(*j[1:]).exists()
    if j[0] == 'ceil':
        return ceil_path(*j[1:]).exists()
    r = resolve(j)
    return r is not None and job_done(r)


def _run_job(j, threads, logp):
    import warnings
    warnings.filterwarnings('ignore')
    t0 = time.time()
    try:
        if j[0] == 'unit':
            do_unit(*j[1:], threads=threads, logp=logp)
        elif j[0] == 'ceil':
            ceiling_fold(*j[1:], threads=threads, logp=logp)
        return j, time.time() - t0, None
    except Exception:                                            # noqa: BLE001
        import traceback
        return j, time.time() - t0, traceback.format_exc()[-2500:]


def run(a):
    """Dynamic scheduler: runs every pending job; 'cebra_sel' jobs are released as soon as their rung's
    sweep is complete and the dim is selected."""
    logp = OUT / 'run_log.txt'
    names = a.jobs.split(',')
    allj = [j for n in names for j in jobs_for(n)]
    seen, J = set(), []
    for j in allj:
        if j not in seen:
            seen.add(j)
            J.append(j)
    J = [j for j in J if not job_done(j)]
    df.log_to(logp, f'== run {a.jobs}: {len(J)} jobs to do, {a.workers} workers x {a.threads} threads '
                    f'(pid {os.getpid()})')
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
    ready = [resolve(j) for j in J if resolve(j) is not None]
    held = [j for j in J if resolve(j) is None]
    submitted, logged = set(), set()
    nerr = 0
    ctx = mp.get_context('spawn')
    with ProcessPoolExecutor(a.workers, mp_context=ctx, initializer=df._worker_init, initargs=(a.threads,)) as ex:
        futs = set()

        def submit(js):
            for j in js:
                if j not in submitted and not job_done(j):
                    submitted.add(j)
                    futs.add(ex.submit(_run_job, j, a.threads, logp))
        submit(ready)
        while futs:
            done, _ = wait(futs, return_when=FIRST_COMPLETED)
            for fu in done:
                futs.discard(fu)
                j, dt, err = fu.result()
                if err:
                    nerr += 1
                    df.log_to(logp, f'  ERROR {j}: {err}')
            still = []
            for j in held:
                r = resolve(j)
                if r is None:
                    still.append(j)
                else:
                    if (j[1], j[2]) not in logged:
                        logged.add((j[1], j[2]))
                        df.log_to(logp, f'  selection {j[1]}/{j[2]}: CEBRA {r[4]} (label-free rule)')
                    submit([r])
            held = still
    if held:
        df.log_to(logp, f'  {len(held)} held jobs never released (sweep incomplete)')
    df.log_to(logp, f'== done {a.jobs} ({nerr} errors)')


def main():
    if sys.argv[1:2] == ['summary']:
        from scripts import w7_ladder_summary as su
        su.summary()
        return
    if sys.argv[1:2] == ['geometry']:
        print(json.dumps({k: v for k, v in geometry().items() if 'um' not in k or 'voxel' in k}, indent=1)[:3000])
        return
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['run'])
    ap.add_argument('--jobs', required=True)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--threads', type=int, default=1)
    run(ap.parse_args())


if __name__ == '__main__':
    main()
