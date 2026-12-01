"""T12 gain sweep: sim.cns.scale_weights (G1), reach-episode design, selection helpers (no data/)."""
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse

from sim.cns import scale_weights

DATA = Path(__file__).resolve().parents[1] / 'data' / 'malecns' / 'malecns_traced_meta.parquet'


def synth(seed=0, n=50):
    rng = np.random.default_rng(seed)
    W = sparse.random(n, n, density=0.1, random_state=seed, format='csc') * 1e-3
    W.data *= np.where(rng.random(W.nnz) < 0.3, -1, 1)
    apl = dict(kc_idx=np.arange(5), w_kc=rng.random(5) * 1e-3, k=0.1, tau=0.01)
    ps = dict(idx=np.arange(3), Wp=sparse.random(3, n, density=0.2, random_state=seed + 1, format='csc'),
              tauA=0.01, tauB=0.1, K=0.05)
    return W, apl, ps


def test_weight_scale_one_is_identity():
    W, apl, ps = synth()
    W1, apl1, ps1 = scale_weights(W, apl, ps, 1.0)
    assert W1 is W and apl1 is apl and ps1 is ps          # same objects: bit-identical by construction


@pytest.mark.parametrize('g', [1.25, 1.5, 2.0])
def test_weight_scale_multiplies_every_synapse(g):
    W, apl, ps = synth()
    Wd, wkc, Wpd = W.toarray().copy(), apl['w_kc'].copy(), ps['Wp'].toarray().copy()
    Wg, aplg, psg = scale_weights(W, apl, ps, g)
    assert np.array_equal(Wg.toarray(), Wd * g)
    assert np.array_equal(aplg['w_kc'], wkc * g) and aplg['k'] == apl['k'] and aplg['tau'] == apl['tau']
    assert np.array_equal(psg['Wp'].toarray(), Wpd * g) and psg['K'] == ps['K']
    assert np.array_equal(W.toarray(), Wd) and np.array_equal(apl['w_kc'], wkc)   # inputs untouched
    assert np.array_equal(np.sign(Wg.toarray()), np.sign(Wd))


@pytest.mark.parametrize('g', [0.0, -1.0, float('nan')])
def test_weight_scale_rejects_bad_gain(g):
    with pytest.raises(ValueError):
        scale_weights(*synth(), g)


def test_reach_episode_design():
    from scripts import w5_gain_sweep as gs
    assert gs.N_REACH == 24 and gs.GAINS == (1.0, 1.25, 1.5, 1.75, 2.0)
    seeds = set()
    for s in gs.REACH_STATES:
        eps = gs.reach_eps(s)
        assert len(eps) == 8
        order = []
        for e in eps:
            sp, segs = gs.spec_segs('reach', e)
            assert sp['words'] == [] and sp['T'] == 4.0 and sp['bg_scheme']['name'] == 'class_v2'
            assert [g['state'] for g in segs].count('baseline') == 1 and len(segs) == 2
            a = gs.state_seg(e)
            assert segs[a]['state'] == s and segs[a]['level_hz'] == gs.h.LEVEL_HZ[s]
            order.append(a)
            seeds.add(sp['seed'])
            assert gs.reach_spec(e) == sp                      # fixed: same spec at every gain / wiring
        assert order == [1, 0] * 4                             # baseline first, then alternated
    assert len(seeds) == 24


def test_bh_and_hop_rows():
    from scripts import w5_gain_sweep as gs
    q = gs.bh(np.array([0.01, 0.04, 0.03, 0.5]))
    assert np.allclose(q, [0.04, 0.16 / 3, 0.16 / 3, 0.5])
    assert gs.hop_row(np.array([0, 1, 2, 3, 4, 7, 10 ** 6])).tolist() == [-1, 0, 1, 2, 3, 3, 4]


@pytest.mark.skipif(not DATA.exists(), reason='needs data/malecns')
def test_cns_model_weight_scale_one_bit_identical():
    from sim.cns import cns_model, W4_CALIB
    a = cns_model('cns', 'calib', verbose=False, **W4_CALIB)
    b = cns_model('cns', 'calib', verbose=False, weight_scale=1.0, **W4_CALIB)
    for x, y in ((a['W'], b['W']), (a['presyn']['Wp'], b['presyn']['Wp'])):
        assert np.array_equal(x.indptr, y.indptr) and np.array_equal(x.indices, y.indices)
        assert np.array_equal(x.data, y.data)
    assert np.array_equal(a['apl']['w_kc'], b['apl']['w_kc'])
    assert a['info'].keys() == b['info'].keys() and 'weight_scale' not in b['info']
