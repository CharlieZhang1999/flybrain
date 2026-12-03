"""W5 T13: the opt-in membrane noise (noise_sigma) in sim/lif_torch and sim/lif_torch_fast.

N1  noise off = control, bit for bit:
    - noise_sigma=0.0 (explicit) == the default call, counts and t/i records, both simulators,
      rng='numpy' and 'torch', with every option on (gap + APL + presyn + blocks);
    - with noise off, lif_torch (float64, rng='numpy') still equals the untouched NumPy simulator
      sim/lif_numpy spike for spike (the Week 4 parity, which pins the control code path);
    - no noise key in the returned state when noise is off.
N2  noise on is seeded and reproducible:
    - the same trial run twice gives identical spikes; a different seed gives different spikes;
      noise changes the spikes; the noise is identical across wirings (same draws: with W = 0 and
      W = the synthetic W, every neuron's first spike under noise alone is the same until synaptic
      input arrives, checked via the noise-only trajectory);
    - fast == reference with noise on (same draws from the same generator);
    - resume with noise: split run == single run (the noise generator state is saved);
    - stationary SD of v with the threshold disabled and no input is within 10 % of sigma
      (both simulators, sigma = 2 and 4 mV).
"""
import numpy as np
import pytest
import torch
from scipy import sparse

from sim import lif_numpy, lif_torch, lif_torch_fast
from sim.lif_numpy import P
from synth import make_network, params

KW = dict(device='cpu', dtype=torch.float64, record=True)
CAPS = dict(spike_cap=64, syn_cap=2048)
T_RUN = 0.2
SIMS = {'ref': lif_torch.run_trial, 'fast': lambda *a, **k: lif_torch_fast.run_trial(*a, **k, **CAPS)}


@pytest.fixture(scope='module')
def net():
    return make_network()


def _blocks(net):
    s = net['sens']
    return [(0.0, 0.12, s[:12], 200.0), (0.06, 0.2, s[8:], 250.0)]


def _all(net, seed=3):
    return net['W_ps'], [], dict(params=params(T_RUN), seed=seed, blocks=_blocks(net), gap=net['gap'],
                                 apl=net['apl'], presyn=net['presyn'])


def _eq(a, b):
    np.testing.assert_array_equal(np.asarray(a['counts']), np.asarray(b['counts']))
    np.testing.assert_array_equal(a['t'], b['t'])
    np.testing.assert_array_equal(a['i'], b['i'])


@pytest.mark.parametrize('sim', ['ref', 'fast'])
@pytest.mark.parametrize('rng', ['numpy', 'torch'])
def test_noise_off_is_default(net, sim, rng):
    W, exc, kw = _all(net)
    a = SIMS[sim](W, exc, rng=rng, **kw, **KW)
    b = SIMS[sim](W, exc, rng=rng, noise_sigma=0.0, **kw, **KW)
    assert int(np.asarray(a['counts']).sum()) > 200
    _eq(a, b)


def test_noise_off_matches_numpy_simulator(net):
    W, exc, kw = _all(net)
    c_np = np.asarray(lif_numpy.run_trial(W, exc, **kw))
    c_t = np.asarray(lif_torch.run_trial(W, exc, rng='numpy', noise_sigma=0.0, device='cpu',
                                         dtype=torch.float64, **kw))
    assert int(c_np.sum()) > 200
    np.testing.assert_array_equal(c_np, c_t)


@pytest.mark.parametrize('sim', ['ref', 'fast'])
def test_noise_off_state_has_no_noise_key(net, sim):
    W, exc, kw = _all(net)
    out = SIMS[sim](W, exc, rng='torch', return_state=True, **kw, **KW)
    assert 'n_gen' not in out['state']


@pytest.mark.parametrize('sim', ['ref', 'fast'])
def test_noise_reproducible(net, sim):
    W, exc, kw = _all(net)
    a = SIMS[sim](W, exc, rng='torch', noise_sigma=3e-3, **kw, **KW)
    b = SIMS[sim](W, exc, rng='torch', noise_sigma=3e-3, **kw, **KW)
    _eq(a, b)
    off = SIMS[sim](W, exc, rng='torch', **kw, **KW)
    assert not np.array_equal(np.asarray(a['counts']), np.asarray(off['counts']))
    W2, exc2, kw2 = _all(net, seed=4)
    c = SIMS[sim](W2, exc2, rng='torch', noise_sigma=3e-3, **kw2, **KW)
    assert not np.array_equal(np.asarray(a['counts']), np.asarray(c['counts']))


def test_noise_fast_equals_reference(net):
    W, exc, kw = _all(net)
    for rng in ('numpy', 'torch'):
        a = lif_torch.run_trial(W, exc, rng=rng, noise_sigma=3e-3, **kw, **KW)
        b = SIMS['fast'](W, exc, rng=rng, noise_sigma=3e-3, **kw, **KW)
        assert b['fallback'] is False
        _eq(a, b)


@pytest.mark.parametrize('sim', ['ref', 'fast'])
def test_noise_resume(net, sim):
    W, exc, kw = _all(net)
    one = SIMS[sim](W, exc, rng='torch', noise_sigma=3e-3, **kw, **KW)
    p1 = dict(kw['params'], t_run=0.1)
    a = SIMS[sim](W, exc, rng='torch', noise_sigma=3e-3, return_state=True, **dict(kw, params=p1), **KW)
    assert 'n_gen' in a['state']
    b = SIMS[sim](W, exc, rng='torch', noise_sigma=3e-3, state=a['state'], **kw, **KW)
    np.testing.assert_array_equal(np.asarray(one['counts']), np.asarray(b['counts']))
    np.testing.assert_array_equal(one['t'], np.concatenate([a['t'], b['t']]))
    np.testing.assert_array_equal(one['i'], np.concatenate([a['i'], b['i']]))


def test_noise_same_across_wiring():
    """The noise draws do not depend on W: with the threshold disabled and no input, v is the same
    for an empty and a dense W (no spikes, so W never acts) and differs only through the seed."""
    n = 500
    p = dict(P, t_run=0.05, v_th=np.inf)
    Wd = sparse.random(n, n, density=0.05, random_state=1, format='csc') * P['w_syn']
    v = []
    for W in (sparse.csc_matrix((n, n)), Wd):
        out = lif_torch.run_trial(W, [], params=p, seed=11, noise_sigma=3e-3, device='cpu',
                                  dtype=torch.float64, rng='torch', return_state=True)
        v.append(out['state']['v'].numpy())
    np.testing.assert_array_equal(v[0], v[1])


@pytest.mark.parametrize('sim', ['ref', 'fast'])
@pytest.mark.parametrize('sigma', [2e-3, 4e-3])
def test_noise_stationary_sd(sim, sigma):
    """Threshold disabled, no input: after 10 membrane time constants the SD of v across 20,000
    neurons is within 10 % of sigma (expected sigma x 1.0025 with the exact decay)."""
    n = 20000
    p = dict(P, t_run=0.2, v_th=np.inf)
    W = sparse.csc_matrix((n, n))
    run = lif_torch.run_trial if sim == 'ref' else lif_torch_fast.run_trial
    out = run(W, [], params=p, seed=5, noise_sigma=sigma, device='cpu', dtype=torch.float64,
              rng='torch', return_state=True)
    v = out['state']['v'].numpy()
    sd = float(np.std(v - P['v_0']))
    assert abs(sd / sigma - 1) < 0.10, (sd, sigma)
    assert abs(float(np.mean(v - P['v_0']))) < 0.05 * sigma
    assert int(np.asarray(out['counts']).sum()) == 0
