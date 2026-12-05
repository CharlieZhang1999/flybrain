"""W5 T14 R2: unit tests of the graded (threshold-linear rate) model, sim/graded.py. No data needed."""
import numpy as np
import pytest
from scipy import sparse

from sim import graded as gr

torch = pytest.importorskip('torch')


def _model(W, g=1.0, b=0.0, dtype=torch.float64, **kw):
    return gr.Graded(sparse.csr_matrix(W), g, b, dtype=dtype, **kw)


def test_fixed_knobs():
    assert gr.TAU == 0.020 and gr.THETA == 0.0 and gr.R_MAX == 200.0 and gr.DT == 1e-3
    assert gr.ALPHA == 0.9 and gr.RHO_REAL == 0.516 and gr.BIN_S == 0.05 and gr.B_TARGET_HZ == 2.0
    assert gr.gain() == pytest.approx(0.9 / 0.516)


def test_a_relaxation_w0():
    """(a) W = 0, constant u: v relaxes to b + u with time constant tau (Euler, dt = 1 ms)."""
    n, b = 5, 2.0
    u = np.array([0.0, 1.0, 5.0, 20.0, 100.0])
    M = _model(np.zeros((n, n)), g=1.7, b=b)
    T = 0.2
    out = M.run([(0.0, T, np.array([i]), float(u[i])) for i in range(n) if u[i]], T, v_init=np.zeros(n), bin_s=0.001)
    rates = out['rates']                      # r(t) = v(t) at steps t = 0..199 (theta 0, below r_max)
    k = np.arange(rates.shape[0])
    euler = (b + u)[None, :] * (1 - (1 - gr.DT / gr.TAU) ** k)[:, None]
    np.testing.assert_allclose(rates, euler, rtol=1e-6, atol=1e-9)    # rates are stored as float32
    analytic = (b + u)[None, :] * (1 - np.exp(-k * gr.DT / gr.TAU))[:, None]
    np.testing.assert_allclose(rates, analytic, atol=0.03 * (b + u).max())    # Euler vs exp: O(dt / tau)
    # time constant: at t = tau, 1 - 1/e of the way (within the Euler error)
    j = int(round(gr.TAU / gr.DT))
    np.testing.assert_allclose(rates[j] / (b + u), 1 - np.exp(-1), atol=0.01)
    # the end state is b + u
    np.testing.assert_allclose(out['v_end'], b + u, rtol=1e-4)
    # from a steady start nothing moves
    out2 = M.run([(0.0, T, np.array([i]), float(u[i])) for i in range(n) if u[i]], T, v_init='steady')
    np.testing.assert_allclose(out2['v_end'], b + u, atol=1e-9)


def test_b_clip():
    """(b) r is clipped to [0, r_max]."""
    v = np.array([-50.0, -1e-9, 0.0, 0.5, 199.9, 200.0, 250.0, 1e6])
    r = gr.rate(v)
    np.testing.assert_array_equal(r, [0, 0, 0, 0.5, 199.9, 200, 200, 200])
    rt = gr.rate(torch.as_tensor(v))
    np.testing.assert_array_equal(rt.numpy(), r)
    # in a run: a neuron driven to 500 Hz sits at r_max (flagged), a strongly inhibited one at 0
    W = np.zeros((3, 3)); W[2, 0] = -10.0
    M = _model(W, g=1.0, b=1.0)
    out = M.run([(0.0, 0.3, np.array([0]), 500.0)], 0.3, v_init='rest')
    assert out['rates'].max() <= gr.R_MAX and out['rates'].min() >= 0
    assert out['rates'][-1, 0] == gr.R_MAX and out['at_max'][-1, 0] and not out['at_max'][:, 1:].any()
    assert out['rates'][-1, 2] == 0.0


def test_c_seeded():
    """(c) the same seed gives identical output (dynamics, Poisson readout, spike arrays)."""
    rng = np.random.default_rng(0)
    n = 60
    W = sparse.random(n, n, density=0.1, random_state=1, data_rvs=lambda k: rng.normal(0, 1, k)).toarray()
    rho = np.abs(np.linalg.eigvals(W)).max()
    blocks = [(0.0, 0.5, np.arange(10), 30.0), (0.2, 0.4, np.arange(5, 20), 100.0)]

    def once(seed):
        M = gr.Graded(sparse.csr_matrix(W), 0.9 / rho, 2.0)
        o = M.run(blocks, 0.5)
        c = gr.poisson_counts(o['rates'], gr.BIN_S, seed)
        return o, c, gr.counts_to_ti(c, 500)
    a, b_, c_ = once(7), once(7), once(8)
    np.testing.assert_array_equal(a[0]['rates'], b_[0]['rates'])
    np.testing.assert_array_equal(a[1], b_[1])
    np.testing.assert_array_equal(a[2][0], b_[2][0]); np.testing.assert_array_equal(a[2][1], b_[2][1])
    assert not np.array_equal(a[1], c_[1])
    # spike arrays bin back to the counts with the T11 50 ms binning (t // 500)
    t, i = a[2]
    back = np.zeros_like(a[1]); np.add.at(back, (t // 500, i), 1)
    np.testing.assert_array_equal(back, a[1])


@pytest.mark.parametrize('seed', [0, 1, 2])
def test_d_steady_state_matches_linear_solve(seed):
    """(d) small random signed W, alpha < 1: the simulated steady state matches the linear solve on the
    active set (and the fixed-point solver gives the same state)."""
    rng = np.random.default_rng(seed)
    n = 80
    W = (rng.random((n, n)) < 0.1) * rng.normal(0, 1, (n, n))
    rho = np.abs(np.linalg.eigvals(W)).max()
    g, b = 0.9 / rho, 2.0
    u = np.zeros(n); u[:10] = rng.uniform(20, 150, 10)
    M = gr.Graded(sparse.csr_matrix(W), g, b, dtype=torch.float64)
    blocks = [(0.0, 3.0, np.array([i]), float(u[i])) for i in range(10)]
    out = M.run(blocks, 3.0, v_init='rest')          # 150 tau of Euler dynamics
    v_sim = out['v_end']
    v_lin, A, S = gr.linear_steady_state_active(W, g, b, u, v_sim)
    assert A.sum() > 10 and (~A).sum() > 0          # both active and silent neurons
    np.testing.assert_allclose(v_sim, v_lin, atol=1e-6)
    # silent neurons are really below threshold, active ones inside (0, r_max): self-consistent
    assert (v_lin[~A & ~S] <= gr.THETA + 1e-9).all() and ((v_lin[A] > 0) & (v_lin[A] < gr.R_MAX)).all()
    v_fp, it, res = M.steady_state(u)
    assert res < 1e-6
    np.testing.assert_allclose(v_fp, v_lin, atol=1e-5)


def test_schedule_matches_lif_step_rule():
    """Block edges use round(t / dt) and [s0, s1), as sim/lif_torch; overlapping blocks add."""
    sch = gr.block_schedule([(0.0, 0.0104, np.array([0]), 10.0), (0.005, 0.02, np.array([0, 1]), 5.0)], 3, 30)
    edges = [(a, c) for a, c, _ in sch]
    assert edges == [(0, 5), (5, 10), (10, 20), (20, 30)]
    np.testing.assert_array_equal(sch[1][2], [15.0, 5.0, 0.0])
    np.testing.assert_array_equal(sch[3][2], [0.0, 0.0, 0.0])
