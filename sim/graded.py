"""Week 5 T14: graded (threshold-linear rate) model on the control's W.

Brief: progress/week5/team/T14_graded_model_brief.md (all knobs fixed there).

Per neuron i, Euler step dt (1 ms):
    tau dv_i/dt = -v_i + b + g * sum_j W_ij r_j + u_i(t),    r_i = min(max(v_i - theta, 0), r_max)
v and r are in Hz. W is the control's W (post x pre, signed, the sim.cns calibration, volts per
spike); g = alpha / rho makes g W dimensionless. u_i(t) is the sum of the rates (Hz) of every input
block (t_on, t_off, idx, rate_hz) that covers neuron i at step t, the same block list the spiking
control gets (stimuli.mixtures.to_blocks + stimuli.states.state_blocks); step t is inside a block when
round(t_on / dt) <= t < round(t_off / dt), as in sim/lif_torch.

Only W enters the model (the brief's equation): the rate APL, the presynaptic inhibition of sensory
terminals and the gap junctions of the spiking control are not part of it.

Step order (step t, t = 0 .. nsteps-1): r(t) from v(t); record r(t); v(t+1) = v(t) + dt/tau *
(-v(t) + b + g W r(t) + u(t)).

Readout: per neuron and bin (50 ms), the mean of r over the bin's steps; Poisson spike counts with that
mean x bin length, from numpy default_rng(seed) (poisson_counts).

No dependence on sim/lif_torch*; sim.cns is not imported here.
"""
import warnings

import numpy as np

TAU = 0.020        # s, the control's membrane time constant
THETA = 0.0        # Hz, soft threshold
R_MAX = 200.0      # Hz, ceiling (the stability check's 200 Hz)
DT = 1e-3          # s
BIN_S = 0.05       # s, readout bin
ALPHA = 0.9
RHO_REAL = 0.516   # spectral radius of the real W (T12, results/w5/gain_sweep/linear/rho.json: 0.51598)
B_TARGET_HZ = 2.0  # resting-rate target of the b rule


def rate(v, theta=THETA, r_max=R_MAX):
    """r = min(max(v - theta, 0), r_max) (numpy or torch)."""
    try:
        import torch
        if isinstance(v, torch.Tensor):
            return torch.clamp(v - theta, 0.0, r_max)
    except ImportError:            # pragma: no cover
        pass
    return np.clip(v - theta, 0.0, r_max)


def gain(alpha=ALPHA, rho=RHO_REAL):
    return float(alpha) / float(rho)


def block_schedule(blocks, n, nsteps, dt=DT):
    """Piecewise-constant input: list of (s0, s1, u) with u (n,) float64 in Hz on steps [s0, s1).
    Covers [0, nsteps); u is recomputed from scratch on every piece (no running sums)."""
    edges = {0, nsteps}
    bl = []
    for b0, b1, ix, r in blocks or []:
        s0, s1 = int(round(b0 / dt)), int(round(b1 / dt))
        s0, s1 = max(s0, 0), min(s1, nsteps)
        if s1 <= s0 or r == 0:
            continue
        bl.append((s0, s1, np.asarray(ix, np.int64), float(r)))
        edges.update((s0, s1))
    e = sorted(edges)
    out = []
    for a, c in zip(e[:-1], e[1:]):
        u = np.zeros(n)
        for s0, s1, ix, r in bl:
            if s0 <= a < s1:
                np.add.at(u, ix, r)
        out.append((a, c, u))
    return out


class Graded:
    """The graded model on one W. device 'cpu'; dtype torch.float32 (default) or float64."""

    def __init__(self, W, g, b, tau=TAU, theta=THETA, r_max=R_MAX, dt=DT, dtype=None, threads=None):
        import torch
        if threads:
            torch.set_num_threads(int(threads))
        self.torch = torch
        self.dtype = dtype or torch.float32
        self.n = W.shape[0]
        self.g, self.b, self.tau, self.theta, self.r_max, self.dt = float(g), float(b), float(tau), float(theta), \
            float(r_max), float(dt)
        warnings.filterwarnings('ignore', message='Sparse (invariant|CSR)')
        C = W.tocsr()
        C.sort_indices()
        # g folded into the matrix: gW r in one product
        self.A = torch.sparse_csr_tensor(torch.as_tensor(C.indptr.astype(np.int64)),
                                         torch.as_tensor(C.indices.astype(np.int64)),
                                         torch.as_tensor(C.data.astype(np.float64) * self.g, dtype=self.dtype),
                                         size=C.shape)

    def _t(self, x):
        return self.torch.as_tensor(np.asarray(x, np.float64), dtype=self.dtype)

    def r(self, v):
        return rate(v, self.theta, self.r_max)

    def drive(self, v, u):
        """b + g W r(v) + u (torch)."""
        return self.b + self.torch.mv(self.A, self.r(v)) + u

    def steady_state(self, u, v0=None, tol=None, max_iter=3000, omega=1.0):
        """Fixed point v = b + g W r(v) + u by damped iteration v <- (1-omega) v + omega drive(v).
        Returns (v numpy float64, n_iter, max |v_new - v| at the end). Stops when max |dv| < tol (Hz);
        tol defaults to 1e-9 in float64 and 1e-4 in float32 (float32 spacing at 200 Hz is 1.5e-5).
        If the undamped iteration does not settle, it restarts once with omega = 0.5."""
        if tol is None:
            tol = 1e-9 if self.dtype == self.torch.float64 else 1e-4
        torch = self.torch
        ut = self._t(u)
        v = self._t(np.full(self.n, self.b) + u if v0 is None else v0)
        d = float('inf')
        for k in range(1, max_iter + 1):
            vn = (1 - omega) * v + omega * self.drive(v, ut)
            d = float(torch.max(torch.abs(vn - v)))
            v = vn
            if d < tol:
                return v.double().numpy(), k, d
            if not np.isfinite(d):
                break
        if omega == 1.0:
            return self.steady_state(u, v0, tol, max_iter, omega=0.5)
        return v.double().numpy(), max_iter, d

    def run(self, blocks, T, v_init='steady', bin_s=BIN_S, ss_tol=None):
        """Simulate [0, T). v_init: 'steady' (fixed point for the t = 0 input), 'rest' (v = b) or an array.
        Returns dict(rates (n_bins, n) float32 mean r per bin, at_max (n_bins, n) bool: r reached r_max
        on any step of the bin, v_end, ss_iter, ss_resid)."""
        torch = self.torch
        nsteps = int(round(T / self.dt))
        bsteps = int(round(bin_s / self.dt))
        nb = -(-nsteps // bsteps)
        sched = block_schedule(blocks, self.n, nsteps, self.dt)
        info = {}
        if isinstance(v_init, str) and v_init == 'steady':
            v0, it, res = self.steady_state(sched[0][2], tol=ss_tol)
            info.update(ss_iter=it, ss_resid=res)
        elif isinstance(v_init, str) and v_init == 'rest':
            v0 = np.full(self.n, self.b)
        else:
            v0 = np.asarray(v_init, np.float64)
        v = self._t(v0)
        acc = torch.zeros((nb, self.n), dtype=torch.float64)
        atm = torch.zeros((nb, self.n), dtype=torch.bool)
        cnt = np.zeros(nb)
        k = self.dt / self.tau
        for s0, s1, u in sched:
            ut = self._t(u) + self.b
            for t in range(s0, s1):
                r = self.r(v)
                j = t // bsteps
                acc[j] += r
                atm[j] |= r >= self.r_max
                cnt[j] += 1
                v = v + k * (ut + torch.mv(self.A, r) - v)
        rates = (acc / torch.as_tensor(cnt)[:, None]).float().numpy()
        return dict(rates=rates, at_max=atm.numpy(), v_end=v.double().numpy(), **info)


def poisson_counts(rates, bin_s, seed):
    """Poisson spike counts per bin from mean rates (n_bins, n) [Hz]; numpy default_rng(seed)."""
    rng = np.random.default_rng(int(seed))
    lam = np.asarray(rates, np.float64) * float(bin_s)
    return rng.poisson(lam).astype(np.int32)


def counts_to_ti(counts, bin_steps):
    """Counts (n_bins, n) -> spike arrays (t, i), int32, sorted by bin then neuron; every spike of a bin at
    its first step t = bin * bin_steps (bin_steps in the control's 0.1 ms steps: 500 for 50 ms), so the
    T11 50 ms binning (t // 500) gives back exactly the counts."""
    b, i = np.nonzero(counts)
    c = counts[b, i]
    return (np.repeat(b * bin_steps, c).astype(np.int32), np.repeat(i, c).astype(np.int32))


def linear_steady_state_active(W, g, b, u, v, theta=THETA, r_max=R_MAX):
    """Linear solve on the active set of a candidate steady state v (for checks; dense, small W only).
    Active A: theta < v < theta + r_max; saturated S: v >= theta + r_max. Solves
    (I - g W_AA) v_A = b + u_A - g W_AA theta + g W_AS r_max and returns the full v with
    v_~A = b + u + g W[:, A] (v_A - theta) + g W[:, S] r_max."""
    Wd = np.asarray(W.toarray() if hasattr(W, 'toarray') else W, np.float64)
    u = np.asarray(u, np.float64)
    A = (v > theta) & (v < theta + r_max)
    S = v >= theta + r_max
    ia, is_ = np.flatnonzero(A), np.flatnonzero(S)
    M = np.eye(len(ia)) - g * Wd[np.ix_(ia, ia)]
    rhs = b + u[ia] - g * Wd[np.ix_(ia, ia)].sum(1) * theta + g * Wd[np.ix_(ia, is_)].sum(1) * r_max
    vA = np.linalg.solve(M, rhs)
    r = np.zeros(len(v)); r[ia] = vA - theta; r[is_] = r_max
    out = b + u + g * Wd @ r
    out[ia] = vA
    return out, A, S
