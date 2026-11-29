"""Week 5 T11 arm C: an open-loop chemical-signal (neuromodulator) layer.

One modulator per state (hunger, thirst, arousal). The form follows Asis 2026
(arXiv:2611.09930): the modulator signal is the mean firing drive of the source
population and acts on a named set of targets. Here it is open loop: the source
signal is the state's *drive schedule* (the state segments), not the simulated
spikes, so the concentration is known before the run.

  concentration  c_s(t) = first-order low-pass of u_s(t), tau_s dc/dt = u_s - c,
                 c_s(0) = 0, where u_s(t) = level_hz(t) / ref_hz[s] while a segment of
                 state s is on (else 0). ref_hz[s] is the state's nominal drive
                 (scripts/w5_hidden_state.LEVEL_HZ), so c_s = 1 is "full
                 concentration" for a nominal-level segment held for >> tau_s.
  effect         an excitability (bias) increase on the target neurons, proportional
                 to c_s: extra tonic Poisson input at rate magnitude_hz * c_s(t) to
                 every target neuron, through lif_torch.run_trial blocks (the same
                 mechanism as the state drive). c_s(t) is held piecewise constant on
                 PIECE_S pieces (the exact mean of c_s over the piece), one block per
                 piece with c > C_MIN. W is not touched, and no block is made while
                 c_s = 0 (before the first segment of state s).
  sign           excitatory only: run_trial's Poisson drive can only add kicks, so a
                 lowered rate (inhibition) cannot be expressed without editing
                 sim/lif_torch*, which this task may not do. Inhibitory entries of the
                 Scout table are listed but not applied (TARGETS[...]['apply'] False).
  side effect    run_trial sets the refractory period of every neuron that is in any
                 block of a trial to 0 (as for word and state neurons in v1). So a
                 target neuron in an episode with c_s > 0 has no refractory period in
                 that episode. Noted in the write-up.

This module imports no torch and no MaleCNS loader (CI tests it on synthetic tables).
"""
import numpy as np

DT = 1e-4
PIECE_S = 0.02
C_MIN = 1e-4


def _q(x):
    return round(round(float(x) / DT) * DT, 4)


def drive_schedule(segments, state, ref_hz):
    """[(t_on, t_off, u)] of state `state`: u = level_hz / ref_hz for its segments."""
    out = []
    for s in segments:
        if s['state'] == state and s['level_hz'] > 0:
            out.append((float(s['t_on']), float(s['t_off']), float(s['level_hz']) / float(ref_hz)))
    return sorted(out)


def _u_at(sched, t):
    for a, b, u in sched:
        if a <= t < b:
            return u
    return 0.0


def concentration_pieces(segments, state, ref_hz, tau, T, piece=PIECE_S):
    """Exact piece means of c_s on [0, T) for pieces of length `piece` (edges at the
    segment times too). Returns (edges (m+1,), mean c per piece (m,), c at the edges (m+1,)).
    c solves tau dc/dt = u(t) - c, c(0) = 0, with u piecewise constant."""
    sched = drive_schedule(segments, state, ref_hz)
    T = _q(T)
    edges = set(_q(x) for x in np.arange(0.0, T + 1e-12, piece))
    for a, b, _ in sched:
        edges.update((_q(a), _q(b)))
    edges = np.array(sorted(e for e in edges if 0.0 <= e <= T))
    c_edge = np.zeros(len(edges))
    c_mean = np.zeros(len(edges) - 1)
    c = 0.0
    for j in range(len(edges) - 1):
        a, b = edges[j], edges[j + 1]
        u = _u_at(sched, 0.5 * (a + b))
        h = b - a
        e = np.exp(-h / tau)
        # c(t) = u + (c0 - u) e^{-(t-a)/tau}; mean over [a, b]
        c_mean[j] = u + (c - u) * tau * (1 - e) / h
        c = u + (c - u) * e
        c_edge[j + 1] = c
    return edges, c_mean, c_edge


def modulator_blocks(segments, state, targets_idx, ref_hz, tau, magnitude_hz, T, piece=PIECE_S):
    """run_trial blocks of the modulator of `state`: [(t0, t1, idx, magnitude_hz * mean c), ...],
    one per piece with mean c > C_MIN. targets_idx: neuron indices."""
    idx = np.asarray(sorted(set(int(x) for x in targets_idx)), np.int64)
    if len(idx) == 0 or magnitude_hz <= 0:
        return []
    edges, cm, _ = concentration_pieces(segments, state, ref_hz, tau, T, piece)
    return [(float(edges[j]), float(edges[j + 1]), idx, float(magnitude_hz * cm[j]))
            for j in range(len(cm)) if cm[j] > C_MIN]


def expected_rate(blocks, t):
    """Total extra rate (Hz) per target at time t from a list of modulator blocks (for tests)."""
    return sum(r for a, b, _, r in blocks if a <= t < b)


# ------------------------------------------------------------------ target table (Scout T11 + Lead decisions)
# kind 'gain': sensory targets that receive word input; their word Poisson rate is multiplied by
#   (1 + sign * GAIN * c_s(t)) (Lead decision 2; Inagaki 2012: ~1.2-1.4x).
# kind 'bias': central targets; extra tonic Poisson input BIAS_HZ[state] * c_s(t).
# apply False: listed but not applied (inhibitory central targets: run_trial has no inhibitory
#   input block; Lead decision 2).
GAIN = 0.2
TAU_S = {'hunger': 1.0, 'thirst': 1.0, 'arousal': 1.0}      # assumption (no second-scale tau published)
REF_HZ = {'hunger': 20.0, 'thirst': 100.0, 'arousal': 20.0}  # = scripts/w5_hidden_state.LEVEL_HZ
TARGETS = [
    # state, modulator, cell type, kind, sign, apply, citation
    ('hunger', 'sNPF', 'ORN_DM1', 'gain', +1, True, 'Root et al. 2011 Cell 145:133'),
    ('hunger', 'sNPF', 'ORN_DM2', 'gain', +1, True, 'Root et al. 2011 Cell 145:133'),
    ('hunger', 'sNPF', 'ORN_DM4', 'gain', +1, True, 'Root et al. 2011 Cell 145:133'),
    ('hunger', 'sNPF (AKH)', 'LB1a', 'gain', -1, True, 'Inagaki, Panse, Anderson 2014 Neuron 84:806'),
    ('hunger', 'sNPF (AKH)', 'LB1b', 'gain', -1, True, 'Inagaki, Panse, Anderson 2014 Neuron 84:806'),
    ('hunger', 'sNPF (AKH)', 'LB1c', 'gain', -1, True, 'Inagaki, Panse, Anderson 2014 Neuron 84:806'),
    ('hunger', 'sNPF (AKH)', 'LB1d', 'gain', -1, True, 'Inagaki, Panse, Anderson 2014 Neuron 84:806'),
    ('thirst', 'NPF', 'NPFL1-I', 'bias', +1, True, 'Landayan et al. 2021 eLife 10:e66286'),
    ('thirst', 'LK', 'PPL103', 'bias', -1, False, 'Senapati et al. 2019 Nat Neurosci 22:2029'),
    ('thirst', 'LK', 'PAM02', 'bias', -1, False, 'Senapati et al. 2019 Nat Neurosci 22:2029'),
    ('arousal', 'P1 state (no modulator identified)', 'LC10a', 'bias', +1, True,
     'Hindmarsh Sten et al. 2021 Nature 595:549'),
]
# Bias magnitude at c_s = 1 (Hz of extra Poisson input per target neuron), fixed before any decoder
# run (A3). Lead decision (29 Nov, option 3): M = 0.2 x the state's own nominal drive level
# (thirst 0.2 x 100 Hz, arousal 0.2 x 20 Hz). The brief's "+20 % of the targets' baseline rate" is
# undefined here: both central targets are silent at baseline in v1 calib (LC10a 0.000 Hz,
# NPFL1-I 0.009 Hz), and every Poisson kick is suprathreshold, so M Hz of input adds ~M spikes/s.
# Hunger has no central (bias) target; its targets are sensory (gain).
BIAS_HZ = {'hunger': 0.0, 'thirst': 20.0, 'arousal': 4.0}


def ready():
    return BIAS_HZ is not None


def config(pilot=False, bias_hz=None):
    b = bias_hz if bias_hz is not None else BIAS_HZ
    return {s: dict(tau_s=TAU_S[s], ref_hz=REF_HZ[s], gain=GAIN,
                    magnitude_hz=(None if b is None else float(b[s] if isinstance(b, dict) else b)),
                    gain_targets=('sensory word input x (1 +/- gain c)' if s == 'hunger' else None))
            for s in TAU_S}


def target_indices(meta, pos=None, exclude=()):
    """dict state -> dict(gain_exc, gain_inh, bias) of sorted neuron indices (rows of meta), applied
    entries only, minus `exclude`; plus a table (list of dicts) of every entry with its n."""
    ty = meta['type'].astype(object).where(meta['type'].notna(), '').astype(str).to_numpy()
    ex = set(int(x) for x in exclude)
    out = {s: dict(gain_exc=set(), gain_inh=set(), bias=set()) for s in TAU_S}
    table = []
    for s, modu, t, kind, sign, apply, cite in TARGETS:
        idx = [int(x) for x in np.flatnonzero(ty == t) if int(x) not in ex]
        table.append(dict(state=s, modulator=modu, type=t, kind=kind, sign=sign, apply=apply, n=len(idx),
                          citation=cite, tau_s=TAU_S[s]))
        if not apply:
            continue
        key = 'bias' if kind == 'bias' else ('gain_exc' if sign > 0 else 'gain_inh')
        out[s][key].update(idx)
    out = {s: {k: np.array(sorted(v), np.int64) for k, v in d.items()} for s, d in out.items()}
    return out, table


def all_targets(targets):
    """Union of every applied target neuron (for the no-direct track)."""
    return np.array(sorted({int(x) for d in targets.values() for v in d.values() for x in v}), np.int64)


def gain_split(block, segments, state, targets_exc, targets_inh, ref_hz, tau, gain, T, piece=PIECE_S):
    """Split one word block (t0, t1, idx, rate) into: the non-target cells at the original rate, and
    per piece of c_s the excited / inhibited target cells at rate * (1 +/- gain * mean c). With c = 0
    in a piece the target cells keep the original rate (the block is unchanged there)."""
    t0, t1, idx, rate = block
    idx = np.asarray(idx, np.int64)
    exc = idx[np.isin(idx, targets_exc)]
    inh = idx[np.isin(idx, targets_inh)]
    rest = idx[~np.isin(idx, np.concatenate([exc, inh]))]
    if len(exc) == 0 and len(inh) == 0:
        return [block]
    out = [(t0, t1, rest, rate)] if len(rest) else []
    edges, cm, _ = concentration_pieces(segments, state, ref_hz, tau, T, piece)
    cuts = sorted(set([_q(t0), _q(t1)] + [float(e) for e in edges if t0 < e < t1]))
    for a, b in zip(cuts[:-1], cuts[1:]):
        j = int(np.searchsorted(edges, 0.5 * (a + b)) - 1)
        c = float(cm[j]) if 0 <= j < len(cm) else 0.0
        for grp, sg in ((exc, 1), (inh, -1)):
            if len(grp):
                out.append((a, b, grp, float(rate * max(0.0, 1 + sg * gain * c))))
    return out
