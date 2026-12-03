"""W5 T13 pipeline checks that need no data: reach episode specs and seeds, T12 reuse mapping."""
from scripts import w5_gain_sweep as gs
from scripts import w5_noise as nz


def test_reach_seeds_unique_and_t12_specs_reused():
    seeds = [nz.reach_seed(e) for e in range(nz.N_REACH)]
    assert len(set(seeds)) == nz.N_REACH == 36
    for e in range(nz.N_REACH):
        t = nz.t12_index(e)
        if t is None:
            assert e % nz.N_REP >= nz.N_T12
            continue
        assert nz.reach_spec(e) == gs.reach_spec(t)
        assert nz.reach_segments(e) == gs.reach_segments(t)


def test_reach_design():
    for s in nz.REACH_STATES:
        eps = nz.reach_eps(s)
        assert len(eps) == 12
        assert sum(nz.state_seg(e) for e in eps) == 6          # order alternated
        for e in eps:
            assert nz.reach_spec(e)['words'] == []
            seg = nz.reach_segments(e)
            assert seg[nz.state_seg(e)]['state'] == s and seg[1 - nz.state_seg(e)]['state'] == 'baseline'


def test_sigmas_and_rule_constants():
    assert nz.SIGMAS == (0.0, 2.0, 3.0, 3.5, 4.0)
    assert nz.SELECT_STATE == 'hunger' and nz.SELECT_PCT == 1.0 and nz.N_REP == 12
    assert nz.RUNAWAY_FRAC == 0.01 and nz.REST_MAX_HZ == 5.0 and nz.BUDGET_H == 20.0
