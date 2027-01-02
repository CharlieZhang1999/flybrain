"""W10 Day 3 summary step: HD1, HD3 and HD5 as the brief writes them, on made-up score files."""
import json

import pandas as pd
import pytest

from scripts import w10_dog as G
from scripts import w10_dog_baselines as BL
from scripts import w10_dog_summary as S

DOGS = [1, 2, 3, 4]
COUNTS = pd.DataFrame(dict(dog=[1, 1, 2, 3, 4], t2_late=[60, 40, 120, 99, 300]))


def row(target, model, bacc, control='real', seed=0, window=''):
    return dict(target=target, window=window, model=model, control=control, seed=seed, bacc=bacc, recall=[], folds=[])


def t1(real=0.8, shift=0.5, f7f8=0.6):
    return dict(rows=[row('t1', 'logistic', real), row('t1', 'bigru', 0.99), *([row('t1', 'f7f8', f7f8)] if f7f8 else []),
                      *[row('t1', 'logistic', shift + (-1) ** i * 0.1, 'shift', i) for i in range(10)]])


def t2(p=0.01, ceiling=0.5, length=0.3, nn=0.4):
    w = dict(window='late')
    return dict(perm_p=p, rows=[row('t2', 'logistic', ceiling, **w), row('t2', 'length', length, **w), row('t2', 'length_nn', nn, **w)])


def write(folder, name, files):
    for d, f in files.items():
        (folder / f'{name}_dog{d}.json').write_text(json.dumps(f))


def n400(p=0.01, mass=-9.0):
    c = dict(first=5, stop=9, mass=mass, p=p, from_s=0.3, to_s=0.4, direction=f'mismatch more {"negative" if mass < 0 else "positive"}')
    return dict(dogs=['1', '2'], clusters=[c], mean_uv=-1.0, significant=p < 0.05)


def test_all_verdicts(tmp_path):
    write(tmp_path, 't1', {d: t1() for d in DOGS})
    write(tmp_path, 't2_late', {1: t2(), 2: t2(p=0.2), 3: t2(), 4: t2(nn=0.46)})
    (tmp_path / 'n.json').write_text(json.dumps(n400()))
    v, table = S.summarise(tmp_path, tmp_path / 'n.json', COUNTS, DOGS)
    assert v['HD1']['verdict'] == 'pass' and v['HD1']['dogs'][1]['shift_min'] == pytest.approx(0.4)
    assert v['HD1']['dogs'][1]['shift_max'] == pytest.approx(0.6) and v['HD1']['dogs'][1]['shift_sd'] > 0.1                # the spread
    assert v['HD3']['verdict'] == 'pass' and v['HD3']['dogs_that_count'] == [1] and (v['HD3']['needed'], v['HD3']['qualifying']) == (1, 3)
    assert v['HD5']['verdict'] == 'pass' and v['HD5']['directions'] == ['mismatch more negative']
    t = table.set_index(['dog', 'target', 'model', 'control'])
    assert t.loc[(1, 't1', 'logistic', 'shift'), 'n'] == 10 and t.loc[(1, 't1', 'logistic', 'shift'), 'mean'] == pytest.approx(0.5)
    json.dumps(v)


def test_missing_dogs_give_no_verdict(tmp_path):
    write(tmp_path, 't1', {d: t1() for d in DOGS[:3]})
    write(tmp_path, 't2_late', {1: t2(), 2: t2()})
    v, _ = S.summarise(tmp_path, tmp_path / 'none.json', COUNTS, DOGS)
    assert v['HD1'] == dict(verdict='incomplete', missing=[4]) and v['HD3'] == dict(verdict='incomplete', missing=[4])
    assert v['HD5']['verdict'] == 'incomplete'
    write(tmp_path, 't2_late', {4: t2()})                          # dog 3 has 99 trials: HD3 does not wait for it
    assert S.summarise(tmp_path, tmp_path / 'none.json', COUNTS, DOGS)[0]['HD3']['verdict'] == 'pass'


def test_hd1_fails_on_the_score_or_on_the_control():
    assert S.verdict_hd1({d: t1(real=0.69) for d in DOGS}, [])['verdict'] == 'fail'
    bad = S.verdict_hd1({d: t1(shift=0.54) for d in DOGS}, [])
    assert bad['verdict'] == 'fail' and not bad['control_ok']


def test_hd3_needs_a_third_of_the_qualifying_dogs():
    def case(yes, n):
        return S.verdict_hd3({d: t2(p=0.01 if d < yes else 0.5) for d in range(n)}, [])
    assert case(5, 14)['verdict'] == 'pass' and case(4, 14)['verdict'] == 'fail' and case(4, 14)['needed'] == 5
    assert case(4, 12)['verdict'] == 'pass' and case(3, 12)['verdict'] == 'fail'


def test_hd3_qualifying_dogs_match_the_brief():
    counts = pd.read_csv(G.ROOT / 'results' / 'w10' / 'labels' / 'class_counts.csv')
    assert S.qualifying(counts) == [0, 1, 2, 6, 8, 12, 16, 18, 20, 21, 22, 23, 24, 28]


def test_hd5_reports_either_direction():
    assert S.verdict_hd5(n400(mass=9.0))['directions'] == ['mismatch more positive']
    r = S.verdict_hd5(n400(p=0.05))
    assert r['verdict'] == 'fail' and r['directions'] == []


def test_movement_flag():
    f = S.movement_flags({1: t1(0.8, f7f8=0.75), 2: t1(0.8, f7f8=0.74), 3: t1(0.8, f7f8=None)})
    assert f == {1: True, 2: False, 3: None}


def test_no_summary_before_the_lock(tmp_path, monkeypatch):
    monkeypatch.setattr(BL, 'BRIEF', tmp_path / 'none.md')
    with pytest.raises(SystemExit, match='not locked'):
        S.main()
