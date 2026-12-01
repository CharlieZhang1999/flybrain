#!/usr/bin/env python
"""W5 T12 Part 1b decoders (G5): the T11 A6 decoders on the 120 v1 episodes regenerated at g*.

Everything is scripts/w5_three_arm_decode.py (linear on 100 PCs + bidirectional GRU, v1 5-fold CV by
episode, permuted-label control, tracks full / no_hop1 / no_direct with the T11 neuron sets, v1 labels);
only the input files (results/w5/gain_sweep/v1/g<g*>/activity) and the output folder
(results/w5/gain_sweep/decode/<arm>_<cfg>_<track>/, arm = g<g*>) change. g* is read from
results/w5/gain_sweep/gstar.json. Arm A rows are the T11 ones (results/w5/three_arm/decode/summary.csv).
Usage: python scripts/w5_gain_sweep_decode.py [--cfgs calib,shuffle] [--tracks ...] [--models ...]
       [--perm both] [--threads 4]       |   python scripts/w5_gain_sweep_decode.py summary
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import w5_gain_sweep as gs  # noqa: E402
from scripts import w5_three_arm_decode as dec  # noqa: E402


def setup():
    g = json.loads((gs.OUT / 'gstar.json').read_text())['gstar']
    if g is None:
        sys.exit('no g*: Part 1b skipped')
    arm = gs.gtag(g)
    dec.OUT = gs.OUT / 'decode'
    dec.act_file = lambda a, k, cfg: gs.paths('v1', g, k, cfg)[0]       # noqa: E731
    return arm


def main():
    arm = setup()
    if sys.argv[1:2] == ['summary']:
        print(dec.summary().to_string(index=False)); return
    sys.argv = [sys.argv[0], '--arms', arm] + sys.argv[1:]
    dec.main()


if __name__ == '__main__':
    main()
