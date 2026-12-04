#!/usr/bin/env python
"""W5 T13 Part B decoders (N6): the T11 A6 decoders on the 120 v1 episodes regenerated at sigma*.

Everything is scripts/w5_three_arm_decode.py (linear on 100 PCs + bidirectional GRU, v1 5-fold CV by
episode, permuted-label control, tracks full / no_hop1 / no_direct with the T11 neuron sets, v1 labels);
only the input files (results/w5/noise/v1/s<sigma*>/activity) and the output folder
(results/w5/noise/decode/<arm>_<cfg>_<track>/, arm = s<sigma*>) change. sigma* is read from
results/w5/noise/sigma_star.json. Control rows are T11 arm A (results/w5/three_arm/decode/summary.csv).
Usage: python scripts/w5_noise_decode.py [--cfgs calib,shuffle] [--tracks ...] [--models ...]
       [--perm both] [--threads 4]       |   python scripts/w5_noise_decode.py summary
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import w5_noise as nz  # noqa: E402
from scripts import w5_three_arm_decode as dec  # noqa: E402


def setup():
    s = json.loads((nz.OUT / 'sigma_star.json').read_text())['sigma_star_mv']
    if s is None:
        sys.exit('no sigma*: Part B skipped')
    dec.OUT = nz.OUT / 'decode'
    dec.act_file = lambda a, k, cfg: nz.own_paths('v1', s, k, cfg)[0]       # noqa: E731
    return nz.stag(s)


def main():
    arm = setup()
    if sys.argv[1:2] == ['summary']:
        print(dec.summary().to_string(index=False)); return
    sys.argv = [sys.argv[0], '--arms', arm] + sys.argv[1:]
    dec.main()


if __name__ == '__main__':
    main()
