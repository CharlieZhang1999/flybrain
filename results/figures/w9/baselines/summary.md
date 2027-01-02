# W9 Day 3: baselines, supervised ceilings and controls on the Willett recordings

Written by `scripts/w9_baselines_summary.py` from `results.csv`. Specification: `progress/week9/T20_willett_brief.md` with its amendments. No label-free unit has been run. Scores are balanced accuracy on held-out bins.

## H1

| | statement | threshold | measured | verdict |
|---|---|---|---|---|
| H1 | Supervised ceiling on target 1, session folds, is high; circular-shift control is at chance | bacc >= 0.80; control within 0.03 of 0.50 | biGRU (T9) 0.969; control L2 logistic 0.498, biGRU (T9) 0.498 | **holds** |

The ceiling is the better of the two supervised models, a rule fixed in `scripts/w9_baselines.py` before the first run.

## What H2 needs on session folds

H2 needs (a) + 0.05 and the ceiling - 0.12. The brief does not say which supervised model is the ceiling.

| ceiling | its score | ceiling - 0.12 | (a) + 0.05 | H2 bar |
|---|---|---|---|---|
| L2 logistic | 0.854 | 0.734 | 0.804 | 0.804 |
| biGRU (T9) (the rule above) | 0.969 | 0.849 | 0.804 | 0.849 |

## Target 1: preparing vs speaking

### Session folds

| model | balanced accuracy | SD over folds | range over folds | folds x seeds |
|---|---|---|---|---|
| (a) threshold on total 6v activity | 0.754 | 0.016 | 0.738 to 0.780 | 5 x 1 |
| (b) time since trial start | 0.953 | 0.092 | 0.788 to 0.995 | 5 x 1 |
| (c) majority class | 0.500 | 0.000 | 0.500 to 0.500 | 5 x 1 |
| L2 logistic | 0.854 | 0.055 | 0.761 to 0.896 | 5 x 1 |
| L2 logistic, shifted labels | 0.498 | 0.002 | 0.496 to 0.500 | 5 x 3 |
| L2 logistic, surrogate recording | 0.499 | 0.001 | 0.498 to 0.500 | 5 x 3 |
| biGRU (T9) | 0.969 | 0.056 | 0.869 to 0.997 | 5 x 3 |
| biGRU (T9), shifted labels | 0.498 | 0.003 | 0.495 to 0.502 | 5 x 3 |

### Block folds

| model | balanced accuracy | SD over sessions | range over sessions | sessions x seeds |
|---|---|---|---|---|
| (a) threshold on total 6v activity | 0.754 | 0.026 | 0.701 to 0.793 | 19 x 1 |
| (b) time since trial start | 0.998 | 0.003 | 0.988 to 1.000 | 19 x 1 |
| (c) majority class | 0.500 | 0.000 | 0.500 to 0.500 | 19 x 1 |
| L2 logistic | 0.948 | 0.018 | 0.912 to 0.975 | 19 x 1 |
| L2 logistic, shifted labels | 0.498 | 0.008 | 0.486 to 0.519 | 19 x 3 |
| L2 logistic, surrogate recording | 0.500 | 0.006 | 0.491 to 0.509 | 19 x 3 |
| biGRU (T9) | 0.996 | 0.003 | 0.985 to 0.999 | 19 x 3 |
| biGRU (T9), shifted labels | 0.500 | 0.011 | 0.489 to 0.533 | 19 x 3 |

### Per session fold (mean over seeds)

| model | fold 0 | fold 1 | fold 2 | fold 3 | fold 4 |
|---|---|---|---|---|---|
| (a) threshold on total 6v activity | 0.758 | 0.747 | 0.738 | 0.746 | 0.780 |
| (b) time since trial start | 0.788 | 0.994 | 0.994 | 0.995 | 0.993 |
| (c) majority class | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 |
| L2 logistic | 0.761 | 0.852 | 0.896 | 0.887 | 0.876 |
| L2 logistic, shifted labels | 0.500 | 0.499 | 0.496 | 0.497 | 0.500 |
| L2 logistic, surrogate recording | 0.498 | 0.500 | 0.498 | 0.499 | 0.499 |
| biGRU (T9) | 0.869 | 0.985 | 0.997 | 0.997 | 0.997 |
| biGRU (T9), shifted labels | 0.499 | 0.502 | 0.499 | 0.495 | 0.496 |

### Per test session

| session | (a), session folds | (b), session folds | L2 logistic, session folds | L2 logistic, block folds | biGRU (T9), session folds | biGRU (T9), block folds |
|---|---|---|---|---|---|---|
| 2022.04.28 | 0.789 | 0.729 | 0.758 | 0.947 | 0.797 | 0.998 |
| 2022.05.05 | 0.721 | 0.729 | 0.717 | 0.945 | 0.823 | 0.999 |
| 2022.05.17 | 0.767 | 0.848 | 0.795 | 0.938 | 0.948 | 0.997 |
| 2022.05.19 | 0.774 | 0.999 | 0.824 | 0.928 | 0.996 | 0.997 |
| 2022.05.24 | 0.758 | 0.998 | 0.861 | 0.925 | 0.988 | 0.995 |
| 2022.05.26 | 0.739 | 0.998 | 0.837 | 0.912 | 0.980 | 0.993 |
| 2022.06.02 | 0.753 | 0.989 | 0.878 | 0.936 | 0.992 | 0.993 |
| 2022.06.07 | 0.741 | 0.994 | 0.832 | 0.922 | 0.980 | 0.985 |
| 2022.06.14 | 0.770 | 0.995 | 0.920 | 0.966 | 0.999 | 0.998 |
| 2022.06.16 | 0.752 | 0.993 | 0.878 | 0.948 | 0.993 | 0.994 |
| 2022.06.21 | 0.735 | 0.992 | 0.911 | 0.963 | 0.998 | 0.997 |
| 2022.06.23 | 0.700 | 0.996 | 0.879 | 0.945 | 0.998 | 0.998 |
| 2022.06.28 | 0.713 | 0.995 | 0.895 | 0.960 | 0.998 | 0.998 |
| 2022.07.05 | 0.729 | 0.997 | 0.911 | 0.975 | 0.997 | 0.999 |
| 2022.07.14 | 0.775 | 0.996 | 0.902 | 0.964 | 0.999 | 0.999 |
| 2022.07.21 | 0.761 | 0.993 | 0.844 | 0.953 | 0.995 | 0.997 |
| 2022.07.27 | 0.791 | 0.991 | 0.865 | 0.962 | 0.997 | 0.997 |
| 2022.07.29 | 0.786 | 0.996 | 0.893 | 0.972 | 0.999 | 0.999 |
| 2022.08.02 | 0.767 | 0.994 | 0.878 | 0.953 | 0.995 | 0.996 |

## Target 2: rest vs word, diagnostic blocks, go period

### Day folds

| model | balanced accuracy | SD over folds | range over folds | folds x seeds |
|---|---|---|---|---|
| (a) threshold on total 6v activity | 0.606 | 0.026 | 0.580 to 0.642 | 5 x 1 |
| (c) majority class | 0.500 | 0.000 | 0.500 to 0.500 | 5 x 1 |
| L2 logistic | 0.813 | 0.035 | 0.760 to 0.848 | 5 x 1 |
| L2 logistic, shifted labels | 0.501 | 0.005 | 0.495 to 0.508 | 5 x 3 |

## Target 3: voiced vs silent, go period

### Session folds

| model | balanced accuracy | SD over folds | range over folds | folds x seeds |
|---|---|---|---|---|
| (c) majority class | 0.500 | 0.000 | 0.500 to 0.500 | 5 x 1 |
| L2 logistic | 0.669 | 0.036 | 0.610 to 0.702 | 5 x 1 |

### Block folds

| model | balanced accuracy | SD over sessions | range over sessions | sessions x seeds |
|---|---|---|---|---|
| (c) majority class | 0.500 | 0.000 | 0.500 to 0.500 | 17 x 1 |
| L2 logistic | 0.756 | 0.019 | 0.717 to 0.802 | 17 x 1 |

## Target 4: 51 cues, first 1 s after go

Chance is 1/51 = 0.020. One session, so block folds only.

### Block folds

| model | balanced accuracy | SD over folds | range over folds | folds x seeds |
|---|---|---|---|---|
| (c) majority class | 0.020 | 0.000 | 0.020 to 0.020 | 5 x 1 |
| L2 logistic | 0.948 | 0.021 | 0.922 to 0.980 | 5 x 1 |

## Target 4: 51 cues, last 1 s before go

Chance is 1/51 = 0.020. One session, so block folds only.

### Block folds

| model | balanced accuracy | SD over folds | range over folds | folds x seeds |
|---|---|---|---|---|
| (c) majority class | 0.020 | 0.000 | 0.020 to 0.020 | 5 x 1 |
| L2 logistic | 0.648 | 0.016 | 0.623 to 0.667 | 5 x 1 |

## Resources

| part | units | wall, min | GPU reserved, MB | CPU peak, MB |
|---|---|---|---|---|
| t1_session_interrupted | 35 | 1.8 | not recorded | not recorded |
| t1_session | 15 | 1.2 | 19086 | 3552 |
| t1_session_gru | 30 | 18.1 | 4286 | 2396 |
| t2 | 30 | 0.1 | 478 | 1354 |
| t3_session | 10 | 0.3 | 4880 | 2027 |
| t1_block | 950 | 2.1 | 520 | 1477 |
| t1_block_gru_2of3 | 180 | 26.0 | 692 | 1569 |
| t1_block_gru_0of3 | 210 | 26.0 | 668 | 1568 |
| t1_block_gru_1of3 | 180 | 26.2 | 674 | 1570 |
| t3_block | 170 | 0.3 | 452 | 1405 |
| t4 | 20 | 2.4 | 0 | 1016 |
| **sum of processes** | 1830 | 104.4 | | |

Parts named `_0of3` and so on ran at the same time, so the elapsed time is shorter than the sum.
