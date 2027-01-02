# W9 Day 4: label-free recovery and calibration on the Willett recordings

Written by `scripts/w9_labelfree_summary.py` from `results.csv`. Specification: `progress/week9/T20_willett_brief.md` with Amendments 1 to 3. Development sessions only; the fresh sessions are untouched. Scores are balanced accuracy on held-out bins.

## Verdicts

| hypothesis | bar | measured | verdict |
|---|---|---|---|
| H2, session folds (the verdict) | >= 0.849 (biGRU ceiling) | 0.949 | **holds** |
| H2, block folds | >= 0.876 (biGRU ceiling) | 0.984 | **holds** |
| secondary: logistic bar, session folds | >= 0.804 | 0.949 | reached |
| secondary: logistic bar, block folds | >= 0.828 | 0.984 | reached |
| H3, 128-channel rung only | real - surrogate > 1 fold SD (0.035) | 0.949 - 0.500 = 0.449 | **holds** (artefact check only, see below) |
| H6, rest vs word, day folds | >= 0.60 | 0.881 | **holds** |
| secondary: (a) + 0.05, set after Day 3 | >= 0.656 | 0.881 | reached |
| check: clusters do not follow the session | MI(cluster, session) < MI(cluster, state) | 0.761 vs 0.599 nats | **fails** |

**What H3 shows.** The surrogate breaks the cross-channel structure, but also the alignment between activity and labels. In 15 of 15 surrogate units all 16 clusters get the same name, which forces a score of 0.500. H3 therefore rules out that the pipeline itself produces the score; it does not show that the cross-channel structure is needed.

**Trial-shuffle control, outside the H3 verdict** (added after the first numbers). Each channel takes its activity from a different trial of the same block at the same time within the trial, counted from the trial start during the delay and from the go cue afterwards. This keeps the trial timing and the average response of every channel, and breaks what the channels share within a single trial. Label-free score: 0.946 (SD 0.036) against 0.949 on the real recording; real - shuffled +0.002 on average, -0.014 to +0.012 over folds.

![recovery](recovery.png)

### Cluster-follows-session check

The verdict above uses the rule as the brief words it. The adjusted values were added after the first numbers and decide nothing; whether they replace the rule is for the owner. Two states allow at most 0.69 nats; 15 or 16 training sessions allow up to 2.7.

|  | MI, training bins (the rule), nats | MI, test bins, nats | adjusted MI, training bins | adjusted MI, test bins |
|---|---|---|---|---|
| cluster and session | 0.761 | 0.101 | 0.290 | 0.055 |
| cluster and state | 0.599 | 0.533 | 0.368 | 0.372 |

## Target 1: preparing vs speaking

### Session folds

| model | balanced accuracy | SD over folds | range |
|---|---|---|---|
| **label-free, CEBRA + k-means 16** | 0.949 | 0.035 | 0.897 to 0.982 |
| label-free, surrogate recording | 0.500 | 0.000 | 0.500 to 0.500 |
| label-free, trial shuffle (added after the first numbers) | 0.946 | 0.036 | 0.884 to 0.971 |
| (a) threshold on total 6v activity (Day 3) | 0.754 | 0.016 | 0.738 to 0.780 |
| (b) time since trial start (Day 3) | 0.953 | 0.092 | 0.788 to 0.995 |
| (c) majority class (Day 3) | 0.500 | 0.000 | 0.500 to 0.500 |
| L2 logistic (Day 3) | 0.854 | 0.055 | 0.761 to 0.896 |
| biGRU (T9) (Day 3) | 0.969 | 0.056 | 0.869 to 0.997 |
| L2 logistic on 10 bins, 0.6 s (added after the first numbers) | 0.946 | 0.043 | 0.871 to 0.976 |

| model | fold 0 | fold 1 | fold 2 | fold 3 | fold 4 |
|---|---|---|---|---|---|
| label-free | 0.897 | 0.932 | 0.954 | 0.980 | 0.982 |
| label-free, seed 0 | 0.887 | 0.930 | 0.963 | 0.986 | 0.982 |
| label-free, seed 1 | 0.904 | 0.940 | 0.952 | 0.968 | 0.981 |
| label-free, seed 2 | 0.899 | 0.927 | 0.946 | 0.985 | 0.982 |
| label-free, surrogate | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 |
| label-free, trial shuffle (added) | 0.884 | 0.947 | 0.962 | 0.968 | 0.971 |
| (a) threshold on total 6v activity (Day 3) | 0.758 | 0.747 | 0.738 | 0.746 | 0.780 |
| L2 logistic (Day 3) | 0.761 | 0.852 | 0.896 | 0.887 | 0.876 |
| biGRU (T9) (Day 3) | 0.869 | 0.985 | 0.997 | 0.997 | 0.997 |
| L2 logistic on 10 bins (added) | 0.871 | 0.945 | 0.976 | 0.972 | 0.967 |

### Block folds

| model | balanced accuracy | SD over sessions | range |
|---|---|---|---|
| **label-free, CEBRA + k-means 16** | 0.984 | 0.009 | 0.956 to 0.995 |
| (a) threshold on total 6v activity (Day 3) | 0.754 | 0.026 | 0.701 to 0.793 |
| (b) time since trial start (Day 3) | 0.998 | 0.003 | 0.988 to 1.000 |
| (c) majority class (Day 3) | 0.500 | 0.000 | 0.500 to 0.500 |
| L2 logistic (Day 3) | 0.948 | 0.018 | 0.912 to 0.975 |
| biGRU (T9) (Day 3) | 0.996 | 0.003 | 0.985 to 0.999 |

### Per session

| session | label-free, session folds | label-free, block folds | (a), session folds | logistic, session folds | logistic, block folds |
|---|---|---|---|---|---|
| 2022.04.28 | 0.871 | 0.992 | 0.789 | 0.758 | 0.947 |
| 2022.05.05 | 0.878 | 0.995 | 0.721 | 0.717 | 0.945 |
| 2022.05.17 | 0.931 | 0.989 | 0.767 | 0.795 | 0.938 |
| 2022.05.19 | 0.935 | 0.979 | 0.774 | 0.824 | 0.928 |
| 2022.05.24 | 0.940 | 0.975 | 0.758 | 0.861 | 0.925 |
| 2022.05.26 | 0.911 | 0.956 | 0.739 | 0.837 | 0.912 |
| 2022.06.02 | 0.952 | 0.974 | 0.753 | 0.878 | 0.936 |
| 2022.06.07 | 0.927 | 0.972 | 0.741 | 0.832 | 0.922 |
| 2022.06.14 | 0.958 | 0.989 | 0.770 | 0.920 | 0.966 |
| 2022.06.16 | 0.941 | 0.980 | 0.752 | 0.878 | 0.948 |
| 2022.06.21 | 0.965 | 0.987 | 0.735 | 0.911 | 0.963 |
| 2022.06.23 | 0.954 | 0.987 | 0.700 | 0.879 | 0.945 |
| 2022.06.28 | 0.983 | 0.989 | 0.713 | 0.895 | 0.960 |
| 2022.07.05 | 0.986 | 0.992 | 0.729 | 0.911 | 0.975 |
| 2022.07.14 | 0.984 | 0.992 | 0.775 | 0.902 | 0.964 |
| 2022.07.21 | 0.966 | 0.985 | 0.761 | 0.844 | 0.953 |
| 2022.07.27 | 0.978 | 0.986 | 0.791 | 0.865 | 0.962 |
| 2022.07.29 | 0.990 | 0.991 | 0.786 | 0.893 | 0.972 |
| 2022.08.02 | 0.981 | 0.987 | 0.767 | 0.878 | 0.953 |

## Target 2: rest vs word, diagnostic day folds

| model | balanced accuracy | SD over folds | range |
|---|---|---|---|
| **label-free, CEBRA + k-means 16** | 0.881 | 0.023 | 0.854 to 0.911 |
| (a) threshold on total 6v activity (Day 3) | 0.606 | 0.026 | 0.580 to 0.642 |
| (c) majority class (Day 3) | 0.500 | 0.000 | 0.500 to 0.500 |
| L2 logistic (Day 3) | 0.813 | 0.035 | 0.760 to 0.848 |

| model | fold 0 | fold 1 | fold 2 | fold 3 | fold 4 |
|---|---|---|---|---|---|
| label-free | 0.897 | 0.911 | 0.869 | 0.872 | 0.854 |
| label-free, seed 0 | 0.929 | 0.908 | 0.868 | 0.867 | 0.849 |
| label-free, seed 1 | 0.865 | 0.908 | 0.864 | 0.856 | 0.858 |
| label-free, seed 2 | 0.896 | 0.918 | 0.876 | 0.894 | 0.854 |
| (a) threshold on total 6v activity (Day 3) | 0.625 | 0.593 | 0.642 | 0.592 | 0.580 |
| L2 logistic (Day 3) | 0.798 | 0.848 | 0.828 | 0.832 | 0.760 |

## Confidence, target 1

![confidence](confidence.png)

p(state) grades its own best guess, with temperature and conformal threshold from the validation blocks (`km_val`). The other four use no label and grade the named clusters.

| folds | ECE | mean confidence | accuracy | confidence - accuracy | Brier | conformal coverage (target 0.90) | set size |
|---|---|---|---|---|---|---|---|
| session folds | 0.024 ± 0.015 | 0.956 | 0.949 | +0.006 | 0.084 | 0.860 | 0.885 |
| session folds, surrogate | 0.022 ± 0.022 | 0.539 | 0.540 | -0.001 | 0.498 | 0.714 | 1.372 |
| block folds | 0.015 ± 0.018 | 0.978 | 0.985 | -0.008 | 0.027 | 0.899 | 0.906 |

### Session folds

| confidence | AUROC, right vs wrong | accuracy, all bins | most confident 80 % | most confident 50 % |
|---|---|---|---|---|
| p(state), km_val | 0.794 | 0.949 | 0.975 | 0.975 |
| margin | 0.646 | 0.948 | 0.956 | 0.967 |
| seed agreement | 0.700 | 0.948 | 0.961 | 0.974 |
| temporal stability | 0.752 | 0.948 | 0.965 | 0.979 |
| mean rank | 0.753 | 0.948 | 0.964 | 0.979 |

### Block folds

| confidence | AUROC, right vs wrong | accuracy, all bins | most confident 80 % | most confident 50 % |
|---|---|---|---|---|
| p(state), km_val | 0.886 | 0.985 | 0.996 | 0.997 |
| margin | 0.602 | 0.984 | 0.985 | 0.987 |
| seed agreement | 0.614 | 0.984 | 0.986 | 0.987 |
| temporal stability | 0.664 | 0.984 | 0.987 | 0.989 |
| mean rank | 0.673 | 0.984 | 0.987 | 0.989 |

## Early stopping

The brief says "early-stopped". The fixed method checks the validation loss every 250 iterations, stops after 2,000 without improvement, and ends at 10,000 in any case. The network with the best validation loss is used. Best iterations of the block-fold units are in `results.csv` (`es_best_it`).

No session-fold unit stopped early: all 30 (real and surrogate) ran to 10,000 iterations, with the best iteration at 8,750 or later. This deviates from the brief's word "early-stopped".

| units | number | stopped early | lowest best iteration | median | highest | best at the limit of 10,000 |
|---|---|---|---|---|---|---|
| target 1, block folds | 285 | 285 | 500 | 2250 | 5000 | 0 |
| target 1, session folds | 15 | 0 | 9000 | 10000 | 10000 | 10 |
| target 1, session folds, surrogate | 15 | 0 | 8750 | 9750 | 10000 | 3 |
| target 1, session folds, trial shuffle | 15 | 0 | 9000 | 9750 | 10000 | 5 |
| target 2, day folds | 15 | 14 | 750 | 3750 | 8250 | 0 |

| best iteration | fold 0 | fold 1 | fold 2 | fold 3 | fold 4 |
|---|---|---|---|---|---|
| target 1, session folds, seed 0 | 10000 | 10000 | 10000 | 10000 | 10000 |
| target 1, session folds, seed 1 | 9250 | 10000 | 9500 | 10000 | 10000 |
| target 1, session folds, seed 2 | 10000 | 9750 | 10000 | 9000 | 9250 |
| target 1, session folds, surrogate, seed 0 | 10000 | 10000 | 8750 | 8750 | 9750 |
| target 1, session folds, surrogate, seed 1 | 10000 | 9750 | 9500 | 9500 | 9750 |
| target 1, session folds, surrogate, seed 2 | 9250 | 9750 | 9750 | 9000 | 9500 |
| target 1, session folds, trial shuffle, seed 0 | 9750 | 10000 | 10000 | 9500 | 9500 |
| target 1, session folds, trial shuffle, seed 1 | 10000 | 10000 | 9750 | 9000 | 9750 |
| target 1, session folds, trial shuffle, seed 2 | 9500 | 9250 | 10000 | 9750 | 9250 |
| target 2, day folds, seed 0 | 3750 | 1500 | 3500 | 750 | 4250 |
| target 2, day folds, seed 1 | 7500 | 1250 | 4000 | 1000 | 8250 |
| target 2, day folds, seed 2 | 6000 | 1250 | 5000 | 1000 | 6500 |

## Resources

| part | units | wall, min | GPU reserved, MB | CPU peak, MB |
|---|---|---|---|---|
| t1_session_out_of_memory | 0 | 0.8 | not recorded | 5960 |
| t1_session | 1 | 1.4 | 270 | 4116 |
| t1_session_stopped | 4 | 5.5 | not recorded | not recorded |
| t1_session_surrogate_stopped | 0 | 0.4 | not recorded | not recorded |
| t1_session_s0 | 0 | 0.0 | 0 | 1814 |
| t1_session_s1_stopped | 0 | 0.6 | not recorded | not recorded |
| t1_session_s0 | 0 | 0.0 | 0 | 1597 |
| t1_session_s1 | 5 | 6.8 | 1056 | 4581 |
| t1_session_s2 | 5 | 7.0 | 1056 | 4525 |
| t1_session_surrogate_s0 | 5 | 10.1 | 1056 | 4391 |
| t1_session_surrogate_s1 | 5 | 10.2 | 1056 | 5058 |
| t1_session_surrogate_s2 | 5 | 10.0 | 1056 | 5122 |
| t2_day | 15 | 6.9 | 100 | 2652 |
| t1_block_0of2 | 150 | 47.2 | 68 | 2405 |
| t1_block_1of2 | 135 | 44.6 | 72 | 2528 |
| reference_10_bin_logistic | 5 | 1.1 | 5510 | not recorded |
| scoring | 330 | 1.3 | 0 | not recorded |
| t1_session_trial_shuffle_s0 | 5 | 6.9 | 1056 | 4347 |
| t1_session_trial_shuffle_s1 | 5 | 6.9 | 1056 | 4429 |
| t1_session_trial_shuffle_s2 | 5 | 6.9 | 1056 | 4445 |
| **sum of processes** |  | 174.8 |  |  |
