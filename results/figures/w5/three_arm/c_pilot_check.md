# T11 arm C pilot check (real wiring, pilot episodes 1, 4, 5, 7, 13, 20)

Mean rate (Hz) of the central modulator targets per 2 s segment, arm A (v1) vs arm C.
Bias at c = 1: thirst NPFL1-I 20 Hz, arousal LC10a 4 Hz (Lead decision, option 3), tau 1 s.

| target | ep | segment | A | C |
|---|---|---|---|---|
| LC10a (275) | 1 | arousal | 0.000 | 2.469 |
| LC10a (275) | 13 | arousal | 0.000 | 1.735 |
| LC10a (275) | all other segments | - | 0.000 | 0.000 |
| NPFL1-I (2) | 5 | thirst / following baseline | 0.00 / 0.00 | 8.25 / 5.75 |
| NPFL1-I (2) | 7 | thirst / following baseline | 0.00 / 0.00 | 14.50 / 7.25 |
| NPFL1-I (2) | 1, 13 | arousal (driven by P1 in A too) | 19.25, 12.75 | 19.00, 11.25 |

The targets respond only while c_s > 0 (in the state segment and, through tau = 1 s, the decay into
the next segment). Expected mean c over a 2 s segment from rest is about 0.57 x level / ref; LC10a at
1.7-2.5 Hz matches 4 Hz x c. Stability of the pilot episodes: max 50 ms-bin fraction above 200 Hz
0.000-0.0x % (run_log.txt).
