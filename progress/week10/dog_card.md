# W10 Day 1: dog EEG dataset card (Boros, Magyari et al. 2024)

Counts come from the files on disk (`dog_sessions.csv`, built by `scripts/w10_dog_survey.py`). Examples, for the owner:
`dog_examples.html`. Nothing has been decoded.

## Read this first: what differs from the plan
1. **There are 4,232 sound trials, not 8,468.** The marker files write each marker on two lines (`trigger` and `stimtype`), and the
   plan counted lines. Dog 21 has 396 trials, not 792. Every count below is in real sound onsets.
2. **Marker times are wrong in all 23 concatenated files we opened.** From the second part of such a file on, the marker file is
   too early by 2.4 to 109 s, compared with the Trigger channel stored in the same samples as the EEG. This moves 980 of the 3,334
   development onsets. The loader corrects it, and every onset then lands within 3 samples (6 ms) of a recorded pulse.
   The 8 concatenated files of the fresh dogs are not checked yet.
3. **The word probably does not start at sound onset.** The press release gives the phrase "Zara, look, the ball". The files
   mark only the start and end of the sound (median 2.6 s). The planned T2 window, 0 to 1 s after onset, may therefore hold the
   dog's name instead of the word.
4. **FCz is unusable in 25 of the 61 development sessions.** It sits at the amplifier limit for more than half of the session.
5. **Two sessions are at 100 Hz, not 500:** 24_s4 and 26_s2. They also lost many markers.

## The deposit
| | |
|---|---|
| data | Figshare 24499297, version 1, 2024-04-04, doi 10.6084/m9.figshare.24499297 |
| paper | Boros M, Magyari L, Morvai B, Hernández-Pérez R, Dror S, Andics A. Neural evidence for referential understanding of object words in dogs. Current Biology 34(8), 1750-1754 (2024), doi 10.1016/j.cub.2024.02.029 |
| files | 236, 1.107 GB. We keep 233 (0.977 GB) and skip the 3 videos |
| check | size and md5 as Figshare lists them; sha-256 in `data/manifests/dog_boros2024.sha256` |
| content | 27 dogs (numbers 0 to 28, without 4 and 17), 76 sessions, 19.9 h |
| also there | trigger codes, three MATLAB scripts, one trial-count table (.xls) |

**Licence: CC BY 4.0.** Source: the DataCite record of the DOI (`rightsIdentifier` cc-by-4.0), accepted by the Chief Of Staff on
2027-01-01. The licence field of the Figshare API is empty. Any figure must credit Boros, Magyari et al. 2024, link the licence and
say what was changed.

## Recording
- **Channels:** F7, Fz, F8, FCz, A1, Cz, in that order in the file, plus `Trigger`. 500 Hz except the two sessions above. 32-bit float, µV.
- **`Trigger` holds the word codes.** `load_eeg` never returns it.
- **Signals are raw:** large offsets, strong 50 Hz mains, and eye and muscle artefacts of several hundred µV.
- **Blank stretches.** In 12 of the 61 development sessions the file holds the amplifier's test signal for a while instead of EEG: all
  six channels at 0, or all at 100 µV, in turns of about one second. Share of the file: 24_s4 81 %, 11_s1 68 %, 0_s2 28 %, 2_s9 21 %,
  21_s3 17 %, 2_s10 11 %, 0_s1 10 %, 0_s4 8 %, 24_s3 5 %, 22_s3 1.4 %, 8_s1 0.6 %, 3_s1 0.2 %. No trial touches one (1.6 s
  before to 6 s after sound onset), but they would distort any average over the whole file. `blank_samples` finds them. The 100 is stored
  as 99.99988, so a test for exactly 100 misses about half.
- **Saturated channels** (beyond 500,000 µV for more than half of the session): 26 of 61 development sessions. FCz in 25, F8 in 5,
  F7 in 1. Fz, Cz and A1 never.

## One trial
| step | median | range |
|---|---|---|
| trial start to sound on | 1.54 s | |
| sound on to sound off | 2.60 s | 1.07-4.98 s (complete sounds; one incomplete sound in 26_s1 lasts 0.62 s) |
| sound on to object | 3.65 s | 2.10-6.04 s |
| sound on to trial end | 5.74 s | 3.94-8.11 s |

From 4,177 complete trials, which have every marker from sound on to trial end. The start marker is often lost at the beginning
of a file, so it is not required.

**Check against the authors' table.** Their .xls lists match and mismatch trials for 67 sessions. Our counts agree in all 67. The
table leaves out dogs 3, 11 and 18 and sessions 0_s1 to 0_s3.

## Dogs
| dog | sessions | sounds | complete | words 1-5 | match / mismatch | minutes | |
|---|---|---|---|---|---|---|---|
| 0 | 9 | 345 | 345 | 69 70 66 68 72 | 172 / 173 | 125 |  |
| 1 | 2 | 210 | 210 | 42 42 42 42 42 | 105 / 105 | 42 |  |
| 2 | 3 | 300 | 300 | 60 60 60 60 60 | 150 / 150 | 93 |  |
| 3 | 1 | 30 | 30 | 6 6 6 6 6 | 15 / 15 | 14 |  |
| 5 | 1 | 59 | 59 | 11 12 12 12 12 | 30 / 29 | 9 |  |
| 6 | 1 | 118 | 118 | 23 24 24 23 24 | 59 / 59 | 19 |  |
| 7 | 1 | 63 | 63 | 12 12 14 13 12 | 33 / 30 | 11 |  |
| 8 | 2 | 180 | 180 | 36 36 36 36 36 | 90 / 90 | 36 |  |
| 9 | 3 | 272 | 272 | 55 54 55 54 54 | 135 / 137 | 58 | fresh |
| 10 | 3 | 220 | 220 | 46 44 45 43 42 | 110 / 110 | 63 | fresh |
| 11 | 2 | 53 | 30 | 6 6 6 6 6 | 15 / 15 | 33 |  |
| 12 | 3 | 180 | 180 | 36 36 36 36 36 | 90 / 90 | 59 |  |
| 13 | 3 | 120 | 120 | 24 24 24 24 24 | 60 / 60 | 28 | fresh |
| 14 | 1 | 30 | 30 | 6 6 6 6 6 | 15 / 15 | 11 |  |
| 15 | 2 | 154 | 154 | 30 30 32 31 31 | 77 / 77 | 28 | fresh |
| 16 | 4 | 155 | 155 | 32 30 30 32 31 | 78 / 77 | 46 |  |
| 18 | 3 | 120 | 120 | 24 24 24 24 24 | 60 / 60 | 29 |  |
| 19 | 4 | 132 | 132 | 25 27 28 26 26 | 68 / 64 | 54 | fresh |
| 20 | 2 | 120 | 120 | 24 24 24 24 24 | 60 / 60 | 40 |  |
| 21 | 5 | 396 | 396 | 79 80 80 77 80 | 199 / 197 | 114 |  |
| 22 | 5 | 270 | 270 | 54 54 54 54 54 | 135 / 135 | 74 |  |
| 23 | 4 | 182 | 182 | 37 36 36 36 37 | 91 / 91 | 51 |  |
| 24 | 5 | 140 | 135 | 25 27 29 27 27 | 68 / 67 | 73 |  |
| 25 | 1 | 30 | 30 | 6 6 6 6 6 | 15 / 15 | 6 |  |
| 26 | 2 | 53 | 26 | 5 4 6 6 5 | 13 / 13 | 22 |  |
| 27 | 1 | 60 | 60 | 12 12 12 12 12 | 30 / 30 | 19 |  |
| 28 | 3 | 240 | 240 | 48 48 48 48 48 | 120 / 120 | 41 |  |
| all | 76 | 4,232 | 4,177 | | 2,093 / 2,084 | 1196 | |

Every dog has five words. Word numbers mean different words in different dogs. Trials per session are in `dog_sessions.csv`:
30 in half of the files that hold a single recording, 5 to 120 overall.

## Stimuli
- **Recordings are reused in some dogs.** In 11 of the 22 development dogs (1, 3, 5, 6, 7, 11, 12, 14, 16, 18 and 20) each
  word has only 2 or 3 distinct sound lengths over all trials, so the same 2 or 3 recordings were probably played again and again.
  In the other dogs nearly every trial has its own length.
- **Sound length gives the word away** in the dogs with reused recordings. Label-free code may use sound offset to
  cut a window of fixed length, but never the length itself.
- **Trial order comes from a small set of lists.** The 89 recordings inside the development files use 36 orders, and ten orders
  are shared between recordings. Dogs 16 and 22 each got one order twice. A decoder that sees trial position could learn it.

## Anomalies, all kept and flagged
| session | what | what we do |
|---|---|---|
| 11_s1 | marker codes damaged (29,725 zeros, periodic 220, object codes wrong); markers stop after 6 of 26 minutes | 23 sound onsets used, no words |
| 11_s2 | only `trigger` lines, no `stimtype` | read normally, 30 trials |
| 5_s1 | marker file kept the authors' name | found through the header |
| 24_s4 | 100 Hz, markers lost | 5 onsets, no complete trial |
| 26_s2 | 100 Hz, markers lost | 24 onsets, no complete trial |
| 26_s1 | some markers lost | 29 onsets, 26 complete |
| 2_s9 | 26 minutes recorded after the last trial | nothing to do |
| several | code 255 (start or break of a recording), code 6 (2020 sessions); neither is in the code list | ignored |

- **Small marker drift, not corrected.** In 21_s4 the marker file falls behind the recorded pulses step by step, to 3 samples (6 ms) at
  the end. In 0_s4 and 2_s11 it reaches 2 samples, and in 15 other development sessions 1 sample. The loader corrects only the
  large shifts of concatenated files.
- **Long gaps between trials** in the development set: 0_s4 820 s, 21_s4 522 s, 21_s3 418 s, 16_s1 332 s, 0_s9 295 s.
- **Session numbers are not days.** 24_s4 and 24_s5 share a date, as do 2_s9 and 2_s10, 21_s2 and 21_s3, and 9_s1 to 9_s3.
- **15_s1** was recorded under dog number 4, according to its header.

## Fresh set and folds
**Fresh dogs: 9, 10, 13, 15, 19.** Drawn once with `default_rng(0)` from the 17 dogs with at least 100 sound onsets, without dogs
0 and 21, which the examples page opens. The plan's limit of 200 was in doubled counts. The Chief Of Staff agreed to 100 before the
draw.

Of the fresh dogs, Day 1 read headers and marker files only. That included, before the draw, a listing of their word counts and
sound lengths. Their EEG was downloaded and checksummed, not opened. The loader refuses it without `allow_fresh=True`.

Folds for the other 22 dogs are in `results/w10/folds/dogs.json`. No fold has been run.
- Two or more usable sessions: leave one session out.
- One usable session with two or more recording parts (dogs 5, 6, 7, 27): leave one part out. The last part of dog 7 has only 3
  trials and is joined to the one before.
- Otherwise: 5 contiguous blocks of trials.
- The same file gives each dog's usable channels (3 to 5, FCz never) and its kind of stimuli.
- For words (T2), 11_s1, 24_s4 and 26_s2 are left out because they have no complete trial. Dogs 11 and 26 then have one session
  and use blocks.

- For hearing against silence (T1), 11_s1 and 24_s4 are left out because fewer than 10 sounds have an offset marker. Dog 11 then uses
  blocks there too.

## Two joins placed by hand: 6_s1 and 28_s1
The rule puts both in the wrong place. It puts a join at the largest one-sample jump. In these two that jump is weak: 6 and 8 times the
median step. At the other joins it is 12 to 1,700 times, except the first join of 6_s1 (8). The 50 Hz mains hum gives a second,
independent sign: its phase breaks where two recordings meet. At the other 29 joins of the 500 Hz files the phase breaks at the
rule's join too. In 12_s1, 12_s3 and 20_s1 this evidence is weak, but the jump itself is clear (58, 172 and 735 times).

| session | the rule's join | what is there | real join | evidence |
|---|---|---|---|---|
| 6_s1 | 299,215 | mains phase runs on (0.02 rad), no change of level | 298,950 | phase turns by 3.0 rad, F8 drops by about 550 µV and stays there |
| 28_s1 | 303,042 | mains phase runs on (0.07 rad), no change of level | 304,100 | phase turns by 0.7 rad, level steps of 290 to 1,290 µV in every channel but FCz |

- **Corrected.** The real joins are named in the code (`JOIN_AT` in `scripts/w10_dog_features.py`). Features and labels were rebuilt. The
  other 59 sessions did not change.
- **Size of the error:** 0.53 s and 2.1 s. No sound and no scored bin lay between the wrong and the real join. The nearest scored bin is
  0.8 s from the real join in 6_s1 and 19 s in 28_s1.
- **Counts.** A new stretch starts its 60 ms bins at another sample, so a few bins at class edges change class:

| | silence | hearing | ambiguous | no class | all bins |
|---|---|---|---|---|---|
| 6_s1, before | 4,454 | 4,269 | 505 | 10,089 | 19,317 |
| 6_s1, after | 4,451 | 4,268 | 507 | 10,091 | 19,317 |
| 28_s1, before | 5,055 | 5,076 | 510 | 9,515 | 20,156 |
| 28_s1, after | 5,054 | 5,073 | 522 | 9,507 | 20,156 |
| all 61 sessions, before | 144,132 | 142,581 | 14,148 | 595,288 | 896,149 |
| all 61 sessions, after | 144,128 | 142,577 | 14,162 | 595,282 | 896,149 |

The numbers of T2 windows, kept T3 trials and shortened silence windows did not change.

## First look at dogs 21 and 0
- **The examples page filters each session in one go, across blank stretches and joins.** The Day 2 pipeline filters each stretch on its
  own, with a steeper high-pass (order 5, not 2). So the jump into and out of a blank can leak into the EEG next to it on the page.
  No trial touches a blank. The averages on the page are for looking only, and no result uses them.
- **Sound onset:** Cz shows a small positive peak near 0.3 s in both dogs.
- **Match against mismatch at Fz, 200-600 ms:** mismatch is lower by 5.1 µV (standard error 4.4) in dog 21 and by 1.7 µV (2.6) in
  dog 0. Neither is clear on its own.
- **Artefacts cost many trials at Fz.** With the authors' 110 µV limit, 109 of 396 sound-onset trials survive in dog 21 and 150 of
  345 in dog 0.

## Reproduce
```
python scripts/w10_dog_fetch.py      # download and verify, under a minute here
python scripts/w10_dog_folds.py      # fresh.json, dogs.json
python scripts/w10_dog_survey.py     # dog_sessions.csv and the numbers above
python scripts/w10_dog_page.py       # dog_examples.html
pytest -q tests/test_w10_dog.py
```
Python needs numpy, scipy, pandas and matplotlib. MNE is not used. `FLYBRAIN_DOG_DIR` points to a data folder elsewhere.
