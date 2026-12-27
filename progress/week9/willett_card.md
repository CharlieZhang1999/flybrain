# W9 Day 1: Willett speech-BCI dataset card

**Status: draft. No recording has been downloaded yet.** Dryad serves files only to signed-in users,
and on 2026-12-27 it refused our valid token: "This new account is not yet able to download data. Downloads will be
enabled within 3 weeks after account creation." Rows marked
*pending* need the files or their readmes and are not guessed. Everything else has a source: [D] Dryad page and API,
[P] Nature paper (Europe PMC full text), [S] its
Supplementary Methods, [C] the authors' code (github.com/fwillett/speechBCI), [B] a later paper
that describes the benchmark (arXiv 2603.14002).

## The two releases are one deposit
The Brain-to-Text '24 data is not a separate Dryad record. It is `competitionData.tar.gz` inside the 2023 Nature
deposit [C]. One licence, one participant and one download gate therefore cover both.

| | 2023 Nature release | Brain-to-Text '24 |
|---|---|---|
| DOI | 10.5061/dryad.x69p8czpq, latest version published 2023-09-01 [D] | same |
| licence | CC0 1.0 [D] | same |
| files | `sentences` 14.80 GB, `tuningTasks` 0.94 GB, `diagnosticBlocks` 0.61 GB (tar.gz) [D] | `competitionData` 3.67 GB (tar.gz) [D] |
| size unpacked | *pending* | *pending* |
| participant | T12: bulbar-onset ALS, can vocalise, speech not intelligible [P] | same |
| sentences | 12,100 in total [D] | 8,800 train, 880 test, 1,200 held out [B] |
| sessions | 24 sentence sessions listed in the code, 2022-04-28 to 2022-08-25 [C]; tuning tasks on 2022-04-21, 04-26 and 05-03 [C]; 27 sessions of all kinds [S]; count on disk *pending* | same 24 names are looped over [C]; count on disk *pending* |
| layout | one continuous array per session, trials given as index ranges [C, for tuningTasks; `sentences` *pending*] | one array per trial [C] |
| go-cue and delay timing | `goTrialEpochs`, `delayTrialEpochs` [C, for tuningTasks; `sentences` *pending*] | the authors' code reads none; *pending* |
| labels | sentence text; cue identity for words, phonemes and movements [C, D] | sentence text; removed for the held-out part [C] |
| format | MATLAB `.mat`, read with scipy [D] | same |

Sentence sessions listed in the code [C]: 04-28, 05-05, 05-17, 05-19, 05-24, 05-26, 06-02, 06-07, 06-14, 06-16,
06-21, 06-23, 06-28, 07-05, 07-14, 07-21, 07-27, 07-29, 08-02, 08-11, 08-13, 08-18, 08-23, 08-25 (all 2022). The code
marks 06-23, 08-18, 08-23 and 08-25 as silent (non-vocal) speech. Later papers say 25 sessions; to be settled from the
files.

Not planned for download, agreed with the coordinator: the two language models (52 GB) and `derived.tar.gz` (8 GB of RNN
training files). Week 9 does not use them.

**Brain-to-Text '25** exists: doi 10.5061/dryad.dncjsxm85, 11.6 GB, a different participant (T15, 256 electrodes) [D].
It sits behind the same sign-in, so it is not a way round the block. Not downloaded.

## Recording
- **Arrays:** four 64-channel arrays, 256 channels. Two are in area 6v (speech motor cortex) and two in area 44 (part
  of Broca's area) [P]. Columns 1-128 are 6v and 129-256 are 44 [C].
- **Use 6v only.** Area 44 carried little or no information about speech, and the authors dropped it [P].
- **Active channels:** on average 119.6 +- 5.0 of the 128 electrodes in 6v fired at 2 Hz or more, over days 27-148 after
  the implant [S].
- **Features, 20 ms bins** [D]: threshold crossings (`tx1` to `tx4`, one per threshold) and spike-band power
  (`spikePow`) [C]. The paper's main threshold is -4.5 x RMS; -3.5 decoded slightly better [P]. Which `tx` is which is
  *pending*.
- **These are not single neurons.** A channel's crossings mix several nearby cells.
- **Drift:** the authors normalise per block and train a separate input layer per day [P, C]. Block-wise
  normalisation is the minimum for us too.

## Trial structure
| task | delay | go period | after it |
|---|---|---|---|
| sentences | 4.0-5.0 s, mean 4.5 | until T12 presses a button | next trial at once |
| 50 single words | 2.0-3.0 s, mean 2.5 | 2.0 s | next trial at once |
| phonemes | 1.8-2.8 s, mean 2.3 | 1.7 s | next trial at once |
| orofacial movements | 2.0-3.0 s, mean 2.5 | 1.0 s | 1.0 s return to neutral |
| diagnostic block | 1.5-2.5 s, mean 2.0 | 2.0 s | next trial at once |

All from [S], table 3. Delays are drawn at random within the range.

- **Delay:** a red square and the sentence appear. T12 reads it and prepares.
- **Go:** the square turns green and T12 attempts the sentence, aloud or mouthed depending on the session.
- **There is no rest period between sentence trials** [S]. Blocks last 5-10 minutes without a break.
- **Real-time blocks differ:** after the button press the computer reads the decoded text aloud, and T12 presses again to
  continue [S]. T12 is listening then, not resting. How the files mark this is *pending*.
- **True rest does exist in `diagnosticBlocks`:** seven words plus a "do nothing" condition, 8 repetitions each. The paper
  lists 12 days with a vocal diagnostic block [S]. That is about 8 rest trials of 2 s per day, so it is small.

**There is no per-bin phoneme or word timing** in any source read so far. Phoneme sequences are generated from the
sentence text with a dictionary and carry no times [S, C]. The "silence" token after each word does not mean literal
silence [S]. `audioEnvelope` (microphone loudness) is in the continuous files [D] and could mark real voicing onset.

## Splits
Each day's last block (40 sentences) is `test`, the first two (80 sentences) are `competitionHoldOut` without text, and
the rest is `train` [C]. The 2023-09-01 version fixed wrong 05-19 and 05-26 splits, an overlap on 06-21 and a mistimed
06-28 block [D]. Older copies should not be used.

## Fly comparison
| | fly (T15 to T19) | Willett, area 6v |
|---|---|---|
| time bin | 50 ms | 20 ms; 50 ms is not a multiple, so use 40 ms (2 bins) or 60 ms (3 bins) |
| signals | about 6,000 active neurons, single cells | 128 channels, multi-unit; doubled if power is added |
| state segment | 2 s = 40 bins | 2 s = 100 bins of 20 ms, or 50 bins of 40 ms |
| recording | 4 s episodes, one switch at a fixed 2 s | continuous, switches at variable times |
| closest rung of the T17 ladder | - | between 1 % of neurons (about 60 cells, 0.515) and 64 pooled regions (0.765) |
| state label | known exactly from the simulation | only task timing; what T12 was really doing is not observed |

The ladder row is a comparison of channel count only, not a forecast.

## Recommendation (provisional until the files are read)
**Primary: the 2023 `sentences` files, not the '24 benchmark.** Week 9 needs a state that changes over time and a record
of when it changes. The continuous files are the ones expected to carry the go cue and the delay. The benchmark cuts the recording into single trials, and the authors' code finds no timing in it. Its
strength, a fixed split for scoring sentence text, is not what we test. If the `sentences` readme shows no epochs, the
fallback is `tuningTasks`, where the epochs are confirmed by the authors' code.

**State mapping, provisional: two states on `sentences`, preparing (delay) and attempting speech (go).** They alternate at
variable times. Every delay is longer than the fly's 2 s segments; go-period lengths are *pending*. The planned three states do not fit this task:
- **Rest:** sentence blocks have none. The delay is not rest: T12 is reading and preparing, and the paper decodes the
  upcoming word from delay activity in the ventral 6v array.
- **Post-speech:** the next sentence appears at the button press. Only the real-time blocks have a period after it.

**For a rest check, use the "do nothing" trials in `diagnosticBlocks`** (rest / preparing / attempting a word). It is the
only instructed rest in the deposit found so far, on 12 or more days, but it is too small to be the primary set. It is a
0.6 GB download, so it is worth getting early.

Two cautions for Day 2. The sentence appears on screen at the start of the delay, so a preparing / attempting split could
partly reflect reading. The first few hundred ms of the go period are reaction time, labelled as speech.

## Reproduce
```
python scripts/w9_willett_fetch.py          # needs DRYAD_TOKEN in .env; checks Dryad's sha-256, writes MD5SUMS.txt
python scripts/w9_willett_fetch.py --verify-only    # for files downloaded in a browser into data/willett/
pytest -q tests/test_w9_willett.py
```
The loader keeps trial timing on the label side. If the state is defined from timing, then timing is the label, and
label-free code must not see it. `load_neural` and `segments` are the label-free path.
