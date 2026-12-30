# W9 Day 1: Willett speech-BCI dataset card

All counts are from the files on disk (`progress/week9/willett_sessions.csv`, built by `scripts/w9_willett_survey.py`).
Other facts carry a source: [R] the deposit's readmes, [P] the Nature paper, [S] its Supplementary Methods, [C] the authors'
code (github.com/fwillett/speechBCI). Examples: `progress/week9/willett_examples.html`.

## The two releases are one deposit
The Brain-to-Text '24 data is `competitionData.tar.gz` inside the 2023 Nature deposit, cut from the `sentences` files [R].

| | 2023 Nature release | Brain-to-Text '24 |
|---|---|---|
| DOI | 10.5061/dryad.x69p8czpq, version of 2023-09-01 | same |
| licence | CC0 1.0 (Dryad record) | same |
| files | `sentences`, `diagnosticBlocks`, `tuningTasks` | `competitionData` |
| size, tar.gz | 14.80 + 0.61 + 0.94 GB | 3.67 GB |
| size, unpacked | 14 + 0.6 + 0.9 GiB | 6.5 GiB |
| participant | T12: bulbar-onset ALS, can vocalise, speech not intelligible [P] | same |
| trials | 10,900 sentences; 2,048 diagnostic; 3,140 tuning | 8,800 train, 880 test, 1,200 held out |
| sessions | 24 sentence, 16 diagnostic, 4 tuning files | 24 train, 24 test, 15 held out |
| recorded time | 33.0 h sentences, 2.3 h diagnostic, 3.7 h tuning | 18.8 h |
| layout | one continuous array per session | one array per trial |
| **go-cue and delay timing** | **yes**: `goTrialEpochs`, `delayTrialEpochs`, and `trialState` per bin | **no**: go period only, delay cut off |
| labels | sentence text; cue word, phoneme or movement | sentence text; held-out text replaced by "HELD OUT" |
| microphone | loudness per bin, raw audio, MFCCs (not on 04-21) | none |
| format | MATLAB `.mat`, read with scipy | same |

The 10,900 sentences plus the 1,200 held-out ones give the 12,100 of the paper.

Sentence sessions (2022): 04-28, 05-05, 05-17, 05-19, 05-24, 05-26, 06-02, 06-07, 06-14, 06-16, 06-21, 06-23, 06-28, 07-05,
07-14, 07-21, 07-27, 07-29, 08-02, 08-11, 08-13, 08-18, 08-23, 08-25. In 06-23, 08-18, 08-23 and 08-25 T12 mouthed the
sentences without voice. Diagnostic blocks: 16 days, 06-16 to 08-25. Tuning: 04-21 (two), 04-26, 05-03.

**How it got here.** Dryad blocks downloads from new accounts for up to 3 weeks, so the owner downloaded the archives in a
browser. All four archives and the readmes match the sha-256 that Dryad publishes. md5 values are in
`data/willett/MD5SUMS.txt`. Not copied: the language models and `derived.tar.gz`.

**Other data.** Brain-to-Text '25 exists (doi 10.5061/dryad.dncjsxm85, 11.6 GB, participant T15) and was not downloaded.
The 2021 handwriting BCI data (`handwritingBCIData.tar.gz`) is on the owner's machine under `willett-hand-writing/`. It has not
been opened.

## Recording
- **Arrays:** four 64-channel arrays, 256 channels. Columns 1-128 are area 6v (speech motor cortex), 129-256 area 44 (part of
  Broca's area) [R].
- **Use 6v only,** as the authors do [P, R]. In session 04-28, area 44 also shows brief bursts across many channels at once
  while T12 speaks. The cause is not known; they look like an artefact.
- **Active channels** (2 Hz or more at -4.5 x RMS, whole session), sentence sessions: 113-127 of 128 in 6v, 112-128 in area 44.
  Diagnostic files: 112-125 and 112-122. Tuning files: 117-126 and 104-118.
- **Features, 20 ms bins** [R]: threshold crossings at -3.5, -4.5, -5.5 and -6.5 x RMS (`tx1` to `tx4`) and spike-band power
  (`spikePow`). The readme suggests `tx1` with `spikePow`; the page and counts here use `tx2`.
- **These are not single neurons.** A channel mixes several nearby cells.
- **Drift is severe** [R]. Normalise within each block.

## Trial structure
| files | delay (s) | go period (s) | after it |
|---|---|---|---|
| sentences, 04-28 and 05-05 | 8.0-9.0 | 4.2-18.4, mean 10-11 | next trial at once |
| sentences, 05-17 | 5.0-9.0, median 5.5 | mean 7.0 | next trial at once |
| sentences, 05-19 onward | median 3.4-3.5, range 1.9-4.1 | session means 5.0-7.2 | next trial at once, or playback |
| 50 single words | 2.0-3.0 | 2.0 | next trial at once |
| phonemes | 1.7-2.8 | 1.7 | next trial at once |
| orofacial movements | 2.0-3.0 | 1.0 | 1.0 s return to neutral |
| diagnostic, 7 words and "do nothing" | 1.4-2.5 | 2.0 | next trial at once |

The sentence delays differ from the paper's table (4.0-5.0 s). Use the files.

- **Go period:** from the green square to T12's button press. In the 20 sessions with voice, the first sound comes 0.91 s
  after the cue and 0.60 s of silence precedes the button (median of the session medians; `scripts/w9_willett_voice.py`). The
  threshold is 20 % of the way from the delay's median loudness to the trial's peak. At 10 % and 30 % the numbers are
  0.87 / 0.56 s and 0.94 / 0.64 s. Session 05-26 gives 0.22 / 0.04 s, which is not real:
  its microphone is as loud in the silent delay as in the go period.
- **Playback:** from 06-14 on, real-time blocks have a further period, 157 minutes in all, coded 3 in `trialState`. The
  readme does not document code 3. From [S] it should be the computer reading the decoded sentence aloud.
- **No instructed rest in the sentence files.** Recording also stops between blocks [R].
- **Instructed rest elsewhere:** 256 "do nothing" trials in the diagnostic files and 76 in the tuning files.

**There is no per-bin phoneme or word timing.** Phoneme sequences can be generated from the text, without times [S].
`decoderOutput` holds the authors' real-time phoneme guesses. It comes from a decoder trained on the text, so label-free code
must not use it.

## Splits
Per day: the first two blocks are held out, the last valid block is `test`, the rest is `train` [R]. Fifty-word-set and repeated
sentences are left out of all three [R]. There is no official split for the continuous files. For us, whole blocks should be
held out, since normalisation and drift are per block.

## Fly comparison
| | fly (T15 to T19) | Willett, area 6v |
|---|---|---|
| time bin | 50 ms | 20 ms. 50 is not a multiple, so use 40 ms (2 bins) or 60 ms (3 bins) |
| signals | about 6,000 active neurons, single cells | 128 channels, 113-127 active, several cells each; doubled if power is added |
| state segment | 2 s = 40 bins | 2 s = 100 bins, or 50 bins of 40 ms |
| natural state length | 2 s, one switch at a fixed time | delay about 3.5 s, go about 5-7 s, both variable |
| amount | 4 s episodes | 33 h; one session is 37-118 minutes |
| state label | exact, from the simulation | the task's timing; what T12 was doing is not observed |
| nearest T17 rung by signal count | - | between about 60 single neurons (0.515) and 64 pooled regions (0.765) |

The last row compares signal counts only. It is not a forecast.

## Recommendation
**Primary: the 2023 `sentences` files.** Week 9 needs a state that switches over time and a record of when it switches. These
files are continuous and mark every delay and go period per bin. The '24 benchmark keeps only the go period, so every bin would
have the same state. Its strength, a fixed split for scoring sentence text, is not what we test.

**State mapping: preparing (delay) against attempting speech (go), on `sentences`.** The planned rest / attempted speech /
post-speech does not fit: there is no instructed rest, and only real-time blocks have a period after speech. The switch is
visible in the averages: 6v rises a few tenths of a second after the go cue in all three sessions plotted, mouthed speech
included.
- Leave out the playback period, or start with open-loop blocks, which have none.
- Score with and without the first second after the go cue. T12 is mostly not yet speaking then, though 6v is already active.

**Second test, with real rest: rest / preparing / attempting a word, on `diagnosticBlocks`.** Words exceed rest in 6v on 16 of 16
days (0.3-1.3 s after the cue). It is small: 256 rest trials of about 4 s, delay included.

**Something finer, for later:** in 19 of the 20 sessions with voice (not 05-26), microphone loudness could split the go period into speaking and
silent bins.

Trial timing is the label in all of these. The loader keeps it apart: `load_neural` and `segments` are the label-free path.

## Reproduce
```
python scripts/w9_willett_fetch.py --verify-only    # archives already in data/willett/: check sha-256, unpack, md5
python scripts/w9_willett_survey.py                 # willett_sessions.csv
python scripts/w9_willett_voice.py                  # first sound and silence before the button
python scripts/w9_willett_page.py                   # willett_examples.html
pytest -q tests/test_w9_willett.py
```
Set `FLYBRAIN_WILLETT_DIR` to use a data folder outside this checkout. The default is `data/willett/`.
