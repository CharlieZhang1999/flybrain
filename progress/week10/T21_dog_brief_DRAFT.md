# T21 brief, DRAFT: which word did the dog hear? (Weeks 10 and 11)

**DRAFT, 2027-01-01. Not locked.** The Chief Of Staff locks it before any run that gives a score. The scripts refuse to run until then. No dog recording
has been decoded. The Chief Of Staff answered the nine open questions of the first draft, and four follow-up
choices, on 2027-01-01. The answers are built in.
What is still open is at the end. Day 2 preparation filled in details of the method; they are listed under "Set in Day 2 preparation".

Basis: the plan approved on 2027-01-01, the Willett brief (T20), and the Day 1 card (`progress/week10/dog_card.md`).

## Question
Can the label-free pipeline used for the fly and for Willett find, in dog EEG, when a dog hears speech and which of five words it
hears? How does the result compare with the human word task at matched recording quality?

Word identity here means telling sounds apart. It does not show that the dog understands the word.

## Fixed method (no tuning on the dogs)
- **Times:** only from `w10_dog.sound_on`, `sound_off` and `events`, which correct the marker shift. Never from a `.vmrk` directly.
- **Filter:** 0.1-35 Hz, as the authors use, for all targets. Butterworth, forward and backward, order 5 for the high-pass and 6 for the
  low-pass: what FieldTrip 20200409 does with the authors' settings.
- **Artefacts, T1 and T2:** clip the filtered signal at ±110 µV. No trial is dropped. The clipped fraction is reported per dog.
- **Artefacts, T3:** the authors' drop rule exactly (see T3).
- **Blank samples** (the amplifier's test signal, all channels at 0 or all at 100 µV; `w10_dog.blank_samples`) are left out of the
  z-scoring mean and SD and of every window and training segment. A window or segment that touches one is not used
  (`w10_dog.clear`). Blanks are found on the raw signal of all six channels, before FCz is dropped. Tests cover this.
- **Filter at blanks:** each stretch between blanks is filtered on its own, so that the jump to 0 does not leak into the EEG.
- **Samples at the amplifier limit** (raw signal of any kept channel beyond 500,000 µV) do not enter the z-score mean and SD. They keep
  their value, so no bin, window or trial is lost. A stretch with under 10 s of other samples uses all of its samples for the mean
  and SD, and is left out of label-free training (next section).
- **Order of steps:** find blanks, filter, clip, z-score within recording part (`w10_dog.zscore`), 60 ms bins.
- **Latents:** early-stopped CEBRA-Time with the T16/T17 settings, as adapted for recordings of unequal length in T20 Amendment 1 B.
- **Hard decoder:** k-means with K = 16 on training bins, each cluster named by its majority training label (T18).
- **Confidence:** as in T20.
- **Scope:** everything is within one dog. Words differ between dogs, so there is no cross-dog word model.
- **Transfer from Willett:** protocol, controls, scorer and ladder. No weights.

### Left out of label-free training: four saturated stretches
Under 10 s of each lies below the amplifier limit. They are 22,186 of the 896,149 development bins. No other stretch is left out. Label-free
fits take their rows from `train60` in the feature files, which is False for these bins.

| session | samples (start to stop) | samples in all | below the limit | 60 ms bins | sounds |
|---|---|---|---|---|---|
| 2_s9 | 801,102 to 1,305,053 | 503,951 (1,007.9 s) | 20 (0.04 s) | 16,798 | 0 |
| 24_s3 | 257,750 to 265,700 | 7,950 (15.9 s) | 697 (1.4 s) | 265 | 0 |
| 24_s4 | 5,950 to 7,320 | 1,370 (13.7 s) | 638 (6.4 s) | 228 | 0 |
| 24_s4 | 16,360 to 45,730 | 29,370 (293.7 s) | 358 (3.6 s) | 4,895 | 5 |

24_s4 is at 100 Hz, the others at 500 Hz. T1, T2 and T3 leave 24_s4 out, so no scored trial is affected.

### What label-free code may use
- **Allowed:** `load_eeg`, its helpers, and the sound onset and offset markers. The label-free T2 run may cut its windows at the offset.
- **Not allowed:** word, object, match, object time, `markers()`, and the `Trigger` channel.
- **Never: the length of a sound** (offset minus onset). The onset and offset markers only cut windows of fixed length; they are never
  features. In the dogs with repeated recordings the length alone names the word. A test scans every `scripts/w10_*.py` for it. Two label-side
  functions are named exceptions: `hearing_mask` builds the T1 classes, and `sound_seconds` gives baseline (e) its input.

### Channels
FCz is dropped for every dog. Any other channel is dropped for a dog when it reaches the amplifier limit (500,000 µV) in more than 5 %
of that dog's trials, counted from 1.6 s before to 6 s after sound onset.

| dogs | channels | count |
|---|---|---|
| 12 | Fz, A1, Cz | 3 |
| 14 | Fz, F8, A1, Cz | 4 |
| 16, 18 | F7, Fz, A1, Cz | 4 |
| the other 18 development dogs | F7, Fz, F8, A1, Cz | 5 |

The human EEG-like rung uses the same channel count as the dog it is compared with. The lists are in `results/w10/folds/dogs.json`.
Fresh dogs get theirs by the same rule on the last day.

## Targets, ranked
1. **T1: hearing against the silence before the sound**, per 60 ms bin, chance 0.50. Hearing is sound on to sound off. Silence is a
   window as long as the sound, ending 0.1 s before its onset. Bins that touch the 0.1 s either side of onset are ambiguous and not
   scored. Where the previous trial has not ended, the silence window is cut short.
2. **T2: which of 5 words**, within dog, chance 0.20. Supervised ceiling, then label-free cluster purity and AMI, as in Willett
   target 4. Two windows, both fixed now:
   - **main: the last 1.0 s before sound offset.** The sounds appear to be phrases that end with the word ("Zara, look, the ball").
     The shortest complete sound lasts 1.07 s, so the window is always inside the sound. One incomplete sound, in 26_s1, lasts 0.62 s; T2
     uses complete trials only.
   - **second: 0 to 1 s after sound onset.**
3. **T3, a check and not a target:** the match/mismatch (N400) effect at Fz, 206-606 ms after the object. Trials run from -0.2 to 1 s, are
   detrended, and have the mean of -0.2 to 0 s removed. As in the authors' script
   (`analysis_OBJ_NAME_EEG_preproc_classicthrs_merged.m`, lines 143-168), a trial is dropped when any of the six channels goes beyond
   ±110 µV, or when max + |min| within 51 consecutive samples exceeds 120 µV. Their loop starts such stretches at samples 1 to 400 only,
   so this second check stops about 0.7 s after the object. We copy that. FCz is used here for dropping trials only, as they did.

## T2 is reported for two groups of dogs
**Rule.** Over all complete trials of a dog, count the distinct sound lengths of each word. Lengths within 8 ms of a neighbour count as
one. If no word has more than 3, the dog has **repeated recordings**, otherwise **many recordings** (or live speech).

| group | development dogs | with at least 100 trials |
|---|---|---|
| repeated recordings | 1, 3, 5, 6, 7, 11, 12, 14, 16, 18, 20 | 1, 6, 12, 16, 18, 20 |
| many recordings | 0, 2, 8, 21, 22, 23, 24, 25, 26, 27, 28 | 0, 2, 8, 21, 22, 23, 24, 28 |

Both groups count for HD3. The split is disclosure: with repeated recordings, a T2 success may mean that the recording was
recognised and not the word. Dog 8 is mixed: its first session has 3 lengths per word, its second nearly one per trial.

## Baselines and controls, run before any label-free run
- (a) Threshold on total activity per bin, fitted on training folds: the label-free floor.
- (b) Time since trial start only: a reference. For T1 it will be close to perfect, because silence always comes first.
- (c) Majority class.
- (d) **F7 and F8 alone**, same classifier, reported next to the full-channel score for T1. If (d) is within 0.05 of the full score, T1
  is flagged as possibly movement-driven. Dogs 14, 16 and 18 have only one of the two channels. Dog 12 has neither, so it gets no (d).
- (e) **Sound length alone** for T2: two versions, the same classifier and a nearest-length rule, on the same folds. The only input
  is offset minus onset. Both are reported per dog next to the supervised ceiling, and **HD3 uses the better one**. It is a label-side baseline and never reaches label-free code.
- Supervised ceiling: L2 logistic regression, same folds and seeds.
- Shifted labels: the label track moved by at least one whole trial. For HD1, 10 shifts per dog: the dog's control is their mean, and the
  verdict is on the median over dogs. The spread within each dog is reported. One shift can land in phase with the trials and score far
  from 0.50; a test on synthetic data shows this. For T2, word labels permuted within session.
- Surrogate recording: each channel shifted in time by its own random amount, within recording part.

## Folds
Fixed per dog, with the rule written out, in `results/w10/folds/dogs.json`. Three seeds.
- **Two or more usable sessions:** leave one session out.
- **One usable session with two or more recording parts** (dogs 5, 6, 7, 27): leave one part out. A part with fewer than 10 trials joins its
  neighbour; this affects dog 7 only (30, 30 and 3 trials become 30 and 33).
- **One session, one part** (dogs 3, 14, 25, and dogs 11 and 26 for T2): 5 contiguous blocks.

**Fresh dogs 9, 10, 13, 15, 19** stay closed until the last day.

- **T1** leaves out sessions with fewer than 10 sounds that have an offset marker: 11_s1 and 24_s4. Dog 11 then has one session and gets
  5 blocks.

## Set in Day 2 preparation
Accepted by the Chief Of Staff. No score was computed. Numbers are from `results/w10/labels/class_counts.csv` and the feature build.
- **Joins of concatenated files** also end a stretch. A join is not marked in the data. It is placed at the largest one-sample jump
  between the last sound of one part and the first of the next. Two joins are placed by hand (6_s1 at 298,950, 28_s1
  at 304,100; evidence in the card). The z-score is per stretch. Stretches under 10 s are not used.
- **T1 bins:** 144,128 silence, 142,577 hearing, 14,162 ambiguous (144,132, 142,581 and 14,148 before the two joins were
  corrected). The silence window is cut short in 439 trials.
- **T2 features:** 10 means of 100 ms per channel. 3,279 sounds are usable, which is every complete development trial.
- **T3 trials:** the authors' rule keeps 548 of 1,645 match and 576 of 1,637 mismatch trials. A dog needs 5 kept trials of each kind, which
  16 of 22 have
  (all but 3, 6, 11, 14, 18 and 24). Sessions at 100 Hz are left out, because the rule counts samples.
- **Baseline (a)** uses the root mean square over channels, because EEG is signed.
- **Baseline (e)** is also run as a nearest-length rule. A linear rule on one number cannot name 5 words with 3 lengths each, so
  the logistic version can look weak where the length gives the word away. HD3 uses the better of the two for each dog.
- **HD3 permutation test:** words permuted within session 1,000 times, the whole logistic fit repeated, choice of C included.
- **Supervised biGRU:** a second ceiling, the Week 5 network and search. 3 seeds.

## Hypotheses
| | statement | threshold |
|---|---|---|
| HD1 | Supervised T1 works; shifted labels are at chance | median balanced accuracy over dogs >= 0.70; median over dogs of the shift control (mean of 10 shifts per dog) within 0.03 of 0.50 |
| HD2 | Label-free T1 beats the floor | >= baseline (a) + 0.05 |
| HD3 | Supervised T2, main window, is above chance in some dogs, and not only through sound length | in at least a third of dogs with at least 100 real trials (**units wait for the owner**): permutation p < 0.05 **and** balanced accuracy >= baseline (e) + 0.05, where (e) is the better of its two versions in that dog |
| HD4 | Label-free clusters carry word information, main window | AMI above shuffled by more than one fold SD |
| HD5 | Match and mismatch differ at Fz, 206-606 ms (weaker than planned) | cluster permutation p < 0.05; direction reported, not pre-specified |
| HD6 | Dog T2 ceiling is reported against the human EEG-like rung | same features, same channel count per dog; a report, no pass mark |

**HD3 is a correction of units, not a new threshold, and waits for the owner.** The plan said 200 trials but counted each marker
twice, so 200 meant 100 real trials. In real trials, 14 development dogs qualify, so a third means at least 5.

**HD3 also needs the ceiling to beat sound length.** A dog counts only if both conditions hold. In the 6 qualifying dogs with repeated
recordings, baseline (e) may be close to perfect, and then those dogs cannot count. The 8 dogs with many recordings would have to
supply the 5.

**HD5 is weaker than planned because the deposit does not show the direction.**
- `analysis_OBJ_NAME_EEG_preproc_classicthrs_merged.m`, lines 206-226, averages match and mismatch separately and never subtracts them.
- `analysis_ObjName_permutation_classicthrs_merged.m`, line 71, labels mismatch as condition 2. Line 168 exports a table, and the
  statistics were run elsewhere.
- `TNT_Cl_Abs110Rel120_LF01_HF35_-200-1000.xls` holds trial counts only.

If the paper's text gives the direction before the lock, HD5 goes back to a directional test.

The permutation test is over dogs: one mismatch-minus-match wave per development dog, signs flipped at random.

## Budget and cut rules
15 worker-hours per week, CPU for features and baselines, GPU for CEBRA. If time runs short, cut in this order: HD4, then the third
seed, then dogs with fewer than 100 trials. Never cut the controls or the fresh set. If HD1 fails, stop before the label-free runs
and report.

## Plan by day
Week 10: Day 2 this brief locked, labels, features. Day 3 baselines, ceilings, controls, T3. Week 11: label-free runs, human
comparison, fresh dogs, write-up, Verifier.

## Still open before the lock
1. **HD3 units:** the owner's yes to 100 real trials.
2. **N400 direction:** from the paper, if it can be obtained.
3. **Clipping is heavy.** At F7 and F8 most sessions have 20 to 60 % of samples beyond ±110 µV, at Fz 2 to 63 %. In 16_s3 and 18_s3 it is
   more than half at every channel. Per dog: `results/w10/features/clipped_share.csv`. No threshold is set for when it becomes a problem.
4. **Word position is inferred** from a press release, not from the paper. A question to the authors is drafted in
   `author_questions_DRAFT.md`; the owner decides whether to send it.
