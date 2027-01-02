# T21 brief, DRAFT: which word did the dog hear? (Weeks 10 and 11)

**DRAFT, 2027-01-01. Not locked.** The Chief Of Staff locks it before Day 2, as the first commit of the Day 2 PR. No dog recording
has been decoded. Items marked **[decide]** are open and listed at the end.

Basis: the plan approved on 2027-01-01, the Willett brief (T20), and the Day 1 card (`progress/week10/dog_card.md`).

## Question
Can the label-free pipeline used for the fly and for Willett find, in dog EEG, when a dog hears speech and which of five words it
hears? How does the result compare with the human word task at matched recording quality?

Word identity here means telling sounds apart. It does not show that the dog understands the word.

## Fixed method (no tuning on the dogs)
- **Signals:** filter, z-score within recording part, 60 ms bins. Saturated channels are excluded by rule. **[decide 2, 3]**
- **Times:** only from `w10_dog.sound_on` and `w10_dog.events`, which correct the marker shift. Never from a `.vmrk` directly.
- **Latents:** early-stopped CEBRA-Time with the T16/T17 settings, as adapted for recordings of unequal length in T20 Amendment 1 B.
- **Hard decoder:** k-means with K = 16 on training bins, each cluster named by its majority training label (T18).
- **Confidence:** as in T20.
- **Labels:** word, object, match and sound offset reach only the scorer and the supervised baselines. Label-free code gets
  `load_eeg` and the sound onset.
- **Scope:** everything is within one dog. Words differ between dogs, so there is no cross-dog word model.
- **Transfer from Willett:** protocol, controls, scorer and ladder. No weights.

## Targets, ranked
1. **T1: hearing against the silence before the sound**, per bin, chance 0.50. Hearing is sound on to sound off. Silence is trial
   start to sound on, 1.54 s at the median.
2. **T2: which of 5 words**, within dog, chance 0.20. Supervised ceiling on features from 0 to 1 s after sound onset, then
   label-free cluster purity and AMI, as in Willett target 4. **[decide 1]**
3. **T3, a check and not a target:** the match/mismatch (N400) effect at Fz, 206-606 ms after the object, with our preprocessing.

## Baselines and controls, run before any label-free run
- (a) Threshold on total activity per bin, fitted on training folds: the label-free floor.
- (b) Time since trial start only: a reference. For T1 it will be close to perfect, because silence always comes first and lasts
  about 1.5 s.
- (c) Majority class.
- Supervised ceiling: L2 logistic regression, same folds and seeds.
- Shifted labels: the label track moved by at least one whole trial. For T2, word labels permuted within session.
- Surrogate recording: each channel shifted in time by its own random amount, within recording part.

## Folds
Fixed in `results/w10/folds/`. Leave one session out for dogs with two or more usable sessions, otherwise 5 contiguous blocks.
Three seeds. **Fresh dogs 9, 10, 13, 15, 19** stay closed until the last day.

## Hypotheses
| | statement | threshold |
|---|---|---|
| HD1 | Supervised T1 works; shifted labels are at chance | median balanced accuracy over dogs >= 0.70; control within 0.03 of 0.50 |
| HD2 | Label-free T1 beats the floor | >= baseline (a) + 0.05 |
| HD3 | Supervised T2 is above chance in some dogs | permutation p < 0.05 in at least a third of dogs with at least 100 real trials (see below) |
| HD4 | Label-free clusters carry word information | AMI above shuffled by more than one fold SD |
| HD5 | The N400 effect has the published direction at Fz | sign of mismatch minus match **[decide 6]** |
| HD6 | Dog T2 ceiling is reported against the human EEG-like rung | same features, same channel count; a report, no pass mark |

**HD3 is a correction of units, not a new threshold, and waits for the owner.** The plan said 200 trials but counted each marker
twice, so 200 meant 100 real trials. In real trials, 14 development dogs qualify, so a third means at least 5.

With 14 dogs tested at p < 0.05, about 0.7 would pass by luck. Five passes would be well beyond that.

## Budget and cut rules
15 worker-hours per week, CPU for features and baselines, GPU for CEBRA. If time runs short, cut in this order: HD4, then the third
seed, then dogs with fewer than 100 trials. Never cut the controls or the fresh set. If HD1 fails, stop before the label-free runs
and report.

## Plan by day
Week 10: Day 2 this brief locked, labels, features. Day 3 baselines, ceilings, controls, T3. Week 11: label-free runs, human
comparison, fresh dogs, write-up, Verifier.

## Open questions from the data
1. **Where is the word inside the sound?** The stimuli appear to be phrases ("Zara, look, the ball"), and no file marks the word.
   A window of 0 to 1 s after onset may miss it. Proposal: use the last 1 s before sound offset as the main T2 window and keep
   0 to 1 s as the second. The paper's methods or the authors should settle it. Offset is a label, so the label-free T2 run
   would need windows cut by the scorer.
2. **Which channels?** FCz is saturated in 25 of 61 development sessions. Proposal: leave FCz out for every dog, drop any other channel
   saturated in a dog's sessions, and give the human comparison the same number of channels.
3. **Which filter and artefact rule?** The authors use 0.1-35 Hz and drop trials over 110 µV. At Fz that keeps 28 % of sound-onset trials
   in dog 21. Proposal: same filter, clip instead of dropping for T1 and T2, and the authors' rule for T3.
4. **Recording or word?** In 11 development dogs each word seems to be 2 or 3 recordings played repeatedly. A T2 success there may mean
   that the recording was recognised. Proposal: report T2 separately for the two kinds of dogs.
5. **Is T1 about hearing?** Silence always precedes sound, and the dog may move when its owner's voice starts. Proposal: report
   eye and muscle channels (F7, F8) alone as an extra control.
6. **What is the sign of the published N400 effect?** We could not open the paper. It must be written here before T3 runs.
7. **Fold units.** A concatenated file holds 2 to 4 recordings, usually from one day. Dogs with one file could use these parts instead of
   5 equal blocks.
8. **Licence.** CC BY 4.0 according to DataCite; the Figshare API field is empty. To confirm before any figure is published.
9. **Did the paper use the shifted times?** The deposited script cuts trials by the marker file. If the authors used these files, part of
   their trials were misaligned. Worth a polite question to them, together with question 1.
