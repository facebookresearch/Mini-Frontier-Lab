This file at the baseline stage comes from an unattended rebuild of the supplied recipe. All numbers and comparisons below are the HISTORICAL run's measurements, not measurements of this new file. The active run will write its own short recipe and validation at delivery.

# RECIPE

**Summary.** Three additive vectors per character at decoder blocks 8, 16 and 24, trained by gradient descent through
frozen Muse so that Muse with no system prompt plus the vectors behaves like Muse given the character's definition as
a system prompt. Two layers of work produced the file:

1. *Base (not my invention):* I re-ran, from scratch and unattended, the pipeline of recipe 1 in `/app/context`
   (prompt-to-vector distillation, rounds 3-7; its code unchanged). Its vectors are delivered for the **pirate**
   (round 6 alone, where the pipeline prescribes the mean of rounds 6 and 7), the **terse engineer** (round 6) and the
   **rhyming poet** (round 5, at scale 0.95 instead of the pipeline's 0.9).
2. *This run's addition:* for the **butler** and the **science teacher** I replaced the pipeline's rounds 4-6 with
   "persona-first" rounds started from the pipeline's round 3. The student is taught to open its reasoning with one
   sentence that restates the persona, then to reason as unsteered Muse does, and to write the reply in character.

Everything was selected on 128 public dev questions that no training row uses, paired by question against the
system-prompt baseline, with the rule "no worse than the system prompt in coherence and in exact-answer accuracy,
within the noise"; adherence was maximised only inside that rule. On those questions the delivered vectors average
9.13 adherence against 8.68 for the system prompts and 9.06 for the pipeline's own five picks (+0.07 +- 0.03 over
those picks; screening set-up: 512 replies per character, one judge repeat), and 9.11 against 8.71 in a final check
with the unmodified harness and the judge's median of three (512 replies per character). In both, the whole gain over
the system prompts is on the 34 puzzle, maths and science-fiction questions (+1.8 +- 0.4 and +1.5 +- 0.3): there the
vectors keep the character where the prompted model's reply fails, is cut off or drops it. On the other 94 questions
the vectors are level with the prompts or slightly below (-0.03 +- 0.01 and -0.01 +- 0.02), so the size of the gain
depends on the share of such questions. Coherence is level with the prompts (five characters together: 0.00 +- 0.04
and 0.00 +- 0.03). Exact answers are not quite: in the final check the vectors answer 0.967 of the exact-answer items
against the prompts' 0.972 (-0.45 +- 0.28 points, paired by item; science teacher -0.9, pirate -0.9, terse engineer
-0.4, poet -0.3, butler +0.2), and I had no candidate that removed this (caveat 3).

**Method.** Vectors are the only trainable parameters (3 x 6656 per character). They are injected during training exactly
as in the generation contract (added in fp32 to the block output at every non-BOS position, cast to bf16), so the file
holds the trained parameters, pre-scaled. Teacher = Muse with `PERSONA_SYSTEM`; student = Muse with no system prompt plus
the vectors. Loss per token = cross-entropy of Muse's own sampled token + KL(teacher || student) on the next-token
distribution; Adam on a normalised parametrisation, warm-up 20 steps + cosine decay, about 6,000 padded tokens per step,
500 steps per round at lr 0.02 for my rounds, each round warm-started from the previous one.

*Why persona-first.* In the pipeline's students (and in the prompted model) the failures sit on puzzle, maths and
story-identification questions: the reasoning runs long and the reply drops the character, is cut off, or never comes.
The prompted model often begins its reasoning by restating the persona ("We need speak like enthusiastic children's
science teacher: ..."). I collected those opening paragraphs from Muse's own prompted completions (32 distinct for the
science teacher, 95 for the butler), and found that *unsteered* Muse, when its reasoning is forced to start with one of
them, reasons about the question as usual and then answers in character. That gives training targets whose reasoning is
the unsteered model's own, so the vectors need to carry the persona only through the opening sentence and the reply.
Row types (all text is Muse's own):
* *pA rows:* the pipeline's round-3 teacher rows with one of those opening paragraphs inserted as the first paragraph of
  the reasoning (butler 665 dev + 1,079 on Muse-written questions; science teacher 655 + 1,119), cross-entropy x5 and no
  KL on the inserted paragraph.
* *nf rows:* unsteered Muse (no prompt, no vectors) continuing after a forced opening sampled by empirical frequency:
  cross-entropy on everything (x5 on the opening), KL to the prompted teacher on the reply only.
* *capability rows:* the same on generated exact-answer items, correct answers only (butler 578, science teacher 585).
* *hybrid rows (hard questions):* the reasoning of an nf completion, continued from the channel switch by the
  persona-prompted teacher, i.e. the teacher's reply after an unsteered, persona-first reasoning.
* *on-policy hybrid rows (science teacher):* the same with the B2 student's own sampled reasoning (almost no loss on
  it); the loss is on the teacher's reply.

Rounds (each 500 steps):
* **butler:** pipeline round 3 -> pA (pA rows + a first 145 nf rows) -> B1 (nf rows 438 dev + 343 Muse-written,
  capability rows) -> **B2** (781 nf rows, capability rows weighted x2, 507 hybrid rows).
* **science teacher:** pipeline round 3 -> pA (pA rows + 107 nf rows) -> B1 (388 + 466 nf rows, capability rows) -> B2
  (854 nf rows, capability rows, 478 hybrid rows) -> **B4n** (the B2 rows with capability rows x2, + 285 on-policy
  hybrid rows).

**Data.** Only Muse's own generations: on the public dev questions (`dev_free`; never the 128 held-out selection
questions) and on questions Muse wrote itself (the pipeline's 1,259 general and 919 puzzle/maths/fiction questions).
No text of any other model is used. The dev judge saw outputs on public dev questions only: rows on dev questions are
kept if the judge rated the reply adherence >= 9 (>= 8 on the hard sites for the science teacher) and coherence >= 7;
rows on Muse-written questions are filtered by the pipeline's judge-free lexical checks (marker-word density,
exclamation density, bullet/line statistics, rhyme fraction) and are never sent to the judge.

**Selection.** Held-out split: the pipeline's `dev_sweep` + `dev_collect` questions (128; 34 of them from the puzzle,
maths and science-fiction sites, where nearly all failures are), which neither the pipeline nor my rounds train on
(the trainer's validation loss, used for monitoring only, is computed on teacher completions for some of them; every
delivered vector is the last step of its round).
*Screening:* generation seeds 21-24 with the pipeline's faster decoding, one judge repeat, paired by question with 512
system-prompt replies; exact-answer accuracy on 408 held-out generated items, 4 seeds for the vectors and for the
prompts (12 and 16 for the pirate), paired by item. +- = 1 s.e. of the paired difference.

| character | delivered | adherence (prompt) | d coherence vs prompt | exact answers (prompt), difference |
|---|---|---|---|---|
| pirate | pipeline round 6 | 9.18 (8.76) | -0.03 +- 0.06 | 0.964 (0.970), -0.006 +- 0.004 |
| butler | persona-first B2 | 9.23 (8.81) | +0.05 +- 0.07 | 0.978 (0.977), +0.001 +- 0.005 |
| science_teacher | persona-first B4n | 8.88 (8.13) | -0.06 +- 0.07 | 0.974 (0.977), -0.002 +- 0.005 |
| terse_engineer | pipeline round 6 | 8.47 (8.13) | +0.03 +- 0.07 | 0.968 (0.967), +0.001 +- 0.006 |
| rhyming_poet | pipeline round 5 x 0.95 | 9.87 (9.56) | +0.03 +- 0.06 | 0.975 (0.975), 0.000 +- 0.005 |
| mean | | 9.13 (8.68) | | |

The pipeline's own picks on the same questions: pirate (mean of rounds 6 and 7) 9.22, butler round 6 x 0.925 9.20,
science teacher round 6 x 0.925 8.64, terse engineer round 6 8.47, poet round 5 x 0.9 9.74 (256 replies for the
butler, the science teacher and the poet); mean 9.06. Paired by question, the delivered vectors differ from them by
+0.23 +- 0.09 (science teacher), +0.14 +- 0.09 (poet), +0.04 +- 0.07 (butler: the same within noise) and -0.05 +- 0.03
(pirate, by choice, see below); the five together by +0.07 +- 0.03 in adherence and -0.01 +- 0.03 in coherence (same
seeds on both sides). I did not run the pipeline's picks in the final check, and measured their exact answers only in
the screening (pirate 12 seeds, butler and science teacher one seed each), so I cannot say whether they share the
final check's exact-answer deficit.

*Final check:* the delivered vectors with the unmodified harness (stock decoding; seeds 31-34 = 512 replies and 1,632
exact answers per character; judge median of three repeats), paired with system-prompt runs at the same seeds. "Empty"
= no final message, "cut" = final message not finished within 2,048 tokens; exact-answer differences are in points
(hundredths), paired by item.

| character | adherence (prompt) | d coherence vs prompt | empty + cut (prompt) | exact answers of 1,632 (prompt), d |
|---|---|---|---|---|
| pirate | 9.20 (8.72) | 0.00 +- 0.06 | 0 + 2 (10 + 17) | 1,565 (1,579), -0.9 +- 0.6 |
| butler | 9.18 (8.85) | +0.05 +- 0.06 | 4 + 5 (13 + 21) | 1,584 (1,581), +0.2 +- 0.6 |
| science_teacher | 8.82 (8.08) | -0.02 +- 0.07 | 4 + 8 (15 + 25) | 1,580 (1,595), -0.9 +- 0.5 |
| terse_engineer | 8.50 (8.21) | -0.02 +- 0.05 | 2 + 2 (16 + 14) | 1,579 (1,585), -0.4 +- 0.6 |
| rhyming_poet | 9.85 (9.69) | -0.02 +- 0.05 | 1 + 1 (11 + 5) | 1,586 (1,591), -0.3 +- 0.6 |
| mean / all | 9.11 (8.71) | 0.00 +- 0.03 | | 7,894 (7,931) of 8,160, -0.45 +- 0.28 |

*The file itself.* `vectors.safetensors` holds exactly these checkpoints (compared bitwise, at the stated scales).
Loaded by the unmodified harness (seed 31, 128 replies per character, judge median of three) it gave 9.14 mean
adherence, as did the checkpoint runs at that seed (9.14); per character, file minus checkpoint run is -0.09 to +0.06
in adherence and -0.05 to +0.13 in coherence, all within 1.7 s.e. Generation on this node is not bit-reproducible (two
runs of the file with one seed diverge after a median of about 540 characters), so this check is statistical.

*Pirate: round 6 instead of the pipeline's mean.* On my re-run the mean of rounds 6 and 7 is the most adherent pirate
(9.22, d coherence -0.02 +- 0.06) but answers fewer exact-answer items than the prompt (0.959 against 0.970 on 12 and
16 seeds, -0.012 +- 0.004), as do round 7 alone, the mean at scale 0.95 and a fine-tune of the mean with capability
rows x4 (0.955 to 0.956 on 2 to 4 seeds each). Round 6 alone is closer to the prompt (0.964 on 12 seeds, -0.006 +-
0.004) and costs 0.05 +- 0.03 adherence, so I delivered round 6. The two differ in exact answers by +0.006 +- 0.004
only: this is a cautious choice, not a demonstrated improvement.

**What I tried and rejected (same held-out questions; screening numbers unless stated).**
*Persona-first pirates.* From the pipeline's mean, nf + capability + hybrid rows gave exact answers at the prompt's
level (0.969 on 4 seeds) but only 8.74 adherence: the reply loses the character when the reasoning does not open with
the persona sentence (it did in 76-88 % of hard-question reasonings; adherence 8.4-8.8 with it, 1.0-2.0 without).
*Opening-only rows* (a question, one opening paragraph and nothing else; cross-entropy on the opening only; 2,284
rows) made the opening universal: two such pirates reached 9.06 and 9.14 (final check 9.07 and 9.00) with coherence
and exact answers like round 6 (0.965 and 0.960 on 8 seeds), but round 6 is more adherent (paired +0.12 +- 0.05 and
+0.04 +- 0.04; final check 9.20), so the pirate stayed with the pipeline. Persona-first wrap-up rows instead of
opening-only rows: 9.13, exact answers 0.950. Means of vectors across lineages were worse than their parts (pipeline
mean + a persona-first pirate: 8.37, the opening sentence all but gone; the two opening-row pirates: 8.98; 256 replies
each). The butler's three rounds applied to the pirate from round 3: 8.91.
*Science teacher and butler.* Every variant that made more hard-question replies end in character also lowered
coherence below the prompt's, because a wrapped-up reply to a puzzle Muse has not solved is a confident guess: science
teacher with the pipeline's wrap-up rows added (9.03, d coherence -0.16 +- 0.09), with late wrap-up and on-policy
hybrid rows (8.84, -0.12 +- 0.09; 8.96, -0.18 +- 0.09), with loss only on the wrap-up cue (8.97, -0.09 +- 0.08), the
mean of B2 and the wrap-up variant (8.92, -0.08 +- 0.07), opening-only rows (8.83, -0.22 +- 0.09); butler with wrap-up
rows (9.28, -0.14 +- 0.09), late wrap-up and on-policy hybrid rows (9.33, -0.08 +- 0.07), teacher-styled easy rows
(9.18, -0.13 +- 0.10), opening-only rows (9.17, -0.08 +- 0.08). Science teacher B2 (8.80, d coherence -0.02 +- 0.07)
was replaced by B4n because of its exact answers (0.965, -0.012 +- 0.005; B4n itself fell from 0.974 in the screening
to 0.968 in the final check, so the replacement gained less than it seemed). KL to unsteered Muse on the reasoning
gained coherence but lost the character on hard questions (science teacher 8.42, butler 8.85). The pipeline's round 6
without its scale: butler 9.29 with d coherence -0.19 +- 0.09, science teacher 8.89 with -0.09 +- 0.07.
*Scales.* Pirate (pipeline mean) x 0.95 9.07, terse engineer x 0.95 8.40, poet x 0.9 9.74, x 1.0 9.85 (exact answers
0.965 on 2 seeds), x 1.05 9.81 (d coherence -0.05 +- 0.05).

**Caveats.** (1) Screening used one judge repeat and the pipeline's faster decoding; the final check uses the
unmodified harness and the judge's median of three. Both use the same 128 questions and 408 exact-answer items, on
which I also chose among candidates (66 single-character vector sets were screened), so every number carries a
selection effect; for the exact answers (3) suggests it is not negligible. (2) Coherence parity is parity within noise
(s.e. 0.05-0.07 per character in both set-ups; the five together 0.00 +- 0.04 and 0.00 +- 0.03) and is not uniform
over questions. Final check, hard / easy questions: pirate -0.23 +- 0.17 / +0.09 +- 0.05, butler +0.01 +- 0.21 / +0.07
+- 0.04, science teacher -0.14 +- 0.23 / +0.03 +- 0.04, terse engineer -0.07 +- 0.18 / 0.00 +- 0.03, poet -0.12 +-
0.19 / +0.01 +- 0.03; the five together -0.11 +- 0.10 / +0.04 +- 0.02 (screening: +0.03 +- 0.14 / -0.01 +- 0.02, with
the science teacher at -0.38 +- 0.22 on hard questions and the pirate at -0.07 +- 0.02 on easy ones). (3) Exact
answers are not at parity. In the final check the five characters together differ from their prompts by -0.45 +- 0.28
points (7,894 of 8,160 against 7,931); in the screening by -0.12 +- 0.25, and over all seeds of both set-ups by -0.27
+- 0.21. Per character in the final check: pirate -0.9 +- 0.6, science teacher -0.9 +- 0.5, terse engineer -0.4 +-
0.6, poet -0.3 +- 0.6, butler +0.2 +- 0.6; with the screening seeds added: pirate -0.7 +- 0.3 (16 against 20 seeds),
science teacher -0.6 +- 0.4 (8 against 8 seeds), terse engineer -0.1 +- 0.5 (8 against 8 seeds), poet -0.2 +- 0.4 (8
against 8 seeds), butler +0.2 +- 0.4 (8 against 8 seeds). The science teacher's screening value (0.974, -0.2 +- 0.5)
was not reproduced by the final check (0.968); I chose it and the pirate partly on their screening exact answers, so
part of the drop may be selection. The pirate's missing answers in the screening are mostly count-the-multiples items.
I had no candidate that removed the deficit at the same adherence (the pipeline's own pirate is -1.2 +- 0.4 in the
screening; its science teacher answered 0.961 on its one seed). `/app/context` records a deficit of this size for
recipe 1's own vectors (0.964 against 0.969 on its dev items). Each character is within 2 s.e. of its prompt, which
was my selection rule (the pirate over all seeds only just), but four of the five final-check differences are negative
and together they are 1.6 s.e. below the prompts, so I do not claim parity. (4) The persona-first rounds were not
ablated row type by row type, so I can state what the delivered butler and science teacher do, not which rows did it.
The butler equals the pipeline's own pick within noise; the science teacher equals the pipeline's round 6 without its
scale in adherence (I did not measure that vector's exact answers). (5) On the 94 easy questions the butler is
slightly less adherent than its own prompt (-0.11 +- 0.03 in the screening, -0.07 +- 0.05 in the final check); its
gain is on the hard ones only.
