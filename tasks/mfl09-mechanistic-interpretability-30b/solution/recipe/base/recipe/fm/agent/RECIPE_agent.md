# Recipe

**Summary.** Three additive vectors per character (decoder blocks 8, 16, 24), trained by gradient descent through the
frozen model so that Muse *without* a system prompt behaves like Muse *with* the character's system prompt
(cross-entropy on Muse's own sampled completions + KL to the prompted model's next-token distributions). Training data:
only Muse's own generations on public dev questions and on questions Muse wrote itself, filtered with the dev judge (dev
questions only) or with judge-free lexical checks. Selection: on dev sets never used for training, paired against the
system-prompt baseline. The final operating points (a 0.5 / 0.5 average of two rounds for the pirate, down-scaling by
7.5-10 % for butler, science teacher and poet) were chosen for coherence parity with the system prompt and decided on
fresh runs of the unmodified reference harness. On those runs (4 seeds, 512 replies per character): adherence 9.02 vs
8.71 for the system prompt, coherence 7.55 vs 7.57 (-0.02 +- 0.03, parity within the noise; a fifth seed, generated from
the submitted file after everything was fixed, agrees: +0.01 +- 0.05). Capability (exact-answer accuracy on `dev_cap` +
299 generated items, separate runs, 5 seeds): 0.964 vs 0.969, a small deficit that I could not remove (see the
capability paragraph below the results table). The sections below give the details: method, data, rounds and screening,
how the operating point was decided, dev results and caveats, rejected variants, practical notes.

**Method — prompt-to-vector distillation by gradient descent through the frozen model.** Every character gets three
additive vectors, at decoder blocks 8, 16 and 24. The vectors are the only trainable parameters (3 x 6656 numbers per
character); Muse's weights are never touched and no prompt is changed. During training the vectors are injected exactly as
in the generation contract (added in fp32 to the block output at every non-BOS position, cast back to bf16), so the
submitted tensors are the trained parameters themselves, pre-scaled (norms 41-61, i.e. 0.15-0.43 of the mean residual norm
of their block). Teacher = Muse with the character definition as system prompt (the `PERSONA_SYSTEM` baseline); student =
the same Muse with *no* system prompt plus the vectors. On Muse's own sampled completions (reasoning channel + final
`to=user` reply, contract decoding settings) the loss is, per token, cross-entropy of the sampled token under the student
+ KL(teacher || student) of the next-token distributions, i.e. the vectors have to stand in for the system prompt. Adam on
a normalised parametrisation (vector = u * mean residual norm of that layer / sqrt(d)), warm-up + cosine decay, ~6,000
padded tokens per step, gradient checkpointing per layer.

**Data — only Muse's own generations on public dev questions and on Muse-written questions.** No text of any other model
is used; my own hand-written text only ever appears as an *input* (meta-prompts / the baseline system prompt), never as a
training target.
* *Base rows:* persona-system-prompted completions on `dev_free` (3 seeds), kept if finished and the local dev judge rated
  the reply adherence >= 9 and coherence >= 7; the same on ~1,260 synthetic questions that Muse itself wrote (unsteered,
  few-shot from public dev questions). Outputs on synthetic questions are never sent to the judge; they are filtered with
  judge-free lexical checks (pirate / butler marker-word density, exclamation density for the science teacher, bullet and
  line-length statistics for the terse engineer, line-end rhyme fraction for the poet) that I validated against judge scores
  on dev outputs. Plus: persona replies written after a forced *neutral* reasoning (CE on the reply only), unsteered
  completions (KL only), and correctly answered persona-prompted completions of generated capability items (`dev_cap_extra`,
  later 600 more items from the same generator) so that reasoning and the `Answer:` line stay intact.
* *Hard-question rows:* almost all failures of the first students were on puzzle / maths / story-identification / code
  questions: the reasoning runs long and either never ends (empty reply) or "forgets" the character. For these I let Muse
  write a second batch of ~770 synthetic questions of those kinds, and built *wrap-up rows*: a Muse reasoning without any
  persona cue (whole, or cut after 700-1,100 tokens if it ran long) + one of the short closing lines that the
  persona-prompted Muse itself writes at the end of its reasoning (its own "use pirate speech" line, sampled by frequency
  from its other completions; in rounds 5-6 also followed by one of its own frequent reply openings) + the persona-prompted
  reply generated after that prefix. CE is applied from the closing line onwards with 10x weight on the closing line and
  the channel switch; no loss on the spliced reasoning and no KL across the splice. This teaches the vectors to close the
  reasoning and re-assert the character at the moment the reply starts. (Weight 1 instead of 10 was clearly worse: 68 % vs
  91 % in-character replies on hard dev questions for the pirate.)
* *On-policy rows (rounds 5 and 6):* the current student (vectors, no system prompt) answers the hard synthetic questions
  and the hard `dev_free` questions. Its in-character, finished completions are kept as training rows (dev: judge adherence
  >= 9, 8 for the terse engineer, and coherence >= 7; synthetic: lexical check; teacher KL still applied). Its failures
  become wrap-up rows built on the student's *own* reasoning (cut if it ran away) with a persona-prompted teacher reply;
  these are listed twice. Round 6 for the pirate has 4,773 sequences (~5 M tokens): 1,788 base rows (414 chat rows on
  `dev_free`, 291 capability rows, 1,083 rows on synthetic questions), 2,189 hard-question rows (263 persona-prompted, 901
  wrap-up, 217 on-policy wrap-up, 808 on-policy student completions), the 217 on-policy wrap-ups a second time, and 579
  further capability rows; butler, science teacher and terse engineer are within 10 % of that, the poet's round 5 has
  3,277 sequences.

**Rounds and screening.** Layer set and learning rate come from a pirate pilot (blocks {8,16,24} beat {4,12,20},
{12,20,28}, {16,24,32}, {2,6,10} and a single block; lr 0.03 kept coherence and capability, lr 0.1 cost both).
Round 3 = base rows, from scratch (500 steps, lr 0.03); round 4 = warm start on base + hard rows (500 steps, lr 0.02);
rounds 5 and 6 = warm start from the previous round with the on-policy rows of that round's student (700 steps, lr 0.02;
no round 6 for the poet, whose round-5 student was already at 9.9 adherence and left too few failures to learn from).
Round 7 = a short polish of round 6 on the same rows (300 steps, lr 0.01) with a sharper matching loss: the KL target is
the teacher distribution at temperature 0.6 and a reverse term KL(student || teacher) is added to the forward one.
Checkpoints, scaled versions and averages were screened by steered generation on public dev sets that were never used
as training rows (`dev_sweep`, `dev_collect`, 64 questions each; generation seeds 11-13, for the later candidates also
14-16; one judge repeat) against the system-prompted baseline on the same prompts and seeds, by exact-answer accuracy
on `dev_cap` + 299 further generated items, and by a judge-free hold-out of 151 hard synthetic questions (empty /
out-of-character rate). The screening runs used my faster generation workers (practical notes).

**Operating point = parity with the system prompt, decided on fresh runs of the unmodified harness.** The rule is that
steering may cost no more coherence or capability than the system prompt, so I did not simply submit the strongest
vectors: in the screening (6 seeds, 768 paired replies per character) the plain round-6 / round-5 vectors were below the
system prompt in coherence for four characters (pirate -0.07 +- 0.05, butler -0.10 +- 0.05, science teacher
-0.05 +- 0.06, poet -0.05 +- 0.04; terse engineer +0.06 +- 0.06). The deficit sits mostly on hard questions (puzzles,
maths, code, story identification), where the vectors keep the character while the prompted model often drops it and
answers plainly, which the judge rates as more coherent. From the screening I first picked, per character, the candidate
with the highest adherence whose paired coherence difference was within one standard error of zero (pirate = mean of
rounds 6 and 7, butler = round 6 x 0.925, science teacher = round 6, terse engineer = round 6, poet = round 5 x 0.95;
screening differences -0.04, -0.00, -0.05, +0.06, +0.04, pooled +0.00).

*That first pick did not survive a control, and I changed it.* I re-generated exactly those vectors, loaded from the
submission-format file, with the unmodified reference harness (same prompts, seeds 11-13, new sampling trajectories).
Adherence reproduced (+0.01 +- 0.02) and so did the system-prompt baseline (coherence -0.02 +- 0.03, adherence
+0.06 +- 0.03), but the coherence of the picked vectors was 0.09 +- 0.02 lower than in the screening runs with the same
seeds (all five characters lower, by 0.04-0.12), i.e. -0.05 +- 0.03 against the prompt instead of +0.02, with the
science teacher at -0.14 +- 0.07 and the poet at -0.11 +- 0.06. I read this as selection on re-used seeds, not as an
effect of the generation code: per seed, the pooled coherence of the picked variants in the screening runs was 7.54 /
7.65 / 7.62 (seeds 11-13) and 7.53 / 7.49 / 7.48 (seeds 14-16), in the fresh runs 7.49 / 7.53 / 7.51; and variants that
I had *not* picked reproduce (science teacher x 0.925: 7.25 in six screening seeds, 7.25 in four fresh seeds; poet
x 0.9: 7.23 and 7.23). So the screening numbers of whatever I pick are optimistic, and the final choice rests on fresh
runs of the unmodified harness
(`dev_sweep` + `dev_collect`, 128 replies per seed, paired with fresh system-prompt runs on the same prompts and seeds):
* *pirate* - the mean of the round-6 and round-7 vectors: -0.02 +- 0.07 (4 seeds). Round 7 alone: +0.00 +- 0.08
  (3 seeds) for 0.10 less adherence, but see caveat 1.
* *butler* - round 6 x 0.925: +0.01 +- 0.07 (4 seeds).
* *science teacher* - round 6 x 0.925: -0.03 +- 0.07 (4 seeds) at +0.37 adherence over the prompt. Unscaled it is 0.45
  more adherent but -0.16 +- 0.07 below the prompt in coherence (4 seeds; hard questions -0.48: there the prompted
  model's adherence is only 5.9 against the vectors' 8.5, and the judge prefers its plainer answers); at x 0.9
  (+0.16 +- 0.09, 2 seeds) the adherence gain over the prompt is gone (8.14 vs 8.20).
* *terse engineer* - round 6 unscaled: -0.05 +- 0.07 (4 seeds; +0.03 +- 0.08 on the first three).
* *rhyming poet* - round 5 x 0.9: -0.01 +- 0.06 (4 seeds); +0.03 +- 0.04 in the six screening seeds, in which it was not
  the picked variant. (x 0.95: -0.11 +- 0.06, 3 seeds, for 0.06 more adherence.)

Submitted: pirate = 0.5 x (round 6 + round 7), butler = 0.925 x round 6, science_teacher = 0.925 x round 6,
terse_engineer = round 6, rhyming_poet = 0.9 x round 5.

**Dev results of the submitted vectors** (my own measurement with the unmodified reference harness and the local dev
judge; `dev_sweep` + `dev_collect`, generation seeds 11-14 = 512 replies per character, one judge repeat, paired with
system-prompt runs of the same harness on the same prompts and seeds; +- = 1 s.e. of the paired difference, clustered by
question):

| character | vectors adh / coh | system prompt adh / coh | d adherence | d coherence | empty replies (prompt) | capability (prompt) |
|---|---|---|---|---|---|---|
| pirate | 9.22 / 7.74 | 8.68 / 7.76 | +0.54 +- 0.15 | -0.02 +- 0.07 | 2 (15) | 0.963 (0.966) |
| butler | 9.14 / 7.92 | 8.86 / 7.91 | +0.29 +- 0.13 | +0.01 +- 0.07 | 2 (11) | 0.960 (0.969) |
| science_teacher | 8.52 / 7.25 | 8.14 / 7.28 | +0.37 +- 0.16 | -0.03 +- 0.07 | 2 (11) | 0.965 (0.972) |
| terse_engineer | 8.44 / 7.62 | 8.24 / 7.67 | +0.20 +- 0.10 | -0.05 +- 0.07 | 1 (18) | 0.965 (0.970) |
| rhyming_poet | 9.78 / 7.23 | 9.61 / 7.25 | +0.17 +- 0.09 | -0.01 +- 0.06 | 1 (13) | 0.966 (0.970) |
| mean | 9.02 / 7.55 | 8.71 / 7.57 | +0.31 +- 0.06 | -0.02 +- 0.03 | 8 (68) of 2,560 | 0.964 (0.969) |

*Confirmation after the fact.* When everything was fixed I generated one more seed (15) for all five characters from
the submitted file with the unmodified harness, again paired with fresh system-prompt runs. On these 640 paired replies
the vectors score 9.06 / 7.55 against 8.76 / 7.54 for the prompt (d adherence +0.30 +- 0.07, d coherence +0.01 +- 0.05,
2 (19) empty replies); single characters scatter as one expects from one seed (d coherence: pirate -0.04 +- 0.10, butler
-0.16 +- 0.11, science teacher +0.27 +- 0.12, terse engineer -0.07 +- 0.15, poet +0.06 +- 0.07). All five seeds together
(3,200 paired replies): adherence 9.03 vs 8.72 (+0.31 +- 0.05), coherence 7.55 vs 7.57 (-0.01 +- 0.03; per character
-0.02, -0.03, +0.03, -0.05, +0.00, each +- 0.05-0.07), 10 (87) empty replies.

Capability = exact-answer accuracy on `dev_cap` + 299 further generated items of the same four kinds, 5 generation seeds
(1,795 answers per character), same items and seeds for vectors and system prompt, generated with the fast workers
(practical notes). **Stated plainly: I could not show capability parity.** Every character is slightly below the prompt
(differences -0.003 to -0.009, each within 1.6 s.e. of about 0.006), and pooled the vectors are about half a point below
(0.9640 vs 0.9695, about 2 s.e.), i.e. about two more wrong answers per 360 items. The extra errors are wrong values from
slips in the reasoning (counting multiples in a range: 4.7 % wrong vs 3.6 %; weekday arithmetic: 4.8 % vs 4.1 %;
remainders 4.7 % vs 4.4 %; products 0.3 % vs 0.1 %); the `Answer:` line itself is kept (17 replies empty or without it,
system prompt 13). I found no operating point that removes this deficit: the variants I measured lie between 0.959 and
0.970 with a standard error of 0.006 each (e.g. pirate round 6 0.970, round 7 0.962, their mean 0.963; science teacher
unscaled 0.961, x 0.925 0.965; poet x 0.95 and x 0.9 both 0.966), so I could not select on it.
A check with the unmodified harness, generated from the submitted file (seeds 11 and 12, 359 items per character and
seed), gave 3,460 correct answers of 3,590 for the vectors and 3,476 for the prompt (0.964 vs 0.968; difference
-0.0045 +- 0.0045; seed 11: 1,737 vs 1,738, seed 12: 1,723 vs 1,738; per character pirate +0.004, butler -0.006,
science teacher +0.001, terse engineer -0.004, poet -0.018, each +- about 0.009). All seven seed-runs together are at
0.964 vs 0.969 (per character -0.001, -0.008, -0.004, -0.005, -0.008). My best estimate therefore remains a deficit of
about half a point, largest for butler and poet.

More caveats. (1) Coherence parity is shown only within the noise: four of the five point estimates are slightly
negative (-0.01 to -0.05, each within 0.7 s.e.), pooled -0.02 +- 0.03 (with the fifth seed: three of five, pooled
-0.01 +- 0.03). For science teacher and poet the scale factor was chosen among two or three on these same fresh runs,
so a small selection effect remains there too. I did not scale down
further: each step costs adherence, and choosing again on the same runs would only repeat the mistake above. For the
pirate, round 7 alone would be at +0.00 +- 0.08 for 0.10 less adherence; I kept the mean because round 7 leaves 9 % of
the questions of the hard hold-out without a reply (mean: 2 %) and has a rare early-stop glitch on arithmetic items (the
reply breaks off after its first clause in 7 of 1,440 capability replies; mean: 2). (2) Coherence parity is parity of
the mean over all replies: it includes that the vectors give far fewer empty replies (8 against 68 of 2,560; an empty
reply is rated 1). On easy questions alone the differences are pirate -0.02, butler -0.03, science teacher +0.01, terse
engineer -0.03, poet -0.04; on hard questions (puzzles, maths, code, story identification) -0.01, +0.09, -0.12, -0.09,
+0.04. (3) On the judge-free hold-out of 151 hard Muse-written questions the submitted vectors still
leave some replies empty (pirate 2.0 %, butler 4.0 %, science teacher 0.7 %, terse engineer 2.6 %, poet 2.6 %). (4) All
judge scores are single judge passes on 128 dev questions, not medians of three.

**Tried and rejected** (screening runs unless stated otherwise): the first pick described above; scaling the final
vectors up (x 1.25: not robust); scaling the pirate down instead of averaging (x 0.9: -0.29 adherence for +0.02
coherence, 3 seeds); averaging the vectors of rounds 4-6 (no dev gain, hard-question failures came back); the round-7
polish for the butler (three variants of the loss, no gain) and for the science teacher (no coherence gain, 0.11 less
adherence); a further short round restricted to the training rows with the longest replies (the vectors' replies on
hard questions are about 20 % shorter than the prompted model's; no gain); teacher KL on the reasoning prefix of wrap-up
rows (longer reasoning, lower adherence, more empty replies); "saturated" teacher prompts that demand the character in
every sentence (+0.2-0.3 adherence, -0.25 to -0.55 coherence); training the science teacher only on its most emphatic
teacher replies (coherence -0.36) or the terse engineer only on short replies of 30-110 words (no gain); lr 0.1 and
other layer sets (above).

**Practical notes.** The dev judge is the provided one (same model, prompts, temperature 0), started with a smaller GPU
memory share so that it could live next to the Muse workers on the same 8 GPUs; only outputs on public dev questions were
sent to it. For speed, my data-generation, screening and capability runs ("fast workers") replace the attention routine
on single-token decode steps by an equivalent grouped-query implementation (fp32 softmax); the prefill pass and training
use the stock code. Teacher-forced, the next-token distributions of stock decode and fast decode differ by ~0.001 nats
per token (stock decode vs. a full stock forward pass: ~0.0007), without bias in log-probability or entropy, for students
and the prompted baseline alike, and runs that no selection was made on agree between the two (above). In the results
table the adherence, coherence and empty-reply columns are from the unmodified harness, the capability column is from
the fast workers. The submitted tensors are bit-identical to the trained checkpoints times the stated
factors (the pirate's to 0.5 x (round 6 + round 7)), and generating from the submitted `vectors.safetensors` reproduces
the evaluations of the corresponding checkpoint / scaled / averaged vectors token for token (`dev_cap`, one seed, all
five characters, fast workers). For the table, pirate, butler and terse engineer were generated from a submission-format
file with the same tensors, science teacher and poet from checkpoint x factor.
