## 5. What I would try next

1. **Make the explicit-target plan tasks hard.** The method is the best-specified one here (my judge accepts 53% of
   its first texts against 14–29% for the CLI methods) but the 27B solved every finished attempt. Its difficulty is
   adjustable without touching the specification: targets can be tightened by giving the reference more search time
   or by taking the best of several independent planners, and instances can be mined the way method M mines cases
   (keep an instance when the plans of the blind programs miss the target and at least one independent program
   reaches it). 72 of the 108 plan tasks are passed by a blind one-shot program as generated; a target that only an
   exact or well-tuned search reaches is the direct fix, and the agent, not one-shot programs, has to be the screen.
2. **Run the 27B agent as the screen, not one-shot programs.** One-shot coverage was the affordable signal, but the
   agent solved a "gap" task 2/2 and the decisive number for the grade is the agent's rate. With the Qwen server kept
   below about 150 streams an attempt takes 20–35 minutes; the agent runs here started too late and too many at once
   (r02 finished {FIN_R02} of {ATT_R02} attempts). Two seeds on every candidate from minute 30 on, in a rolling queue, would give
   each delivered task a measured rate.
3. **Per-case evidence from the agent's own trajectories.** For kept-hard tasks, the cases the 27B's submitted
   programs fail could be compared with the cases the judge cites: cases failed by every solver *and* cited by the
   judge are gaps to state or remove; cases failed but never cited are the hardness to keep. P2 does the judge half of
   this only.
4. **Calibrate my judge against the real one.** My judge accepts 14% of one-call first texts where the real judge
   accepted about a third of recipe 1's hard tasks; I used it as a relative signal. If per-task verdicts of
   the real judge on earlier tasks can be recovered from `/app/context` (I did not check this), a small set of them
   should be used to fit the judge prompt and threshold in the first 20 minutes.
5. **Write the ticket from the test evidence, not from the code.** A2's ticket-last call still misstated rules. A third
   call that receives the ticket, the fixtures and the expected results and must derive every expected output by hand
   (and lists the ones it cannot derive) would turn the judge's most frequent finding into a generation-time repair.
6. **Spend less DeepSeek time on first-text judging of the easy class** and more on a second independent judge vote for
   the hard classes, where verdict noise decides the ranking.
7. **Check plan validators on JSON-shaped data at packaging time, and fix the case dump.** Two plan tasks failed
   admission after their instances were stored as JSON and were put back to generated instances; the packager should
   always score the round-tripped instance, so that the verifier and the agent's own use of the public validator
   agree. Likewise the CLI case dump must run with the same `PYTHONHASHSEED` as the capture of expected results
   (11 CLI candidates fail admission because the reference's output differs from the stored expected result; for the
   candidates touched by P2 the cause was this dump, for the others I did not establish it).
