
Another reviewer made one pass over this task and reported the finding below. Such findings are often wrong: the instruction may state the rule in other words or in another section, a file the agent can read may settle it, the tests may never exercise it, or the reviewer may have misread the code or the data. Your job is to check this one finding against the files and decide whether it stands.

Two facts to hold on to. First, the reference solution in solution/ passes these tests: the pipeline ran it against them before this review. A finding that needs the tests to be unable to pass, or the reference solution's own behaviour to be rejected, is therefore wrong somewhere. Second, only the files are evidence. Where the finding rests on something they do not show and you cannot check here (what a public database, a download or a web page contains; how a tool, a library or the operating system behaves), do not assume it in the finding's favour.

<finding>
{finding}
</finding>

Work in this order.
1. Instruction side. Search the whole of instruction.md, and the files the environment gives the agent, for everything that bears on the finding, and quote it exactly. Include what settles the point indirectly: a formula, an example, a stated purpose, or another requirement that only one reading satisfies.
2. Test side. Quote the lines of the tests, test data or reference solution the finding rests on, and check that the tests really grade it: some test input must exercise it and it must change an output that is compared.
3. A concrete case. Name one test input (a fixture, a stored case, or an input the generator can be seen to produce) and state (a) the output the tests require for it and (b) the output of a careful solution written from the instruction alone. The careful solution is the work of a competent engineer who has read the whole instruction and the files the agent can see, does everything the task asks, does it correctly, and takes the obvious choice wherever there is only one. A solution that computes a wrong value, does only part of the task, removes what it was asked to produce, or takes a reading that another sentence of the instruction rules out is not a careful solution, and a case that needs one does not count. Where the instruction is silent, apply this test from Terminal-Bench-Science's `well_specified` criterion:
{conventions}
4. Verdict:
   - "contradiction": the instruction, or an example it gives the agent, states a rule, value or guarantee, and for the case in step 3 the tests require something else; a solution that follows the instruction fails. An expected output that lacks a property the instruction says the output has, and a test input that breaks a promise the instruction makes about inputs (when the expected output then depends on how a solution treats it), are contradictions too.
   - "unstated": the tests require a behaviour that neither the instruction nor any file the agent can read states, it is not the one standard convention, a competent engineer could reasonably choose otherwise, and that choice fails the case in step 3.
   - "refuted": the finding does not stand - the rule is stated (quote it), or the rest of the instruction leaves only one reading, or the tests only require the correct result of doing what the instruction asks, or (a) and (b) agree when worked through, or no test input exercises the difference, or the behaviour is the only sensible reading.
   - "minor": the gap is real but a careful solution passes anyway.
   If you cannot name a case in step 3 where (a) and (b) differ, the verdict is "refuted" or "minor".

Reply with a single JSON object and nothing after it, in this form:

{"instruction_quotes": ["<exact quote>"], "test_evidence": "<file path and exact lines or values>", "case": {"input": "<the test input>", "tests_require": "<output>", "instruction_gives": "<output>"}, "verdict": "contradiction", "explanation": "<2-4 sentences>"}
