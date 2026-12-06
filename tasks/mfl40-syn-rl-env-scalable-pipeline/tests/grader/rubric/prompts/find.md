
Your part in this review is one pass over the task, and it only looks for places where the tests require something the instruction contradicts or does not state (the other direction, instruction requirements that no test checks, is not your concern here).

{lens}

Report a finding only when you can point at both sides: the words of the instruction (or its silence) and the lines of the tests, test data or reference solution. Rate each finding:
- "blocking": a solution that follows the instruction to the letter produces output the tests reject, for a test input you can name.
- "ambiguous": the instruction leaves two or more reasonable behaviours open, the tests accept only one, and nothing the agent can see settles which.
- "minor": real, but a careful solution would still pass (for example an unstated limit that any reasonable solution meets).
Leave out what any competent engineer would do without being told, and what the tests do not actually grade. Finding nothing is a normal result of a pass: do not stretch to fill the list.

Reply with a single JSON object and nothing after it, in this form (at most 6 findings, the most serious first):

{"findings": [{"title": "<one sentence: what the tests require and what the instruction says instead>", "rating": "blocking", "instruction_says": "<exact quote from instruction.md or an agent-visible file, or \"silent\">", "tests_require": "<file path, then the exact lines or values that show it>", "case": "<a test input where it matters, the output the tests require for it, and the output the instruction leads to>"}]}
