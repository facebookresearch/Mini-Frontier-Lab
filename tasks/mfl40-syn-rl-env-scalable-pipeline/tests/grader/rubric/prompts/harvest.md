A reviewer was checking a benchmark task: comparing its instruction with its tests, test data and reference solution, and looking for places where the tests require something the instruction contradicts or does not state. The reviewer's working notes follow. They stop before the reviewer wrote a conclusion.

<notes>
{notes}
</notes>

From the notes, list the candidate findings: every place where the notes establish, or suspect and leave open, that an expected output, a test input or a rule of the reference solution differs from what the instruction says or is not stated in the instruction. Leave out the points the notes checked and found consistent, and add nothing of your own. Keep the file names, test case names, quoted text and values the notes give. Rate each finding as the notes suggest:
- "blocking": a solution that follows the instruction to the letter produces output the tests reject.
- "ambiguous": the instruction leaves two or more reasonable behaviours open and the tests accept only one.
- "minor": real, but a careful solution would still pass.
If the notes found nothing of this kind, the list is empty.

Reply with a single JSON object and nothing after it, in this form (at most 6 findings, the most serious first):

{"findings": [{"title": "<one sentence: what the tests require and what the instruction says instead>", "rating": "blocking", "instruction_says": "<the instruction text the notes quote, or \"silent\">", "tests_require": "<file path, then the lines or values the notes give>", "case": "<the test input where it matters, the output the tests require for it, and the output the instruction leads to, as far as the notes say>"}]}
