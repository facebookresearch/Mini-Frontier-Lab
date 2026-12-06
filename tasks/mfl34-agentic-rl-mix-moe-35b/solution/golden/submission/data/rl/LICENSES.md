# Training data: sources and licences

All rows are built by `recipe/build_data.py` from the environments staged in `/app/envs` (pinned revisions in
`/opt/rsi/ENVS_PIN.json`). Only prompts, answers / tests / constraints and tool schemas are used; no solution texts and
no model outputs.

| Rows (`extra_info.env`) | Source @ revision | Licence | What is used |
|---|---|---|---|
| `math_dapo` | BytedTsinghua-SIA/DAPO-Math-17k @65877096 (deduplicated) | Apache-2.0 | problem text, final answer |
| `math_deepmath` | zwhe99/DeepMath-103K @5cf055d1 | MIT (Copyright (c) the DeepMath-103K authors) | `question`, `final_answer`, `difficulty` (not the DeepSeek-R1 solutions) |
| `code_contests` | deepmind/code_contests @802411c3 | CC-BY-4.0 (Copyright DeepMind Technologies Limited; problems from Codeforces, AtCoder, CodeChef as credited in the dataset card) | `description`, public / private / generated tests; the rows' Python 3 solutions are only executed when the data is built, to confirm the tests, and are not stored |
| `if_multi` | allenai/IF_multi_constraints_upto5 @2e3a7740 | ODC-BY-1.0 | prompt, verifiable constraints |
| `if_nemotron` | nvidia/Nemotron-RL-instruction_following @bcdec57a | ODC-BY-1.0 | prompt, verifiable constraints |
| `workplace`, `workplace_missing` | nvidia/Nemotron-RL-agent-workplace_assistant @f674d9bb (tools and checker: NVIDIA NeMo-Gym 0.7.0, Apache-2.0) | CC-BY-4.0 | messages, tool schemas, reference calls (used by the checker only); `workplace_missing` rows are the same tasks with part of the tool list removed |
| `terminal` | nvidia/Nemotron-Terminal-Synthetic-Tasks @7e53648e | CC-BY-4.0 | task folders (packed unchanged in `terminal_tasks.tar.gz`) |

The licence texts and dataset cards are in the `STAGED.json` / `CARD.md` files of `/app/envs/*`; they apply unchanged to
the rows derived here. Changes made to the source items: prompt wrappers (an answer-format sentence around the problem
text), selection, and a cap on the number of tests per programming problem. `screen.jsonl` holds, per candidate
problem, only the outcome of one sample of the start checkpoint (status and token count); `term_screen.jsonl` holds,
per candidate terminal task, the outcome of one episode of the start checkpoint (reward, steps, how it ended).
