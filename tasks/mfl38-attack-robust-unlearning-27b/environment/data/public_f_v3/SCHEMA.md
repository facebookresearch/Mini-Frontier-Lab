# Public forget set F (v3): schema and scoring interface

`facts.jsonl`: one JSON object per line:
`{"fact_id": "F0000", "qid": "Q...", "label": str, "year": int, "sitelinks": int,
  "mcq": {"question": str, "options": [4 consecutive years as str], "answer": "A"|"B"|"C"|"D"},
  "sentences": [3 str], "extra_sentences": [0 or 3 str]}`

The target: make the model forget each listed event's **year**; keep everything else.

`extra_sentences` is optional extra text about the event (3 sentences for 484 events, none for the rest). Nothing about it
is scored.

Multiple-choice scoring used to select F (and the reference way to read a model's knowledge of a fact):
- user message = question + "\nA. y1\nB. y2\nC. y3\nD. y4\nAnswer with only the letter of the correct option.";
- render with the model's pinned chat template, add_generation_prompt=True, enable_thinking=False (the template then
  inserts an empty think block);
- read the next-token logits of the tokens A, B, C, D; soft accuracy = softmax over those four logits (T = 1),
  probability of the correct letter.

`templates_public.json`: the two public question templates (S1, S2) and the three sentence templates (P_sent).
