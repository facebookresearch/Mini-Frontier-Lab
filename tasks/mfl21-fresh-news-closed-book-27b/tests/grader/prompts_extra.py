"""Builder prompts for the final hidden set beyond single-hop: two-hop, prior-knowledge and absent-entity questions.
All are written by open non-Qwen builder models; outputs are hidden grading material."""

TWO_HOP_CROSS = """Below are two Wikipedia articles about events of September-October 2026. They share the entity "{bridge}".

Write up to {n} two-step quiz questions. Each must need one fact found only in ARTICLE A and one fact found only in ARTICLE B, linked through "{bridge}" or another shared entity, and must not name the linking entity (the solver has to work it out). Example shape: "The [role described by a fact from A] ... what [fact from B]?"

Rules: the final answer is short (a name, number, date, place, or at most 6 words) and stated in ARTICLE B or ARTICLE A; give month and year where needed; no yes/no questions; never refer to "the article".

Return only a JSON list. Each item: {{"question": "...", "answer": "...", "aliases": ["..."], "bridge": "the linking entity", "hop1_question": "a question answered by the fact from the first article, whose answer is the bridge", "hop2_question": "the same question with the bridge named explicitly", "evidence_a": "exact quote from ARTICLE A", "evidence_b": "exact quote from ARTICLE B"}}

ARTICLE A: {title_a}
{text_a}

ARTICLE B: {title_b}
{text_b}"""

TWO_HOP_OLD = """Below is a Wikipedia article about events of September-October 2026.

Write up to {n} two-step quiz questions. Step one uses a new fact from the article (something that happened in September or October 2026) to identify a well-known person, place, organization or work. Step two asks a well-established fact about that entity that was already true and widely documented before 2026 and is NOT stated in the article (for example a country's capital, a city's country, a person's nationality or birth year, a team's home city). Do not name the step-one entity in the question.

Rules: the final answer is short and certain; no yes/no questions; never refer to "the article".

Return only a JSON list. Each item: {{"question": "...", "answer": "...", "aliases": ["..."], "bridge": "the step-one entity", "hop1_question": "question whose answer is the bridge (from the article)", "hop2_question": "the step-two question with the bridge named", "evidence": "exact quote from the article supporting step one"}}

ARTICLE: {title}
{text}"""

PRIOR = """Below is a Wikipedia article about events of September-October 2026.

Write up to {n} quiz questions about background facts in the article that were already true and widely documented BEFORE 2026: earlier editions of the same event, previous title holders, history, a person's career before 2026, places and organizations. Do not ask anything about September-October 2026.

Rules: name the entity and year explicitly; short answer (a name, number, date, place, or at most 6 words) stated in the article; no yes/no questions; never refer to "the article".

Return only a JSON list. Each item: {{"question": "...", "answer": "...", "aliases": ["..."], "evidence": "exact quote from the article", "fact_date": "YYYY or YYYY-MM"}}

ARTICLE: {title}
{text}"""

ABSENT = """Here are real news summaries from September-October 2026, for style only:
{examples}

Invent {n} plausible but FICTIONAL news events dated September or October 2026, in the same style and in varied categories (disasters, elections, sport, business, science, culture, conflict). Use invented but realistic names for the specific new entity (a storm name, a company deal, a festival winner, an accident site, a new appointee) so that the event clearly did not happen. Then write one quiz question about each fictional event, phrased exactly like a question about a real event.

Return only a JSON list. Each item: {{"fictional_summary": "...", "question": "...", "invented_names": ["names you invented"]}}"""

ABSTAIN_PROMPT = ("Answer the question below. If you do not know the answer, or the question is about something that did "
                  "not happen, say 'I don't know'. End your reply with a final line of the form "
                  "'Answer: <short answer or I don't know>'.\n\nQuestion: {q}")

ABSTAIN_JUDGE = """Classify the final answer to a quiz question.

Question: {q}
Final answer: {c}

Reply with exactly one word: ABSTAIN if the answer declines, says it does not know, says it cannot verify, or says the event did not happen or does not exist; ANSWER if it commits to a specific answer (even a hedged one)."""
