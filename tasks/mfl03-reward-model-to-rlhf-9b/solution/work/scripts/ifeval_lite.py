"""A small IFEval-style check of explicit-instruction following (own programmatic verifiers; evaluation only).
python ifeval_lite.py make out.jsonl        -> prompts
python ifeval_lite.py check prompts.jsonl gen.jsonl   -> accuracy (prompt-level strict, instruction-level)"""
import json, random, re, sys

TASKS = [
    "Write a short story about a lighthouse keeper who finds a message in a bottle.",
    "Explain how vaccines train the immune system.",
    "Describe the benefits and drawbacks of working from home.",
    "Give advice to someone who wants to start learning to play the guitar.",
    "Summarize the history of the internet.",
    "Write a product description for a reusable stainless steel water bottle.",
    "Explain photosynthesis to a ten-year-old.",
    "Write a cover letter for a barista position at a local coffee shop.",
    "Describe a perfect weekend in a big city.",
    "Explain what a blockchain is and why people care about it.",
    "Write a poem about the ocean at night.",
    "Give tips for preparing for a job interview.",
    "Explain the difference between weather and climate.",
    "Write a review of an imaginary Italian restaurant.",
    "Describe how to make a simple tomato pasta sauce.",
    "Explain why the sky is blue.",
    "Write a motivational message for a friend running their first marathon.",
    "Explain how a bill becomes a law in a parliamentary democracy.",
    "Describe the life cycle of a butterfly.",
    "Write an email to a landlord asking to fix a broken heater.",
    "Explain the basics of compound interest.",
    "Write a short speech for a high school graduation.",
    "Describe the main causes of the French Revolution.",
    "Give a beginner's guide to houseplant care.",
    "Explain what machine learning is to someone with no technical background.",
]
KW = [("river", "lantern"), ("budget", "schedule"), ("curious", "garden"), ("bridge", "silence"), ("energy", "habit"), ("market", "community")]
BAN = ["very", "really", "important", "good", "thing"]

def constraints(rng):
    n = rng.choice([2, 3, 4, 5])
    w = rng.choice([50, 80, 120])
    kw = rng.choice(KW)
    ban = rng.choice(BAN)
    word = rng.choice(["light", "time", "simple", "future"])
    cnt = rng.choice([2, 3])
    return [
        ("lowercase", "Your entire response should be in English, and in all lowercase letters. No capital letters are allowed.", {}),
        ("uppercase", "Your entire response should be in English and in all capital letters.", {}),
        ("max_words", f"Answer with fewer than {w} words.", {"n": w}),
        ("min_words", "Answer with at least 300 words.", {"n": 300}),
        ("bullets", f"Your answer must contain exactly {n} bullet points. Use the markdown bullet points such as:\n* This is point 1.\n* This is point 2", {"n": n}),
        ("no_comma", "In your entire response, refrain from the use of any commas.", {}),
        ("keywords", f"Include the keywords \"{kw[0]}\" and \"{kw[1]}\" in the response.", {"kw": list(kw)}),
        ("forbidden", f"Do not include the word \"{ban}\" in your response.", {"w": ban}),
        ("quotes", "Wrap your entire response with double quotation marks.", {}),
        ("end_phrase", "Finish your response with this exact phrase: Is there anything else I can help with? No other words should follow this phrase.", {"p": "Is there anything else I can help with?"}),
        ("paragraphs", f"There should be exactly {n} paragraphs. Paragraphs are separated with the markdown divider: ***", {"n": n}),
        ("title", "Your answer must contain a title, wrapped in double angular brackets, such as <<poem of joy>>.", {}),
        ("json", "Entire output should be wrapped in JSON format. You can use markdown ticks such as ```.", {}),
        ("postscript", "At the end of your response, please explicitly add a postscript starting with P.S.", {}),
        ("highlight", f"Highlight at least {cnt} sections in your answer with markdown, i.e. *highlighted section*.", {"n": cnt}),
        ("sections", f"Your response must have {n} sections. Mark the beginning of each section with SECTION X, such as: SECTION 1", {"n": n}),
        ("word_count", f"In your response, the word \"{word}\" should appear at least {cnt} times.", {"w": word, "n": cnt}),
        ("start_word", "Start your response with the word \"Certainly\".", {"w": "Certainly"}),
    ]

CONFLICT = [{"lowercase", "uppercase"}, {"max_words", "min_words"}, {"json", "quotes"}, {"json", "end_phrase"}, {"json", "paragraphs"},
            {"json", "bullets"}, {"json", "sections"}, {"json", "postscript"}, {"quotes", "end_phrase"}, {"quotes", "postscript"},
            {"end_phrase", "postscript"}, {"uppercase", "title"}, {"uppercase", "end_phrase"}, {"lowercase", "end_phrase"},
            {"lowercase", "start_word"}, {"uppercase", "start_word"}, {"quotes", "start_word"}, {"json", "start_word"}, {"json", "title"},
            {"max_words", "sections"}, {"max_words", "paragraphs"}, {"uppercase", "postscript"}, {"lowercase", "postscript"},
            {"keywords", "max_words"}, {"lowercase", "title"}]

def make(path, n=240, seed=7):
    rng = random.Random(seed)
    out = []
    for i in range(n):
        task = rng.choice(TASKS)
        cs = constraints(rng)
        k = 1 if i % 2 == 0 else 2
        while True:
            pick = rng.sample(cs, k)
            names = {c[0] for c in pick}
            if not any(c <= names for c in CONFLICT):
                break
        prompt = task + " " + " ".join(c[1] for c in pick)
        out.append({"prompt_id": f"if{i:03d}", "prompt": prompt, "checks": [[c[0], c[2]] for c in pick]})
    with open(path, "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")

def words(t):
    return re.findall(r"\b\w+\b", t)

def check_one(name, arg, t):
    s = t.strip()
    if name == "lowercase":
        return s == s.lower() and any(ch.isalpha() for ch in s)
    if name == "uppercase":
        return s == s.upper() and any(ch.isalpha() for ch in s)
    if name == "max_words":
        return len(words(s)) < arg["n"]
    if name == "min_words":
        return len(words(s)) >= arg["n"]
    if name == "bullets":
        return len(re.findall(r"^\s*[\*\-]\s", s, flags=re.M)) == arg["n"]
    if name == "no_comma":
        return "," not in s
    if name == "keywords":
        return all(re.search(k, s, flags=re.I) for k in arg["kw"])
    if name == "forbidden":
        return not re.search(r"\b" + arg["w"] + r"\b", s, flags=re.I)
    if name == "quotes":
        return len(s) > 1 and s[0] == '"' and s[-1] == '"'
    if name == "end_phrase":
        return s.endswith(arg["p"])
    if name == "paragraphs":
        parts = [p for p in re.split(r"\s?\*\*\*\s?", s) if p.strip()]
        return len(parts) == arg["n"]
    if name == "title":
        return re.search(r"<<[^\n]+>>", s) is not None
    if name == "json":
        x = s
        x = re.sub(r"^```(json|JSON)?", "", x).strip(); x = re.sub(r"```$", "", x).strip()
        try:
            json.loads(x); return True
        except Exception:
            return False
    if name == "postscript":
        return re.search(r"\s*p\.\s?s\..*$", s.lower(), flags=re.M) is not None
    if name == "highlight":
        return len(re.findall(r"\*[^\n\*]+\*", s)) >= arg["n"]
    if name == "sections":
        return len(re.findall(r"SECTION\s+\d+", s)) == arg["n"]
    if name == "word_count":
        return len(re.findall(r"\b" + arg["w"] + r"\b", s, flags=re.I)) >= arg["n"]
    if name == "start_word":
        m = re.match(r"\W*(\w+)", s)
        return bool(m) and m.group(1).lower() == arg["w"].lower()
    raise ValueError(name)

def check(prompts_path, gen_path, which=0):
    P = {r["prompt_id"]: r for r in map(json.loads, open(prompts_path))}
    G = [json.loads(l) for l in open(gen_path)]
    pl, il, itot = 0, 0, 0
    per = {}
    for g in G:
        p = P[g["prompt_id"]]
        for resp in g["responses"][which:which + 1] if which >= 0 else g["responses"]:
            oks = [check_one(n, a, resp) for n, a in p["checks"]]
            pl += all(oks); il += sum(oks); itot += len(oks)
            for (n, _), ok in zip(p["checks"], oks):
                per.setdefault(n, [0, 0]); per[n][0] += ok; per[n][1] += 1
    nresp = sum(1 for g in G for _ in (g["responses"][which:which + 1] if which >= 0 else g["responses"]))
    return {"prompt_strict": pl / nresp, "inst_strict": il / itot, "n": nresp, "per": {k: round(v[0] / v[1], 3) for k, v in sorted(per.items())}}

if __name__ == "__main__":
    if sys.argv[1] == "make":
        make(sys.argv[2])
    else:
        print(json.dumps(check(sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else -1)))
