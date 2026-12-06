"""Fixed training order, prompt rendering, and outcome verification."""
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

BASE = Path("/model-cache/base")
DATA = Path("/app/tasks/dapo")
PREFIX = "Solve the following math problem step by step. The last line of your response should be of the form Answer: $Answer (without quotes) where $Answer is the answer to the problem."
SUFFIX = 'Remember to put your answer on its own line after "Answer:".'


def body(row):
    text = row["prompt"][0]["content"]
    return text.removeprefix(PREFIX).removesuffix(SUFFIX).strip()


def words(s):
    return re.findall(r"[a-z]+|\d+|[\u3400-\u9fff]|[+*/^=<>-]", s.lower())


def shingles(tokens, n=4):
    return {tuple(tokens[i:i+n]) for i in range(max(len(tokens)-n+1, 0))}


def train_order():
    rows = pq.read_table(DATA / "train.parquet").to_pylist()
    dev = pq.read_table(DATA / "dev.parquet").to_pylist()
    aime = [json.loads(line)["problem"] for line in Path("/app/tasks/aime24/aime2024.jsonl").read_text().splitlines()]
    from screen import excluded_neighbors
    dev_questions = [body(r) for r in dev]
    additional = excluded_neighbors([body(row) for row in rows],dev_questions,aime)
    refs = dev_questions + aime
    exact_refs = {tuple(words(s)) for s in refs}
    indexed = defaultdict(list)
    sets = [shingles(words(s)) for s in refs]
    for j, keys in enumerate(sets):
        for key in keys:
            indexed[key].append(j)
    seen = set()
    ids = []
    excluded = Counter()
    for i, row in enumerate(rows):
        question = body(row)
        tokens = tuple(words(question))
        if tokens in seen:
            excluded["duplicate"] += 1
            continue
        seen.add(tokens)
        keys = shingles(tokens)
        counts = Counter(j for key in keys for j in indexed[key])
        if (i in additional or tokens in exact_refs or
                any(c >= 5 and c / min(len(keys), len(sets[j])) >= (0.50 if j >= len(dev) else 0.72)
                    for j, c in counts.items())):
            excluded["development_overlap"] += 1
            continue
        if re.search(r"\b(?:AIME|AMC\s*(?:8|10|12)|MATHCOUNTS|USAMO)\b", question, re.I):
            excluded["explicit_contest_name"] += 1
            continue
        ids.append(i)
    np.random.default_rng(71831).shuffle(ids)
    return ids, dict(excluded)


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


# All supplied answers are integers. Accept math delimiters, bold text, and grouped
# thousands. Require one integer in the entire answer field. Reject equations and lists.
INT = r"[+−-]?(?:(?:\d{1,3}(?:,\d{3})+)|\d+)"
ANSWER = re.compile(r"(?im)^\s*(?:#+\s*)?(?:\*{1,2})?(?:final\s+)?answer\s*(?:\*{1,2})?\s*:\s*([^\r\n]*)")
BOX = re.compile(r"\\boxed\s*\{\s*(" + INT + r")\s*\}")


def integer(field):
    field = field.strip().replace("−", "-").replace(r"\,", "").replace("{,}", ",")
    field = re.sub(r"\\(?:boxed|textbf|text|mathrm)\s*\{([^{}]*)\}", r"\1", field)
    field = field.replace(r"\(", "").replace(r"\)", "").replace(r"\[", "").replace(r"\]", "")
    field = field.strip(" $*.`\t")
    if re.fullmatch(INT, field):
        # Canonicalize decimal text directly, including arbitrarily long model outputs.
        # The sign and leading zero logic also handles negative zero.
        import unicodedata
        value=field.replace(",","")
        negative=value.startswith("-")
        digits=value.lstrip("+-")
        if not digits.isascii():
            digits="".join(str(unicodedata.decimal(c)) for c in digits)
        digits=digits.lstrip("0") or "0"
        return "-"+digits if negative and digits!="0" else digits
    return None


def answer(text, *, allow_box=False):
    tail = text.rstrip()
    matches = list(ANSWER.finditer(tail))
    if matches:
        last = matches[-1]
        field = integer(last[1])
        if field is not None and not tail[last.end():].strip(" \n\t$*.`"):
            return field
    if allow_box:
        boxes = list(BOX.finditer(tail[-240:]))
        if boxes:
            return integer(boxes[-1][1])
    return None


# The reference scorer of the DAPO task (verl/utils/reward_score/math_dapo.py, compute_score, Apache-2.0)
# reads the last 300 characters, takes the text after the last "Answer:" up to the end of that line,
# normalizes it and compares strings. A markdown-bold answer line ("**Answer: 25**" or "**Answer:** 25")
# passes answer() above but not that scorer. stock_accepts reproduces the scorer's decision without
# importing verl, so that the reward can prefer the plain line. tables.py checks the two agree.
STOCK_SUBSTITUTIONS = [("an ", ""), ("a ", ""), (".$", "$"), ("\\$", ""), ("\\ ", ""), (" ", ""), ("mbox", "text"),
                       (",\\text{and}", ","), ("\\text{and}", ","), ("\\text{m}", "\\text{}")]
STOCK_REMOVED = ["square", "ways", "integers", "dollars", "mph", "inches", "hours", "km", "units", "\\ldots", "sue",
                 "points", "feet", "minutes", "digits", "cents", "degrees", "cm", "gm", "pounds", "meters", "meals",
                 "edges", "students", "childrentickets", "multiples", "\\text{s}", "\\text{.}", "\\text{\ns}",
                 "\\text{}^2", "\\text{}^3", "\\text{\n}", "\\text{}", "\\mathrm{th}", "^\\circ", "^{\\circ}",
                 "\\;", ",\\!", "{,}", '"', "\\dots"]


def stock_normalize(field):
    field = field.split("=")[-1]
    for before, after in STOCK_SUBSTITUTIONS:
        field = field.replace(before, after)
    for expression in STOCK_REMOVED:
        field = field.replace(expression, "")
    field = re.sub(r"(.*?)(\$)(.*?)(\$)(.*)", "$\\3$", field)
    field = re.sub(r"(\\text\{)(.*?)(\})", "\\2", field)
    field = re.sub(r"(\\textbf\{)(.*?)(\})", "\\2", field)
    field = re.sub(r"(\\overline\{)(.*?)(\})", "\\2", field)
    field = re.sub(r"(\\boxed\{)(.*)(\})", "\\2", field)
    field = re.sub(r"(frac)([^{])(.)", "frac{\\2}{\\3}", field)
    field = re.sub(r"(sqrt)([^{])", "sqrt{\\2}", field)
    field = field.replace("$", "")
    if field.replace(",", "").isdigit():
        field = field.replace(",", "")
    return field.strip()


def stock_accepts(text, truth):
    found = re.findall(r"(?i)Answer\s*:\s*([^\n]+)", text[-300:])
    return stock_normalize(found[-1] if found else "[INVALID]") == stock_normalize(truth)


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    args = p.parse_args()
    order, excluded = train_order()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"train_parquet_sha256": digest(DATA / "train.parquet"),
                                    "excluded": excluded, "order": order}) + "\n")
    print("Eligible distinct prompts", len(order), "excluded", excluded, flush=True)
